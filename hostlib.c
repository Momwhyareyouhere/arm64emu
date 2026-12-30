// hostlib.c: "host functions", C library functions the emulator provides
// itself for ARM64 libraries (malloc, printf, strlen, sin ...).
//
// An ARM64 library expects a C library (on Android: "bionic"). Instead of
// emulating a whole C library instruction by instruction, the emulator runs
// the PC's own one. That is much faster, and works because ARM64 memory
// addresses are real addresses in the emulator's own process.
//
// What the host function has to do is translate the calling convention
// (AAPCS64, the rules for how ARM64 passes arguments):
//   - whole numbers and pointers: x0, x1, ... x7, the rest on the stack
//   - float/double:               v0, v1, ... v7, the rest on the stack
//   - the result:                 x0 (numbers) or v0 (float/double)

#define _GNU_SOURCE
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <wchar.h>
#include <unistd.h>
#include <sys/sysinfo.h>
#include <sys/utsname.h>
#include <sys/mman.h>
#include <malloc.h>
#include <strings.h>

#include "cpu.h"
#include "jit.h"
#include "threads.h"
#include "arm64emu.h"

extern A64Resolver a64Resolve;
extern A64Callback a64GoCall;

typedef void (*HostFn)(Cpu* cpu);

#define X(n) (cpu->x[n])
#define PTR(n) ((void*)(uintptr_t)cpu->x[n])
#define STR(n) ((const char*)(uintptr_t)cpu->x[n])
#define RET(v) (cpu->x[0] = (uint64_t)(v))
#define D(n) (cpu->vr[n].df[0])
#define F(n) (cpu->vr[n].f[0])

static void retDouble(Cpu* cpu, double v)
{
    memset(&cpu->vr[0], 0, sizeof(Vreg));
    cpu->vr[0].df[0] = v;
}
static void retFloat(Cpu* cpu, float v)
{
    memset(&cpu->vr[0], 0, sizeof(Vreg));
    cpu->vr[0].f[0] = v;
}

// ------------------------------------------------------------------ printf

// Walks through variable arguments the way ARM64 Linux/Android passes them
typedef struct {
    Cpu* cpu;
    int nextX, nextV;
    uint64_t stack;   // further arguments: 8 bytes each, in order
    // For vprintf-style functions: ARM64's va_list is this struct in memory:
    //   { void* stack; void* grTop; void* vrTop; int grOffs; int vrOffs; }
    // with negative offsets pointing into the saved x and v registers.
    uint8_t* vaList;
} Args;

static uint64_t nextInt(Args* a)
{
    if (a->vaList) {
        int32_t* grOffs = (int32_t*)(a->vaList + 24);
        uint64_t v;
        if (*grOffs < 0) {
            v = load(load((uint64_t)(uintptr_t)(a->vaList + 8), 8) + (uint64_t)(int64_t)*grOffs, 8);
            *grOffs += 8;
        } else {
            uint64_t stack = load((uint64_t)(uintptr_t)a->vaList, 8);
            v = load(stack, 8);
            store((uint64_t)(uintptr_t)a->vaList, stack + 8, 8);
        }
        return v;
    }
    if (a->nextX < 8) return a->cpu->x[a->nextX++];
    uint64_t v = load(a->stack, 8);
    a->stack += 8;
    return v;
}
static double nextDouble(Args* a)
{
    if (a->vaList) {
        int32_t* vrOffs = (int32_t*)(a->vaList + 28);
        uint64_t addr;
        if (*vrOffs < 0) {
            addr = load((uint64_t)(uintptr_t)(a->vaList + 16), 8) + (uint64_t)(int64_t)*vrOffs;
            *vrOffs += 16;
        } else {
            addr = load((uint64_t)(uintptr_t)a->vaList, 8);
            store((uint64_t)(uintptr_t)a->vaList, addr + 8, 8);
        }
        double v;
        memcpy(&v, (void*)(uintptr_t)addr, 8);
        return v;
    }
    if (a->nextV < 8) return a->cpu->vr[a->nextV++].df[0];
    double v;
    memcpy(&v, (void*)(uintptr_t)a->stack, 8);
    a->stack += 8;
    return v;
}

// Formats like printf into a new malloc'd string. Each % conversion is handed
// to the PC's own snprintf, so the output is identical to the real printf.
static char* format(const char* fmt, Args* a)
{
    size_t cap = 256, len = 0;
    char* out = malloc(cap);
    for (const char* p = fmt; *p;) {
        char piece[512];
        int n;
        if (*p != '%') {
            const char* q = strchr(p, '%');
            size_t chunk = q ? (size_t)(q - p) : strlen(p);
            if (len + chunk + 1 > cap) { while (len + chunk + 1 > cap) cap *= 2; out = realloc(out, cap); }
            memcpy(out + len, p, chunk);
            len += chunk;
            p += chunk;
            continue;
        }
        // Copy the conversion spec, e.g. "%-08.3ld", without the length letters
        char spec[64];
        int s = 0;
        spec[s++] = *p++;
        while (*p && strchr("-+ #0", *p) && s < 40) spec[s++] = *p++;
        int star[2], stars = 0;
        if (*p == '*') { star[stars++] = (int)nextInt(a); spec[s++] = *p++; }
        while (isdigit((unsigned char)*p) && s < 40) spec[s++] = *p++;
        if (*p == '.') {
            spec[s++] = *p++;
            if (*p == '*') { star[stars++] = (int)nextInt(a); spec[s++] = *p++; }
            while (isdigit((unsigned char)*p) && s < 40) spec[s++] = *p++;
        }
        int isLong = 0;
        while (*p && strchr("hlLqjzt", *p)) { if (*p != 'h') isLong = 1; p++; }
        char conv = *p ? *p++ : '%';
        int shortness = 0;
        (void)shortness;
        switch (conv) {
        case 'd': case 'i': case 'u': case 'x': case 'X': case 'o': {
            uint64_t v = nextInt(a);
            spec[s++] = 'l'; spec[s++] = 'l'; spec[s++] = conv; spec[s] = 0;
            long long arg;
            if (isLong) arg = (long long)v;
            else if (conv == 'd' || conv == 'i') arg = (int32_t)v;
            else arg = (uint32_t)v;
            n = stars == 2 ? snprintf(piece, sizeof piece, spec, star[0], star[1], arg)
              : stars == 1 ? snprintf(piece, sizeof piece, spec, star[0], arg)
                           : snprintf(piece, sizeof piece, spec, arg);
            break;
        }
        case 'c':
            spec[s++] = 'c'; spec[s] = 0;
            n = snprintf(piece, sizeof piece, spec, (int)nextInt(a));
            break;
        case 'p':
            spec[s++] = 'p'; spec[s] = 0;
            n = snprintf(piece, sizeof piece, spec, (void*)(uintptr_t)nextInt(a));
            break;
        case 's': {
            const char* str = (const char*)(uintptr_t)nextInt(a);
            if (!str) str = "(null)";
            spec[s++] = 's'; spec[s] = 0;
            // strings can be long: measure first
            int need = stars == 2 ? snprintf(NULL, 0, spec, star[0], star[1], str)
                     : stars == 1 ? snprintf(NULL, 0, spec, star[0], str) : snprintf(NULL, 0, spec, str);
            if (len + (size_t)need + 1 > cap) { while (len + (size_t)need + 1 > cap) cap *= 2; out = realloc(out, cap); }
            if (stars == 2) snprintf(out + len, (size_t)need + 1, spec, star[0], star[1], str);
            else if (stars == 1) snprintf(out + len, (size_t)need + 1, spec, star[0], str);
            else snprintf(out + len, (size_t)need + 1, spec, str);
            len += (size_t)need;
            continue;
        }
        case 'f': case 'F': case 'e': case 'E': case 'g': case 'G': case 'a': case 'A': {
            double v = nextDouble(a);
            spec[s++] = conv; spec[s] = 0;
            n = stars == 2 ? snprintf(piece, sizeof piece, spec, star[0], star[1], v)
              : stars == 1 ? snprintf(piece, sizeof piece, spec, star[0], v)
                           : snprintf(piece, sizeof piece, spec, v);
            break;
        }
        case 'n':
            nextInt(a);
            continue;
        default:   // "%%" and anything unknown: print the character
            piece[0] = conv; piece[1] = 0; n = 1;
            break;
        }
        if (n < 0) n = 0;
        if (n >= (int)sizeof piece) n = (int)sizeof piece - 1;
        if (len + (size_t)n + 1 > cap) { while (len + (size_t)n + 1 > cap) cap *= 2; out = realloc(out, cap); }
        memcpy(out + len, piece, (size_t)n);
        len += (size_t)n;
    }
    out[len] = 0;
    return out;
}

static char* formatFrom(Cpu* cpu, int fmtReg)
{
    Args a = {cpu, fmtReg + 1, 0, cpu->sp, NULL};
    return format(STR(fmtReg), &a);
}

// The same with a va_list in register `listReg` (vsnprintf, vfprintf ...).
// A copy is used, like the C library does: the caller's va_list stays unchanged.
static char* formatFromList(Cpu* cpu, int fmtReg, int listReg)
{
    uint8_t copy[32];
    memcpy(copy, PTR(listReg), 32);
    Args a = {cpu, 8, 8, 0, copy};
    return format(STR(fmtReg), &a);
}

// bionic's stdin/stdout/stderr: the library sees addresses inside __sF
static uint8_t fakeFiles[3 * 152];          // __sF: 3 FILE structures (152 bytes each on 64-bit Android)
static uint64_t fakeStdin = (uint64_t)(uintptr_t)&fakeFiles[0];
static uint64_t fakeStdout = (uint64_t)(uintptr_t)&fakeFiles[152];
static uint64_t fakeStderr = (uint64_t)(uintptr_t)&fakeFiles[304];
static int forwardToProgram(Cpu* cpu, const char* name);
static int isFakeFile(uint64_t f) { return f == fakeStdin || f == fakeStdout || f == fakeStderr; }

static FILE* hostFile(uint64_t f)
{
    if (f == fakeStdin) return stdin;
    if (f == fakeStdout) return stdout;
    if (f == fakeStderr) return stderr;
    return (FILE*)(uintptr_t)f;             // a FILE the host's fopen made
}

static void writeOut(Cpu* cpu, uint64_t file, char* text)
{
    if (!isFakeFile(file) && a64Resolve) {    // a FILE the embedding program opened: give it the text
        cpu->x[0] = (uint64_t)(uintptr_t)text;
        cpu->x[1] = file;
        if (forwardToProgram(cpu, "fputs")) { free(text); return; }
    }
    FILE* f = hostFile(file);
    if (f == stderr) fflush(stdout);
    RET(fputs(text, f) < 0 ? -1 : (int64_t)strlen(text));
    free(text);
}
static void h_fprintf(Cpu* cpu) { writeOut(cpu, X(0), formatFrom(cpu, 1)); }
static void h_vfprintf(Cpu* cpu) { writeOut(cpu, X(0), formatFromList(cpu, 1, 2)); }
static void h_vsnprintf(Cpu* cpu)
{
    char* s = formatFromList(cpu, 2, 3);
    size_t n = strlen(s), size = X(1);
    if (size) {
        size_t c = n < size - 1 ? n : size - 1;
        memcpy(PTR(0), s, c);
        ((char*)PTR(0))[c] = 0;
    }
    RET(n);
    free(s);
}
static void h_vsnprintf_chk(Cpu* cpu)       // __vsnprintf_chk(buf, size, flags, slen, fmt, va_list)
{
    char* s = formatFromList(cpu, 4, 5);
    size_t n = strlen(s), size = X(1);
    if (size) {
        size_t c = n < size - 1 ? n : size - 1;
        memcpy(PTR(0), s, c);
        ((char*)PTR(0))[c] = 0;
    }
    RET(n);
    free(s);
}
static void h_vasprintf(Cpu* cpu)
{
    char* s = formatFromList(cpu, 1, 2);
    *(char**)PTR(0) = s;                     // the caller frees it with free(): same malloc
    RET(strlen(s));
}
// A FILE the embedding program opened goes to its own version of the function
#define OWN_FILE(file, name) if ((file) && !isFakeFile(file) && a64Resolve && forwardToProgram(cpu, name)) return
static void h_fputs(Cpu* cpu) { OWN_FILE(X(1), "fputs"); RET(fputs(STR(0), hostFile(X(1)))); }
static void h_fputc(Cpu* cpu) { OWN_FILE(X(1), "fputc"); RET(fputc((int)X(0), hostFile(X(1)))); }
static void h_fwrite(Cpu* cpu) { OWN_FILE(X(3), "fwrite"); RET(fwrite(PTR(0), X(1), X(2), hostFile(X(3)))); }
static void h_fflush_file(Cpu* cpu) { OWN_FILE(X(0), "fflush"); RET(fflush(X(0) ? hostFile(X(0)) : NULL)); }
static void h_setvbuf(Cpu* cpu) { (void)cpu; RET(0); }

static void h_printf(Cpu* cpu)
{
    char* s = formatFrom(cpu, 0);
    fputs(s, stdout);
    RET(strlen(s));
    free(s);
}
static void h_snprintf(Cpu* cpu)
{
    char* s = formatFrom(cpu, 2);
    size_t n = strlen(s), size = X(1);
    if (size) {
        size_t c = n < size - 1 ? n : size - 1;
        memcpy(PTR(0), s, c);
        ((char*)PTR(0))[c] = 0;
    }
    RET(n);
    free(s);
}
static void h_sprintf(Cpu* cpu)
{
    char* s = formatFrom(cpu, 1);
    strcpy(PTR(0), s);
    RET(strlen(s));
    free(s);
}
static void h_android_log_print(Cpu* cpu)   // __android_log_print(priority, tag, fmt, ...)
{
    static const char* level = "??VDIWEF";
    char* s = formatFrom(cpu, 2);
    int prio = (int)X(0);
    fprintf(stdout, "%c/%s: %s\n", prio >= 0 && prio < 8 ? level[prio] : '?', STR(1) ? STR(1) : "", s);
    RET(1);
    free(s);
}
static void h_android_log_vprint(Cpu* cpu)  // __android_log_vprint(priority, tag, fmt, va_list)
{
    static const char* level = "??VDIWEF";
    char* s = formatFromList(cpu, 2, 3);
    int prio = (int)X(0);
    fprintf(stdout, "%c/%s: %s\n", prio >= 0 && prio < 8 ? level[prio] : '?', STR(1) ? STR(1) : "", s);
    RET(1);
    free(s);
}
static void h_android_log_write(Cpu* cpu)   // __android_log_write(priority, tag, text)
{
    static const char* level = "??VDIWEF";
    int prio = (int)X(0);
    fprintf(stdout, "%c/%s: %s\n", prio >= 0 && prio < 8 ? level[prio] : '?', STR(1) ? STR(1) : "", STR(2));
    RET(1);
}
static void h_puts(Cpu* cpu) { RET(puts(STR(0))); }
static void h_putchar(Cpu* cpu) { RET(putchar((int)X(0))); }


// ---------------------------------------------------------- strings, memory

static void h_strlen(Cpu* cpu) { RET(strlen(STR(0))); }
static void h_strcmp(Cpu* cpu) { RET((int64_t)strcmp(STR(0), STR(1))); }
static void h_strncmp(Cpu* cpu) { RET((int64_t)strncmp(STR(0), STR(1), X(2))); }
static void h_strcpy(Cpu* cpu) { RET(strcpy(PTR(0), STR(1))); }
static void h_strncpy(Cpu* cpu) { RET(strncpy(PTR(0), STR(1), X(2))); }
static void h_strcat(Cpu* cpu) { RET(strcat(PTR(0), STR(1))); }
static void h_strchr(Cpu* cpu) { RET(strchr(STR(0), (int)X(1))); }
static void h_strrchr(Cpu* cpu) { RET(strrchr(STR(0), (int)X(1))); }
static void h_strstr(Cpu* cpu) { RET(strstr(STR(0), STR(1))); }
static void h_strdup(Cpu* cpu) { RET(strdup(STR(0))); }
static void h_memcpy(Cpu* cpu) { RET(memcpy(PTR(0), PTR(1), X(2))); }
static void h_memmove(Cpu* cpu) { RET(memmove(PTR(0), PTR(1), X(2))); }
static void h_memset(Cpu* cpu) { RET(memset(PTR(0), (int)X(1), X(2))); }
static void h_memcmp(Cpu* cpu) { RET((int64_t)memcmp(PTR(0), PTR(1), X(2))); }
static void h_memchr(Cpu* cpu) { RET(memchr(PTR(0), (int)X(1), X(2))); }
static void h_malloc(Cpu* cpu) { RET(malloc(X(0))); }
static void h_calloc(Cpu* cpu) { RET(calloc(X(0), X(1))); }
static void h_realloc(Cpu* cpu) { RET(realloc(PTR(0), X(1))); }
static void h_free(Cpu* cpu) { free(PTR(0)); }
static void h_posix_memalign(Cpu* cpu) { RET(posix_memalign(PTR(0), X(1), X(2))); }
static void h_aligned_alloc(Cpu* cpu) { RET(aligned_alloc(X(0), X(1))); }
static void h_atoi(Cpu* cpu) { RET((int64_t)atoi(STR(0))); }
static void h_strtol(Cpu* cpu) { RET(strtol(STR(0), PTR(1), (int)X(2))); }
static void h_strtoul(Cpu* cpu) { RET(strtoul(STR(0), PTR(1), (int)X(2))); }
static void h_strtod(Cpu* cpu) { retDouble(cpu, strtod(STR(0), PTR(1))); }
static void h_toupper(Cpu* cpu) { RET(toupper((int)X(0))); }
static void h_tolower(Cpu* cpu) { RET(tolower((int)X(0))); }

// qsort calls an ARM64 comparison function: the emulator runs it for each pair
typedef struct { Cpu* cpu; uint64_t compare; } Sort;
static int compareThunk(const void* a, const void* b, void* sort)
{
    uint64_t args[2] = {(uint64_t)(uintptr_t)a, (uint64_t)(uintptr_t)b};
    return (int)callGuest(((Sort*)sort)->cpu, ((Sort*)sort)->compare, args, 2);
}
static void h_qsort(Cpu* cpu)
{
    Sort sort = {cpu, X(3)};
    qsort_r(PTR(0), X(1), X(2), compareThunk, &sort);
}

// ---------------------------------------------------------------- the rest

// errno lives in the thread's Cpu: one per ARM64 thread, and no C thread-local
// variable (which would shift Go's own thread-local data when embedded in rbxrt)
static void h_errno(Cpu* cpu) { RET(&cpu->errnoValue); }   // __errno (bionic), __errno_location (glibc): see hostCall
static void h_abort(Cpu* cpu) { (void)cpu; fflush(stdout); fprintf(stderr, "arm64emu: the program called abort()\n"); exit(134); }
static void h_exit(Cpu* cpu) { fflush(stdout); exit((int)X(0)); }
static void h_zero(Cpu* cpu) { RET(0); }   // __cxa_atexit, __cxa_finalize, __register_atfork ...: nothing to do
static void h_stack_chk_fail(Cpu* cpu) { (void)cpu; fprintf(stderr, "arm64emu: stack smashing detected\n"); exit(134); }
static void h_time(Cpu* cpu) { time_t t = time(NULL); if (X(0)) *(int64_t*)PTR(0) = t; RET(t); }
static void h_getpid(Cpu* cpu) { RET(getpid()); }

// Maths: arguments and results in v registers
static void h_sqrt(Cpu* cpu) { retDouble(cpu, sqrt(D(0))); }
static void h_sin(Cpu* cpu) { retDouble(cpu, sin(D(0))); }
static void h_cos(Cpu* cpu) { retDouble(cpu, cos(D(0))); }
static void h_tan(Cpu* cpu) { retDouble(cpu, tan(D(0))); }
static void h_atan(Cpu* cpu) { retDouble(cpu, atan(D(0))); }
static void h_atan2(Cpu* cpu) { retDouble(cpu, atan2(D(0), D(1))); }
static void h_exp(Cpu* cpu) { retDouble(cpu, exp(D(0))); }
static void h_log(Cpu* cpu) { retDouble(cpu, log(D(0))); }
static void h_log10(Cpu* cpu) { retDouble(cpu, log10(D(0))); }
static void h_pow(Cpu* cpu) { retDouble(cpu, pow(D(0), D(1))); }
static void h_fmod(Cpu* cpu) { retDouble(cpu, fmod(D(0), D(1))); }
static void h_floor(Cpu* cpu) { retDouble(cpu, floor(D(0))); }
static void h_ceil(Cpu* cpu) { retDouble(cpu, ceil(D(0))); }
static void h_fabs(Cpu* cpu) { retDouble(cpu, fabs(D(0))); }
static void h_sqrtf(Cpu* cpu) { retFloat(cpu, sqrtf(F(0))); }
static void h_sinf(Cpu* cpu) { retFloat(cpu, sinf(F(0))); }
static void h_cosf(Cpu* cpu) { retFloat(cpu, cosf(F(0))); }
static void h_tanf(Cpu* cpu) { retFloat(cpu, tanf(F(0))); }
static void h_atan2f(Cpu* cpu) { retFloat(cpu, atan2f(F(0), F(1))); }
static void h_expf(Cpu* cpu) { retFloat(cpu, expf(F(0))); }
static void h_logf(Cpu* cpu) { retFloat(cpu, logf(F(0))); }
static void h_powf(Cpu* cpu) { retFloat(cpu, powf(F(0), F(1))); }
static void h_fmodf(Cpu* cpu) { retFloat(cpu, fmodf(F(0), F(1))); }

// getauxval: "which processor features exist". Reporting none makes libraries
// pick their plain code instead of special instructions (crypto, SVE ...).
static void h_getauxval(Cpu* cpu)
{
    // AT_HWCAP: the processor features the emulator really has: FP, ASIMD
    // (NEON) and the LSE atomics. With 0 here, libraries take their slowest
    // paths (compare-and-swap as a load-exclusive/store-exclusive loop).
    // Crypto, CRC32, fp16 and the rest are not claimed: not implemented.
    if (X(0) == 6) RET(4096);                     // AT_PAGESZ
    else if (X(0) == 16) RET(1u << 0 | 1u << 1 | 1u << 8);  // AT_HWCAP: FP | ASIMD | ATOMICS
    else RET(0);
}
static void h_sysconf(Cpu* cpu)
{
    // Android/ARM64 numbers for the common questions
    switch ((int)X(0)) {
    case 0x27: RET(4096); break;                     // _SC_PAGESIZE
    case 0x28: RET(4096); break;                     // _SC_PAGE_SIZE
    case 0x60: case 0x61: RET(4); break;             // _SC_NPROCESSORS_CONF / ONLN
    case 0x6: RET(100); break;                       // _SC_CLK_TCK
    default: RET(-1); break;
    }
}
static void h_getenv(Cpu* cpu) { (void)cpu; RET(0); }   // an empty environment
static void h_strerror(Cpu* cpu) { RET(strerror((int)X(0))); }
static void h_clock_gettime(Cpu* cpu)
{
    struct timespec ts;
    int r = clock_gettime((clockid_t)X(0), &ts);
    if (r != 0) cpu->errnoValue = errno;          // e.g. EINVAL for an unknown clock
    else if (PTR(1)) { int64_t* out = PTR(1); out[0] = ts.tv_sec; out[1] = ts.tv_nsec; }
    RET(r);
}
static void h_gettimeofday(Cpu* cpu)
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    if (PTR(0)) { int64_t* out = PTR(0); out[0] = ts.tv_sec; out[1] = ts.tv_nsec / 1000; }
    RET(0);
}
static void h_strnlen(Cpu* cpu) { RET(strnlen(STR(0), X(1))); }
static void h_strcasecmp(Cpu* cpu) { RET((int64_t)strcasecmp(STR(0), STR(1))); }
static void h_strncasecmp(Cpu* cpu) { RET((int64_t)strncasecmp(STR(0), STR(1), X(2))); }
static void h_strtoll(Cpu* cpu) { RET(strtoll(STR(0), PTR(1), (int)X(2))); }
static void h_strtoull(Cpu* cpu) { RET(strtoull(STR(0), PTR(1), (int)X(2))); }
static void h_strtof(Cpu* cpu) { retFloat(cpu, strtof(STR(0), PTR(1))); }
static void h_atof(Cpu* cpu) { retDouble(cpu, atof(STR(0))); }
static void h_atol(Cpu* cpu) { RET(atol(STR(0))); }
static void h_isalpha(Cpu* cpu) { RET(isalpha((int)X(0)) != 0); }
static void h_isdigit(Cpu* cpu) { RET(isdigit((int)X(0)) != 0); }
static void h_isspace(Cpu* cpu) { RET(isspace((int)X(0)) != 0); }
static void h_isalnum(Cpu* cpu) { RET(isalnum((int)X(0)) != 0); }
static void h_isxdigit(Cpu* cpu) { RET(isxdigit((int)X(0)) != 0); }
static void h_isupper(Cpu* cpu) { RET(isupper((int)X(0)) != 0); }
static void h_islower(Cpu* cpu) { RET(islower((int)X(0)) != 0); }
static void h_isprint(Cpu* cpu) { RET(isprint((int)X(0)) != 0); }
static void h_rand(Cpu* cpu) { RET(rand()); }
static void h_srand(Cpu* cpu) { srand((unsigned)X(0)); }
static void h_malloc_usable_size(Cpu* cpu) { RET(malloc_usable_size(PTR(0))); }

// Locales: one fake "C" locale for everything (newlocale, uselocale, ...)
static uint64_t fakeLocale[16];
static void h_locale(Cpu* cpu) { RET(&fakeLocale); }
static void h_ctype_mb_cur_max(Cpu* cpu) { RET(1); }
static void h_arc4random_buf(Cpu* cpu)       // random bytes
{
    uint8_t* p = PTR(0);
    for (uint64_t i = 0; i < X(1); i++) p[i] = (uint8_t)rand();
}
static void h_getentropy(Cpu* cpu) { h_arc4random_buf(cpu); RET(0); }
static void h_one(Cpu* cpu) { RET(1); }
static void h_getpagesize(Cpu* cpu) { RET(4096); }
static void h_memrchr(Cpu* cpu) { RET(memrchr(PTR(0), (int)X(1), X(2))); }
static void h_strcspn(Cpu* cpu) { RET(strcspn(STR(0), STR(1))); }
static void h_strspn(Cpu* cpu) { RET(strspn(STR(0), STR(1))); }
static void h_strpbrk(Cpu* cpu) { RET(strpbrk(STR(0), STR(1))); }
static void h_strncat(Cpu* cpu) { RET(strncat(PTR(0), STR(1), X(2))); }
static void h_wcslen(Cpu* cpu) { const uint32_t* w = PTR(0); uint64_t n = 0; while (w[n]) n++; RET(n); }
static void h_ldexp(Cpu* cpu) { retDouble(cpu, ldexp(D(0), (int)X(0))); }
static void h_ldexpf(Cpu* cpu) { retFloat(cpu, ldexpf(F(0), (int)X(0))); }
static void h_round(Cpu* cpu) { retDouble(cpu, round(D(0))); }
static void h_log2(Cpu* cpu) { retDouble(cpu, log2(D(0))); }
static void h_exp2(Cpu* cpu) { retDouble(cpu, exp2(D(0))); }
static void h_acos(Cpu* cpu) { retDouble(cpu, acos(D(0))); }
static void h_asin(Cpu* cpu) { retDouble(cpu, asin(D(0))); }
static void h_acosf(Cpu* cpu) { retFloat(cpu, acosf(F(0))); }
static void h_asinf(Cpu* cpu) { retFloat(cpu, asinf(F(0))); }
static void h_atanf(Cpu* cpu) { retFloat(cpu, atanf(F(0))); }
static void h_log10f(Cpu* cpu) { retFloat(cpu, log10f(F(0))); }
static void h_log2f(Cpu* cpu) { retFloat(cpu, log2f(F(0))); }
static void h_exp2f(Cpu* cpu) { retFloat(cpu, exp2f(F(0))); }
static void h_hypot(Cpu* cpu) { retDouble(cpu, hypot(D(0), D(1))); }
static void h_hypotf(Cpu* cpu) { retFloat(cpu, hypotf(F(0), F(1))); }
static void h_cbrt(Cpu* cpu) { retDouble(cpu, cbrt(D(0))); }
static void h_tanh(Cpu* cpu) { retDouble(cpu, tanh(D(0))); }
static void h_tanhf(Cpu* cpu) { retFloat(cpu, tanhf(F(0))); }
static void h_nan(Cpu* cpu) { retDouble(cpu, nan("")); }

// Wide characters in the plain "C" locale: one byte = one character (ASCII)
static void h_mbtowc(Cpu* cpu)                // mbtowc(wchar* out, const char* s, size_t n)
{
    if (!X(1)) { RET(0); return; }
    if (!X(2)) { RET(-1); return; }
    uint8_t c = *(const uint8_t*)PTR(1);
    if (X(0)) *(uint32_t*)PTR(0) = c;
    RET(c ? 1 : 0);
}
static void h_mbrtowc(Cpu* cpu)               // mbrtowc(wchar* out, const char* s, size_t n, mbstate*)
{
    if (!X(1)) { RET(0); return; }
    if (!X(2)) { RET(-2); return; }
    uint8_t c = *(const uint8_t*)PTR(1);
    if (c >= 0x80) { errno = EILSEQ; RET(-1); return; }
    if (X(0)) *(uint32_t*)PTR(0) = c;
    RET(c ? 1 : 0);
}
static void h_mbrlen(Cpu* cpu)
{
    if (!X(0)) { RET(0); return; }
    if (!X(1)) { RET(-2); return; }
    uint8_t c = *(const uint8_t*)PTR(0);
    RET(c >= 0x80 ? -1 : (c ? 1 : 0));
}
static void h_wcrtomb(Cpu* cpu)               // wcrtomb(char* s, wchar wc, mbstate*)
{
    if (!X(0)) { RET(1); return; }
    uint32_t wc = (uint32_t)X(1);
    if (wc >= 0x80) { RET(-1); return; }
    *(uint8_t*)PTR(0) = (uint8_t)wc;
    RET(1);
}
static void h_btowc(Cpu* cpu) { int c = (int)X(0); RET(c >= 0 && c < 0x80 ? (uint64_t)c : 0xffffffffu); }
static void h_wctob(Cpu* cpu) { uint32_t c = (uint32_t)X(0); RET(c < 0x80 ? (int64_t)c : -1); }
static void h_mbsrtowcs(Cpu* cpu)             // mbsrtowcs(wchar* dst, const char** src, size_t len, mbstate*)
{
    const uint8_t** src = PTR(1);
    uint32_t* dst = PTR(0);
    uint64_t n = 0, max = X(2);
    const uint8_t* p = *src;
    while (!dst || n < max) {
        if (*p >= 0x80) { RET(-1); return; }
        if (dst) dst[n] = *p;
        if (!*p) { if (dst) *src = NULL; RET(n); return; }
        n++; p++;
    }
    *src = p;
    RET(n);
}
static void h_mbsnrtowcs(Cpu* cpu)            // mbsnrtowcs(dst, const char** src, size_t nms, size_t len, mbstate*)
{
    const uint8_t** src = PTR(1);
    uint32_t* dst = PTR(0);
    uint64_t n = 0, nms = X(2), max = X(3);
    const uint8_t* p = *src;
    while (nms-- && (!dst || n < max)) {
        if (*p >= 0x80) { RET(-1); return; }
        if (dst) dst[n] = *p;
        if (!*p) { if (dst) *src = NULL; RET(n); return; }
        n++; p++;
    }
    if (dst) *src = p;
    RET(n);
}
static void h_wcsnrtombs(Cpu* cpu)            // wcsnrtombs(char* dst, const wchar** src, size_t nwc, size_t len, mbstate*)
{
    const uint32_t** src = PTR(1);
    uint8_t* dst = PTR(0);
    uint64_t n = 0, nwc = X(2), max = X(3);
    const uint32_t* p = *src;
    while (nwc-- && (!dst || n < max)) {
        if (*p >= 0x80) { RET(-1); return; }
        if (dst) dst[n] = (uint8_t)*p;
        if (!*p) { if (dst) *src = NULL; RET(n); return; }
        n++; p++;
    }
    if (dst) *src = p;
    RET(n);
}
#define ISW(name, test) static void h_##name(Cpu* cpu) { uint32_t c = (uint32_t)X(0); RET(c < 0x80 && test((int)c)); }
ISW(iswalpha, isalpha) ISW(iswblank, isblank) ISW(iswcntrl, iscntrl) ISW(iswdigit, isdigit) ISW(iswlower, islower)
ISW(iswprint, isprint) ISW(iswpunct, ispunct) ISW(iswspace, isspace) ISW(iswupper, isupper) ISW(iswxdigit, isxdigit)
static void h_towlower(Cpu* cpu) { uint32_t c = (uint32_t)X(0); RET(c < 0x80 ? (uint32_t)tolower((int)c) : c); }
static void h_towupper(Cpu* cpu) { uint32_t c = (uint32_t)X(0); RET(c < 0x80 ? (uint32_t)toupper((int)c) : c); }
static void h_wmemchr(Cpu* cpu)
{
    uint32_t* p = PTR(0);
    for (uint64_t i = 0; i < X(2); i++) if (p[i] == (uint32_t)X(1)) { RET(&p[i]); return; }
    RET(0);
}
static void h_wmemcmp(Cpu* cpu)
{
    const uint32_t *a = PTR(0), *b = PTR(1);
    for (uint64_t i = 0; i < X(2); i++) if (a[i] != b[i]) { RET(a[i] < b[i] ? -1 : 1); return; }
    RET(0);
}
static void h_strxfrm(Cpu* cpu)               // strxfrm_l(dst, src, n, locale): "C" locale = copy
{
    size_t len = strlen(STR(1));
    if (X(2) > len) memcpy(PTR(0), STR(1), len + 1);
    RET(len);
}
static void h_wcscoll(Cpu* cpu)
{
    const uint32_t *a = PTR(0), *b = PTR(1);
    while (*a && *a == *b) { a++; b++; }
    RET(*a < *b ? -1 : *a > *b);
}
static void h_wcsxfrm(Cpu* cpu)
{
    const uint32_t* src = PTR(1);
    uint64_t len = 0;
    while (src[len]) len++;
    if (X(2) > len) memcpy(PTR(0), src, (len + 1) * 4);
    RET(len);
}
static void h_localeconv(Cpu* cpu)
{
    // bionic's struct lconv: 10 char* fields, then 14 char fields
    static char* fields[10] = {".", "", "", "", "", "", "", "", "", ""};
    static uint8_t lconv[80 + 16];
    for (int i = 0; i < 10; i++) memcpy(lconv + 8 * i, &fields[i], 8);
    memset(lconv + 80, 127, 14);              // CHAR_MAX: "not available"
    RET(lconv);
}

// Memory mapping: ARM64 and x86-64 Linux use the same numbers for mmap's flags
static void h_mmap(Cpu* cpu)
{
    void* r = mmap(PTR(0), X(1), (int)X(2), (int)X(3), (int)X(4), (off_t)X(5));
    RET(r);
}
// code there may be gone or new: the JIT forgets its translations
static void h_munmap(Cpu* cpu) { RET(munmap(PTR(0), X(1))); jitMemoryChanged(X(0), X(1)); }
static void h_mprotect(Cpu* cpu)
{
    RET(mprotect(PTR(0), X(1), (int)X(2)));
    if (X(2) & PROT_EXEC) jitMemoryChanged(X(0), X(1));
}
static void h_mremap(Cpu* cpu) { RET(mremap(PTR(0), X(1), X(2), (int)X(3), PTR(4))); }
static void h_msync(Cpu* cpu) { RET(msync(PTR(0), X(1), (int)X(2))); }
static void h_write(Cpu* cpu) { if (X(0) == 2) fflush(stdout); RET(write((int)X(0), PTR(1), X(2))); }
static void h_read(Cpu* cpu) { RET(read((int)X(0), PTR(1), X(2))); }
static void h_close(Cpu* cpu) { RET(X(0) > 2 ? close((int)X(0)) : 0); }

// Structures that look the same on ARM64 and x86-64 Linux can be passed straight through
static void h_sysinfo(Cpu* cpu) { RET(sysinfo(PTR(0))); }
static void h_uname(Cpu* cpu) { RET(uname(PTR(0))); }
static void h_localtime_r(Cpu* cpu) { time_t t = *(int64_t*)PTR(0); RET(localtime_r(&t, PTR(1)) ? X(1) : 0); }
static void h_gmtime_r(Cpu* cpu) { time_t t = *(int64_t*)PTR(0); RET(gmtime_r(&t, PTR(1)) ? X(1) : 0); }
static void h_localtime(Cpu* cpu) { time_t t = *(int64_t*)PTR(0); RET(localtime(&t)); }
static void h_gmtime(Cpu* cpu) { time_t t = *(int64_t*)PTR(0); RET(gmtime(&t)); }
static void h_mktime(Cpu* cpu) { RET(mktime(PTR(0))); }
static void h_strftime(Cpu* cpu) { RET(strftime(PTR(0), X(1), STR(2), PTR(3))); }
static void h_clock(Cpu* cpu) { RET(clock()); }
static void h_difftime(Cpu* cpu) { retDouble(cpu, difftime((time_t)X(0), (time_t)X(1))); }

// The stack of the calling thread, for pthread_getattr_np + pthread_attr_getstack (an estimate)
static void h_pthread_attr_getstack(Cpu* cpu)  // (attr, void** addr, size_t* size)
{
    uint64_t top = (cpu->sp + (1 << 20)) & ~0xfffull;
    *(uint64_t*)PTR(1) = top - (8 << 20);
    *(uint64_t*)PTR(2) = 8 << 20;
    RET(0);
}
static void h_sched_prio(Cpu* cpu) { RET(0); }

static void h_strerror_r(Cpu* cpu)             // POSIX version (bionic): int strerror_r(err, buf, len)
{
    snprintf(PTR(1), X(2), "%s", strerror((int)X(0)));
    RET(0);
}
static void h_gnu_strerror_r(Cpu* cpu)         // GNU version: char* __gnu_strerror_r(err, buf, len)
{
    snprintf(PTR(1), X(2), "%s", strerror((int)X(0)));
    RET(X(1));
}

// syscall(number, args...): the same as the svc instruction, with everything moved by one register
static void h_syscall(Cpu* cpu)
{
    uint64_t saved[7];
    memcpy(saved, cpu->x, sizeof saved);
    cpu->x[8] = saved[0];
    for (int i = 0; i < 6; i++) cpu->x[i] = saved[i + 1];
    if (getenv("ARM64EMU_VERBOSE")) fprintf(stderr, "arm64emu: syscall(%lu)\n", (unsigned long)saved[0]);
    systemCall(cpu);
    // The C library's syscall() returns -1 and sets errno on failure
    int64_t r = (int64_t)cpu->x[0];
    if (r < 0 && r > -4096) { errno = (int)-r; cpu->x[0] = (uint64_t)-1; }
}

// open(): ARM64 numbers four of the flags differently from x86-64
static int translateOpenFlags(uint64_t f)
{
    int out = (int)(f & ~0x3c000ull);
    if (f & 0x4000) out |= O_DIRECTORY;
    if (f & 0x8000) out |= O_NOFOLLOW;
    if (f & 0x10000) out |= O_DIRECT;
    if (f & 0x20000) out |= O_LARGEFILE;
    return out;
}
// For safety the emulated code may only read files for now: anything that
// would create, change or delete a file is refused.
static int openAllowed(int flags) { return (flags & O_ACCMODE) == O_RDONLY && !(flags & (O_CREAT | O_TRUNC)); }
static void h_open(Cpu* cpu)
{
    int flags = translateOpenFlags(X(1));
    if (!openAllowed(flags)) { errno = EACCES; RET(-1); return; }
    int fd = open(STR(0), flags, (mode_t)X(2));
    if (getenv("ARM64EMU_VERBOSE")) fprintf(stderr, "arm64emu: open(\"%s\") = %d\n", STR(0), fd);
    RET(fd);
}
static void h_openat(Cpu* cpu)
{
    int flags = translateOpenFlags(X(2));
    if (!openAllowed(flags)) { errno = EACCES; RET(-1); return; }
    int dir = (int)X(0) == -100 ? AT_FDCWD : (int)X(0);
    RET(openat(dir, STR(1), flags, (mode_t)X(3)));
}
static void h_lseek(Cpu* cpu) { RET(lseek((int)X(0), (off_t)X(1), (int)X(2))); }
static void h_pread(Cpu* cpu) { RET(pread((int)X(0), PTR(1), X(2), (off_t)X(3))); }

// The rest of the maths functions Roblox imports
static void h_sincos(Cpu* cpu) { *(double*)PTR(0) = sin(D(0)); *(double*)PTR(1) = cos(D(0)); }
static void h_sincosf(Cpu* cpu) { *(float*)PTR(0) = sinf(F(0)); *(float*)PTR(1) = cosf(F(0)); }
static void h_sinh(Cpu* cpu) { retDouble(cpu, sinh(D(0))); }
static void h_cosh(Cpu* cpu) { retDouble(cpu, cosh(D(0))); }
static void h_sinhf(Cpu* cpu) { retFloat(cpu, sinhf(F(0))); }
static void h_coshf(Cpu* cpu) { retFloat(cpu, coshf(F(0))); }
static void h_expm1(Cpu* cpu) { retDouble(cpu, expm1(D(0))); }
static void h_erff(Cpu* cpu) { retFloat(cpu, erff(F(0))); }
static void h_erfcf(Cpu* cpu) { retFloat(cpu, erfcf(F(0))); }
static void h_cbrtf(Cpu* cpu) { retFloat(cpu, cbrtf(F(0))); }
static void h_frexp(Cpu* cpu) { int e; retDouble(cpu, frexp(D(0), &e)); *(int32_t*)PTR(0) = e; }
static void h_frexpf(Cpu* cpu) { int e; retFloat(cpu, frexpf(F(0), &e)); *(int32_t*)PTR(0) = e; }
static void h_modf(Cpu* cpu) { double i; retDouble(cpu, modf(D(0), &i)); *(double*)PTR(0) = i; }
static void h_modff(Cpu* cpu) { float i; retFloat(cpu, modff(F(0), &i)); *(float*)PTR(0) = i; }
static void h_scalbn(Cpu* cpu) { retDouble(cpu, scalbn(D(0), (int)X(0))); }
static void h_ilogb(Cpu* cpu) { RET((int64_t)ilogb(D(0))); }
static void h_nextafterf(Cpu* cpu) { retFloat(cpu, nextafterf(F(0), F(1))); }
static void h_remainderf(Cpu* cpu) { retFloat(cpu, remainderf(F(0), F(1))); }
static void h_remquof(Cpu* cpu) { int q; retFloat(cpu, remquof(F(0), F(1), &q)); *(int32_t*)PTR(0) = q; }
static void h_finitef(Cpu* cpu) { RET(isfinite(F(0)) != 0); }
static void h_ldiv(Cpu* cpu) { ldiv_t d = ldiv((long)X(0), (long)X(1)); cpu->x[0] = (uint64_t)d.quot; cpu->x[1] = (uint64_t)d.rem; }
static void h_atoll(Cpu* cpu) { RET(atoll(STR(0))); }
static void h_bsearch(Cpu* cpu)
{
    // bsearch(key, base, n, size, compare): the comparison is ARM64 code
    uint8_t* base = PTR(1);
    uint64_t lo = 0, hi = X(2), size = X(3), cmp = X(4), key = X(0);
    while (lo < hi) {
        uint64_t mid = (lo + hi) / 2;
        uint64_t args[2] = {key, (uint64_t)(uintptr_t)(base + mid * size)};
        int c = (int)callGuest(cpu, cmp, args, 2);
        if (c == 0) { RET(base + mid * size); return; }
        if (c < 0) hi = mid; else lo = mid + 1;
    }
    RET(0);
}

// setjmp/longjmp: the registers a function must keep (x19-x30, sp, d8-d15) go
// into the jmp_buf (bionic's has 32 words; this uses 21). The stub's "ret"
// then returns to x30: after setjmp to its caller, after longjmp to the caller
// of the setjmp that filled the buffer, which sees the value given (1 for 0).
// The signal mask (sigsetjmp) is not kept: the emulator delivers no signals.
static void h_setjmp(Cpu* cpu)
{
    uint64_t* b = PTR(0);
    for (int i = 0; i < 12; i++) b[i] = cpu->x[19 + i];
    b[12] = cpu->sp;
    for (int i = 0; i < 8; i++) b[13 + i] = cpu->vr[8 + i].d[0];
    RET(0);
}
static void h_longjmp(Cpu* cpu)
{
    const uint64_t* b = PTR(0);
    uint32_t v = (uint32_t)X(1);
    for (int i = 0; i < 12; i++) cpu->x[19 + i] = b[i];
    cpu->sp = b[12];
    for (int i = 0; i < 8; i++) cpu->vr[8 + i].d[0] = b[13 + i];
    RET(v ? v : 1);
}

// strlcpy, strlcat (BSD, bionic): copy what fits, always end with a 0, give
// the length the whole result would have
// long double: 128 bits on ARM64 (IEEE quad), returned in v0
static void retQuad(Cpu* cpu, __float128 v) { memcpy(&cpu->vr[0], &v, 16); }
static void h_strtold(Cpu* cpu) { retQuad(cpu, (__float128)strtof128(STR(0), PTR(1))); }
static void h_wcstold(Cpu* cpu) { retQuad(cpu, (__float128)wcstof128(PTR(0), PTR(1))); }

// swprintf(wchar_t* out, size_t size, const wchar_t* fmt, ...): printf's, through UTF-8
static char* wideToUtf8(const uint32_t* w)
{
    size_t n = 0;
    while (w[n]) n++;
    char* out = malloc(4 * n + 1);
    char* o = out;
    for (size_t i = 0; i < n; i++) {
        uint32_t c = w[i];
        if (c < 0x80) *o++ = (char)c;
        else {
            int more = c < 0x800 ? 1 : c < 0x10000 ? 2 : 3;
            static const uint8_t lead[4] = {0, 0xc0, 0xe0, 0xf0};
            *o++ = (char)(lead[more] | (c >> (6 * more)));
            while (more--) *o++ = (char)(0x80 | ((c >> (6 * more)) & 0x3f));
        }
    }
    *o = 0;
    return out;
}
static void h_swprintf(Cpu* cpu)
{
    uint32_t* out = PTR(0);
    uint64_t size = X(1), n = 0;
    char* fmt = wideToUtf8(PTR(2));
    Args a = {.cpu = cpu, .nextX = 3, .nextV = 0, .stack = cpu->sp};
    char* text = format(fmt, &a);
    free(fmt);
    const uint8_t* t = (const uint8_t*)text;
    int fits = size > 0;
    while (*t && fits) {
        int more = *t < 0x80 ? 0 : *t < 0xe0 ? 1 : *t < 0xf0 ? 2 : 3;
        uint32_t c = more ? *t & (0x3f >> more) : *t;
        t++;
        for (; more && (*t & 0xc0) == 0x80; more--) c = c << 6 | (*t++ & 0x3f);
        if (n + 1 >= size) fits = 0;
        else out[n++] = c;
    }
    if (size) out[n] = 0;
    free(text);
    RET(fits ? n : (uint64_t)-1);
}

// The character table some code reads directly: (_ctype_ + 1)[c], bionic's bits
static uint8_t ctypeTable[257];
static uint64_t ctypeVar = (uint64_t)(uintptr_t)ctypeTable;
__attribute__((constructor)) static void fillCtype(void)
{
    for (int c = 0; c < 128; c++) {
        int b = isupper(c) ? 1 : islower(c) ? 2 : isdigit(c) ? 4 : ispunct(c) ? 0x10 : 0;
        if (isspace(c)) b |= 8;
        if (iscntrl(c)) b |= 0x20;
        if (isxdigit(c) && !isdigit(c)) b |= 0x40;
        if (c == ' ') b |= 0x80;
        ctypeTable[c + 1] = (uint8_t)b;
    }
}

static void h_strlcpy(Cpu* cpu)
{
    char* d = PTR(0);
    const char* s = STR(1);
    size_t n = X(2), len = strlen(s);
    if (n) {
        size_t c = len < n - 1 ? len : n - 1;
        memcpy(d, s, c);
        d[c] = 0;
    }
    RET(len);
}
static void h_strlcat(Cpu* cpu)
{
    char* d = PTR(0);
    const char* s = STR(1);
    size_t n = X(2), dl = strnlen(d, n), sl = strlen(s);
    if (dl < n) {
        size_t c = sl < n - dl - 1 ? sl : n - dl - 1;
        memcpy(d + dl, s, c);
        d[dl + c] = 0;
    }
    RET(dl + sl);
}

// ------------------------------------------------------------------- table

static const struct { const char* name; HostFn fn; } table[] = {
    {"printf", h_printf}, {"snprintf", h_snprintf}, {"sprintf", h_sprintf},
    {"__android_log_print", h_android_log_print}, {"__android_log_vprint", h_android_log_vprint}, {"__android_log_write", h_android_log_write},
    {"puts", h_puts}, {"putchar", h_putchar}, {"fflush", h_fflush_file},
    {"fprintf", h_fprintf}, {"vfprintf", h_vfprintf}, {"vsnprintf", h_vsnprintf}, {"__vsnprintf_chk", h_vsnprintf_chk},
    {"vasprintf", h_vasprintf}, {"fputs", h_fputs}, {"fputc", h_fputc}, {"fwrite", h_fwrite},
    {"__fwrite_chk", h_fwrite}, {"setvbuf", h_setvbuf},
    {"strlen", h_strlen}, {"strcmp", h_strcmp}, {"strncmp", h_strncmp}, {"strcpy", h_strcpy},
    {"strncpy", h_strncpy}, {"strcat", h_strcat}, {"strchr", h_strchr}, {"strrchr", h_strrchr},
    {"strstr", h_strstr}, {"strdup", h_strdup},
    {"setjmp", h_setjmp}, {"_setjmp", h_setjmp}, {"sigsetjmp", h_setjmp},
    {"longjmp", h_longjmp}, {"_longjmp", h_longjmp}, {"siglongjmp", h_longjmp},
    {"strlcpy", h_strlcpy}, {"strlcat", h_strlcat},
    {"strtold", h_strtold}, {"strtold_l", h_strtold}, {"wcstold", h_wcstold}, {"swprintf", h_swprintf},
    {"isdigit_l", h_isdigit}, {"islower_l", h_islower}, {"isupper_l", h_isupper}, {"isxdigit_l", h_isxdigit},
    {"toupper_l", h_toupper}, {"tolower_l", h_tolower}, {"__strncat_chk", h_strncat},
    {"memcpy", h_memcpy}, {"memmove", h_memmove}, {"memset", h_memset}, {"memcmp", h_memcmp}, {"memchr", h_memchr},
    {"__memcpy_chk", h_memcpy}, {"__memset_chk", h_memset}, {"__memmove_chk", h_memmove},
    {"__strlen_chk", h_strlen},
    {"malloc", h_malloc}, {"calloc", h_calloc}, {"realloc", h_realloc}, {"free", h_free},
    {"posix_memalign", h_posix_memalign}, {"aligned_alloc", h_aligned_alloc},
    {"atoi", h_atoi}, {"strtol", h_strtol}, {"strtoul", h_strtoul}, {"strtod", h_strtod},
    {"toupper", h_toupper}, {"tolower", h_tolower}, {"qsort", h_qsort},
    {"__errno", h_errno}, {"__errno_location", h_errno},
    {"abort", h_abort}, {"exit", h_exit}, {"__stack_chk_fail", h_stack_chk_fail},
    {"__cxa_atexit", h_zero}, {"__cxa_finalize", h_zero}, {"__register_atfork", h_zero},
    {"time", h_time}, {"getpid", h_getpid},
    {"sqrt", h_sqrt}, {"sin", h_sin}, {"cos", h_cos}, {"tan", h_tan}, {"atan", h_atan}, {"atan2", h_atan2},
    {"exp", h_exp}, {"log", h_log}, {"log10", h_log10}, {"pow", h_pow}, {"fmod", h_fmod},
    {"floor", h_floor}, {"ceil", h_ceil}, {"fabs", h_fabs},
    {"sqrtf", h_sqrtf}, {"sinf", h_sinf}, {"cosf", h_cosf}, {"tanf", h_tanf}, {"atan2f", h_atan2f},
    {"expf", h_expf}, {"logf", h_logf}, {"powf", h_powf}, {"fmodf", h_fmodf},
    {"pthread_mutex_destroy", h_zero}, {"pthread_mutexattr_destroy", h_zero},
    {"pthread_cond_destroy", h_zero}, {"pthread_rwlock_destroy", h_zero},
    {"pthread_key_delete", h_zero}, {"pthread_atfork", h_zero}, {"pthread_setname_np", h_zero},
    {"getauxval", h_getauxval}, {"sysconf", h_sysconf}, {"getenv", h_getenv}, {"strerror", h_strerror},
    {"clock_gettime", h_clock_gettime}, {"gettimeofday", h_gettimeofday},
    {"__system_property_get", h_zero}, {"android_set_abort_message", h_zero},
    {"dl_iterate_phdr", dlIteratePhdr}, {"dladdr", dlAddr}, {"dlopen", dlOpen}, {"dlsym", dlSym},
    {"dlerror", dlError}, {"dlclose", dlClose},
    {"sigaction", h_zero}, {"sigemptyset", h_zero}, {"sigaddset", h_zero}, {"signal", h_zero},
    {"strnlen", h_strnlen}, {"strcasecmp", h_strcasecmp}, {"strncasecmp", h_strncasecmp},
    {"strtoll", h_strtoll}, {"strtoull", h_strtoull}, {"strtof", h_strtof}, {"atof", h_atof}, {"atol", h_atol},
    {"isalpha", h_isalpha}, {"isdigit", h_isdigit}, {"isspace", h_isspace}, {"isalnum", h_isalnum},
    {"isxdigit", h_isxdigit}, {"isupper", h_isupper}, {"islower", h_islower}, {"isprint", h_isprint},
    {"rand", h_rand}, {"srand", h_srand}, {"malloc_usable_size", h_malloc_usable_size},
    {"open", h_open}, {"__open_2", h_open}, {"openat", h_openat}, {"fopen", h_zero},
    {"lseek", h_lseek}, {"pread", h_pread}, {"pread64", h_pread}, {"__pread_chk", h_pread},
    {"newlocale", h_locale}, {"uselocale", h_locale}, {"duplocale", h_locale}, {"freelocale", h_zero},
    {"__ctype_get_mb_cur_max", h_ctype_mb_cur_max}, {"__cxa_thread_atexit_impl", h_zero},
    {"arc4random_buf", h_arc4random_buf}, {"getentropy", h_getentropy},
    {"pthread_attr_destroy", h_zero},
    {"pthread_attr_setschedparam", h_zero}, {"pthread_condattr_destroy", h_zero}, {"pthread_sigmask", h_zero},
    {"sched_getcpu", h_zero}, {"sem_destroy", h_zero},
    {"prctl", h_zero}, {"madvise", h_zero}, {"sigfillset", h_zero},
    {"sigaltstack", h_zero}, {"getuid", h_zero}, {"geteuid", h_zero}, {"getppid", h_one},
    {"getpagesize", h_getpagesize}, {"memrchr", h_memrchr}, {"strcspn", h_strcspn}, {"strspn", h_strspn},
    {"strpbrk", h_strpbrk}, {"strncat", h_strncat}, {"wcslen", h_wcslen},
    {"__strcpy_chk", h_strcpy}, {"__strcat_chk", h_strcat}, {"__strchr_chk", h_strchr},
    {"__strncpy_chk", h_strncpy}, {"__strncpy_chk2", h_strncpy},
    {"ldexp", h_ldexp}, {"ldexpf", h_ldexpf}, {"round", h_round}, {"log2", h_log2}, {"exp2", h_exp2},
    {"acos", h_acos}, {"asin", h_asin}, {"acosf", h_acosf}, {"asinf", h_asinf}, {"atanf", h_atanf},
    {"log10f", h_log10f}, {"log2f", h_log2f}, {"exp2f", h_exp2f}, {"hypot", h_hypot}, {"hypotf", h_hypotf},
    {"cbrt", h_cbrt}, {"tanh", h_tanh}, {"tanhf", h_tanhf}, {"nan", h_nan},
    {"mbtowc", h_mbtowc}, {"mbrtowc", h_mbrtowc}, {"mbrlen", h_mbrlen}, {"wcrtomb", h_wcrtomb},
    {"btowc", h_btowc}, {"wctob", h_wctob}, {"mbsrtowcs", h_mbsrtowcs}, {"mbsnrtowcs", h_mbsnrtowcs},
    {"wcsnrtombs", h_wcsnrtombs},
    {"iswalpha_l", h_iswalpha}, {"iswblank_l", h_iswblank}, {"iswcntrl_l", h_iswcntrl}, {"iswdigit_l", h_iswdigit},
    {"iswlower_l", h_iswlower}, {"iswprint_l", h_iswprint}, {"iswpunct_l", h_iswpunct}, {"iswspace_l", h_iswspace},
    {"iswupper_l", h_iswupper}, {"iswxdigit_l", h_iswxdigit}, {"towlower_l", h_towlower}, {"towupper_l", h_towupper},
    {"wmemchr", h_wmemchr}, {"wmemcmp", h_wmemcmp}, {"strcoll_l", h_strcmp}, {"strxfrm_l", h_strxfrm},
    {"wcscoll_l", h_wcscoll}, {"wcsxfrm_l", h_wcsxfrm}, {"localeconv", h_localeconv},
    {"strtoll_l", h_strtoll}, {"strtoull_l", h_strtoull},
    {"mmap", h_mmap}, {"munmap", h_munmap}, {"mprotect", h_mprotect}, {"mremap", h_mremap}, {"msync", h_msync},
    {"mlock", h_zero}, {"write", h_write}, {"__write_chk", h_write}, {"read", h_read}, {"__read_chk", h_read},
    {"close", h_close},
    {"sysinfo", h_sysinfo}, {"uname", h_uname}, {"localtime_r", h_localtime_r}, {"gmtime_r", h_gmtime_r},
    {"localtime", h_localtime}, {"gmtime", h_gmtime}, {"mktime", h_mktime}, {"strftime", h_strftime},
    {"strftime_l", h_strftime}, {"clock", h_clock}, {"difftime", h_difftime},
    {"tzset", h_zero}, {"pthread_getattr_np", h_zero}, {"pthread_attr_getstack", h_pthread_attr_getstack},
    {"pthread_getschedparam", h_zero},
    {"pthread_setschedparam", h_zero}, {"sched_get_priority_max", h_sched_prio},
    {"sched_get_priority_min", h_sched_prio}, {"sched_getscheduler", h_zero}, {"sched_getparam", h_zero},
    {"sched_setscheduler", h_zero}, {"getpriority", h_zero}, {"setpriority", h_zero},
    {"openlog", h_zero}, {"syslog", h_zero}, {"closelog", h_zero},
    {"strerror_r", h_strerror_r}, {"__gnu_strerror_r", h_gnu_strerror_r}, {"syscall", h_syscall},
    {"sincos", h_sincos}, {"sincosf", h_sincosf}, {"sinh", h_sinh}, {"cosh", h_cosh}, {"sinhf", h_sinhf},
    {"coshf", h_coshf}, {"expm1", h_expm1}, {"erff", h_erff}, {"erfcf", h_erfcf}, {"cbrtf", h_cbrtf},
    {"frexp", h_frexp}, {"frexpf", h_frexpf}, {"modf", h_modf}, {"modff", h_modff}, {"scalbn", h_scalbn},
    {"ilogb", h_ilogb}, {"nextafterf", h_nextafterf}, {"remainderf", h_remainderf}, {"remquof", h_remquof},
    {"finitef", h_finitef}, {"ldiv", h_ldiv}, {"atoll", h_atoll}, {"bsearch", h_bsearch},
};
#define TABLE_SIZE ((int)(sizeof table / sizeof table[0]))

// Variables the C library offers (not functions)
uint64_t stackGuard = 0x2b992ddfa23249d6ull;   // __stack_chk_guard: compared at the end of functions

// More C library variables Roblox imports
static uint64_t emptyEnvironment[1];                       // no environment variables
static uint64_t environVar = (uint64_t)(uintptr_t)emptyEnvironment;
static uint64_t optargVar;
static int32_t optindVar = 1;
static char tzStd[] = "UTC", tzDst[] = "UTC";
static uint64_t tznameVar[2] = {(uint64_t)(uintptr_t)tzStd, (uint64_t)(uintptr_t)tzDst};
static int32_t daylightVar;
static int64_t timezoneVar;
static uint8_t in6addrAny[16], in6addrLoopback[16] = {[15] = 1};

static const struct { const char* name; void* address; } dataTable[] = {
    {"environ", &environVar}, {"optarg", &optargVar}, {"optind", &optindVar}, {"tzname", tznameVar},
    {"daylight", &daylightVar}, {"timezone", &timezoneVar}, {"in6addr_any", in6addrAny},
    {"in6addr_loopback", in6addrLoopback},
    {"__stack_chk_guard", &stackGuard}, {"__sF", fakeFiles}, {"_ctype_", &ctypeVar},
    {"stdin", &fakeStdin}, {"stdout", &fakeStdout}, {"stderr", &fakeStderr},
};
#define DATA_SIZE ((int)(sizeof dataTable / sizeof dataTable[0]))

int hostFunctionIndex(const char* name)
{
    for (int i = 0; threadFunctions[i].name; i++)
        if (strcmp(threadFunctions[i].name, name) == 0) return TABLE_SIZE + i;
    for (int i = 0; i < DATA_SIZE; i++)
        if (strcmp(dataTable[i].name, name) == 0) return HOST_DATA;
    for (int i = 0; i < TABLE_SIZE; i++)
        if (strcmp(table[i].name, name) == 0) return i;
    return -1;
}

uint64_t hostDataAddress(const char* name)
{
    for (int i = 0; i < DATA_SIZE; i++)
        if (strcmp(dataTable[i].name, name) == 0) return (uint64_t)(uintptr_t)dataTable[i].address;
    return 0;
}

// Functions the emulator keeps even when an embedding program (rbxrt) offers
// its own: their arguments (variable argument lists, va_list) or their FILE
// and processor-feature answers only fit ARM64 in the emulator's version.
static const char* keptNames[] = {
    "printf", "fprintf", "vfprintf", "snprintf", "sprintf", "vsnprintf", "__vsnprintf_chk", "vasprintf",
    "strtold", "strtold_l", "wcstold", "swprintf", "__android_log_print", "__android_log_vprint", "syscall", "puts", "putchar", "fputs", "fputc", "fwrite", "__fwrite_chk",
    "fflush", "setvbuf", "stdin", "stdout", "stderr", "__sF", "qsort", "bsearch", "getauxval",
    "dl_iterate_phdr", "dladdr", "dlopen", "dlsym", "dlerror", "dlclose", "__errno", "__errno_location",
    "setjmp", "_setjmp", "sigsetjmp", "longjmp", "_longjmp", "siglongjmp", NULL,
};
// Pure functions: they only touch their arguments (or read the clock) and never wait, so the
// emulator's version (the PC's optimized C library) gives the same answer
// much faster than a callback into the embedding program (the engine makes
// ~100,000 such calls a second).
static const char* pureNames[] = {
    "strlen", "strnlen", "strcmp", "strncmp", "strcasecmp", "strncasecmp", "strchr", "strrchr",
    "strstr", "strcpy", "strncpy", "strcat", "strncat", "strdup", "memchr", "memrchr", "memcmp",
    "memcpy", "memmove", "memset", "bcmp", "bzero", "clock_gettime", "gettimeofday", "strlcpy", "strlcat", NULL,
};
int hostKeepsName(const char* name)
{
    for (int i = 0; keptNames[i]; i++)
        if (strcmp(keptNames[i], name) == 0) return 1;
    for (int i = 0; pureNames[i]; i++)        // only those the emulator really has
        if (strcmp(pureNames[i], name) == 0) return hostFunctionIndex(name) >= 0;
    return 0;
}
int hostIsThreadFunction(int index) { return index >= TABLE_SIZE; }

static int stubKind[4096];
static uint64_t stubValue[4096];

void hostStubSet(int stub, int kind, uint64_t value) { stubKind[stub] = kind; stubValue[stub] = value; }

// Calls a native x86-64 function with the ARM64 call's arguments (nativecall.S)
void a64_native_call(const uint64_t ints[6], const uint64_t* stackArgs, uint64_t nstack,
                     const void* vecs, uint64_t fn, uint64_t out[6]);

static void nativeCall(Cpu* cpu, uint64_t fn)
{
    uint64_t stackArgs[10], out[6];
    stackArgs[0] = cpu->x[6];
    stackArgs[1] = cpu->x[7];
    memcpy(&stackArgs[2], (void*)(uintptr_t)cpu->sp, 8 * 8);   // further arguments, if any
    uint8_t vecs[128];
    for (int i = 0; i < 8; i++) memcpy(vecs + 16 * i, &cpu->vr[i], 16);
    static int checkTags = -1;
    if (checkTags < 0) checkTags = getenv("ARM64EMU_CHECK_TAGS") != NULL;
    if (checkTags)
        for (int i = 0; i < 6; i++) {
            uint64_t v = cpu->x[i];
            if ((v >> 56) && !((v >> 47) & 0x1ff)) {             // a pointer with a tag in its top byte?
                Dl_info where;
                fprintf(stderr, "arm64emu: tagged argument %d = %#lx for %s\n", i, (unsigned long)v,
                        dladdr((void*)(uintptr_t)fn, &where) && where.dli_sname ? where.dli_sname : "?");
            }
        }
    a64_native_call(cpu->x, stackArgs, 10, vecs, fn, out);
    cpu->x[0] = out[0];
    cpu->x[1] = out[1];
    memset(&cpu->vr[0], 0, 32);
    memcpy(&cpu->vr[0], &out[2], 16);
    memcpy(&cpu->vr[1], &out[4], 16);
}

static void callbackCall(Cpu* cpu, uint64_t id)
{
    a64GoCall(cpu, (int64_t)id);
}

// With an embedding program: hand the current call (same registers) to its
// version of `name`. Returns 0 if it has none.
static int forwardToProgram(Cpu* cpu, const char* name)
{
    if (!a64Resolve) return 0;
    uint64_t v;
    switch (a64Resolve(name, &v)) {
    case A64_CALLBACK: callbackCall(cpu, v); return 1;
    case A64_NATIVE: nativeCall(cpu, v); return 1;
    default: return 0;
    }
}

static void hostCallInner(Cpu* cpu, int stub);

// Whether translated code may call this stub's function itself, in the middle of
// a block: short functions of the emulator that never wait, never run ARM64
// code and leave pc alone. They are most of the calls real programs make.
int hostCallIsQuick(int stub)
{
    static const char* const quick[] = {
        "pthread_getspecific", "pthread_self", "__errno", "clock_gettime", "strlen", "strcmp", "strncmp", "strchr", "strrchr",
        "memcmp", "memchr", "memcpy", "memmove", "memset",
    };
    if (stubKind[stub] != STUB_HOST) return 0;
    const char* name = stubName(stub);
    for (size_t i = 0; i < sizeof quick / sizeof quick[0]; i++) if (strcmp(name, quick[i]) == 0) return 1;
    return 0;
}

// Remembers which host function the thread is in (for a64_dump_threads); a
// callback can run ARM64 code that makes host calls of its own, hence the save.
void hostCall(Cpu* cpu, int stub)
{
    if (profileEnabled()) profileHostCall(stub);
    int saved = cpu->hostStub;
    cpu->hostStub = stub + 1;
    hostCallInner(cpu, stub);
    cpu->hostStub = saved;
}

static void hostCallInner(Cpu* cpu, int stub)
{
    switch (stubKind[stub]) {
    case STUB_CALLBACK: callbackCall(cpu, stubValue[stub]); return;
    case STUB_NATIVE:                      // a native function sets the PC thread's errno (see below)
        errno = cpu->errnoValue;
        nativeCall(cpu, stubValue[stub]);
        cpu->errnoValue = errno;
        return;
    case STUB_HOST: break;
    default:
        fflush(stdout);
        fprintf(stderr, "arm64emu: the library called %s(), which the emulator does not provide yet (after %lu instructions)\n",
                stubName(stub), (unsigned long)cpu->executed);
        exit(1);
    }
    int index = (int)stubValue[stub];
    // errno: the ARM64 code's lives in its Cpu (__errno hands out its address);
    // the C functions here use the PC thread's errno: copy it in and back out
    errno = cpu->errnoValue;
    if (index >= TABLE_SIZE) threadFunctions[index - TABLE_SIZE].fn(cpu);
    else table[index].fn(cpu);
    cpu->errnoValue = errno;
}
