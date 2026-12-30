// arm64emu: a small ARM64 (AArch64) emulator for Linux programs, written in C.
//
// How it works, in four steps:
//   1. Load:      read the ARM64 program (an ELF file) and put its code and data
//                 in memory at the addresses the program expects.
//   2. Fetch:     read the next 4-byte instruction at the program counter (pc).
//   3. Decode:    look at the instruction's bits to see which instruction it is
//                 and which registers and numbers it uses.
//   4. Execute:   do the same thing with normal C code on the PC's own processor,
//                 then go back to step 2.
//
// When the program wants something from the operating system (print text,
// exit) it runs the "svc" instruction; the emulator then asks Linux on the PC
// to do it (a system call).
//
// This is an interpreter: simple and easy to follow, but slower than real
// hardware. Faster emulators translate whole blocks of code instead.
//
// Usage: ./arm64emu <arm64-program> [arguments...]
//        ARM64EMU_TRACE=1 ./arm64emu ...   prints every instruction it runs

#define _GNU_SOURCE
#include <pthread.h>
#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <signal.h>
#include <sys/stat.h>
#include <dlfcn.h>
#include <execinfo.h>
#include <ucontext.h>

#include "cpu.h"
#include "jit.h"
#include "threads.h"

// ---------------------------------------------------------------- the CPU
// (the Cpu struct and small helpers live in cpu.h)

static int trace = 0;

_Noreturn void fail(Cpu* cpu, const char* what, uint32_t insn)
{
    fprintf(stderr, "arm64emu: %s %08x at pc %#lx (after %lu instructions)\n", what, insn,
            (unsigned long)cpu->pc, (unsigned long)cpu->executed);
    exit(1);
}

// ------------------------------------------------------------- arithmetic

// a + b + carry, and if setFlags the condition flags as ADDS/SUBS/CMP set them.
// Subtraction is a + ~b + 1, so the same function does both.
static uint64_t addWithFlags(Cpu* cpu, uint64_t a, uint64_t b, int carry, int sf, int setFlags)
{
    if (sf) {
        uint64_t r = a + b + (uint64_t)carry;
        if (setFlags) {
            unsigned __int128 u = (unsigned __int128)a + b + (unsigned)carry;
            __int128 s = (__int128)(int64_t)a + (int64_t)b + carry;
            cpu->n = (int)(r >> 63);
            cpu->z = r == 0;
            cpu->c = (int)((u >> 64) & 1);
            cpu->v = s != (__int128)(int64_t)r;
        }
        return r;
    }
    uint32_t a32 = (uint32_t)a, b32 = (uint32_t)b;
    uint32_t r = a32 + b32 + (uint32_t)carry;
    if (setFlags) {
        uint64_t u = (uint64_t)a32 + b32 + (unsigned)carry;
        int64_t s = (int64_t)(int32_t)a32 + (int32_t)b32 + carry;
        cpu->n = (int)(r >> 31);
        cpu->z = r == 0;
        cpu->c = (int)((u >> 32) & 1);
        cpu->v = s != (int64_t)(int32_t)r;
    }
    return r;
}

static void setLogicFlags(Cpu* cpu, uint64_t r, int sf)
{
    cpu->n = (int)(sf ? r >> 63 : (r >> 31) & 1);
    cpu->z = (sf ? r : (uint32_t)r) == 0;
    cpu->c = 0;
    cpu->v = 0;
}

// The 16 conditions of b.cond, csel, ccmp: eq, ne, hs, lo, mi, pl, vs, vc,
// hi, ls, ge, lt, gt, le, al, nv
int conditionHolds(Cpu* cpu, int cond)
{
    int r;
    switch (cond >> 1) {
    case 0: r = cpu->z; break;                               // eq / ne
    case 1: r = cpu->c; break;                               // hs / lo
    case 2: r = cpu->n; break;                               // mi / pl
    case 3: r = cpu->v; break;                               // vs / vc
    case 4: r = cpu->c && !cpu->z; break;                    // hi / ls
    case 5: r = cpu->n == cpu->v; break;                     // ge / lt
    case 6: r = cpu->n == cpu->v && !cpu->z; break;          // gt / le
    default: r = 1; break;                                   // al / nv: always
    }
    if ((cond & 1) && cond != 15) r = !r;
    return r;
}

static uint64_t rotateRight(uint64_t v, int amount, int width)
{
    if (width == 32) v = (uint32_t)v;
    amount %= width;
    if (amount == 0) return v;
    uint64_t r = (v >> amount) | (v << (width - amount));
    return width == 32 ? (uint32_t)r : r;
}

// Shifted register operand: lsl, lsr, asr, ror by `amount`
static uint64_t shiftValue(uint64_t v, int type, int amount, int sf)
{
    int width = sf ? 64 : 32;
    if (!sf) v = (uint32_t)v;
    if (amount == 0) return v;
    switch (type) {
    case 0: v <<= amount; break;
    case 1: v >>= amount; break;
    case 2: v = sf ? (uint64_t)((int64_t)v >> amount) : (uint32_t)((int32_t)(uint32_t)v >> amount); break;
    case 3: v = rotateRight(v, amount, width); break;
    }
    return sf ? v : (uint32_t)v;
}

// Extended register operand: uxtb, uxth, uxtw, uxtx, sxtb, sxth, sxtw, sxtx, then << shift
static uint64_t extendValue(uint64_t v, int option, int shift)
{
    switch (option) {
    case 0: v = (uint8_t)v; break;
    case 1: v = (uint16_t)v; break;
    case 2: v = (uint32_t)v; break;
    case 4: v = (uint64_t)(int64_t)(int8_t)v; break;
    case 5: v = (uint64_t)(int64_t)(int16_t)v; break;
    case 6: v = (uint64_t)(int64_t)(int32_t)v; break;
    default: break; // 3 and 7: the full 64 bits
    }
    return v << shift;
}

// "Bitmask immediates": ARM64 packs numbers like 0x00ff00ff00ff00ff into 13
// bits (N, immr, imms) as a repeating pattern of ones, rotated. This unpacks
// them (the DecodeBitMasks function of the ARM manual). wmask is the value
// itself; tmask is used by the bitfield instructions.
int decodeBitMasks(int n, int imms, int immr, int sf, uint64_t* wmask, uint64_t* tmask)
{
    int combined = (n << 6) | (~imms & 0x3f);
    int len = -1;
    for (int i = 6; i >= 0; i--)
        if (combined & (1 << i)) { len = i; break; }
    if (len < 1) return 0;
    int esize = 1 << len;
    int levels = esize - 1;
    int s = imms & levels, r = immr & levels;
    int d = (s - r) & levels;
    uint64_t emask = esize == 64 ? ~0ull : (1ull << esize) - 1;
    uint64_t welem = s + 1 == 64 ? ~0ull : (1ull << (s + 1)) - 1;
    uint64_t telem = d + 1 == 64 ? ~0ull : (1ull << (d + 1)) - 1;
    // rotate welem right by r inside an element of esize bits
    if (r) welem = ((welem >> r) | (welem << (esize - r))) & emask;
    uint64_t w = 0, t = 0;
    for (int i = 0; i < 64; i += esize) {
        w |= welem << i;
        t |= telem << i;
    }
    if (!sf) {
        w = (uint32_t)w;
        t = (uint32_t)t;
    }
    *wmask = w;
    *tmask = t;
    return 1;
}

// ------------------------------------------------------------------ memory
//
// The program's memory is placed at exactly the addresses it asks for, inside
// the emulator's own process. So an ARM64 address is also a valid address
// here, and loads and stores are plain memory copies.

// One load or store of a register. size: 0 = 1 byte, 1 = 2, 2 = 4, 3 = 8.
// opc: 0 = store, 1 = load, 2 = load signed into x, 3 = load signed into w
static void loadStore(Cpu* cpu, int size, int opc, int rt, uint64_t addr)
{
    int bytes = 1 << size;
    if (opc == 0) {
        store(addr, getReg(cpu, rt, 0), bytes);
        return;
    }
    if (size == 3 && opc >= 2) return; // prfm: a hint to prefetch memory, nothing to do
    uint64_t v = load(addr, bytes);
    if (opc >= 2) {
        v = (uint64_t)signExtend(v, 8 * bytes);
        if (opc == 3) v = (uint32_t)v;
    }
    setReg(cpu, rt, v, 0, 1);
}

// ------------------------------------------------------------ system calls
//
// ARM64 Linux and x86-64 Linux offer the same system calls, but with
// different numbers. The program uses the ARM64 numbers; the emulator calls
// the PC's Linux with the matching x86-64 one.

// The ARM64 struct stat (asm-generic layout, 128 bytes) from the PC's
static void toArm64Stat(const struct stat* st, void* out)
{
    uint8_t* a = out;
    memset(a, 0, 128);
    *(uint64_t*)(a + 0) = st->st_dev;
    *(uint64_t*)(a + 8) = st->st_ino;
    *(uint32_t*)(a + 16) = st->st_mode;
    *(uint32_t*)(a + 20) = (uint32_t)st->st_nlink;
    *(uint32_t*)(a + 24) = st->st_uid;
    *(uint32_t*)(a + 28) = st->st_gid;
    *(uint64_t*)(a + 32) = st->st_rdev;
    *(int64_t*)(a + 48) = st->st_size;
    *(int32_t*)(a + 56) = (int32_t)st->st_blksize;
    *(int64_t*)(a + 64) = st->st_blocks;
    memcpy(a + 72, &st->st_atim, 16);
    memcpy(a + 88, &st->st_mtim, 16);
    memcpy(a + 104, &st->st_ctim, 16);
}

void systemCall(Cpu* cpu)
{
    uint64_t* x = cpu->x;
    long r;
    switch (x[8]) {
    case 63: r = syscall(SYS_read, x[0], x[1], x[2]); break;
    case 64: r = syscall(SYS_write, x[0], x[1], x[2]); break;
    case 66: r = syscall(SYS_writev, x[0], x[1], x[2]); break;
    case 56: r = syscall(SYS_openat, x[0], x[1], x[2], x[3]); break;
    case 57: r = syscall(SYS_close, x[0]); break;
    case 62: r = syscall(SYS_lseek, x[0], x[1], x[2]); break;
    case 172: r = syscall(SYS_getpid); break;
    case 178: r = threadsTid(cpu); break;                           // gettid: the emulated thread's id
    case 98:                                                        // futex: wait/wake for locks (threads.c)
        x[0] = (uint64_t)threadsFutex(x[0], x[1], x[2], x[3], x[4], x[5]);
        return;
    case 270: r = syscall(SYS_process_vm_readv, x[0], x[1], x[2], x[3], x[4], x[5]); break;   // Unity: reads its own memory safely
    case 278: r = syscall(SYS_getrandom, x[0], x[1], x[2]); break;  // getrandom
    case 291: r = syscall(SYS_statx, x[0], x[1], x[2], x[3], x[4]); break;   // statx: same struct on both
    case 79: case 80: {                                             // newfstatat, fstat: struct stat differs
        struct stat st;
        r = x[8] == 79 ? syscall(SYS_newfstatat, x[0], x[1], &st, x[3]) : syscall(SYS_fstat, x[0], &st);
        if (r == 0) toArm64Stat(&st, (void*)(uintptr_t)(x[8] == 79 ? x[2] : x[1]));
        break;
    }
    case 113: r = syscall(SYS_clock_gettime, x[0], x[1]); break;    // clock_gettime
    case 124: r = 0; break;                                         // sched_yield
    case 122: r = 0; break;                                         // sched_setaffinity: only a hint
    case 135: r = 0; break;                                         // rt_sigprocmask
    case 134: r = 0; break;                                         // rt_sigaction
    case 222: r = syscall(SYS_mmap, x[0], x[1], x[2], x[3], x[4], x[5]); break;
    case 215: r = syscall(SYS_munmap, x[0], x[1]); jitMemoryChanged(x[0], x[1]); break;   // code there may be gone
    case 226: r = syscall(SYS_mprotect, x[0], x[1], x[2]); if (x[2] & PROT_EXEC) jitMemoryChanged(x[0], x[1]); break;
    case 233: r = 0; break;                                         // madvise: only a hint
    case 167: r = 0; break;                                         // prctl: naming threads etc.
    case 283: r = 0; break;                                         // membarrier
    case 93:  // exit
    case 94:  // exit_group
        if (getenv("ARM64EMU_STATS")) {
            fprintf(stderr, "arm64emu: %lu instructions executed\n", (unsigned long)cpu->executed);
            fprintf(stderr, "arm64emu: %lu of them as JIT-translated code\n", (unsigned long)jitInstructions);
        }
        exit((int)x[0]);
    default:
        fprintf(stderr, "arm64emu: system call %lu is not supported yet\n", (unsigned long)x[8]);
        r = -ENOSYS;
    }
    x[0] = (uint64_t)(r == -1 ? -errno : r);
}

// ------------------------------------------------------------ instructions
//
// Each group below matches a pattern of fixed bits (the "mask" and "value"
// from the ARM Architecture Reference Manual) and then reads the fields.

// Which group of execute() an instruction belongs to: the checks, in the order
// that decides (the first that matches). Depends on the instruction word alone,
// so run() remembers the answer (see the decode cache there).
enum { GROUP_FPSIMD = 43 };   // everything else: floating point and SIMD (fpsimd.c), or unknown
int classifyInstruction(uint32_t insn)
{
    if ((insn & 0x7c000000) == 0x14000000) return 1;   // b, bl
    if ((insn & 0xff000010) == 0x54000000) return 2;   // b.cond
    if ((insn & 0x7e000000) == 0x34000000) return 3;   // cbz, cbnz
    if ((insn & 0x7e000000) == 0x36000000) return 4;   // tbz, tbnz
    if ((insn & 0xff9ffc1f) == 0xd61f0000) return 5;   // br, blr
    if ((insn & 0xfffffc1f) == 0xd65f0000) return 6;   // ret
    if ((insn & 0xffe0001f) == 0xd4000001) return 7;   // svc #imm
    if ((insn & 0xfffff01f) == 0xd503201f) return 8;   // nop and other hints
    if ((insn & 0xfffff01f) == 0xd503301f) return 9;   // dmb, dsb, isb, clrex: barriers
    if ((insn & 0xffffffe0) == 0xd53bd040) return 10;   // mrs xN, tpidr_el0
    if ((insn & 0xffffffe0) == 0xd51bd040) return 11;   // msr tpidr_el0, xN
    if ((insn & 0xfffff0ff) == 0xd503305f) return 12;   // clrex: forget an exclusive load (nothing to do)
    if ((insn & 0xffffffe0) == 0xd53b4400) return 13;   // mrs xN, fpcr
    if ((insn & 0xffffffe0) == 0xd51b4400) return 14;   // msr fpcr, xN
    if ((insn & 0xffffffe0) == 0xd53b4420) return 15;   // mrs xN, fpsr
    if ((insn & 0xffffffe0) == 0xd51b4420) return 16;   // msr fpsr, xN
    if ((insn & 0xffffffe0) == 0xd53b00e0) return 17;   // mrs xN, dczid_el0 (cache line info)
    if ((insn & 0xffffffe0) == 0xd53be040) return 18;   // mrs xN, cntvct_el0 (a timer)
    if ((insn & 0xffffffe0) == 0xd53be000) return 19;   // mrs xN, cntfrq_el0 (timer frequency)
    if ((insn & 0xffffffe0) == 0xd5380000) return 20;   // mrs xN, midr_el1 (which CPU this is)
    if ((insn & 0x1f000000) == 0x10000000) return 21;   // adr, adrp
    if ((insn & 0x1f000000) == 0x11000000) return 22;   // add, adds, sub, subs (cmp, cmn, mov sp)
    if ((insn & 0x1f800000) == 0x12000000) return 23;   // and, orr, eor, ands with a bitmask
    if ((insn & 0x1f800000) == 0x12800000) return 24;   // movn, movz, movk
    if ((insn & 0x1f800000) == 0x13000000) return 25;   // sbfm, bfm, ubfm (lsl, lsr, asr, sxtw, ubfx...)
    if ((insn & 0x7fa00000) == 0x13800000) return 26;   // extr (ror with an immediate)
    if ((insn & 0x1f000000) == 0x0a000000) return 27;   // and, bic, orr, orn, eor, eon, ands, bics (mov, mvn, tst)
    if ((insn & 0x1f200000) == 0x0b000000) return 28;   // add, adds, sub, subs with a shifted register (neg, cmp)
    if ((insn & 0x1f200000) == 0x0b200000) return 29;   // add, sub with an extended register (uses sp)
    if ((insn & 0x1fe00000) == 0x1a000000) return 30;   // adc, adcs, sbc, sbcs
    if ((insn & 0x1fe00000) == 0x1a800000) return 31;   // csel, csinc, csinv, csneg (cset, cinc, cneg)
    if ((insn & 0x1fe00010) == 0x1a400000) return 32;   // ccmn, ccmp (register or immediate)
    if ((insn & 0x5fe00000) == 0x1ac00000) return 33;   // udiv, sdiv, lslv, lsrv, asrv, rorv
    if ((insn & 0x5fe00000) == 0x5ac00000) return 34;   // rbit, rev16, rev32, rev, clz, cls
    if ((insn & 0x1f000000) == 0x1b000000) return 35;   // madd, msub, smaddl, umaddl, smulh, umulh (mul, mneg)
    if ((insn & 0x3f000000) == 0x08000000) return 36;   // ldxr, stxr, ldaxr, stlxr, ldar, stlr, ldxp, stxp, cas(p)
    if ((insn & 0x3f200c00) == 0x38200000 && !(insn & 0x04000000) && (!(insn & 0x8000) || !(insn & 0x7000))) return 37;
    if ((insn & 0x3b000000) == 0x39000000) return 38;   // ldr/str with an unsigned offset
    if ((insn & 0x3b200000) == 0x38000000) return 39;   // ldur/stur, and pre- and post-indexed ldr/str
    if ((insn & 0x3b200c00) == 0x38200800) return 40;   // ldr/str with a register offset
    if ((insn & 0x3b000000) == 0x18000000) return 41;   // ldr from a literal (pc-relative)
    if ((insn & 0x3a000000) == 0x28000000) return 42;   // ldp/stp: two registers at once
    return GROUP_FPSIMD;
}

// The registers of the ARM64 code this PC thread is running: for the crash
// report in library mode. (A pthread key, not a __thread variable: those would
// move Go's own thread variable in a Go program that has the emulator inside,
// and rbxrt relies on its place.)
static pthread_key_t runningKey;
static pthread_once_t runningOnce = PTHREAD_ONCE_INIT;
static void makeRunningKey(void) { pthread_key_create(&runningKey, NULL); }

#ifndef ARM64EMU_LIBRARY   // loading whole programs and crash messages: only the command-line program
// ---------------------------------------------------------------- loading

// Reads an ARM64 ELF program and maps its parts (segments) at their addresses.
// Returns the entry point: the address of the first instruction.
static uint64_t loadProgram(const char* path)
{
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); exit(1); }
    Elf64_Ehdr eh;
    if (pread(fd, &eh, sizeof eh, 0) != sizeof eh || memcmp(eh.e_ident, ELFMAG, SELFMAG) != 0) {
        fprintf(stderr, "arm64emu: %s is not an ELF program\n", path);
        exit(1);
    }
    if (eh.e_ident[EI_CLASS] != ELFCLASS64 || eh.e_machine != EM_AARCH64) {
        fprintf(stderr, "arm64emu: %s is not a 64-bit ARM program\n", path);
        exit(1);
    }
    if (eh.e_type != ET_EXEC) {
        fprintf(stderr, "arm64emu: only static programs (not PIE/shared) are supported yet\n");
        exit(1);
    }

    Elf64_Phdr ph[64];
    if (eh.e_phnum > 64 || pread(fd, ph, sizeof(Elf64_Phdr) * eh.e_phnum, (off_t)eh.e_phoff) < 0) {
        fprintf(stderr, "arm64emu: cannot read the program headers\n");
        exit(1);
    }
    // One memory area from the lowest to the highest segment address
    uint64_t lo = ~0ull, hi = 0;
    for (int i = 0; i < eh.e_phnum; i++) {
        if (ph[i].p_type != PT_LOAD) continue;
        if (ph[i].p_vaddr < lo) lo = ph[i].p_vaddr;
        if (ph[i].p_vaddr + ph[i].p_memsz > hi) hi = ph[i].p_vaddr + ph[i].p_memsz;
    }
    uint64_t page = 4096;
    lo &= ~(page - 1);
    hi = (hi + page - 1) & ~(page - 1);
    void* want = (void*)(uintptr_t)lo;
    void* got = mmap(want, hi - lo, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (got != want) {
        fprintf(stderr, "arm64emu: cannot place the program at %#lx: %s\n", (unsigned long)lo,
                got == MAP_FAILED ? strerror(errno) : "address taken");
        exit(1);
    }
    for (int i = 0; i < eh.e_phnum; i++) {
        if (ph[i].p_type != PT_LOAD || ph[i].p_filesz == 0) continue;
        if (pread(fd, (void*)(uintptr_t)ph[i].p_vaddr, ph[i].p_filesz, (off_t)ph[i].p_offset) != (ssize_t)ph[i].p_filesz) {
            fprintf(stderr, "arm64emu: cannot read segment %d\n", i);
            exit(1);
        }
    }
    close(fd);
    return eh.e_entry;
}

// The stack, set up the way Linux does it at program start: argc, the
// argument pointers, a 0, the environment pointers, a 0, and an empty
// "auxiliary vector".
static uint64_t setupStack(int argc, char** argv)
{
    size_t size = 8 << 20;  // 8 MB
    char* stack = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (stack == MAP_FAILED) { perror("stack"); exit(1); }
    char* top = stack + size;
    uint64_t argPtrs[64];
    if (argc > 63) argc = 63;
    for (int i = argc - 1; i >= 0; i--) {  // copy the argument strings to the top
        size_t len = strlen(argv[i]) + 1;
        top -= len;
        memcpy(top, argv[i], len);
        argPtrs[i] = (uint64_t)(uintptr_t)top;
    }
    uint64_t* sp = (uint64_t*)((uintptr_t)top & ~15ull);
    int words = 1 + argc + 1 + 1 + 2;          // argc, argv[], 0, envp 0, auxv AT_NULL pair
    sp -= words + (words & 1);                 // keep the stack 16-byte aligned
    int k = 0;
    sp[k++] = (uint64_t)argc;
    for (int i = 0; i < argc; i++) sp[k++] = argPtrs[i];
    sp[k++] = 0;                                // end of argv
    sp[k++] = 0;                                // empty environment
    sp[k++] = AT_NULL;
    sp[k++] = 0;
    return (uint64_t)(uintptr_t)sp;
}

// If the ARM64 code touches memory it should not, the emulator itself crashes
// (guest addresses are real addresses). This says where in the ARM64 code.
static __thread Cpu* crashCpu;
static void onCrash(int sig, siginfo_t* info, void* context)
{
    (void)context;
    char msg[256];
    int n = snprintf(msg, sizeof msg, "arm64emu: crash (signal %d) at ARM64 pc %#lx, bad address %p, after %lu instructions\n",
                     sig, crashCpu ? (unsigned long)crashCpu->pc : 0ul, info->si_addr,
                     crashCpu ? (unsigned long)crashCpu->executed : 0ul);
    fflush(stdout);
    if (write(2, msg, (size_t)n) < 0) {}
    _exit(139);
}

void catchCrashesHere(Cpu* cpu) { crashCpu = cpu; }

static void catchCrashes(Cpu* cpu)
{
    crashCpu = cpu;
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = onCrash;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
}

#else
// In the library, the embedding program (Go) handles crashes itself; our
// handler only prints where the ARM64 code was and then hands the signal on.
void catchCrashesHere(Cpu* cpu) { (void)cpu; }

static struct sigaction previousSegv, previousBus;
static void onCrashChained(int sig, siginfo_t* info, void* context)
{
    Cpu* c = pthread_getspecific(runningKey);
    char msg[512];
    unsigned long rip = 0;
#if defined(__x86_64__)
    rip = (unsigned long)((ucontext_t*)context)->uc_mcontext.gregs[REG_RIP];
#endif
    int n = snprintf(msg, sizeof msg, "arm64emu: crash (signal %d) while ARM64 code ran: pc %#lx, lr %#lx, sp %#lx, bad address %p, after %lu instructions; PC side at %#lx\n",
                     sig, c ? (unsigned long)c->pc : 0ul, c ? (unsigned long)c->x[30] : 0ul,
                     c ? (unsigned long)c->sp : 0ul, info->si_addr, c ? (unsigned long)c->executed : 0ul, rip);
    if (write(2, msg, (size_t)n) < 0) {}
    if (c) {                                         // where pc and lr are, in library terms
        char pcAt[160], lrAt[160];
        describeGuestAddress(c->pc, pcAt, sizeof pcAt);
        describeGuestAddress(c->x[30], lrAt, sizeof lrAt);
        n = snprintf(msg, sizeof msg, "arm64emu:   pc = %s\narm64emu:   lr = %s\n", pcAt, lrAt);
        if (n > (int)sizeof msg) n = sizeof msg;
        if (write(2, msg, (size_t)n) < 0) {}
    }
    // A crash on the PC side while ARM64 code waits at a stub: in which host function?
    const char* host = c ? stubNameAt(c->pc) : NULL;
    Dl_info where;
    if (host || (rip && dladdr((void*)rip, &where) && where.dli_fname)) {
        int found = rip && dladdr((void*)rip, &where);
        n = snprintf(msg, sizeof msg, "arm64emu:   in host function %s; PC code in %s at offset %#lx (%s)\n",
                     host ? host : "?", found && where.dli_fname ? where.dli_fname : "?",
                     found ? rip - (unsigned long)where.dli_fbase : 0ul,
                     found && where.dli_sname ? where.dli_sname : "?");
        if (write(2, msg, (size_t)n) < 0) {}
    }
    if (getenv("ARM64EMU_BACKTRACE")) {             // the PC-side call chain (diagnostics)
        void* frames[48];
        int k = backtrace(frames, 48);
        backtrace_symbols_fd(frames, k, 2);
    }
    struct sigaction* prev = sig == SIGBUS ? &previousBus : &previousSegv;
    if (prev->sa_flags & SA_SIGINFO) prev->sa_sigaction(sig, info, context);
    else if (prev->sa_handler != SIG_DFL && prev->sa_handler != SIG_IGN) prev->sa_handler(sig);
    else { signal(sig, SIG_DFL); raise(sig); }
}

void a64_catch_crashes(void)
{
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = onCrashChained;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_RESTART;
    sigfillset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, &previousSegv);
    sigaction(SIGBUS, &sa, &previousBus);
}
#endif

// All threads together, counted in steps of 4096 (for speed reports)
volatile uint64_t totalInstructions;

// The decode cache: for each address (its low bits), the instruction word last
// seen there and its group. A hit needs the same word, so the answer is always
// right: classify() depends on the word alone, and code that changes or a
// library loaded elsewhere simply misses. Shared by all threads: an entry is
// read and written in one piece.
#define DECODE_CACHE_BITS 16
static uint64_t decodeCache[1 << DECODE_CACHE_BITS];      // group << 32 | insn (512 KB)

static inline int decode(uint64_t pc, uint32_t insn)
{
    uint64_t* e = &decodeCache[(pc >> 2) & ((1 << DECODE_CACHE_BITS) - 1)];
    uint64_t v = __atomic_load_n(e, __ATOMIC_RELAXED);
    if ((uint32_t)v != insn || !(v >> 32)) {        // (no group has number 0: an unused entry)
        v = (uint64_t)classifyInstruction(insn) << 32 | insn;
        __atomic_store_n(e, v, __ATOMIC_RELAXED);
    }
    return (int)(v >> 32);
}

// Every 4096 instructions or so: the counts, the profiler
static __attribute__((noinline)) void everyTurn(Cpu* cpu, uint32_t count, uint32_t translated)
{
    __atomic_fetch_add(&totalInstructions, count, __ATOMIC_RELAXED);
    __atomic_fetch_add(&jitInstructions, translated, __ATOMIC_RELAXED);
    if (profileEnabled()) profileSample(cpu);
    checkSignals(cpu);
}

// ---------------- atomic instructions (for threads)
//
// Many threads run at the same time, so these are the PC's own atomic
// instructions. Shared by the interpreter and translated code (jit.c).

#define EACH_SIZE(bytes, addr, DO)                                                       \
    switch (bytes) {                                                                     \
    case 1: { uint8_t* p = (uint8_t*)(uintptr_t)(addr); DO(uint8_t) } break;             \
    case 2: { uint16_t* p = (uint16_t*)(uintptr_t)(addr); DO(uint16_t) } break;          \
    case 4: { uint32_t* p = (uint32_t*)(uintptr_t)(addr); DO(uint32_t) } break;          \
    default: { uint64_t* p = (uint64_t*)(uintptr_t)(addr); DO(uint64_t) } break;         \
    }

// If memory holds `old`, it becomes `new`. Returns what it held.
static uint64_t compareAndSwap(uint64_t addr, uint64_t old, uint64_t new, int bytes)
{
#define DO(T) return __sync_val_compare_and_swap(p, (T)old, (T)new);
    EACH_SIZE(bytes, addr, DO)
#undef DO
}

// The same for 16 bytes: old[] gets what memory held. 1 if it was swapped.
static int compareAndSwap16(uint64_t addr, uint64_t old[2], const uint64_t new[2])
{
    unsigned char ok;
    __asm__ volatile("lock cmpxchg16b %1; sete %0"
                     : "=q"(ok), "+m"(*(__int128*)(uintptr_t)addr), "+a"(old[0]), "+d"(old[1])
                     : "b"(new[0]), "c"(new[1]) : "cc", "memory");
    return ok;
}

static void storeOrdered(uint64_t addr, uint64_t value, int bytes)   // stlr: seen by all before any later load
{
#define DO(T) __atomic_store_n(p, (T)value, __ATOMIC_SEQ_CST);
    EACH_SIZE(bytes, addr, DO)
#undef DO
}

// Group 36: ldxr, stxr, ldaxr, stlxr, ldar, stlr, ldxp, stxp, cas(p)
//
// An exclusive store (stxr) must fail (report 1; the code then retries) if
// another thread wrote there since the exclusive load (ldxr). Here it succeeds
// if memory still holds what the load read: a value that changed and changed
// back is not noticed, which the usual uses do not mind.
static void executeExclusive(Cpu* cpu, uint32_t insn)
{
    int rd = (int)bits(insn, 4, 0), rn = (int)bits(insn, 9, 5);
    int size = (int)bits(insn, 31, 30), isLoad = (int)bits(insn, 22, 22);
    int o2 = (int)bits(insn, 23, 23), o1 = (int)bits(insn, 21, 21);
    int rs = (int)bits(insn, 20, 16), rt2 = (int)bits(insn, 14, 10);
    uint64_t addr = getReg(cpu, rn, 1);
    int bytes = 1 << size;
    if (o2 == 1 && o1 == 1) {                            // cas, casa, casl, casal: compare and swap
        uint64_t old = compareAndSwap(addr, getReg(cpu, rs, 0), getReg(cpu, rd, 0), bytes);
        setReg(cpu, rs, old, 0, size == 3);
    } else if (o2 == 0 && o1 == 1 && size < 2) {         // casp(a)(l): compare and swap a pair
        // size 0: two 32-bit words, 1: two 64-bit words. Compares memory with
        // rs:rs+1; if equal, stores rt:rt+1 (here rd = rt). rs:rs+1 get the old values.
        if (rt2 != 31 || (rs & 1) || (rd & 1)) fail(cpu, "unknown instruction", insn);
        uint64_t old[2] = {getReg(cpu, rs, 0), getReg(cpu, rs + 1, 0)};
        uint64_t new[2] = {getReg(cpu, rd, 0), getReg(cpu, rd + 1, 0)};
        if (size) {
            compareAndSwap16(addr, old, new);
        } else {
            uint64_t was = compareAndSwap(addr, (uint32_t)old[0] | old[1] << 32, (uint32_t)new[0] | new[1] << 32, 8);
            old[0] = (uint32_t)was;
            old[1] = was >> 32;
        }
        setReg(cpu, rs, old[0], 0, size == 1);
        setReg(cpu, rs + 1, old[1], 0, size == 1);
    } else if (o2 == 0 && o1 == 1 && size >= 2) {        // ldxp/stxp/ldaxp/stlxp: pairs
        int each = size == 3 ? 8 : 4;
        if (isLoad) {
            uint64_t v[2];
            if (each == 8) {
                v[0] = load(addr, 8);
                v[1] = load(addr + 8, 8);                // (if these do not belong together, the stxp fails)
            } else {
                uint64_t both = load(addr, 8);
                v[0] = (uint32_t)both;
                v[1] = both >> 32;
            }
            cpu->exclusiveAddr = addr;
            cpu->exclusiveValue[0] = v[0];
            cpu->exclusiveValue[1] = v[1];
            setReg(cpu, rd, v[0], 0, 1);
            setReg(cpu, rt2, v[1], 0, 1);
        } else {
            int ok = cpu->exclusiveAddr == addr;
            uint64_t old[2] = {cpu->exclusiveValue[0], cpu->exclusiveValue[1]};
            uint64_t new[2] = {getReg(cpu, rd, 0), getReg(cpu, rt2, 0)};
            if (ok && each == 8) {
                ok = compareAndSwap16(addr, old, new);
            } else if (ok) {
                uint64_t both = (uint32_t)old[0] | old[1] << 32;
                ok = compareAndSwap(addr, both, (uint32_t)new[0] | new[1] << 32, 8) == both;
            }
            setReg(cpu, rs, ok ? 0 : 1, 0, 0);           // 0 = the store succeeded
            cpu->exclusiveAddr = 0;
        }
    } else if (o1 == 0) {                                // single register: exclusive or acquire/release
        if (isLoad) {
            uint64_t v = load(addr, bytes);
            if (o2 == 0) { cpu->exclusiveAddr = addr; cpu->exclusiveValue[0] = v; }
            setReg(cpu, rd, v, 0, 1);
        } else if (o2 == 0) {
            uint64_t old = cpu->exclusiveValue[0];
            int ok = cpu->exclusiveAddr == addr && compareAndSwap(addr, old, getReg(cpu, rd, 0), bytes) == old;
            setReg(cpu, rs, ok ? 0 : 1, 0, 0);
            cpu->exclusiveAddr = 0;
        } else {
            storeOrdered(addr, getReg(cpu, rd, 0), bytes);
        }
    } else {
        fail(cpu, "unknown exclusive instruction", insn);
    }
}

// Group 37: ldadd, ldclr, ldeor, ldset, ldsmax, ldsmin, ldumax, ldumin, swp (the "LSE" atomics)
static void executeLse(Cpu* cpu, uint32_t insn)
{
    int rd = (int)bits(insn, 4, 0), rn = (int)bits(insn, 9, 5);
    int size = (int)bits(insn, 31, 30), opc = (int)bits(insn, 14, 12), isSwap = (int)bits(insn, 15, 15);
    int rs = (int)bits(insn, 20, 16), bytes = 1 << size, width = 8 * bytes;
    uint64_t addr = getReg(cpu, rn, 1);
    uint64_t mask = bytes == 8 ? ~0ull : (1ull << width) - 1;
    uint64_t old = 0, val = getReg(cpu, rs, 0) & mask;
    if (isSwap) {
#define DO(T) old = __atomic_exchange_n(p, (T)val, __ATOMIC_SEQ_CST);
        EACH_SIZE(bytes, addr, DO)
#undef DO
    } else if (opc == 0) {                               // add: by far the most common
#define DO(T) old = __atomic_fetch_add(p, (T)val, __ATOMIC_SEQ_CST);
        EACH_SIZE(bytes, addr, DO)
#undef DO
    } else {
        int64_t sv = signExtend(val, width);
        for (;;) {
            uint64_t r;
            old = load(addr, bytes);
            int64_t so = signExtend(old, width);
            switch (opc) {
            case 1: r = old & ~val; break;                   // clear bits
            case 2: r = old ^ val; break;                    // exclusive or
            case 3: r = old | val; break;                    // set bits
            case 4: r = so > sv ? old : val; break;          // signed maximum
            case 5: r = so < sv ? old : val; break;          // signed minimum
            case 6: r = old > val ? old : val; break;        // unsigned maximum
            default: r = old < val ? old : val; break;       // unsigned minimum
            }
            if (compareAndSwap(addr, old, r, bytes) == old) break;
        }
    }
    setReg(cpu, rd, old, 0, size == 3);                  // rd gets the old value (st* forms use xzr)
}

void executeAtomic(Cpu* cpu, uint32_t insn)
{
    if (classifyInstruction(insn) == 36) executeExclusive(cpu, insn);
    else executeLse(cpu, insn);
}

// Runs instructions until a function started by callGuest() returns.
//
// Translated blocks run first (jit.c); the interpreter takes the instructions
// the JIT does not know:
// 1. fetch the instruction, 2. find its group (decode, cached), 3. jump to the
// group's code, which executes it. Each group ends with its own copy of that
// jump (NEXT / DONE below) instead of all sharing one switch: the processor
// predicts many jumps much better than one ("threaded" dispatch, a GNU C
// extension: labels as values).
static void run(Cpu* cpu)
{
    static void* const groups[GROUP_FPSIMD + 1] = {
        [1] = &&g1, [2] = &&g2, [3] = &&g3, [4] = &&g4, [5] = &&g5, [6] = &&g6, [7] = &&g7, [8] = &&g8,
        [9] = &&g9, [10] = &&g10, [11] = &&g11, [12] = &&g12, [13] = &&g13, [14] = &&g14, [15] = &&g15,
        [16] = &&g16, [17] = &&g17, [18] = &&g18, [19] = &&g19, [20] = &&g20, [21] = &&g21, [22] = &&g22,
        [23] = &&g23, [24] = &&g24, [25] = &&g25, [26] = &&g26, [27] = &&g27, [28] = &&g28, [29] = &&g29,
        [30] = &&g30, [31] = &&g31, [32] = &&g32, [33] = &&g33, [34] = &&g34, [35] = &&g35, [36] = &&g36,
        [37] = &&g37, [38] = &&g38, [39] = &&g39, [40] = &&g40, [41] = &&g41, [42] = &&g42,
        [GROUP_FPSIMD] = &&gFpSimd
    };
    pthread_once(&runningOnce, makeRunningKey);
    Cpu* before = pthread_getspecific(runningKey);   // (run can be nested)
    pthread_setspecific(runningKey, cpu);
    uint32_t sinceTurn = 0, translated = 0, insn;
    uint64_t next;
    int sf, rd, rn, rm;

// Fetches the instruction at pc and jumps to its group
#define DISPATCH() do {                                                                \
        if (cpu->returned) goto finished;                                              \
        if (jitEnabled) {               /* translated blocks, one after the other */  \
            JitFn block;                                                               \
            enterCode(cpu);                                                            \
            while ((block = jitBlock(cpu, cpu->pc)) != NULL) {                         \
                int64_t budget = 4096 - (int64_t)sinceTurn;                            \
                cpu->jitBudget = budget;                                               \
                block(cpu);                                                            \
                uint32_t ran = (uint32_t)(budget - cpu->jitBudget);                    \
                translated += ran;                                                     \
                jitLink(cpu);                                                          \
                if ((sinceTurn += ran) >= 4096) {                                      \
                    leaveCode(cpu);                                                    \
                    everyTurn(cpu, sinceTurn, translated);                             \
                    sinceTurn = translated = 0;                                        \
                    enterCode(cpu);                                                    \
                }                                                                      \
            }                                                                          \
            leaveCode(cpu);                                                            \
        }                                                                              \
        if (++sinceTurn >= 4096) { everyTurn(cpu, sinceTurn, translated); sinceTurn = translated = 0; } \
        insn = (uint32_t)load(cpu->pc, 4);                                             \
        if (trace) fprintf(stderr, "%#10lx: %08x\n", (unsigned long)cpu->pc, insn);    \
        next = cpu->pc + 4;                                                            \
        sf = (int)bits(insn, 31, 31);  /* in most groups: 1 = 64-bit, 0 = 32-bit */    \
        rd = (int)bits(insn, 4, 0);                                                    \
        rn = (int)bits(insn, 9, 5);                                                    \
        rm = (int)bits(insn, 20, 16);                                                  \
        goto *groups[decode(cpu->pc, insn)];                                           \
    } while (0)
// The instruction is done (and has set pc itself): on to the next
#define DONE() do { cpu->executed++; DISPATCH(); } while (0)
// The instruction is done: pc moves on to next (the following one, or a branch target)
#define NEXT() do { cpu->pc = next; DONE(); } while (0)

    DISPATCH();

    // ---------------- branches
    g1: {   // b, bl
        if (insn & 0x80000000) cpu->x[30] = next;            // bl saves the return address
        next = cpu->pc + (uint64_t)(signExtend(bits(insn, 25, 0), 26) << 2);
        NEXT();
    }
    g2: {   // b.cond
        if (conditionHolds(cpu, (int)bits(insn, 3, 0)))
            next = cpu->pc + (uint64_t)(signExtend(bits(insn, 23, 5), 19) << 2);
        NEXT();
    }
    g3: {   // cbz, cbnz
        uint64_t v = getReg(cpu, rd, 0);
        if (!sf) v = (uint32_t)v;
        int nonZero = (int)bits(insn, 24, 24);
        if ((v != 0) == nonZero) next = cpu->pc + (uint64_t)(signExtend(bits(insn, 23, 5), 19) << 2);
        NEXT();
    }
    g4: {   // tbz, tbnz
        int bit = (int)((bits(insn, 31, 31) << 5) | bits(insn, 23, 19));
        int set = (int)((getReg(cpu, rd, 0) >> bit) & 1);
        if (set == (int)bits(insn, 24, 24)) next = cpu->pc + (uint64_t)(signExtend(bits(insn, 18, 5), 14) << 2);
        NEXT();
    }
    g5: {   // br, blr
        uint64_t target = getReg(cpu, rn, 0);
        if (insn & 0x00200000) cpu->x[30] = next;
        next = target;
        NEXT();
    }
    g6: {   // ret
        next = getReg(cpu, rn, 0);

        NEXT();
    }
    // ---------------- system
    g7: {   // svc #imm
        int imm = (int)bits(insn, 20, 5);
        if (imm == 0) systemCall(cpu);                       // a Linux system call
        else if (imm == 0xffff) cpu->returned = 1;           // a function started by callGuest() returned
        else { cpu->pc = next; hostCall(cpu, imm - 1); DONE(); }  // a host function stub (loader.c)
        NEXT();
    }
    g8: {   // nop and other hints
        NEXT();
    }
    g9: {   // dmb, dsb, isb: barriers
        __sync_synchronize();
        NEXT();
    }
    g10: {   // mrs xN, tpidr_el0
        setReg(cpu, rd, cpu->tpidr, 0, 1);
        NEXT();
    }
    g11: {   // msr tpidr_el0, xN
        cpu->tpidr = getReg(cpu, rd, 0);
        NEXT();
    }
    g12: {   // clrex: forget an exclusive load (nothing to do)
        NEXT();
    }
    g13: {   // mrs xN, fpcr
        setReg(cpu, rd, cpu->fpcr, 0, 1);
        NEXT();
    }
    g14: {   // msr fpcr, xN
        cpu->fpcr = (uint32_t)getReg(cpu, rd, 0);
        NEXT();
    }
    g15: {   // mrs xN, fpsr
        setReg(cpu, rd, cpu->fpsr, 0, 1);
        NEXT();
    }
    g16: {   // msr fpsr, xN
        cpu->fpsr = (uint32_t)getReg(cpu, rd, 0);
        NEXT();
    }
    g17: {   // mrs xN, dczid_el0 (cache line info)
        setReg(cpu, rd, 0x10, 0, 1);                         // "dc zva not allowed": libraries then avoid it
        NEXT();
    }
    g18: {   // mrs xN, cntvct_el0 (a timer)
        setReg(cpu, rd, cpu->executed, 0, 1);
        NEXT();
    }
    g19: {   // mrs xN, cntfrq_el0 (timer frequency)
        setReg(cpu, rd, 1000000000, 0, 1);
        NEXT();
    }
    g20: {   // mrs xN, midr_el1 (which CPU this is)
        setReg(cpu, rd, 0x410fd034, 0, 1);                   // an ARM Cortex-A53

        NEXT();
    }
    // ---------------- addresses
    g21: {   // adr, adrp
        int64_t imm = signExtend((bits(insn, 23, 5) << 2) | bits(insn, 30, 29), 21);
        if (insn & 0x80000000)
            setReg(cpu, rd, (cpu->pc & ~0xfffull) + (uint64_t)(imm << 12), 0, 1);
        else
            setReg(cpu, rd, cpu->pc + (uint64_t)imm, 0, 1);

        NEXT();
    }
    // ---------------- arithmetic with an immediate number
    g22: {   // add, adds, sub, subs (cmp, cmn, mov sp)
        int sub = (int)bits(insn, 30, 30), setFlags = (int)bits(insn, 29, 29);
        uint64_t imm = bits(insn, 21, 10) << (bits(insn, 22, 22) ? 12 : 0);
        uint64_t a = getReg(cpu, rn, 1);
        uint64_t r = sub ? addWithFlags(cpu, a, ~imm, 1, sf, setFlags) : addWithFlags(cpu, a, imm, 0, sf, setFlags);
        setReg(cpu, rd, r, !setFlags, sf);
        NEXT();
    }
    g23: {   // and, orr, eor, ands with a bitmask
        uint64_t wmask, tmask;
        if (!decodeBitMasks((int)bits(insn, 22, 22), (int)bits(insn, 15, 10), (int)bits(insn, 21, 16), sf, &wmask, &tmask))
            fail(cpu, "bad bitmask in", insn);
        uint64_t a = getReg(cpu, rn, 0), r;
        int opc = (int)bits(insn, 30, 29);
        switch (opc) {
        case 0: r = a & wmask; break;
        case 1: r = a | wmask; break;
        case 2: r = a ^ wmask; break;
        default: r = a & wmask; setLogicFlags(cpu, r, sf); break;
        }
        setReg(cpu, rd, r, opc != 3, sf);
        NEXT();
    }
    g24: {   // movn, movz, movk
        int opc = (int)bits(insn, 30, 29), shift = (int)bits(insn, 22, 21) * 16;
        uint64_t imm = (uint64_t)bits(insn, 20, 5) << shift;
        if (opc == 0) setReg(cpu, rd, ~imm, 0, sf);
        else if (opc == 2) setReg(cpu, rd, imm, 0, sf);
        else if (opc == 3) setReg(cpu, rd, (getReg(cpu, rd, 0) & ~(0xffffull << shift)) | imm, 0, sf);
        else fail(cpu, "unknown move-wide", insn);
        NEXT();
    }
    g25: {   // sbfm, bfm, ubfm (lsl, lsr, asr, sxtw, ubfx...)
        uint64_t wmask, tmask;
        int immr = (int)bits(insn, 21, 16), imms = (int)bits(insn, 15, 10), width = sf ? 64 : 32;
        if (!decodeBitMasks((int)bits(insn, 22, 22), imms, immr, sf, &wmask, &tmask))
            fail(cpu, "bad bitfield in", insn);
        uint64_t src = getReg(cpu, rn, 0), dst = getReg(cpu, rd, 0);
        uint64_t rotated = rotateRight(src, immr, width), r;
        switch (bits(insn, 30, 29)) {
        case 0: {  // sbfm: copies the sign bit into the upper bits
            uint64_t top = ((src >> imms) & 1) ? ~0ull : 0;
            r = (top & ~tmask) | (rotated & wmask & tmask);
            break;
        }
        case 1: {  // bfm: inserts bits, keeping the rest of the destination
            uint64_t bottom = (dst & ~wmask) | (rotated & wmask);
            r = (dst & ~tmask) | (bottom & tmask);
            break;
        }
        case 2: r = rotated & wmask & tmask; break;  // ubfm
        default: fail(cpu, "unknown bitfield", insn); DONE();
        }
        setReg(cpu, rd, r, 0, sf);
        NEXT();
    }
    g26: {   // extr (ror with an immediate)
        int lsb = (int)bits(insn, 15, 10), width = sf ? 64 : 32;
        uint64_t hi = getReg(cpu, rn, 0), lo = getReg(cpu, rm, 0);
        if (!sf) { hi = (uint32_t)hi; lo = (uint32_t)lo; }
        uint64_t r = lsb == 0 ? lo : (lo >> lsb) | (hi << (width - lsb));
        setReg(cpu, rd, r, 0, sf);

        NEXT();
    }
    // ---------------- arithmetic with registers
    g27: {   // and, bic, orr, orn, eor, eon, ands, bics (mov, mvn, tst)
        uint64_t b = shiftValue(getReg(cpu, rm, 0), (int)bits(insn, 23, 22), (int)bits(insn, 15, 10), sf);
        if (insn & 0x00200000) b = ~b;
        uint64_t a = getReg(cpu, rn, 0), r;
        int opc = (int)bits(insn, 30, 29);
        switch (opc) {
        case 0: r = a & b; break;
        case 1: r = a | b; break;
        case 2: r = a ^ b; break;
        default: r = a & b; setLogicFlags(cpu, r, sf); break;
        }
        setReg(cpu, rd, r, 0, sf);
        NEXT();
    }
    g28: {   // add, adds, sub, subs with a shifted register (neg, cmp)
        int sub = (int)bits(insn, 30, 30), setFlags = (int)bits(insn, 29, 29);
        uint64_t b = shiftValue(getReg(cpu, rm, 0), (int)bits(insn, 23, 22), (int)bits(insn, 15, 10), sf);
        uint64_t a = getReg(cpu, rn, 0);
        uint64_t r = sub ? addWithFlags(cpu, a, ~b, 1, sf, setFlags) : addWithFlags(cpu, a, b, 0, sf, setFlags);
        setReg(cpu, rd, r, 0, sf);
        NEXT();
    }
    g29: {   // add, sub with an extended register (uses sp)
        int sub = (int)bits(insn, 30, 30), setFlags = (int)bits(insn, 29, 29);
        uint64_t b = extendValue(getReg(cpu, rm, 0), (int)bits(insn, 15, 13), (int)bits(insn, 12, 10));
        uint64_t a = getReg(cpu, rn, 1);
        uint64_t r = sub ? addWithFlags(cpu, a, ~b, 1, sf, setFlags) : addWithFlags(cpu, a, b, 0, sf, setFlags);
        setReg(cpu, rd, r, !setFlags, sf);
        NEXT();
    }
    g30: {   // adc, adcs, sbc, sbcs
        int sub = (int)bits(insn, 30, 30), setFlags = (int)bits(insn, 29, 29);
        uint64_t b = getReg(cpu, rm, 0);
        uint64_t r = addWithFlags(cpu, getReg(cpu, rn, 0), sub ? ~b : b, cpu->c, sf, setFlags);
        setReg(cpu, rd, r, 0, sf);
        NEXT();
    }
    g31: {   // csel, csinc, csinv, csneg (cset, cinc, cneg)
        uint64_t r;
        if (conditionHolds(cpu, (int)bits(insn, 15, 12))) {
            r = getReg(cpu, rn, 0);
        } else {
            r = getReg(cpu, rm, 0);
            int inv = (int)bits(insn, 30, 30), inc = (int)bits(insn, 10, 10);
            if (inv) r = ~r;
            if (inc) r += 1;
        }
        setReg(cpu, rd, r, 0, sf);
        NEXT();
    }
    g32: {   // ccmn, ccmp (register or immediate)
        if (conditionHolds(cpu, (int)bits(insn, 15, 12))) {
            uint64_t b = bits(insn, 11, 11) ? bits(insn, 20, 16) : getReg(cpu, rm, 0);
            uint64_t a = getReg(cpu, rn, 0);
            if (bits(insn, 30, 30)) addWithFlags(cpu, a, ~b, 1, sf, 1);
            else addWithFlags(cpu, a, b, 0, sf, 1);
        } else {
            int nzcv = (int)bits(insn, 3, 0);
            cpu->n = (nzcv >> 3) & 1; cpu->z = (nzcv >> 2) & 1; cpu->c = (nzcv >> 1) & 1; cpu->v = nzcv & 1;
        }
        NEXT();
    }
    g33: {   // udiv, sdiv, lslv, lsrv, asrv, rorv
        uint64_t a = getReg(cpu, rn, 0), b = getReg(cpu, rm, 0), r;
        int width = sf ? 64 : 32;
        if (!sf) { a = (uint32_t)a; b = (uint32_t)b; }
        switch (bits(insn, 15, 10)) {
        case 2: r = b ? a / b : 0; break;  // dividing by zero gives 0 on ARM64, no crash
        case 3:
            if (b == 0) r = 0;
            else if (sf) r = ((int64_t)a == INT64_MIN && (int64_t)b == -1) ? a : (uint64_t)((int64_t)a / (int64_t)b);
            else r = ((int32_t)a == INT32_MIN && (int32_t)b == -1) ? a : (uint32_t)((int32_t)a / (int32_t)b);
            break;
        case 8: r = shiftValue(a, 0, (int)(b % (uint64_t)width), sf); break;
        case 9: r = shiftValue(a, 1, (int)(b % (uint64_t)width), sf); break;
        case 10: r = shiftValue(a, 2, (int)(b % (uint64_t)width), sf); break;
        case 11: r = shiftValue(a, 3, (int)(b % (uint64_t)width), sf); break;
        default: fail(cpu, "unknown 2-source instruction", insn); DONE();
        }
        setReg(cpu, rd, r, 0, sf);
        NEXT();
    }
    g34: {   // rbit, rev16, rev32, rev, clz, cls
        uint64_t a = getReg(cpu, rn, 0), r = 0;
        int width = sf ? 64 : 32;
        if (!sf) a = (uint32_t)a;
        switch (bits(insn, 15, 10)) {
        case 0: for (int i = 0; i < width; i++) if (a & (1ull << i)) r |= 1ull << (width - 1 - i); break;
        case 1: for (int i = 0; i < width; i += 16) r |= (uint64_t)__builtin_bswap16((uint16_t)(a >> i)) << i; break;
        case 2:
            if (sf) r = ((uint64_t)__builtin_bswap32((uint32_t)a)) | ((uint64_t)__builtin_bswap32((uint32_t)(a >> 32)) << 32);
            else r = __builtin_bswap32((uint32_t)a);
            break;
        case 3: r = __builtin_bswap64(a); break;
        case 4: r = a == 0 ? (uint64_t)width : (uint64_t)(sf ? __builtin_clzll(a) : __builtin_clz((uint32_t)a)); break;
        case 5: {
            uint64_t s = sf ? (uint64_t)((int64_t)a >> 63) : (uint64_t)((int32_t)a >> 31);
            uint64_t t = (a ^ s) & (sf ? ~0ull : 0xffffffffull);
            r = t == 0 ? (uint64_t)(width - 1) : (uint64_t)((sf ? __builtin_clzll(t) : __builtin_clz((uint32_t)t)) - 1);
            break;
        }
        default: fail(cpu, "unknown 1-source instruction", insn); DONE();
        }
        setReg(cpu, rd, r, 0, sf);
        NEXT();
    }
    g35: {   // madd, msub, smaddl, umaddl, smulh, umulh (mul, mneg)
        int op31 = (int)bits(insn, 23, 21), o0 = (int)bits(insn, 15, 15), ra = (int)bits(insn, 14, 10);
        uint64_t a = getReg(cpu, rn, 0), b = getReg(cpu, rm, 0), acc = getReg(cpu, ra, 0), r;
        switch (op31) {
        case 0: r = o0 ? acc - a * b : acc + a * b; break;
        case 1: { int64_t p = (int64_t)(int32_t)a * (int32_t)b; r = o0 ? acc - (uint64_t)p : acc + (uint64_t)p; break; }
        case 5: { uint64_t p = (uint64_t)(uint32_t)a * (uint32_t)b; r = o0 ? acc - p : acc + p; break; }
        case 2: r = (uint64_t)(((__int128)(int64_t)a * (int64_t)b) >> 64); break;
        case 6: r = (uint64_t)(((unsigned __int128)a * b) >> 64); break;
        default: fail(cpu, "unknown multiply", insn); DONE();
        }
        setReg(cpu, rd, r, 0, sf);


        NEXT();
    }
    // ---------------- atomic instructions (executeAtomic)
    g36: { executeExclusive(cpu, insn); NEXT(); }
    g37: { executeLse(cpu, insn); NEXT(); }
    // ---------------- loads and stores
    g38: {   // ldr/str with an unsigned offset
        if (insn & 0x04000000) { if (!executeFpSimd(cpu, insn)) fail(cpu, "unknown SIMD load/store", insn); cpu->pc = next; DONE(); }
        int size = (int)bits(insn, 31, 30);
        uint64_t addr = getReg(cpu, rn, 1) + ((uint64_t)bits(insn, 21, 10) << size);
        loadStore(cpu, size, (int)bits(insn, 23, 22), rd, addr);
        NEXT();
    }
    g39: {   // ldur/stur, and pre- and post-indexed ldr/str
        if (insn & 0x04000000) { if (!executeFpSimd(cpu, insn)) fail(cpu, "unknown SIMD load/store", insn); cpu->pc = next; DONE(); }
        int size = (int)bits(insn, 31, 30), mode = (int)bits(insn, 11, 10);
        int64_t offset = signExtend(bits(insn, 20, 12), 9);
        uint64_t base = getReg(cpu, rn, 1);
        uint64_t addr = mode == 1 ? base : base + (uint64_t)offset;   // post-index uses the old address
        loadStore(cpu, size, (int)bits(insn, 23, 22), rd, addr);
        if (mode == 1 || mode == 3) setReg(cpu, rn, base + (uint64_t)offset, 1, 1);  // write the new base back
        NEXT();
    }
    g40: {   // ldr/str with a register offset
        if (insn & 0x04000000) { if (!executeFpSimd(cpu, insn)) fail(cpu, "unknown SIMD load/store", insn); cpu->pc = next; DONE(); }
        int size = (int)bits(insn, 31, 30);
        uint64_t offset = extendValue(getReg(cpu, rm, 0), (int)bits(insn, 15, 13), bits(insn, 12, 12) ? size : 0);
        loadStore(cpu, size, (int)bits(insn, 23, 22), rd, getReg(cpu, rn, 1) + offset);
        NEXT();
    }
    g41: {   // ldr from a literal (pc-relative)
        if (insn & 0x04000000) { if (!executeFpSimd(cpu, insn)) fail(cpu, "unknown SIMD load/store", insn); cpu->pc = next; DONE(); }
        uint64_t addr = cpu->pc + (uint64_t)(signExtend(bits(insn, 23, 5), 19) << 2);
        int opc = (int)bits(insn, 31, 30);
        if (opc == 0) loadStore(cpu, 2, 1, rd, addr);
        else if (opc == 1) loadStore(cpu, 3, 1, rd, addr);
        else if (opc == 2) loadStore(cpu, 2, 2, rd, addr);
        NEXT();
    }
    g42: {   // ldp/stp: two registers at once
        if (insn & 0x04000000) { if (!executeFpSimd(cpu, insn)) fail(cpu, "unknown SIMD load/store", insn); cpu->pc = next; DONE(); }
        int opc = (int)bits(insn, 31, 30), mode = (int)bits(insn, 24, 23), isLoad = (int)bits(insn, 22, 22);
        int rt2 = (int)bits(insn, 14, 10);
        int size = opc == 2 ? 3 : 2;
        int64_t offset = signExtend(bits(insn, 21, 15), 7) << size;
        uint64_t base = getReg(cpu, rn, 1);
        uint64_t addr = mode == 1 ? base : base + (uint64_t)offset;
        int loadKind = opc == 1 ? 2 : 1;   // ldpsw sign-extends
        if (isLoad) {
            uint64_t a = load(addr, 1 << size), b = load(addr + (1u << size), 1 << size);
            if (loadKind == 2) { a = (uint64_t)signExtend(a, 32); b = (uint64_t)signExtend(b, 32); }
            setReg(cpu, rd, a, 0, 1);
            setReg(cpu, rt2, b, 0, 1);
        } else {
            store(addr, getReg(cpu, rd, 0), 1 << size);
            store(addr + (1u << size), getReg(cpu, rt2, 0), 1 << size);
        }
        if (mode == 1 || mode == 3) setReg(cpu, rn, base + (uint64_t)offset, 1, 1);
        NEXT();
    }
    gFpSimd:   // floating point and SIMD (fpsimd.c)
        if (executeFpSimd(cpu, insn)) NEXT();
        fail(cpu, "unknown instruction", insn);

finished:
    pthread_setspecific(runningKey, before);
    __atomic_fetch_add(&totalInstructions, sinceTurn, __ATOMIC_RELAXED);
    __atomic_fetch_add(&jitInstructions, translated, __ATOMIC_RELAXED);
    return;
#undef DISPATCH
#undef DONE
#undef NEXT
}

// Runs from pc until "svc #0xffff" (tests/jittest.c); returns where it stopped
uint64_t runAt(Cpu* cpu, uint64_t pc)
{
    cpu->pc = pc;
    cpu->returned = 0;
    run(cpu);
    cpu->returned = 0;
    return cpu->pc;
}

// Goes on from where the registers are, until a function returns or a signal
// handler waits (threads.c)
void resumeGuest(Cpu* cpu)
{
    cpu->returned = 0;
    run(cpu);
    cpu->returned = 0;
}

uint64_t callGuest(Cpu* cpu, uint64_t fn, const uint64_t* args, int nargs)
{
    int wasOutside = cpu->outside;    // called from a host function, or by the embedding program
    if (wasOutside) goInside(cpu);
    // Keep what the ARM64 code that called us (through a host function) still needs
    uint64_t savedPc = cpu->pc, savedLr = cpu->x[30];
    for (int i = 0; i < nargs && i < 8; i++) cpu->x[i] = args[i];
    cpu->x[30] = guestReturnAddress;  // "ret" from fn lands on the svc #0xffff stub
    cpu->pc = fn;
    cpu->returned = 0;
    run(cpu);
    cpu->returned = 0;
    uint64_t result = cpu->x[0];
    cpu->pc = savedPc;
    cpu->x[30] = savedLr;
    if (wasOutside) goOutside(cpu);
    return result;
}

#ifndef ARM64EMU_LIBRARY   // the command-line program; the library (api.c) has no main
static void libraryMode(Cpu* cpu, int argc, char** argv)
{
    // arm64emu --lib libfoo.so [--call name [numbers...]]
    if (argc < 3) { fprintf(stderr, "usage: arm64emu --lib <library.so> [--call <function> [numbers...]]\n"); exit(2); }
    cpu->sp = setupStack(0, argv);
    loadLibrary(cpu, argv[2]);
    if (argc >= 5 && strcmp(argv[3], "--call") == 0) {
        uint64_t fn = findSymbol(argv[4]);
        if (!fn) { fprintf(stderr, "arm64emu: no function called %s\n", argv[4]); exit(1); }
        uint64_t args[8];
        int n = 0;
        for (int i = 5; i < argc && n < 8; i++) args[n++] = (uint64_t)strtoll(argv[i], NULL, 0);
        uint64_t r = callGuest(cpu, fn, args, n);
        fflush(stdout);
        printf("%s returned %ld\n", argv[4], (long)r);
    }
    fflush(stdout);
    if (getenv("ARM64EMU_STATS")) {
        fprintf(stderr, "arm64emu: %lu instructions executed\n", (unsigned long)cpu->executed);
        fprintf(stderr, "arm64emu: %lu of them as JIT-translated code\n", (unsigned long)jitInstructions);
    }
    exit(0);
}

int main(int argc, char** argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <arm64-program> [arguments...]\n"
                        "       %s --lib <library.so> [--call <function> [numbers...]]\n", argv[0], argv[0]);
        return 2;
    }
    trace = getenv("ARM64EMU_TRACE") != NULL;
    if (trace) jitEnabled = 0;                       // a trace shows every instruction: interpret them all

    Cpu* cpuPtr = threadsMainCpu();   // the main thread's registers (threads.c)
    #define cpu (*cpuPtr)
    catchCrashes(&cpu);
    if (strcmp(argv[1], "--lib") == 0) libraryMode(&cpu, argc, argv);
    cpu.pc = loadProgram(argv[1]);
    cpu.sp = setupStack(argc - 1, argv + 1);
    run(&cpu);   // a whole program never "returns": it ends with the exit system call
    #undef cpu
    return 0;
}
#endif
