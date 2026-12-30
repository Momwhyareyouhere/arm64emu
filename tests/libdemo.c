// Test library for the ARM64 loader. Built for ARM64 (run in arm64emu) and
// for the PC (run with the real dynamic loader); both must print the same.
// No headers: the C library functions are declared here by hand.
typedef __WCHAR_TYPE__ wchar_t;
int printf(const char* fmt, ...);
int snprintf(char* buf, unsigned long size, const char* fmt, ...);
int puts(const char* s);
unsigned long strlen(const char* s);
char* strcpy(char* d, const char* s);
int strcmp(const char* a, const char* b);
static int strstr_(const char* s, const char* w)
{
    for (; *s; s++) {
        int i = 0;
        while (w[i] && s[i] == w[i]) i++;
        if (!w[i]) return 1;
    }
    return 0;
}
void* malloc(unsigned long n);
void free(void* p);
void qsort(void* base, unsigned long n, unsigned long size, int (*cmp)(const void*, const void*));
double sqrt(double x);
double sin(double x);
double pow(double x, double y);
float cosf(float x);

// From libhelper.so
extern int helper_counter;
extern const char* helper_name;
int helper_add(int a, int b);

// Data that needs relocations: pointers stored in the library's own memory
static const char* greeting = "Hello from an ARM64 shared library!";
static int square(int x) { return x * x; }
static int twice(int x) { return 2 * x; }
static int (*operations[])(int) = {square, twice};       // own functions (RELATIVE)
static const char* names[] = {"square", "twice"};
static int (*say)(const char*) = puts;                  // an imported function's address (ABS64)
static int started;

__attribute__((constructor)) static void demo_start(void)
{
    started = 1;
    printf("[libdemo] constructor ran, helper says %s\n", helper_name);
}

static int compareInts(const void* a, const void* b)    // called by qsort, from the C library
{
    int x = *(const int*)a, y = *(const int*)b;
    return (x > y) - (x < y);
}

// The dynamic linker, as ARM64 code sees it (in the emulator) and as native
// code sees it (glibc on the PC): the same questions must get the same answers.
typedef struct { const char* fname; void* fbase; const char* sname; void* saddr; } DlInfo;
struct PhdrInfo { unsigned long addr; const char* name; const void* phdr; unsigned short phnum; };
int dladdr(const void* addr, DlInfo* info);
int dl_iterate_phdr(int (*cb)(struct PhdrInfo*, unsigned long, void*), void* data);
void* dlopen(const char* name, int flags);
void* dlsym(void* handle, const char* name);

static int findDemo(struct PhdrInfo* info, unsigned long size, void* data)
{
    (void)size;
    // Does this library's PT_LOAD segment hold demo_main? (Elf64_Phdr: type at 0, vaddr at 16, memsz at 40)
    const unsigned char* ph = info->phdr;
    for (int i = 0; i < info->phnum; i++, ph += 56) {
        unsigned type = *(const unsigned*)ph;
        unsigned long vaddr = *(const unsigned long*)(ph + 16), memsz = *(const unsigned long*)(ph + 40);
        unsigned long target = (unsigned long)data;
        if (type == 1 && target >= info->addr + vaddr && target < info->addr + vaddr + memsz) return 7;
    }
    return 0;
}

long demo_main(long n);

static void dlTests(void)
{
    DlInfo info;
    int ok = dladdr((void*)demo_main, &info);
    printf("dladdr: %d, symbol %s, exact %d, file has libdemo %d\n", ok, info.sname ? info.sname : "-",
           info.saddr == (void*)demo_main, info.fname && strstr_(info.fname, "libdemo.so"));
    printf("dl_iterate_phdr found demo_main: %d\n", dl_iterate_phdr(findDemo, (void*)demo_main));
    void* h = dlopen("libhelper.so", 2);
    int (*add)(int, int) = (int (*)(int, int))dlsym(h, "helper_add");
    printf("dlopen/dlsym helper_add: %d, result %d\n", h != 0 && add != 0, add ? add(40, 2) - 5 : -1);
    printf("dlsym of a missing name: %d\n", dlsym(h, "no_such_function_here") == 0);
}

// setjmp/longjmp: a jump out of nested calls back to setjmp, which then
// returns the value given (1 for 0), with the callee-saved registers restored
typedef long JmpBuf[32];
int setjmp(JmpBuf b);
void longjmp(JmpBuf b, int v) __attribute__((noreturn));
long double strtold(const char* s, char** end);
int swprintf(wchar_t* out, unsigned long size, const wchar_t* fmt, ...);
unsigned long strlcpy(char* dst, const char* src, unsigned long size);
static JmpBuf jumpBack;
static __attribute__((noinline)) void jumpFrom(int depth, int v)
{
    if (depth == 0) longjmp(jumpBack, v);
    jumpFrom(depth - 1, v);
    printf("not reached\n");
}
static __attribute__((noinline)) void jumpTests(long n)
{
    volatile int rounds = 0;
    long kept = n * 3;                 // lives in a callee-saved register
    double keptD = (double)n / 4;      // and in d8-d15
    int r = setjmp(jumpBack);
    rounds++;
    if (r == 0) jumpFrom(5, 7);
    else if (r == 7) jumpFrom(2, 0);
    printf("setjmp: last value %d after %d rounds, kept %ld %.2f\n", r, rounds, kept, keptD);
    char small[6];
    unsigned long need = strlcpy(small, "truncated text", sizeof small);
    printf("strlcpy: \"%s\" needs %lu\n", small, need);
    char* rest;
    // 128 bits on ARM64, 80 on the PC: the sign and exponent are the top 16 of both
    union { long double value; unsigned short part[8]; } half = {strtold("-0.5 more", &rest)};
    printf("strtold: %x, then \"%s\"\n", half.part[sizeof(void*) == 8 && __LDBL_MANT_DIG__ == 113 ? 7 : 4], rest);
    wchar_t wide[24];
    int written = swprintf(wide, 24, L"%d \u00e4\u20ac %s %.2f", -7, "text", 2.5);
    printf("swprintf: %d:", written);
    for (int i = 0; i < written; i++) printf(" %x", (unsigned)wide[i]);
    printf(", too long: %d\n", swprintf(wide, 4, L"%d", 123456));
}

long demo_main(long n)
{
    printf("%s (started = %d)\n", greeting, started);
    say("puts through a function pointer");

    // printf with more than 8 arguments: the last ones go on the stack
    printf("ten numbers: %d %d %d %d %d %d %d %d %d %d\n", 1, 2, 3, 4, 5, 6, 7, 8, 9, 10);
    printf("formats: [%5d] [%-5d] [%05x] [%lu] [%c] [%s] [%%]\n", 42, 42, 255, 123456789012ul, 'A', "text");
    printf("doubles: %.3f %g %e %.2f\n", 3.14159, 0.0001, 12345.678, (double)n / 3.0);
    printf("mixed: %d %.1f %s %.1f %d\n", 1, 2.5, "three", 4.5, 5);

    char buf[64];
    int len = snprintf(buf, sizeof buf, "n = %ld, n*n = %ld", n, n * n);
    printf("snprintf gave \"%s\" (%d characters)\n", buf, len);

    char* copy = malloc(strlen(greeting) + 1);
    strcpy(copy, greeting);
    printf("malloc+strcpy: %s, same = %d\n", copy, strcmp(copy, greeting) == 0);
    free(copy);

    int numbers[] = {42, -7, 19, 0, 1000, 3, -250, 8};
    qsort(numbers, 8, sizeof(int), compareInts);
    printf("qsort:");
    for (int i = 0; i < 8; i++) printf(" %d", numbers[i]);
    printf("\n");

    for (int i = 0; i < 2; i++) printf("%s(%ld) = %d\n", names[i], n, operations[i]((int)n));

    printf("helper_add(%ld, 5) = %d, counter now %d\n", n, helper_add((int)n, 5), helper_counter);
    printf("maths: sqrt(2) = %.10f, sin(1) = %.10f, pow(2, 0.5) = %.10f, cosf(1) = %.6f\n",
           sqrt(2.0), sin(1.0), pow(2.0, 0.5), (double)cosf(1.0f));

    dlTests();
    jumpTests(n);
    return n * 1000 + helper_counter;
}
