// Speed benchmark: a mix of what engine code does (loads/stores, branches,
// calls, multiplies, a little floating point). Built for ARM64 and for the PC
// like fptest.c; both print the same checksum, and timing them side by side
// shows how much slower the emulator is than the real processor.
//
//   make bench    (prints both times and the ratio)

#if defined(__aarch64__)
static long syscall3(long n, long a, long b, long c)
{
    register long x8 __asm__("x8") = n;
    register long x0 __asm__("x0") = a;
    register long x1 __asm__("x1") = b;
    register long x2 __asm__("x2") = c;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2) : "memory");
    return x0;
}
#define SYS_WRITE 64
#define SYS_EXIT 93
#else
static long syscall3(long n, long a, long b, long c)
{
    long r;
    __asm__ volatile("syscall" : "=a"(r) : "a"(n), "D"(a), "S"(b), "d"(c) : "rcx", "r11", "memory");
    return r;
}
#define SYS_WRITE 1
#define SYS_EXIT 60
#endif

typedef unsigned long u64;
typedef unsigned int u32;

void* memset(void* d, int c, unsigned long n)
{
    volatile unsigned char* p = d;
    while (n--) *p++ = (unsigned char)c;
    return d;
}
void* memcpy(void* d, const void* s, unsigned long n)
{
    volatile unsigned char* p = d;
    const unsigned char* q = s;
    while (n--) *p++ = *q++;
    return d;
}

static void print(const char* s)
{
    unsigned long n = 0;
    while (s[n]) n++;
    syscall3(SYS_WRITE, 1, (long)s, (long)n);
}
static void printHex(u64 v)
{
    char buf[17];
    for (int i = 15; i >= 0; i--, v >>= 4) buf[i] = "0123456789abcdef"[v & 15];
    buf[16] = 0;
    print(buf);
}

// 1. Sieve of Eratosthenes: byte loads/stores and branches
static unsigned char sieveMem[1 << 20];
static u64 sieve(void)
{
    u64 n = sizeof sieveMem, count = 0;
    memset(sieveMem, 1, n);
    for (u64 i = 2; i < n; i++) {
        if (!sieveMem[i]) continue;
        count += i;
        for (u64 j = i * i; j < n; j += i) sieveMem[j] = 0;
    }
    return count;
}

// 2. Sorting: compares, swaps, recursion (function calls)
static u32 sortMem[200000];
static void quicksort(u32* a, long lo, long hi)
{
    while (lo < hi) {
        u32 p = a[(lo + hi) / 2];
        long i = lo, j = hi;
        while (i <= j) {
            while (a[i] < p) i++;
            while (a[j] > p) j--;
            if (i <= j) { u32 t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
        }
        if (j - lo < hi - i) { quicksort(a, lo, j); lo = i; }
        else { quicksort(a, i, hi); hi = j; }
    }
}
static u64 sorting(void)
{
    u32 x = 12345;
    long n = sizeof sortMem / sizeof sortMem[0];
    for (long i = 0; i < n; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; sortMem[i] = x; }
    quicksort(sortMem, 0, n - 1);
    u64 h = 0;
    for (long i = 0; i < n; i += 97) h = h * 31 + sortMem[i];
    return h;
}

// 3. Hash table: multiplies, shifts, pointer-sized loads
#define SLOTS (1 << 16)
static u64 keys[SLOTS], vals[SLOTS];
static u64 hashing(void)
{
    memset(keys, 0, sizeof keys);
    u64 h = 0;
    for (u64 i = 1; i <= 40000; i++) {
        u64 k = i * 0x9e3779b97f4a7c15ull;
        u64 s = (k >> 48) & (SLOTS - 1);
        while (keys[s] && keys[s] != k) s = (s + 1) & (SLOTS - 1);
        keys[s] = k;
        vals[s] += i;
    }
    for (u64 r = 0; r < 20; r++)
        for (u64 i = 1; i <= 40000; i += 3) {
            u64 k = i * 0x9e3779b97f4a7c15ull;
            u64 s = (k >> 48) & (SLOTS - 1);
            while (keys[s] != k) s = (s + 1) & (SLOTS - 1);
            h += vals[s] ^ r;
        }
    return h;
}

// 4. Floating point: a small particle simulation (like game update code)
typedef struct { float x, y, vx, vy; } Particle;
static Particle parts[4096];
static u64 physics(void)
{
    for (int i = 0; i < 4096; i++) { parts[i].x = (float)i; parts[i].y = (float)(i % 64); parts[i].vx = 1.5f; parts[i].vy = 0; }
    for (int step = 0; step < 200; step++)
        for (int i = 0; i < 4096; i++) {
            Particle* p = &parts[i];
            p->vy -= 0.1f;
            p->x += p->vx * 0.016f;
            p->y += p->vy * 0.016f;
            if (p->y < 0) { p->y = -p->y; p->vy = -p->vy * 0.5f; }
        }
    u64 h = 0;
    for (int i = 0; i < 4096; i += 7) { union { float f; u32 u; } a = { parts[i].x }, b = { parts[i].y }; h = h * 31 + a.u + b.u; }
    return h;
}

void _start(void)
{
    u64 h = 0;
    for (int round = 0; round < 3; round++) h = h * 7 + sieve() + sorting() + hashing() + physics();
    print("checksum ");
    printHex(h);
    print("\n");
    syscall3(SYS_EXIT, 0, 0, 0);
}
