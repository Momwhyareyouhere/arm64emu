// Test for floating point, SIMD and atomic instructions.
//
// The same source is built twice: natively for the PC (x86-64) and for ARM64.
// The native run prints the correct answers; the ARM64 build run through the
// emulator must print exactly the same. Floats are printed as their raw bits,
// so even the last bit has to match.
//
// Only operations whose result is fixed by the IEEE 754 standard are used
// (no fused multiply-add on one side only, no out-of-range conversions), so
// both processors must agree.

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

// The compiler may turn loops into calls to these, and there is no C library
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

static unsigned long length(const char* s)
{
    unsigned long n = 0;
    while (s[n]) n++;
    return n;
}
static void print(const char* s) { syscall3(SYS_WRITE, 1, (long)s, (long)length(s)); }
static void printU(u64 n)
{
    char buf[24];
    int i = 23;
    buf[i] = 0;
    do { buf[--i] = (char)('0' + n % 10); n /= 10; } while (n);
    print(&buf[i]);
}
static void printI(long n)
{
    if (n < 0) { print("-"); printU((u64)-n); }
    else printU((u64)n);
}
static void printHex(u64 n, int digits)
{
    char buf[17];
    for (int i = digits - 1; i >= 0; i--) { buf[i] = "0123456789abcdef"[n & 15]; n >>= 4; }
    buf[digits] = 0;
    print(buf);
}
static u64 dbits(double d) { u64 u; __builtin_memcpy(&u, &d, 8); return u; }
static u32 fbits(float f) { u32 u; __builtin_memcpy(&u, &f, 4); return u; }
static void line(const char* name, u64 value, int digits)
{
    print(name);
    print(" = ");
    printHex(value, digits);
    print("\n");
}

// "volatile" keeps the compiler from working the answers out in advance:
// the processor (or the emulator) has to do the maths at run time.
static volatile double vd[8] = {1.5, -2.25, 3.0, 1e10, 0.1, -0.0, 7.0, 2.0};
static volatile float vf[8] = {1.5f, -2.25f, 3.0f, 1e10f, 0.1f, -0.0f, 7.0f, 2.0f};
static volatile long vi[4] = {-7, 123456789, 42, -1};

#define N 64
static float fa[N], fb[N], fc[N];
static int ia[N], ib[N], ic[N];
static unsigned char bytes[N];

static long counter;

#if defined(__x86_64__)
__attribute__((force_align_arg_pointer))
#endif
void _start(void)
{
    print("-- double\n");
    double a = vd[0], b = vd[1], c = vd[2], big = vd[3], tenth = vd[4];
    line("a+b", dbits(a + b), 16);
    line("a-b", dbits(a - b), 16);
    line("a*b", dbits(a * b), 16);
    line("a/c", dbits(a / c), 16);
    line("tenth*3", dbits(tenth * 3.0), 16);
    line("sqrt(c)", dbits(__builtin_sqrt(c)), 16);
    line("sqrt(big)", dbits(__builtin_sqrt(big)), 16);
    line("-b", dbits(-b), 16);
    line("fabs(b)", dbits(__builtin_fabs(b)), 16);
    line("floor(b)", dbits(__builtin_floor(b)), 16);
    line("ceil(b)", dbits(__builtin_ceil(b)), 16);
    line("trunc(b)", dbits(__builtin_trunc(b)), 16);
    line("max", dbits(a > c ? a : c), 16);
    line("minus zero", dbits(vd[5]), 16);

    print("-- float\n");
    float fx = vf[0], fy = vf[1], fz = vf[2], ft = vf[4];
    line("x+y", fbits(fx + fy), 8);
    line("x*y", fbits(fx * fy), 8);
    line("x/z", fbits(fx / fz), 8);
    line("t*3", fbits(ft * 3.0f), 8);
    line("sqrtf(z)", fbits(__builtin_sqrtf(fz)), 8);
    line("floorf(y)", fbits(__builtin_floorf(fy)), 8);

    print("-- conversions\n");
    line("double(float t)", dbits((double)ft), 16);
    line("float(double tenth)", fbits((float)tenth), 8);
    print("int(b) = "); printI((long)b); print("\n");
    print("int(big) = "); printI((long)big); print("\n");
    print("unsigned(c) = "); printU((u64)c); print("\n");
    line("double(-7)", dbits((double)vi[0]), 16);
    line("double(123456789)", dbits((double)vi[1]), 16);
    line("float(123456789)", fbits((float)vi[1]), 8);
    print("int(float 1e10/7) = "); printI((long)(vf[3] / vf[6])); print("\n");

    print("-- compare\n");
    print(a < b ? "a<b\n" : "a>=b\n");
    print(b < c ? "b<c\n" : "b>=c\n");
    print(vd[5] == 0.0 ? "-0 == 0\n" : "-0 != 0\n");
    double nan = vd[5] / vd[5];
    print(nan == nan ? "nan == nan\n" : "nan != nan\n");
    print(nan < 1.0 ? "nan < 1\n" : "not nan < 1\n");

    print("-- loops the compiler turns into SIMD\n");
    for (int i = 0; i < N; i++) {
        fa[i] = (float)i * 0.5f;
        fb[i] = (float)(N - i) - 0.25f;
        ia[i] = i * i - 100;
        ib[i] = (i * 7919) % 101;
        bytes[i] = (unsigned char)(i * 37 + 11);
    }
    for (int i = 0; i < N; i++) fc[i] = fa[i] * fb[i] + 1.0f;
    for (int i = 0; i < N; i++) ic[i] = ia[i] > ib[i] ? ia[i] - ib[i] : ib[i] * 3;
    u64 fsum = 0;
    for (int i = 0; i < N; i++) fsum = fsum * 31 + fbits(fc[i]);
    line("float array hash", fsum, 16);
    long isum = 0;
    for (int i = 0; i < N; i++) isum += ic[i];
    print("int array sum = "); printI(isum); print("\n");
    int imax = ia[0];
    for (int i = 1; i < N; i++) imax = ia[i] > imax ? ia[i] : imax;
    print("int array max = "); printI(imax); print("\n");
    u32 bsum = 0;
    for (int i = 0; i < N; i++) bsum += bytes[i];
    print("byte sum = "); printU(bsum); print("\n");
    u64 pop = 0;
    for (int i = 0; i < N; i++) pop += (u64)__builtin_popcountll((u64)ic[i] * 0x9e3779b97f4a7c15ull);
    print("bit count = "); printU(pop); print("\n");
    unsigned char rev[N];
    for (int i = 0; i < N; i++) rev[i] = bytes[N - 1 - i];
    u64 rh = 0;
    for (int i = 0; i < N; i++) rh = rh * 131 + rev[i];
    line("reversed bytes hash", rh, 16);
    double dsum = 0;
    for (int i = 0; i < N; i++) dsum += (double)ia[i] / 8.0;   // in order: no reassociation without -ffast-math
    line("double sum", dbits(dsum), 16);

    print("-- atomics\n");
    for (int i = 0; i < 1000; i++) __atomic_fetch_add(&counter, 3, __ATOMIC_SEQ_CST);
    print("counter = "); printI(counter); print("\n");
    long expected = 3000;
    int swapped = __atomic_compare_exchange_n(&counter, &expected, 77, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    print("cas(3000 -> 77) = "); printI(swapped); print(", counter = "); printI(counter); print("\n");
    expected = 1;
    swapped = __atomic_compare_exchange_n(&counter, &expected, 5, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    print("cas(1 -> 5) = "); printI(swapped); print(", saw "); printI(expected); print("\n");
    long old = __atomic_exchange_n(&counter, 9, __ATOMIC_SEQ_CST);
    print("exchange: old "); printI(old); print(", now "); printI(counter); print("\n");
    __atomic_fetch_or(&counter, 0x30, __ATOMIC_SEQ_CST);
    __atomic_fetch_and(&counter, ~1L, __ATOMIC_SEQ_CST);
    print("or/and: "); printI(counter); print("\n");

    // Integer vector loops the compiler turns into mla/mls, sabd/uabd/uaba,
    // urhadd/uhadd and sqrdmulh-like patterns
    {
        static int acc[16], ma[16], mb[16];
        static unsigned char p8[32], q8[32], avg[32], avg2[32];
        static short s16a[16], s16b[16], sad[16];
        unsigned sum = 0;
        for (int i = 0; i < 16; i++) { acc[i] = i * 1000 - 7; ma[i] = i * 37 - 200; mb[i] = 91 - i * 13; }
        for (int i = 0; i < 32; i++) { p8[i] = (unsigned char)(i * 29 + 3); q8[i] = (unsigned char)(250 - i * 17); }
        for (int i = 0; i < 16; i++) { s16a[i] = (short)(i * 3001 - 20000); s16b[i] = (short)(15000 - i * 2777); }
        for (int r = 0; r < 3; r++) {
            for (int i = 0; i < 16; i++) acc[i] += ma[i] * mb[i];          // mla
            for (int i = 0; i < 16; i++) acc[i] -= mb[i] * 5 * ma[i];      // mls
        }
        for (int i = 0; i < 32; i++) avg[i] = (unsigned char)((p8[i] + q8[i] + 1) >> 1);   // urhadd
        for (int i = 0; i < 32; i++) avg2[i] = (unsigned char)((p8[i] + q8[i]) >> 1);      // uhadd
        for (int i = 0; i < 16; i++) { int d = s16a[i] - s16b[i]; sad[i] = (short)(d < 0 ? -d : d); }   // sabd
        for (int i = 0; i < 32; i++) { int d = p8[i] - q8[i]; sum += (unsigned)(d < 0 ? -d : d); }       // uabd/uaba
        u64 h = 0;
        for (int i = 0; i < 16; i++) h = h * 131 + (unsigned)acc[i] + (unsigned)(unsigned short)sad[i];
        for (int i = 0; i < 32; i++) h = h * 31 + avg[i] * 7 + avg2[i];
        line("integer vector mla/mls/abd/hadd", h, 16);
        print("sum of |a-b| = "); printU(sum); print("\n");
    }

    // The same instructions written out directly (the compiler above computed
    // much of it at compile time). On the PC the C lines give the right answer.
    {
        static volatile int vin[12] = {7, -3, 100000, -65536, 12, 34, -56, 78, 1000, -1000, 3, 99};
        static volatile short hin[16] = {-32768, -32768, 32767, -20000, 12345, 1, -2, 30000,
                                         -32768, 32767, -16384, 16384, 7, -7, 200, -300};
        int a[4], b[4], d[4];
        short x[8], y[8], o1[8], o2[8];
        unsigned char ua[16], ub[16], u1[16], u2[16];
        for (int i = 0; i < 4; i++) { a[i] = vin[i]; b[i] = vin[i + 4]; d[i] = vin[i + 8]; }
        for (int i = 0; i < 8; i++) { x[i] = hin[i]; y[i] = hin[i + 8]; }
        for (int i = 0; i < 16; i++) { ua[i] = (unsigned char)(vin[i % 12] * 13 + i); ub[i] = (unsigned char)(vin[(i + 5) % 12] * 7 - i); }
        int mla[4], mls[4], sabd[4];
        short qd[8], qrd[8];
        unsigned char uh[16], urh[16];
#if defined(__aarch64__)
        __asm__("ld1 {v0.4s}, [%[a]]\n ld1 {v1.4s}, [%[b]]\n ld1 {v2.4s}, [%[d]]\n"
                "mov v3.16b, v2.16b\n mla v3.4s, v0.4s, v1.4s\n st1 {v3.4s}, [%[mla]]\n"
                "mov v4.16b, v2.16b\n mls v4.4s, v0.4s, v1.4s\n st1 {v4.4s}, [%[mls]]\n"
                "sabd v5.4s, v0.4s, v1.4s\n st1 {v5.4s}, [%[sabd]]\n"
                :: [a] "r"(a), [b] "r"(b), [d] "r"(d), [mla] "r"(mla), [mls] "r"(mls), [sabd] "r"(sabd)
                : "v0", "v1", "v2", "v3", "v4", "v5", "memory");
        __asm__("ld1 {v0.8h}, [%[x]]\n ld1 {v1.8h}, [%[y]]\n"
                "sqdmulh v2.8h, v0.8h, v1.8h\n st1 {v2.8h}, [%[qd]]\n"
                "sqrdmulh v3.8h, v0.8h, v1.8h\n st1 {v3.8h}, [%[qrd]]\n"
                "ld1 {v4.16b}, [%[ua]]\n ld1 {v5.16b}, [%[ub]]\n"
                "uhadd v6.16b, v4.16b, v5.16b\n st1 {v6.16b}, [%[uh]]\n"
                "urhadd v7.16b, v4.16b, v5.16b\n st1 {v7.16b}, [%[urh]]\n"
                :: [x] "r"(x), [y] "r"(y), [qd] "r"(qd), [qrd] "r"(qrd), [ua] "r"(ua), [ub] "r"(ub), [uh] "r"(uh), [urh] "r"(urh)
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "memory");
#else
        for (int i = 0; i < 4; i++) {
            mla[i] = (int)((unsigned)d[i] + (unsigned)a[i] * (unsigned)b[i]);
            mls[i] = (int)((unsigned)d[i] - (unsigned)a[i] * (unsigned)b[i]);
            sabd[i] = a[i] > b[i] ? a[i] - b[i] : b[i] - a[i];
        }
        for (int i = 0; i < 8; i++) {
            long p = 2L * x[i] * y[i];
            long hi = p >> 16, hr = (p + (1L << 15)) >> 16;
            qd[i] = (short)(hi > 32767 ? 32767 : hi);
            qrd[i] = (short)(hr > 32767 ? 32767 : hr);
        }
        for (int i = 0; i < 16; i++) { uh[i] = (unsigned char)((ua[i] + ub[i]) >> 1); urh[i] = (unsigned char)((ua[i] + ub[i] + 1) >> 1); }
#endif
        // 64-bit logic forms (size bits pick the operation): orn, bsl, bit, bif on .8b
        u64 lg[4];
#if defined(__aarch64__)
        __asm__("fmov d0, %[a]\n fmov d1, %[b]\n fmov d2, %[c]\n"
                "orn v3.8b, v0.8b, v1.8b\n fmov %[o0], d3\n"
                "mov v4.8b, v2.8b\n bsl v4.8b, v0.8b, v1.8b\n fmov %[o1], d4\n"
                "mov v5.8b, v2.8b\n bit v5.8b, v0.8b, v1.8b\n fmov %[o2], d5\n"
                "mov v6.8b, v2.8b\n bif v6.8b, v0.8b, v1.8b\n fmov %[o3], d6\n"
                : [o0] "=r"(lg[0]), [o1] "=r"(lg[1]), [o2] "=r"(lg[2]), [o3] "=r"(lg[3])
                : [a] "r"((u64)vin[0] * 0x9e3779b97f4a7c15ull), [b] "r"((u64)vin[1] * 0xc2b2ae3d27d4eb4full), [c] "r"((u64)vin[2] * 0x165667b19e3779f9ull)
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6");
#else
        {
            u64 a = (u64)vin[0] * 0x9e3779b97f4a7c15ull, b = (u64)vin[1] * 0xc2b2ae3d27d4eb4full, c = (u64)vin[2] * 0x165667b19e3779f9ull;
            lg[0] = a | ~b;
            lg[1] = (c & a) | (~c & b);       // bsl: select by the destination
            lg[2] = (c & ~b) | (a & b);       // bit: insert a where b is 1
            lg[3] = (c & b) | (a & ~b);       // bif: insert a where b is 0
        }
#endif
        for (int i = 0; i < 4; i++) line("logic 8b", lg[i], 16);
        for (int i = 0; i < 4; i++) { print("mla/mls/sabd: "); printI(mla[i]); print(" "); printI(mls[i]); print(" "); printI(sabd[i]); print("\n"); }
        for (int i = 0; i < 8; i++) { print("sqdmulh/sqrdmulh: "); printI(qd[i]); print(" "); printI(qrd[i]); print("\n"); }
        u64 h = 0;
        for (int i = 0; i < 16; i++) h = h * 257 + uh[i] * 3 + urh[i];
        line("uhadd/urhadd", h, 16);
    }

    // Saturating narrows: sqxtn (signed -> signed), uqxtn (unsigned -> unsigned),
    // sqxtun (signed -> unsigned); 16 -> 8 bit (plus the "2" upper-half form),
    // 32 -> 16 bit, a scalar form, and the saturation flag FPSR.QC.
    {
        short s16[8] = { -32768, -129, -128, -1, 0, 127, 255, 300 };
        int s32[4] = { -100000, -32769, 40000, 12345 };
        signed char sq[16];
        unsigned char uq[8], su[8];
        short sq32[4];
        unsigned short uq32[4], su32[4];
        u64 scalarIn = 0x1234567890ull, scalarOut, qcSat, qcFit;
#if defined(__aarch64__)
        __asm__("ld1 {v0.8h}, [%[s16]]\n ld1 {v1.4s}, [%[s32]]\n"
                "movi v2.16b, #0x55\n sqxtn v2.8b, v0.8h\n sqxtn2 v2.16b, v0.8h\n st1 {v2.16b}, [%[sq]]\n"
                "uqxtn v3.8b, v0.8h\n st1 {v3.8b}, [%[uq]]\n"
                "sqxtun v4.8b, v0.8h\n st1 {v4.8b}, [%[su]]\n"
                "sqxtn v5.4h, v1.4s\n st1 {v5.4h}, [%[sq32]]\n"
                "uqxtn v6.4h, v1.4s\n st1 {v6.4h}, [%[uq32]]\n"
                "sqxtun v7.4h, v1.4s\n st1 {v7.4h}, [%[su32]]\n"
                :: [s16] "r"(s16), [s32] "r"(s32), [sq] "r"(sq), [uq] "r"(uq), [su] "r"(su),
                   [sq32] "r"(sq32), [uq32] "r"(uq32), [su32] "r"(su32)
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "memory");
        __asm__("fmov d0, %[in]\n uqxtn s1, d0\n fmov %w[out], s1\n"
                : [out] "=r"(scalarOut) : [in] "r"(scalarIn) : "v0", "v1");
        __asm__("msr fpsr, xzr\n ld1 {v0.8h}, [%[s16]]\n uqxtn v1.8b, v0.8h\n mrs %[sat], fpsr\n"
                "msr fpsr, xzr\n movi v0.8h, #200\n uqxtn v1.8b, v0.8h\n mrs %[fit], fpsr\n"
                : [sat] "=r"(qcSat), [fit] "=r"(qcFit) : [s16] "r"(s16) : "v0", "v1", "memory");
        qcSat = (qcSat >> 27) & 1; qcFit = (qcFit >> 27) & 1;
#else
        for (int i = 0; i < 8; i++) {
            int v = s16[i];
            unsigned uv = (unsigned short)s16[i];
            sq[i] = sq[8 + i] = (signed char)(v < -128 ? -128 : v > 127 ? 127 : v);
            uq[i] = (unsigned char)(uv > 255 ? 255 : uv);
            su[i] = (unsigned char)(v < 0 ? 0 : v > 255 ? 255 : v);
        }
        for (int i = 0; i < 4; i++) {
            long v = s32[i];
            unsigned long uv = (unsigned)s32[i];
            sq32[i] = (short)(v < -32768 ? -32768 : v > 32767 ? 32767 : v);
            uq32[i] = (unsigned short)(uv > 65535 ? 65535 : uv);
            su32[i] = (unsigned short)(v < 0 ? 0 : v > 65535 ? 65535 : v);
        }
        scalarOut = scalarIn > 0xffffffffull ? 0xffffffffull : scalarIn;
        qcSat = 1; qcFit = 0;
#endif
        u64 h = 0;
        for (int i = 0; i < 16; i++) h = h * 257 + (unsigned char)sq[i];
        line("sqxtn/sqxtn2", h, 16);
        h = 0;
        for (int i = 0; i < 8; i++) h = h * 257 + uq[i] * 3 + su[i];
        line("uqxtn/sqxtun 8b", h, 16);
        h = 0;
        for (int i = 0; i < 4; i++) h = h * 65537 + (unsigned short)sq32[i] * 5 + uq32[i] * 3 + su32[i];
        line("sq/uq/sqxtun 4h", h, 16);
        line("uqxtn scalar", scalarOut, 16);
        line("qc saturated/fits", qcSat * 16 + qcFit, 16);
    }

    // Rounding shifts (srshr/urshr/srsra/ursra, .8h #3 and 64-bit lanes by 64)
    // and narrowing shifts (rshrn, sq/uq(r)shrn, sq(r)shrun, .8h -> .8b #2)
    {
        short s16[8] = { -32768, -129, -5, -4, 3, 4, 1020, 32767 };
        short acc[8] = { 1, -2, 3, -4, 5, -6, 7, -8 };
        short srs[8], urs[8], srsa[8], ursa[8];
        unsigned char nb[7][16];
        u64 big[2] = { 0xffffffffffffffffull, 0x8000000000000000ull }, r64[4], qc;
#if defined(__aarch64__)
        __asm__("ld1 {v0.8h}, [%[s16]]\n ld1 {v1.8h}, [%[acc]]\n"
                "srshr v2.8h, v0.8h, #3\n st1 {v2.8h}, [%[srs]]\n"
                "urshr v3.8h, v0.8h, #3\n st1 {v3.8h}, [%[urs]]\n"
                "mov v4.16b, v1.16b\n srsra v4.8h, v0.8h, #3\n st1 {v4.8h}, [%[srsa]]\n"
                "mov v5.16b, v1.16b\n ursra v5.8h, v0.8h, #3\n st1 {v5.8h}, [%[ursa]]\n"
                :: [s16] "r"(s16), [acc] "r"(acc), [srs] "r"(srs), [urs] "r"(urs), [srsa] "r"(srsa), [ursa] "r"(ursa)
                : "v0", "v1", "v2", "v3", "v4", "v5", "memory");
        __asm__("ld1 {v0.2d}, [%[big]]\n"
                "srshr v1.2d, v0.2d, #64\n urshr v2.2d, v0.2d, #64\n st1 {v1.2d}, [%[r0]]\n st1 {v2.2d}, [%[r2]]\n"
                :: [big] "r"(big), [r0] "r"(&r64[0]), [r2] "r"(&r64[2]) : "v0", "v1", "v2", "memory");
        __asm__("msr fpsr, xzr\n ld1 {v0.8h}, [%[s16]]\n"
                "movi v1.16b, #0x55\n rshrn v1.8b, v0.8h, #2\n rshrn2 v1.16b, v0.8h, #4\n st1 {v1.16b}, [%[o0]]\n"
                "sqshrn v2.8b, v0.8h, #2\n st1 {v2.8b}, [%[o1]]\n"
                "sqrshrn v3.8b, v0.8h, #2\n st1 {v3.8b}, [%[o2]]\n"
                "uqshrn v4.8b, v0.8h, #2\n st1 {v4.8b}, [%[o3]]\n"
                "uqrshrn v5.8b, v0.8h, #2\n st1 {v5.8b}, [%[o4]]\n"
                "sqshrun v6.8b, v0.8h, #2\n st1 {v6.8b}, [%[o5]]\n"
                "sqrshrun v7.8b, v0.8h, #2\n st1 {v7.8b}, [%[o6]]\n"
                "mrs %[qc], fpsr\n"
                : [qc] "=r"(qc)
                : [s16] "r"(s16), [o0] "r"(nb[0]), [o1] "r"(nb[1]), [o2] "r"(nb[2]), [o3] "r"(nb[3]),
                  [o4] "r"(nb[4]), [o5] "r"(nb[5]), [o6] "r"(nb[6])
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "memory");
        qc = (qc >> 27) & 1;
#else
        for (int i = 0; i < 8; i++) {
            int v = s16[i];
            unsigned uv = (unsigned short)s16[i];
            srs[i] = (short)((v + 4) >> 3);
            urs[i] = (short)((uv + 4) >> 3);
            srsa[i] = (short)(acc[i] + srs[i]);
            ursa[i] = (short)(acc[i] + urs[i]);
            int r2 = (v + 2) >> 2, t2 = v >> 2;
            unsigned ur2 = (uv + 2) >> 2, ut2 = uv >> 2;
            nb[0][i] = (unsigned char)r2;
            nb[0][8 + i] = (unsigned char)((v + 8) >> 4);
            nb[1][i] = (unsigned char)(signed char)(t2 < -128 ? -128 : t2 > 127 ? 127 : t2);
            nb[2][i] = (unsigned char)(signed char)(r2 < -128 ? -128 : r2 > 127 ? 127 : r2);
            nb[3][i] = (unsigned char)(ut2 > 255 ? 255 : ut2);
            nb[4][i] = (unsigned char)(ur2 > 255 ? 255 : ur2);
            nb[5][i] = (unsigned char)(t2 < 0 ? 0 : t2 > 255 ? 255 : t2);
            nb[6][i] = (unsigned char)(r2 < 0 ? 0 : r2 > 255 ? 255 : r2);
        }
        for (int i = 0; i < 2; i++) {
            r64[i] = (u64)(((__int128)(long)big[i] + ((__int128)1 << 63)) >> 64);
            r64[2 + i] = (u64)(((unsigned __int128)big[i] + ((unsigned __int128)1 << 63)) >> 64);
        }
        qc = 1;
#endif
        u64 h = 0;
        for (int i = 0; i < 8; i++) h = h * 65537 + (unsigned short)srs[i] * 7 + (unsigned short)urs[i] * 5 + (unsigned short)srsa[i] * 3 + (unsigned short)ursa[i];
        line("srshr/urshr/srsra/ursra", h, 16);
        for (int i = 0; i < 4; i++) line("rounding shift by 64", r64[i], 16);
        h = 0;
        for (int i = 0; i < 16; i++) h = h * 257 + nb[0][i];
        line("rshrn/rshrn2", h, 16);
        for (int k = 1; k < 7; k++) {
            h = 0;
            for (int i = 0; i < 8; i++) h = h * 257 + nb[k][i];
            line("narrowing shift", h, 16);
        }
        line("narrowing shift qc", qc, 16);
    }

    // Float max/min across lanes (fmaxv/fminv/fmaxnmv/fminnmv .4s): -0 vs +0
    // (min gives -0) and a NaN lane (the NM forms skip it, fmaxv returns NaN)
    {
        union { float f[4]; u32 u[4]; } a = { { 1.5f, -0.0f, 7.25f, 0.0f } }, b;
        b.f[0] = -3.0f; b.u[1] = 0x7fc00000u; b.f[2] = 2.0f; b.f[3] = -8.0f;
        union { float f; u32 u; } maxA, minA, maxnmB, minnmB, maxB;
#if defined(__aarch64__)
        __asm__("ld1 {v0.4s}, [%[a]]\n ld1 {v1.4s}, [%[b]]\n"
                "fmaxv s2, v0.4s\n fmov %w[o0], s2\n"
                "fminv s3, v0.4s\n fmov %w[o1], s3\n"
                "fmaxnmv s4, v1.4s\n fmov %w[o2], s4\n"
                "fminnmv s5, v1.4s\n fmov %w[o3], s5\n"
                "fmaxv s6, v1.4s\n fmov %w[o4], s6\n"
                : [o0] "=r"(maxA.u), [o1] "=r"(minA.u), [o2] "=r"(maxnmB.u), [o3] "=r"(minnmB.u), [o4] "=r"(maxB.u)
                : [a] "r"(a.f), [b] "r"(b.f) : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "memory");
#else
        // The answers by ARM's rules (pairwise tree; see the comments above)
        maxA.f = 7.25f;
        minA.u = 0x80000000u;   // min(min(1.5, -0), min(7.25, +0)) = min(-0, +0) = -0
        maxnmB.f = 2.0f;        // maxnm(maxnm(-3, NaN), maxnm(2, -8)) = maxnm(-3, 2)
        minnmB.f = -8.0f;
        maxB.u = 0x7fc00000u;   // the NaN comes through
#endif
        line("fmaxv/fminv", (u64)maxA.u << 32 | minA.u, 16);
        line("fmaxnmv/fminnmv", (u64)maxnmB.u << 32 | minnmB.u, 16);
        line("fmaxv with NaN", maxB.u, 8);
    }

    // The same for neighbouring pairs (fmaxp, fminp, fmaxnmp, fminnmp)
    {
        static const u32 a[4] = {0x3fc00000, 0x80000000, 0x40e80000, 0};            // 1.5, -0, 7.25, +0
        static const u32 b[4] = {0xc0400000, 0x7fc00000, 0x40000000, 0xc1000000};   // -3, NaN, 2, -8
        u64 r[5][2];
#if defined(__aarch64__)
        __asm__("ld1 {v0.4s}, [%[a]]\n ld1 {v1.4s}, [%[b]]\n"
                "fmaxp v2.4s, v0.4s, v1.4s\n fminp v3.4s, v0.4s, v1.4s\n"
                "fmaxnmp v4.4s, v0.4s, v1.4s\n fminnmp v5.4s, v0.4s, v1.4s\n fminp v6.2s, v0.2s, v1.2s\n"
                "st1 {v2.2d, v3.2d, v4.2d, v5.2d}, [%[r]]\n str q6, [%[r], #64]\n"
                : : [a] "r"(a), [b] "r"(b), [r] "r"(r) : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "memory");
#else
        static const u64 byTheRules[5][2] = {
            {0x40e800003fc00000, 0x400000007fc00000}, {0x0000000080000000, 0xc10000007fc00000},
            {0x40e800003fc00000, 0x40000000c0400000}, {0x0000000080000000, 0xc1000000c0400000},
            {0x7fc0000080000000, 0},
        };
        for (int i = 0; i < 5; i++) for (int k = 0; k < 2; k++) r[i][k] = byTheRules[i][k];
#endif
        for (int i = 0; i < 5; i++) { line("pairwise max/min, low", r[i][0], 16); line("pairwise max/min, high", r[i][1], 16); }
    }

    // casp (LSE compare-and-swap of a register pair): one that matches (memory
    // changes) and one that does not; both return the old values
    {
        u64 mem[2] = { 0x1111222233334444ull, 0x5555666677778888ull };
        u64 old1a, old1b, old2a, old2b;
        unsigned int w[2] = { 0xaaaa0001u, 0xbbbb0002u };
        u64 wold;
#if defined(__aarch64__)
        __asm__(".arch armv8.1-a\n"
                "mov x0, %[e0]\n mov x1, %[e1]\n mov x2, %[n0]\n mov x3, %[n1]\n"
                "caspal x0, x1, x2, x3, [%[m]]\n mov %[o1a], x0\n mov %[o1b], x1\n"
                "mov x0, %[e0]\n mov x1, %[e1]\n"            // expects the old values: no longer there
                "casp x0, x1, x2, x3, [%[m]]\n mov %[o2a], x0\n mov %[o2b], x1\n"
                "mov w4, #0x0001\n movk w4, #0xaaaa, lsl #16\n mov w5, #0x0002\n movk w5, #0xbbbb, lsl #16\n"
                "mov w6, #7\n mov w7, #9\n caspl w4, w5, w6, w7, [%[w]]\n"
                "orr %[wo], x4, x5, lsl #32\n"
                : [o1a] "=&r"(old1a), [o1b] "=&r"(old1b), [o2a] "=&r"(old2a), [o2b] "=&r"(old2b), [wo] "=&r"(wold)
                : [m] "r"(mem), [w] "r"(w), [e0] "r"(0x1111222233334444ull), [e1] "r"(0x5555666677778888ull),
                  [n0] "r"(0x0123456789abcdefull), [n1] "r"(0xfedcba9876543210ull)
                : "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "memory");
#else
        old1a = mem[0]; old1b = mem[1];
        mem[0] = 0x0123456789abcdefull; mem[1] = 0xfedcba9876543210ull;
        old2a = mem[0]; old2b = mem[1];
        wold = (u64)w[1] << 32 | w[0];
        w[0] = 7; w[1] = 9;
#endif
        line("casp old (match)", old1a ^ old1b, 16);
        line("casp old (no match)", old2a ^ (old2b << 1), 16);
        line("casp memory", mem[0] + mem[1] * 3, 16);
        line("casp 32-bit", wold ^ ((u64)w[1] << 32 | w[0]), 16);
    }

    // sqdmulh/sqrdmulh by element: .8h with lane 5, .4s with lane 3, a scalar
    // form, and -32768 * -32768 (the one product that saturates)
    {
        short x[8] = { -32768, 12345, -20000, 7, 32767, -1, 16384, -300 };
        short ev[8] = { 0, 1, 2, 3, 4, -32768, 6, 7 };          // lane 5 = -32768
        int xs[4] = { 2000000000, -123456789, 77, -2147483647 - 1 };
        int es[4] = { 0, 0, 0, 1500000000 };                    // lane 3
        short dq[8], drq[8], sc;
        int ds[4];
#if defined(__aarch64__)
        __asm__("ld1 {v4.8h}, [%[x]]\n ld1 {v5.8h}, [%[ev]]\n ld1 {v6.4s}, [%[xs]]\n ld1 {v7.4s}, [%[es]]\n"
                "sqdmulh v16.8h, v4.8h, v5.h[5]\n st1 {v16.8h}, [%[dq]]\n"
                "sqrdmulh v17.8h, v4.8h, v5.h[5]\n st1 {v17.8h}, [%[drq]]\n"
                "sqrdmulh v18.4s, v6.4s, v7.s[3]\n st1 {v18.4s}, [%[ds]]\n"
                "sqrdmulh h19, h4, v5.h[3]\n umov %w[sc], v19.h[0]\n"
                : [sc] "=r"(sc)
                : [x] "r"(x), [ev] "r"(ev), [xs] "r"(xs), [es] "r"(es), [dq] "r"(dq), [drq] "r"(drq), [ds] "r"(ds)
                : "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "memory");
#else
        for (int i = 0; i < 8; i++) {
            long p = 2L * x[i] * ev[5];
            long h = p >> 16, hr = (p + (1L << 15)) >> 16;
            dq[i] = (short)(h > 32767 ? 32767 : h);
            drq[i] = (short)(hr > 32767 ? 32767 : hr);
        }
        for (int i = 0; i < 4; i++) {
            __int128 p = (__int128)xs[i] * es[3] * 2 + ((__int128)1 << 31);
            long h = (long)(p >> 32);
            ds[i] = (int)(h > 2147483647 ? 2147483647 : h);
        }
        sc = (short)((2L * x[0] * ev[3] + (1L << 15)) >> 16);
#endif
        u64 h = 0;
        for (int i = 0; i < 8; i++) h = h * 65537 + (unsigned short)dq[i] * 3 + (unsigned short)drq[i];
        line("sqdmulh/sqrdmulh by element", h, 16);
        h = 0;
        for (int i = 0; i < 4; i++) h = h * 1000003 + (u32)ds[i];
        line("sqrdmulh .4s by element", h, 16);
        line("sqrdmulh scalar by element", (unsigned short)sc, 4);
    }

    // The four fused multiply-adds: which of the product and the addend is negated
    {
        static volatile double vm[3] = {3, 5, 2};
        static volatile float vs[3] = {3, 5, 2};
        double n = vm[0], m = vm[1], a = vm[2], r[4];
        float sn = vs[0], sm = vs[1], sa = vs[2], s[4];
#if defined(__aarch64__)
        __asm__("fmadd %d0, %d1, %d2, %d3" : "=w"(r[0]) : "w"(n), "w"(m), "w"(a));
        __asm__("fmsub %d0, %d1, %d2, %d3" : "=w"(r[1]) : "w"(n), "w"(m), "w"(a));
        __asm__("fnmadd %d0, %d1, %d2, %d3" : "=w"(r[2]) : "w"(n), "w"(m), "w"(a));
        __asm__("fnmsub %d0, %d1, %d2, %d3" : "=w"(r[3]) : "w"(n), "w"(m), "w"(a));
        __asm__("fmadd %s0, %s1, %s2, %s3" : "=w"(s[0]) : "w"(sn), "w"(sm), "w"(sa));
        __asm__("fmsub %s0, %s1, %s2, %s3" : "=w"(s[1]) : "w"(sn), "w"(sm), "w"(sa));
        __asm__("fnmadd %s0, %s1, %s2, %s3" : "=w"(s[2]) : "w"(sn), "w"(sm), "w"(sa));
        __asm__("fnmsub %s0, %s1, %s2, %s3" : "=w"(s[3]) : "w"(sn), "w"(sm), "w"(sa));
#else
        r[0] = a + n * m; r[1] = a - n * m; r[2] = -a - n * m; r[3] = -a + n * m;       // exact: no rounding
        s[0] = sa + sn * sm; s[1] = sa - sn * sm; s[2] = -sa - sn * sm; s[3] = -sa + sn * sm;
#endif
        static const char* const names[4] = {"fmadd", "fmsub", "fnmadd", "fnmsub"};
        for (int i = 0; i < 4; i++) { line(names[i], dbits(r[i]), 16); line(names[i], fbits(s[i]), 8); }
    }

    print("done\n");
    syscall3(SYS_EXIT, 0, 0, 0);
    for (;;) {}
}
