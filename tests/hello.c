// Test program for the emulator. It is compiled for ARM64 (aarch64), so a PC
// cannot run it directly: only through the emulator.
//
// No C library: it talks to the "operating system" with the svc instruction,
// exactly how Linux programs on ARM64 do it. x8 holds the system call number,
// x0..x5 the arguments, and the result comes back in x0.

static long syscall3(long number, long a, long b, long c)
{
    register long x8 __asm__("x8") = number;
    register long x0 __asm__("x0") = a;
    register long x1 __asm__("x1") = b;
    register long x2 __asm__("x2") = c;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2) : "memory");
    return x0;
}

#define SYS_WRITE 64
#define SYS_EXIT 93

static unsigned long length(const char* s)
{
    unsigned long n = 0;
    while (s[n]) n++;
    return n;
}

static void print(const char* s) { syscall3(SYS_WRITE, 1, (long)s, (long)length(s)); }

// Writes a number in decimal: uses division and remainder (udiv, msub)
static void printNumber(unsigned long n)
{
    char buf[24];
    int i = 23;
    buf[i] = 0;
    do {
        buf[--i] = (char)('0' + n % 10);
        n /= 10;
    } while (n);
    print(&buf[i]);
}

// Recursion: tests function calls, the stack, and returning (bl, ret, stp, ldp)
static unsigned long fib(unsigned long n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }

// An array in memory: tests loads and stores
static void sort(long* a, int n)
{
    for (int i = 1; i < n; i++) {
        long v = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > v) {
            a[j + 1] = a[j];
            j--;
        }
        a[j + 1] = v;
    }
}

void _start(void)
{
    print("Hello from ARM64!\n");

    unsigned long sum = 0;
    for (unsigned long i = 1; i <= 100; i++) sum += i;
    print("1 + 2 + ... + 100 = ");
    printNumber(sum);
    print("\n");

    print("fib(20) = ");
    printNumber(fib(20));
    print("\n");

    long numbers[8] = {42, -7, 19, 0, 1000, 3, -250, 8};
    sort(numbers, 8);
    print("sorted:");
    for (int i = 0; i < 8; i++) {
        print(" ");
        if (numbers[i] < 0) {
            print("-");
            printNumber((unsigned long)-numbers[i]);
        } else {
            printNumber((unsigned long)numbers[i]);
        }
    }
    print("\n");

    syscall3(SYS_EXIT, 0, 0, 0);
    for (;;) {}
}
