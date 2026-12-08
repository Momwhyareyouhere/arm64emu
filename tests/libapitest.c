// ARM64 side of the library interface test: everything it imports is
// provided by tests/apitest.c, the way rbxrt provides it.
long native_mix(long a, double b, int c, float d, long e, long f, long g, long h);
double native_half(double x);
long cb_add(long a, long b);
double cb_scale(long n, double x);
long cb_reenter(long x);
unsigned long strlen(const char* s);
int printf(const char* fmt, ...);
extern int data_value;

long square(long x) { return x * x; }

long call_ptr(long (*fn)(long, long), long x) { return fn(x, 1000); }   // like a JNI function table entry

long api_main(void)
{
    printf("native_mix = %ld\n", native_mix(1, 2.5, 3, 4.25f, 5, 6, 7, 8));
    printf("native_half(9) = %.2f\n", native_half(9.0));
    printf("cb_add(40, 2) = %ld\n", cb_add(40, 2));
    printf("cb_scale(3, 1.5) = %.2f\n", cb_scale(3, 1.5));
    printf("cb_reenter(12) = %ld\n", cb_reenter(12));
    printf("strlen(\"emulator\") = %lu\n", strlen("emulator"));
    printf("data_value = %d\n", data_value);
    return 77;
}

// Ten integers and ten doubles: x0..x7 and v0..v7 run out, the rest go on the stack
double many_args(long a0, double d0, long a1, double d1, long a2, double d2, long a3, double d3, long a4, double d4,
                 long a5, double d5, long a6, double d6, long a7, double d7, long a8, double d8, long a9, double d9)
{
    long ints = a0 + 2 * a1 + 3 * a2 + 4 * a3 + 5 * a4 + 6 * a5 + 7 * a6 + 8 * a7 + 9 * a8 + 10 * a9;
    double fps = d0 + 2 * d1 + 3 * d2 + 4 * d3 + 5 * d4 + 6 * d5 + 7 * d6 + 8 * d7 + 9 * d8 + 10 * d9;
    return ints * 1000.0 + fps;
}
float half_float(float f) { return f / 2; }
