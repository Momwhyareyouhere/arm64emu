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
