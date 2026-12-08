// A small library that libdemo.so depends on: tests loading a second ARM64
// library and finding symbols in it (a function and a variable).
int printf(const char* fmt, ...);

int helper_counter = 100;
const char* helper_name = "libhelper";

int helper_add(int a, int b)
{
    helper_counter++;
    return a + b;
}

__attribute__((constructor)) static void helper_start(void)
{
    printf("[%s] constructor ran, counter = %d\n", helper_name, helper_counter);
}
