// Tests arm64emu as a library: plays the embedding program (like rbxrt) and
// answers the ARM64 library's imports with native functions, callbacks and data.
#include <stdio.h>
#include <string.h>
#include "../arm64emu.h"

static long native_mix(long a, double b, int c, float d, long e, long f, long g, long h)
{
    // weights make every argument matter, so a mix-up shows
    return a + (long)(b * 10) * 10 + c * 1000 + (long)(d * 100) * 10000 + e * 10000000 + f * 100000000 +
           g * 1000000000L + h * 10000000000L;
}
static double native_half(double x) { return x / 2; }
static int data_value = 4242;
static Cpu* mainCpu;

static int resolve(const char* name, uint64_t* value)
{
    if (!strcmp(name, "native_mix")) { *value = (uint64_t)(uintptr_t)native_mix; return A64_NATIVE; }
    if (!strcmp(name, "native_half")) { *value = (uint64_t)(uintptr_t)native_half; return A64_NATIVE; }
    if (!strcmp(name, "strlen")) { *value = (uint64_t)(uintptr_t)strlen; return A64_NATIVE; }
    if (!strcmp(name, "cb_add")) { *value = 7; return A64_CALLBACK; }
    if (!strcmp(name, "cb_scale")) { *value = 8; return A64_CALLBACK; }
    if (!strcmp(name, "cb_reenter")) { *value = 10; return A64_CALLBACK; }
    if (!strcmp(name, "data_value")) { *value = (uint64_t)(uintptr_t)&data_value; return A64_DATA; }
    return A64_NONE;
}

static void callback(Cpu* cpu, int64_t id)
{
    switch (id) {
    case 7: case 9: cpu->x[0] = cpu->x[0] + cpu->x[1]; break;
    case 8: cpu->vr[0].df[0] = (double)cpu->x[0] * cpu->vr[0].df[0]; break;
    case 10: {   // calls back into ARM64 code from inside a callback
        uint64_t arg = cpu->x[0];
        cpu->x[0] = a64_call(cpu, a64_symbol("square"), &arg, 1) + 1;
        break;
    }
    }
}

int main(int argc, char** argv)
{
    if (argc < 2) return 2;
    a64_set_resolver(resolve, callback);
    mainCpu = a64_new_thread(0);
    if (a64_load(mainCpu, argv[1]) != 0) return 1;
    uint64_t r = a64_call(mainCpu, a64_symbol("api_main"), NULL, 0);
    fflush(stdout);
    printf("api_main returned %lu\n", (unsigned long)r);
    uint64_t args[2] = {a64_callback_stub(9, "callback 9"), 234};   // an address handed to ARM64 code
    printf("call_ptr through a callback stub = %lu\n", (unsigned long)a64_call(mainCpu, a64_symbol("call_ptr"), args, 2));
    return 0;
}
