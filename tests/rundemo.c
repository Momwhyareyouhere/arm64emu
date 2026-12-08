// Runs a function from a PC (x86-64) shared library with the real dynamic
// loader, the way arm64emu --lib ... --call runs the ARM64 one.
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char** argv)
{
    if (argc < 3) { fprintf(stderr, "usage: rundemo lib.so function [number]\n"); return 2; }
    void* lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) { fprintf(stderr, "%s\n", dlerror()); return 1; }
    long (*fn)(long) = (long (*)(long))dlsym(lib, argv[2]);
    if (!fn) { fprintf(stderr, "no function %s\n", argv[2]); return 1; }
    long r = fn(argc > 3 ? strtol(argv[3], NULL, 0) : 0);
    fflush(stdout);
    printf("%s returned %ld\n", argv[2], r);
    return 0;
}
