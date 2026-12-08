// api.c: arm64emu as a library (see arm64emu.h)
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "arm64emu.h"
#include "threads.h"

A64Resolver a64Resolve;      // used by loader.c and hostlib.c
A64Callback a64GoCall;

void a64_set_resolver(A64Resolver resolve, A64Callback gocall)
{
    a64Resolve = resolve;
    a64GoCall = gocall;
}

Cpu* a64_new_thread(size_t stackSize) { return threadsNewCpu(stackSize); }

int a64_load(Cpu* cpu, const char* path)
{
    globalLock();            // constructors run ARM64 code
    struct Library* lib = loadLibrary(cpu, path);
    globalUnlock();
    return lib ? 0 : -1;
}

uint64_t a64_symbol(const char* name) { return findSymbol(name); }

uint64_t exportAt(uint64_t n, const char** name);

// Visits every export of the loaded libraries.
void a64_exports(void (*visit)(const char* name, uint64_t address, void* ctx), void* ctx)
{
    const char* name;
    uint64_t a;
    for (uint64_t i = 0; (a = exportAt(i, &name)) != 0; i++) visit(name, a, ctx);
}

uint64_t a64_call(Cpu* cpu, uint64_t fn, const uint64_t* args, int nargs)
{
    globalLock();
    uint64_t r = callGuest(cpu, fn, args, nargs);
    globalUnlock();
    return r;
}

extern volatile uint64_t totalInstructions;
uint64_t a64_instructions(void) { return totalInstructions; }

// Where the ARM64 code's errno is for this thread: the embedding program copies
// its own errno there around each call to one of its functions.
int* a64_errno(Cpu* cpu) { return &cpu->errnoValue; }
