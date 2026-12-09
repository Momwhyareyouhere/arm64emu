// api.c: arm64emu as a library (see arm64emu.h)
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "arm64emu.h"
#include "threads.h"
#include "jit.h"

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

uint64_t a64_call_args(Cpu* cpu, uint64_t fn, const A64Args* a, uint64_t* fpResult)
{
    globalLock();
    for (int i = 0; i < a->nv && i < 8; i++) {
        memset(&cpu->vr[i], 0, sizeof cpu->vr[i]);
        cpu->vr[i].d[0] = a->v[i];
    }
    // stack arguments go below the current stack pointer (16-byte aligned), as a caller pushes them
    uint64_t savedSp = cpu->sp;
    if (a->nstack > 0) {
        cpu->sp = (cpu->sp - 8 * (uint64_t)a->nstack) & ~15ull;
        memcpy((void*)(uintptr_t)cpu->sp, a->stack, 8 * (size_t)a->nstack);
    }
    uint64_t r = callGuest(cpu, fn, a->x, a->nx);
    if (fpResult) *fpResult = cpu->vr[0].d[0];
    cpu->sp = savedSp;
    globalUnlock();
    return r;
}

uint64_t librarySymbol(struct Library* lib, const char* name);

A64Library* a64_open(Cpu* cpu, const char* path)
{
    globalLock();            // constructors run ARM64 code
    struct Library* lib = loadLibrary(cpu, path);
    globalUnlock();
    return lib;
}

uint64_t a64_library_symbol(A64Library* lib, const char* name) { return lib ? librarySymbol(lib, name) : 0; }

// The JIT (jit.c): on or off, forget the translations, and a test entry
void a64_set_jit(int on) { jitEnabled = on; }
void a64_jit_flush(void) { globalLock(); jitFlush(); globalUnlock(); }
uint64_t runAt(Cpu* cpu, uint64_t pc);
uint64_t a64_debug_run(Cpu* cpu, uint64_t pc)
{
    globalLock();
    uint64_t r = runAt(cpu, pc);
    globalUnlock();
    return r;
}

extern volatile uint64_t totalInstructions;
uint64_t a64_instructions(void) { return totalInstructions; }

// Where the ARM64 code's errno is for this thread: the embedding program copies
// its own errno there around each call to one of its functions.
int* a64_errno(Cpu* cpu) { return &cpu->errnoValue; }
