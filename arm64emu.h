// arm64emu.h: arm64emu as a library, for programs that embed it (rbxrt).
//
// Typical use:
//   a64_set_resolver(resolve, gocall);   // where imports come from
//   Cpu* cpu = a64_new_thread(0);        // registers + stack for one caller
//   a64_load(cpu, "libfoo.so");          // load, relocate, run constructors
//   a64_call(cpu, a64_symbol("foo"), args, 2);
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "cpu.h"

// What an imported name is, as the embedding program answers it
enum {
    A64_NONE = 0,       // the program does not provide it
    A64_CALLBACK = 1,   // value = an id: calls gocall(cpu, id), arguments in cpu->x / cpu->vr
    A64_NATIVE = 2,     // value = address of a native x86-64 function (called with the System V ABI)
    A64_DATA = 3,       // value = address of a variable
};
typedef int (*A64Resolver)(const char* name, uint64_t* value);
typedef void (*A64Callback)(Cpu* cpu, int64_t id);

void a64_set_resolver(A64Resolver resolve, A64Callback gocall);
Cpu* a64_new_thread(size_t stackSize);                      // 0 = 1 MB
int a64_load(Cpu* cpu, const char* path);                   // 0 on success
uint64_t a64_symbol(const char* name);                      // an export of a loaded library, or 0
int* a64_errno(Cpu* cpu);             // the thread's errno as the ARM64 code sees it
uint64_t a64_instructions(void);  // instructions run so far, all threads (in steps of 4096)
void a64_dump_threads(void);    // print where every emulated thread is (stderr), for hangs
void a64_catch_crashes(void);   // report the ARM64 pc on a crash, then pass it on to the program
void a64_exports(void (*visit)(const char* name, uint64_t address, void* ctx), void* ctx); // every export
uint64_t a64_call(Cpu* cpu, uint64_t fn, const uint64_t* args, int nargs);
uint64_t a64_callback_stub(int64_t id, const char* name);   // an ARM64 address that calls gocall(id)
uint64_t a64_native_stub(uint64_t fn, const char* name);    // an ARM64 address that calls native fn
