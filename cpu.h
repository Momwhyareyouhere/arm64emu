// cpu.h: the emulated ARM64 processor's state and small helpers shared by
// emu.c (integer instructions, loading, system calls) and fpsimd.c (floating
// point and SIMD instructions).
#pragma once

#include <stdint.h>
#include <string.h>

// One 128-bit SIMD/floating-point register, viewed in different sizes:
// as 16 bytes, 8 halves, 4 words or 2 doublewords, or as floats/doubles.
typedef union {
    uint8_t b[16];
    uint16_t h[8];
    uint32_t s[4];
    uint64_t d[2];
    float f[4];
    double df[2];
} Vreg;

// Everything an ARM64 processor remembers between instructions
typedef struct {
    uint64_t x[31];       // general registers x0..x30 (x30 is the "link register")
    uint64_t sp;          // stack pointer
    uint64_t pc;          // program counter: address of the current instruction
    int n, z, c, v;       // condition flags: Negative, Zero, Carry, oVerflow
    Vreg vr[32];          // SIMD/floating-point registers v0..v31 (also seen as q, d, s, h, b)
    uint32_t fpcr, fpsr;  // floating-point control and status registers
    uint64_t tpidr;       // thread pointer register (TPIDR_EL0), used by C libraries
    uint64_t executed;    // how many instructions ran (for the statistics)
    int returned;         // set when a function started by callGuest() has returned
    int errnoValue;       // the thread's errno, for __errno()
    uint64_t exclusiveAddr;   // for ldxr/stxr: where the last exclusive load was (0 = none) ...
    uint64_t exclusiveValue[2];   // ... and what it read there
    int inCode;           // this thread is in translated code (threads.c: enterCode)
    int hostStub;         // the host function this thread is in right now, +1 (0 = running ARM64 code)
    int64_t jitBudget;    // the JIT: instructions translated code may still run before it returns to the main loop
    void* thread;         // the Thread these registers belong to (threads.c)
    int outside;          // the thread is in a host function or idle: its registers stand still (threads.c: signals)
    uint64_t jitLinkSite; // the JIT: the jump a block left by, to be pointed at the next block (0 = none)
} Cpu;

// Stops the emulator with a message about an instruction it cannot run
_Noreturn void fail(Cpu* cpu, const char* what, uint32_t insn);

// Pulls a group of bits out of an instruction: bits(insn, 9, 5) = bits 9..5
static inline uint32_t bits(uint32_t insn, int hi, int lo) { return (insn >> lo) & ((1u << (hi - lo + 1)) - 1); }

// Sign extension: treats the lowest `width` bits as a signed number
static inline int64_t signExtend(uint64_t value, int width)
{
    return (int64_t)(value << (64 - width)) >> (64 - width);
}

// Register number 31 means two different things depending on the instruction:
// the stack pointer (sp) or the "zero register" (xzr: reads 0, writes vanish).
static inline uint64_t getReg(Cpu* cpu, int r, int isSp)
{
    if (r == 31) return isSp ? cpu->sp : 0;
    return cpu->x[r];
}

// sf = 1: a 64-bit x register. sf = 0: a 32-bit w register, the upper half
// is set to zero (that is how ARM64 works).
static inline void setReg(Cpu* cpu, int r, uint64_t value, int isSp, int sf)
{
    if (!sf) value = (uint32_t)value;
    if (r == 31) {
        if (isSp) cpu->sp = value;
        return;
    }
    cpu->x[r] = value;
}

// The program's memory sits at the same addresses inside the emulator's own
// process, so an ARM64 address is a valid pointer here.
// (Each access is one PC access: another thread never sees half of it.)
typedef uint16_t __attribute__((may_alias, aligned(1))) Mem16;
typedef uint32_t __attribute__((may_alias, aligned(1))) Mem32;
typedef uint64_t __attribute__((may_alias, aligned(1))) Mem64;
static inline uint64_t load(uint64_t addr, int bytes)
{
    void* p = (void*)(uintptr_t)addr;
    switch (bytes) {
    case 1: return *(volatile uint8_t*)p;
    case 2: return *(volatile Mem16*)p;
    case 4: return *(volatile Mem32*)p;
    default: return *(volatile Mem64*)p;
    }
}

static inline void store(uint64_t addr, uint64_t value, int bytes)
{
    void* p = (void*)(uintptr_t)addr;
    switch (bytes) {
    case 1: *(volatile uint8_t*)p = (uint8_t)value; break;
    case 2: *(volatile Mem16*)p = (uint16_t)value; break;
    case 4: *(volatile Mem32*)p = (uint32_t)value; break;
    default: *(volatile Mem64*)p = value; break;
    }
}

int conditionHolds(Cpu* cpu, int cond);

// A Linux system call with ARM64 numbering: number in x8, arguments in x0..x5, result in x0 (emu.c)
void systemCall(Cpu* cpu);

// Floating point and SIMD (fpsimd.c): returns 1 if it handled the instruction
int executeFpSimd(Cpu* cpu, uint32_t insn);
float fusedMulAdd(float x, float y, float z);   // fmaf(), but quick on PCs without FMA instructions
uint64_t expandSimdImm(int op, int cmode, int imm8);   // the constant of movi, mvni, fmov (vector)

// Atomic instructions, groups 36 and 37 (emu.c)
void executeAtomic(Cpu* cpu, uint32_t insn);

// ---- running ARM64 functions from C (emu.c)
// Calls the ARM64 function at `fn` with up to 8 integer arguments and runs it
// until it returns. Returns its result (x0). Can be nested: a host function
// called from ARM64 code may call back into ARM64 code (qsort's comparator).
void resumeGuest(Cpu* cpu);                  // goes on from cpu->pc until cpu->returned is set
uint64_t callGuest(Cpu* cpu, uint64_t fn, const uint64_t* args, int nargs);
extern uint64_t guestReturnAddress;
Cpu* threadsMainCpu(void);                   // the main thread's Cpu (threads.c)

// ---- loading shared libraries (loader.c)
struct Library;
struct Library* loadLibrary(Cpu* cpu, const char* path);
uint64_t findSymbol(const char* name);       // an exported symbol of any loaded library, or 0
const char* stubName(int stub);
const char* stubNameAt(uint64_t pc);
int describeGuestAddress(uint64_t addr, char* out, int size);
int profileEnabled(void);            // profile.c (ARM64EMU_PROFILE=1)
void profileSample(Cpu* cpu);
void profileHostCall(int stub);
// libdl for the ARM64 code (loader.c)
void dlOpen(Cpu* cpu);
void dlSym(Cpu* cpu);
void dlClose(Cpu* cpu);
void dlError(Cpu* cpu);
void dlAddr(Cpu* cpu);
void dlIteratePhdr(Cpu* cpu);   // the host function whose stub is at pc, or NULL

// ---- host functions: C code that ARM64 libraries can call (hostlib.c)
#define HOST_MISSING (-2)                     // "nobody provides this": stops with a message when called
#define HOST_DATA (-3)                        // a variable, not a function
int hostFunctionIndex(const char* name);      // -1 if the emulator does not provide it
uint64_t hostDataAddress(const char* name);
enum { STUB_HOST, STUB_CALLBACK, STUB_NATIVE, STUB_MISSING };
void hostStubSet(int stub, int kind, uint64_t value);   // what stub number `stub` runs
int hostIsThreadFunction(int index);          // index from hostFunctionIndex() is a threads.c function
int hostKeepsName(const char* name);          // with an embedding program: still use the emulator's version
void hostCall(Cpu* cpu, int stub);            // runs the host function behind a stub
void hostCallQuick(Cpu* cpu, int stub);       // the same for hostCallIsQuick functions, from translated code
int hostCallIsQuick(int stub);                // translated code may call it without leaving its block
