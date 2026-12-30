// jit.h: the JIT ("just in time" translator, jit.c) for the main loop in emu.c.
//
// A block (ARM64 instructions up to the next branch) is translated once into
// x86-64 code; then the main loop runs that instead of interpreting each
// instruction. Instructions the JIT does not know yet end a block, and the
// interpreter runs them.
#pragma once
#include <stdint.h>
#include "cpu.h"

typedef int (*JitFn)(Cpu* cpu);       // runs a block (and the blocks it jumps to) while cpu->jitBudget lasts; sets cpu->pc

extern int jitEnabled;                // ARM64EMU_JIT=0 turns it off
extern uint64_t jitInstructions;      // instructions run as translated code (for the statistics)

// These two only between enterCode and leaveCode (threads.h):
JitFn jitBlock(Cpu* cpu, uint64_t pc);   // the block that starts at pc (translated on first use); NULL: interpret
void jitLink(Cpu* cpu);               // after a block: lets the jump it left by go straight to the next block
void jitForget(void);                 // forget all translations (outside translated code)
void jitMemoryChanged(uint64_t addr, uint64_t len);   // unmapped or made executable: flushes if code from there was translated
extern uint64_t jitFlushes, jitBlocksTranslated, jitTranslateNs;      // (for the profiler)
int jitTranslatable(uint32_t insn, uint64_t pc);   // whether the JIT knows this instruction (tests)

// From emu.c: the interpreter's decoding, shared with the JIT
int classifyInstruction(uint32_t insn);
int decodeBitMasks(int n, int imms, int immr, int sf, uint64_t* wmask, uint64_t* tmask);
