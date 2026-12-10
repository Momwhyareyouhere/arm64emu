// jit.c: translates ARM64 code into x86-64 code, a block at a time.
//
// A block starts where the main loop is and runs up to and including the next
// branch (or up to the first instruction the JIT does not know: the
// interpreter runs that one). The translated code keeps the ARM64 registers
// where the interpreter keeps them, in the Cpu struct, so the two can take
// turns at any instruction: rbx points to the Cpu, and each instruction loads
// what it reads and stores what it writes. Memory needs nothing special: ARM64
// addresses are the PC's own (see cpu.h).
//
// Every instruction does exactly what the interpreter does (emu.c's groups);
// tests/jittest.c runs thousands of random instructions both ways and compares.
//
// Blocks jump straight into each other ("chaining"): a block leaves by a jump
// that first goes back to the main loop, which then points it at the block it
// wanted (jitLink); a branch to an address in a register (ret, br, blr) looks
// the block up in the table itself. cpu->jitBudget limits how long translated
// code runs before the main loop gets its turn (other threads, signals).
//
// The translations are forgotten (jitFlush) when the program unmaps memory or
// makes it executable: code there may be new.
#define _GNU_SOURCE
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "jit.h"

int jitEnabled = 1;
uint64_t jitInstructions, jitFlushes, jitBlocksTranslated;

// ------------------------------------------------------------ the interpreter's groups
//
// classifyInstruction() (emu.c) numbers the groups in the order it checks them.
// The ones the JIT translates, with one instruction of each to check that the
// numbers still match (see checkGroups).
enum {
    G_B = 1, G_BCOND = 2, G_CBZ = 3, G_TBZ = 4, G_BR = 5, G_RET = 6, G_HINT = 8, G_BARRIER = 9,
    G_ADR = 21, G_ADD_IMM = 22, G_LOGIC_IMM = 23, G_MOVE_WIDE = 24, G_BITFIELD = 25, G_EXTR = 26,
    G_LOGIC_REG = 27, G_ADD_SHIFTED = 28, G_ADD_EXTENDED = 29, G_CSEL = 31, G_MULTIPLY = 35,
    G_LDR_UIMM = 38, G_LDR_UNSCALED = 39, G_LDR_REG = 40, G_LDR_LITERAL = 41, G_LDP = 42,
    G_FPSIMD = 43,
};

static void checkGroups(void)
{
    static const struct { int group; uint32_t insn; } samples[] = {
        {G_B, 0x14000000}, {G_BCOND, 0x54000000}, {G_CBZ, 0x34000000}, {G_TBZ, 0x36000000},
        {G_BR, 0xd61f0000}, {G_BR, 0xd65f03c0} /* ret: br's pattern takes it too */, {G_HINT, 0xd503201f},
        {G_BARRIER, 0xd5033bbf},
        {G_ADR, 0x10000000}, {G_ADD_IMM, 0x91000000}, {G_LOGIC_IMM, 0x12000000}, {G_MOVE_WIDE, 0xd2800000},
        {G_BITFIELD, 0xd3400000}, {G_EXTR, 0x93c00000}, {G_LOGIC_REG, 0xaa0003e0}, {G_ADD_SHIFTED, 0x8b000000},
        {G_ADD_EXTENDED, 0x8b206000}, {G_CSEL, 0x9a800000}, {G_MULTIPLY, 0x9b007c00}, {G_LDR_UIMM, 0xf9400000},
        {G_LDR_UNSCALED, 0xf8400000}, {G_LDR_REG, 0xf8606800}, {G_LDR_LITERAL, 0x58000000}, {G_LDP, 0xa9400000},
        {G_FPSIMD, 0x1e202028} /* fcmp */, {G_FPSIMD, 0x4e20d400} /* fadd v.4s */,
    };
    for (size_t i = 0; i < sizeof samples / sizeof samples[0]; i++) {
        if (classifyInstruction(samples[i].insn) != samples[i].group) {
            fprintf(stderr, "arm64emu: the JIT's group numbers do not match emu.c (%08x is group %d, not %d): JIT off\n",
                    samples[i].insn, classifyInstruction(samples[i].insn), samples[i].group);
            jitEnabled = 0;
            return;
        }
    }
}

// ------------------------------------------------------------ a small x86-64 assembler

typedef struct {
    uint8_t* p;
    uint8_t* end;
    int full;            // ran out of room: the block is thrown away
} Asm;

enum { RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8, R9, R10, R11 };
// x86 condition codes (the low nibble of jcc / setcc / cmovcc)
enum { CC_O = 0, CC_B = 2, CC_AE = 3, CC_E = 4, CC_NE = 5, CC_S = 8 };
// group-1 ALU operations: the /digit of 0x81 and the register forms' opcodes
enum { ALU_ADD = 0, ALU_OR = 1, ALU_AND = 4, ALU_SUB = 5, ALU_XOR = 6, ALU_CMP = 7 };
static const uint8_t aluRegOpcode[8] = {0x01, 0x09, 0, 0, 0x21, 0x29, 0x31, 0x39};   // op r/m, reg
// shifts: the /digit of 0xC1 / 0xD3
enum { SH_ROL = 0, SH_ROR = 1, SH_SHL = 4, SH_SHR = 5, SH_SAR = 7 };

static void byte(Asm* a, uint8_t v)
{
    if (a->p < a->end) *a->p++ = v;
    else a->full = 1;
}
static void dword(Asm* a, uint32_t v) { for (int i = 0; i < 4; i++) byte(a, (uint8_t)(v >> (8 * i))); }
static void qword(Asm* a, uint64_t v) { for (int i = 0; i < 8; i++) byte(a, (uint8_t)(v >> (8 * i))); }

// REX: W = 64-bit operands, R = reg field's high bit, B = r/m (or base) field's high bit
static void rex(Asm* a, int w, int reg, int rm)
{
    uint8_t r = (uint8_t)(0x40 | (w ? 8 : 0) | ((reg & 8) ? 4 : 0) | ((rm & 8) ? 1 : 0));
    if (r != 0x40) byte(a, r);
}

// opcode with a register r/m operand: op reg, rm
static void opRR(Asm* a, int w, uint8_t op1, int op2, int reg, int rm)
{
    rex(a, w, reg, rm);
    byte(a, op1);
    if (op2 >= 0) byte(a, (uint8_t)op2);
    byte(a, (uint8_t)(0xc0 | ((reg & 7) << 3) | (rm & 7)));
}

// opcode with a memory operand [base + disp]
static void opRM(Asm* a, int w, int prefix66, uint8_t op1, int op2, int reg, int base, int32_t disp)
{
    if (prefix66) byte(a, 0x66);
    rex(a, w, reg, base);
    byte(a, op1);
    if (op2 >= 0) byte(a, (uint8_t)op2);
    int mod = disp == 0 && (base & 7) != RBP ? 0 : (disp >= -128 && disp <= 127 ? 1 : 2);
    byte(a, (uint8_t)((mod << 6) | ((reg & 7) << 3) | (base & 7)));
    if ((base & 7) == RSP) byte(a, 0x24);     // a SIB byte: base only
    if (mod == 1) byte(a, (uint8_t)disp);
    else if (mod == 2) dword(a, (uint32_t)disp);
}

static void alu(Asm* a, int w, int op, int dst, int src) { opRR(a, w, aluRegOpcode[op], -1, src, dst); }
static void aluImm(Asm* a, int w, int op, int dst, int32_t imm) { opRR(a, w, 0x81, -1, op, dst); dword(a, (uint32_t)imm); }
static void shiftImm(Asm* a, int w, int op, int dst, int n) { opRR(a, w, 0xc1, -1, op, dst); byte(a, (uint8_t)n); }
static void movRR(Asm* a, int w, int dst, int src) { opRR(a, w, 0x89, -1, src, dst); }   // w = 0: also clears the upper half
static void notR(Asm* a, int w, int r) { opRR(a, w, 0xf7, -1, 2, r); }
static void testRR(Asm* a, int w, int r1, int r2) { opRR(a, w, 0x85, -1, r2, r1); }
static void cmov(Asm* a, int cc, int dst, int src) { opRR(a, 1, 0x0f, 0x40 + cc, dst, src); }

// mov reg, constant (never touches the flags)
static void movImm(Asm* a, int r, uint64_t v)
{
    if (v <= 0xffffffffull) {                       // mov r32, imm32 (clears the upper half)
        rex(a, 0, 0, r);
        byte(a, (uint8_t)(0xb8 + (r & 7)));
        dword(a, (uint32_t)v);
    } else if ((int64_t)v == (int32_t)v) {          // mov r64, sign-extended imm32
        opRR(a, 1, 0xc7, -1, 0, r);
        dword(a, (uint32_t)v);
    } else {                                        // mov r64, imm64
        rex(a, 1, 0, r);
        byte(a, (uint8_t)(0xb8 + (r & 7)));
        qword(a, v);
    }
}

// ------------------------------------------------------------ the Cpu struct, from translated code

#define CPU_X(n) ((int32_t)(offsetof(Cpu, x) + 8 * (n)))
#define CPU_FIELD(f) ((int32_t)offsetof(Cpu, f))

// host register = ARM64 register (31: sp if isSp, else the zero register)
static void getReg64(Asm* a, int host, int r, int isSp)
{
    if (r == 31 && !isSp) movImm(a, host, 0);
    else opRM(a, 1, 0, 0x8b, -1, host, RBX, r == 31 ? CPU_FIELD(sp) : CPU_X(r));
}

// ARM64 register = host register (31: sp if isSp, else nowhere)
static void setReg64(Asm* a, int host, int r, int isSp)
{
    if (r == 31 && !isSp) return;
    opRM(a, 1, 0, 0x89, -1, host, RBX, r == 31 ? CPU_FIELD(sp) : CPU_X(r));
}

// cpu->n, z, c, v from the x86 flags of the last add/sub/and (ARM's C after a
// subtraction is "no borrow": x86's CF inverted). Clobbers rcx, keeps the flags.
static void storeFlags(Asm* a, int isSub)
{
    static const int fields[4] = {offsetof(Cpu, n), offsetof(Cpu, z), offsetof(Cpu, c), offsetof(Cpu, v)};
    int codes[4] = {CC_S, CC_E, isSub ? CC_AE : CC_B, CC_O};
    for (int i = 0; i < 4; i++) {
        opRR(a, 0, 0x0f, 0x90 + codes[i], 0, RCX);           // setcc cl
        opRR(a, 0, 0x0f, 0xb6, RCX, RCX);                    // movzx ecx, cl
        opRM(a, 0, 0, 0x89, -1, RCX, RBX, fields[i]);        // mov [cpu->flag], ecx
    }
}

// eax = 1 if the condition holds (as conditionHolds() in emu.c), else 0
static void condition(Asm* a, int cond)
{
#define LOAD(f) opRM(a, 0, 0, 0x8b, -1, RAX, RBX, CPU_FIELD(f))
#define WITH(op, f) opRM(a, 0, 0, op, -1, RAX, RBX, CPU_FIELD(f))   // op eax, [cpu->f]
    switch (cond >> 1) {
    case 0: LOAD(z); break;
    case 1: LOAD(c); break;
    case 2: LOAD(n); break;
    case 3: LOAD(v); break;
    case 4: LOAD(z); aluImm(a, 0, ALU_XOR, RAX, 1); WITH(0x23, c); break;                // c && !z
    case 5: LOAD(n); WITH(0x33, v); aluImm(a, 0, ALU_XOR, RAX, 1); break;                // n == v
    case 6: LOAD(n); WITH(0x33, v); WITH(0x0b, z); aluImm(a, 0, ALU_XOR, RAX, 1); break; // n == v && !z
    default: movImm(a, RAX, 1); break;
    }
    if ((cond & 1) && cond != 15) aluImm(a, 0, ALU_XOR, RAX, 1);
#undef LOAD
#undef WITH
}

static void setPc(Asm* a, int host) { opRM(a, 1, 0, 0x89, -1, host, RBX, CPU_FIELD(pc)); }

// ---- leaving a block
//
// Every block starts with the same 4 bytes (push rbx; mov rbx, rdi): a jump
// from another block goes past them, to the block's body.
#define PROLOGUE_SIZE 4

static void leave(Asm* a)                    // back to the main loop
{
    alu(a, 0, ALU_XOR, RAX, RAX);
    byte(a, 0x5b);                           // pop rbx
    byte(a, 0xc3);                           // ret
}

// A jump forward to a place not written yet: where its rel32 is (NULL if full)
static uint8_t* jumpForward(Asm* a, int cc)  // cc < 0: jmp, else jcc
{
    if (cc < 0) byte(a, 0xe9);
    else { byte(a, 0x0f); byte(a, (uint8_t)(0x80 + cc)); }
    uint8_t* at = a->p;
    dword(a, 0);
    return a->full ? NULL : at;
}
static void landHere(Asm* a, uint8_t* rel)   // the jump at rel goes to the next byte written
{
    if (rel && !a->full) {
        int32_t d = (int32_t)(a->p - (rel + 4));
        memcpy(rel, &d, 4);
    }
}

// jle when cpu->jitBudget <= 0: where its rel32 is
static uint8_t* budgetGone(Asm* a)
{
    opRM(a, 1, 0, 0x83, -1, ALU_CMP, RBX, CPU_FIELD(jitBudget));   // cmp qword [budget], 0
    byte(a, 0);
    return jumpForward(a, 0xe);                                       // jle
}

// pc = target, a constant: a jump that jitLink points at the target's block
static void exitTo(Asm* a, uint64_t target)
{
    uint8_t* tired = budgetGone(a);
    uint8_t* link = jumpForward(a, -1);      // jmp: to the code below until linked
    landHere(a, tired);
    landHere(a, link);
    movImm(a, RAX, target);
    setPc(a, RAX);
    movImm(a, RCX, (uint64_t)(uintptr_t)link);
    opRM(a, 1, 0, 0x89, -1, RCX, RBX, CPU_FIELD(jitLinkSite));
    leave(a);
}

static void exitIndirect(Asm* a);            // pc = rax (below: it needs the table)

// Floating point and SIMD: translated code calls the interpreter's own
// function (fpsimd.c) for the one instruction and goes on, so they no longer
// end a block. pc is set for it (pc-relative loads, error messages).
int executeFpSimd(Cpu* cpu, uint32_t insn);
_Noreturn void fail(Cpu* cpu, const char* what, uint32_t insn);
static void jitFpSimd(Cpu* cpu, uint32_t insn, uint64_t pc)
{
    cpu->pc = pc;
    if (!executeFpSimd(cpu, insn)) fail(cpu, (insn & 0x0a000000) == 0x08000000 ? "unknown SIMD load/store" : "unknown instruction", insn);
}
static void callFpSimd(Asm* a, uint32_t insn, uint64_t pc)
{
    movRR(a, 1, RDI, RBX);                                    // the Cpu
    movImm(a, RSI, insn);
    movImm(a, RDX, pc);
    movImm(a, RAX, (uint64_t)(uintptr_t)jitFpSimd);
    opRR(a, 0, 0xff, -1, 2, RAX);                             // call rax (the stack is aligned: see translateBlock)
}

// The shifts of add/sub and logic instructions: rcx = shift(rcx) (shiftValue)
static void shiftReg(Asm* a, int r, int type, int amount, int sf)
{
    static const int ops[4] = {SH_SHL, SH_SHR, SH_SAR, SH_ROR};
    if (amount) shiftImm(a, sf, ops[type], r, amount);
}

// The extensions of add/sub (extended register) and register-offset loads: rcx = extend(rcx) << shift (extendValue)
static void extendReg(Asm* a, int option, int shift)
{
    switch (option) {
    case 0: opRR(a, 0, 0x0f, 0xb6, RCX, RCX); break;   // movzx ecx, cl
    case 1: opRR(a, 0, 0x0f, 0xb7, RCX, RCX); break;   // movzx ecx, cx
    case 2: movRR(a, 0, RCX, RCX); break;              // mov ecx, ecx
    case 4: opRR(a, 1, 0x0f, 0xbe, RCX, RCX); break;   // movsx rcx, cl
    case 5: opRR(a, 1, 0x0f, 0xbf, RCX, RCX); break;   // movsx rcx, cx
    case 6: opRR(a, 1, 0x63, -1, RCX, RCX); break;     // movsxd rcx, ecx
    default: break;                                    // 3, 7: all 64 bits
    }
    if (shift) shiftImm(a, 1, SH_SHL, RCX, shift);
}

// A load or store at the address in rax, as loadStore() in emu.c (opc 0: store,
// 1: load, 2: load sign-extended to 64 bits, 3: to 32 bits). Uses rcx.
static void loadStore(Asm* a, int size, int opc, int rt)
{
    if (opc == 0) {
        getReg64(a, RCX, rt, 0);
        switch (size) {
        case 0: opRM(a, 0, 0, 0x88, -1, RCX, RAX, 0); break;   // mov [rax], cl
        case 1: opRM(a, 0, 1, 0x89, -1, RCX, RAX, 0); break;   // mov [rax], cx
        case 2: opRM(a, 0, 0, 0x89, -1, RCX, RAX, 0); break;   // mov [rax], ecx
        default: opRM(a, 1, 0, 0x89, -1, RCX, RAX, 0); break;  // mov [rax], rcx
        }
        return;
    }
    if (size == 3 && opc >= 2) return;                        // prfm: a hint, nothing to do
    switch (size * 4 + opc) {
    case 0 * 4 + 1: opRM(a, 0, 0, 0x0f, 0xb6, RCX, RAX, 0); break;   // movzx ecx, byte [rax]
    case 0 * 4 + 2: opRM(a, 1, 0, 0x0f, 0xbe, RCX, RAX, 0); break;   // movsx rcx, byte [rax]
    case 0 * 4 + 3: opRM(a, 0, 0, 0x0f, 0xbe, RCX, RAX, 0); break;   // movsx ecx, byte [rax]
    case 1 * 4 + 1: opRM(a, 0, 0, 0x0f, 0xb7, RCX, RAX, 0); break;   // movzx ecx, word [rax]
    case 1 * 4 + 2: opRM(a, 1, 0, 0x0f, 0xbf, RCX, RAX, 0); break;   // movsx rcx, word [rax]
    case 1 * 4 + 3: opRM(a, 0, 0, 0x0f, 0xbf, RCX, RAX, 0); break;   // movsx ecx, word [rax]
    case 2 * 4 + 2: opRM(a, 1, 0, 0x63, -1, RCX, RAX, 0); break;     // movsxd rcx, dword [rax]
    case 2 * 4 + 1: case 2 * 4 + 3: opRM(a, 0, 0, 0x8b, -1, RCX, RAX, 0); break;   // mov ecx, [rax]
    default: opRM(a, 1, 0, 0x8b, -1, RCX, RAX, 0); break;            // mov rcx, [rax]
    }
    setReg64(a, RCX, rt, 0);
}

static int64_t sext(uint64_t v, int width) { return (int64_t)(v << (64 - width)) >> (64 - width); }
static uint32_t field(uint32_t insn, int hi, int lo) { return (insn >> lo) & ((1u << (hi - lo + 1)) - 1); }

// ------------------------------------------------------------ one instruction

enum { NO = 0, OK = 1, END = 2 };   // cannot translate / translated / translated and it ends the block

// Translates one instruction. Decides first, emits after: NO emits nothing.
static int translate(Asm* a, uint64_t pc, uint32_t insn, int emit)
{
    int sf = (int)(insn >> 31);
    int rd = (int)field(insn, 4, 0), rn = (int)field(insn, 9, 5), rm = (int)field(insn, 20, 16);
    uint64_t next = pc + 4;

    int group = classifyInstruction(insn);
    if (group == G_FPSIMD || (group >= G_LDR_UIMM && group <= G_LDP && (insn & 0x04000000))) {
        if (emit) callFpSimd(a, insn, pc);
        return OK;
    }
    switch (group) {
    // ---- branches: they end the block
    case G_B: {
        if (!emit) return END;
        uint64_t target = pc + (uint64_t)(sext(field(insn, 25, 0), 26) << 2);
        if (insn & 0x80000000) { movImm(a, RAX, next); setReg64(a, RAX, 30, 0); }   // bl
        exitTo(a, target);
        return END;
    }
    case G_BCOND: {
        if (!emit) return END;
        uint64_t target = pc + (uint64_t)(sext(field(insn, 23, 5), 19) << 2);
        condition(a, (int)(insn & 15));
        testRR(a, 0, RAX, RAX);
        uint8_t* taken = jumpForward(a, CC_NE);
        exitTo(a, next);
        landHere(a, taken);
        exitTo(a, target);
        return END;
    }
    case G_CBZ: {
        if (!emit) return END;
        uint64_t target = pc + (uint64_t)(sext(field(insn, 23, 5), 19) << 2);
        getReg64(a, RAX, rd, 0);
        testRR(a, sf, RAX, RAX);
        uint8_t* taken = jumpForward(a, (insn & 0x01000000) ? CC_NE : CC_E);   // cbnz / cbz
        exitTo(a, next);
        landHere(a, taken);
        exitTo(a, target);
        return END;
    }
    case G_TBZ: {
        if (!emit) return END;
        int bit = (int)((field(insn, 31, 31) << 5) | field(insn, 23, 19));
        uint64_t target = pc + (uint64_t)(sext(field(insn, 18, 5), 14) << 2);
        getReg64(a, RAX, rd, 0);
        opRR(a, 1, 0x0f, 0xba, 4, RAX);                       // bt rax, bit: CF = the bit
        byte(a, (uint8_t)bit);
        uint8_t* taken = jumpForward(a, (insn & 0x01000000) ? CC_B : CC_AE);   // tbnz / tbz
        exitTo(a, next);
        landHere(a, taken);
        exitTo(a, target);
        return END;
    }
    case G_BR:
        if (!emit) return END;
        getReg64(a, RAX, rn, 0);                              // the target first: blr x30 reads x30
        if (insn & 0x00200000) { movImm(a, RCX, next); setReg64(a, RCX, 30, 0); }   // blr
        exitIndirect(a);
        return END;
    case G_RET:
        if (!emit) return END;
        getReg64(a, RAX, rn, 0);
        exitIndirect(a);
        return END;
    case G_HINT: case G_BARRIER:                              // nothing to do (as in the interpreter)
        return OK;

    // ---- arithmetic
    case G_ADR: {
        if (!emit) return OK;
        int64_t imm = sext((field(insn, 23, 5) << 2) | field(insn, 30, 29), 21);
        uint64_t v = (insn & 0x80000000) ? (pc & ~0xfffull) + (uint64_t)(imm << 12) : pc + (uint64_t)imm;
        movImm(a, RAX, v);
        setReg64(a, RAX, rd, 0);
        return OK;
    }
    case G_ADD_IMM: {
        if (!emit) return OK;
        int sub = (int)field(insn, 30, 30), setFlags = (int)field(insn, 29, 29);
        int32_t imm = (int32_t)(field(insn, 21, 10) << (field(insn, 22, 22) ? 12 : 0));
        getReg64(a, RAX, rn, 1);
        aluImm(a, sf, sub ? ALU_SUB : ALU_ADD, RAX, imm);
        if (setFlags) storeFlags(a, sub);
        setReg64(a, RAX, rd, !setFlags);
        return OK;
    }
    case G_LOGIC_IMM: {
        uint64_t wmask, tmask;
        if (!decodeBitMasks((int)field(insn, 22, 22), (int)field(insn, 15, 10), (int)field(insn, 21, 16), sf, &wmask, &tmask))
            return NO;
        if (!emit) return OK;
        static const int ops[4] = {ALU_AND, ALU_OR, ALU_XOR, ALU_AND};
        int opc = (int)field(insn, 30, 29);
        getReg64(a, RAX, rn, 0);
        movImm(a, RCX, wmask);
        alu(a, sf, ops[opc], RAX, RCX);
        if (opc == 3) storeFlags(a, 0);
        setReg64(a, RAX, rd, opc != 3);
        return OK;
    }
    case G_MOVE_WIDE: {
        int opc = (int)field(insn, 30, 29), shift = (int)field(insn, 22, 21) * 16;
        if (opc == 1) return NO;
        if (!emit) return OK;
        uint64_t imm = (uint64_t)field(insn, 20, 5) << shift;
        if (opc == 3) {                                       // movk: keep the other bits
            getReg64(a, RAX, rd, 0);
            movImm(a, RCX, ~(0xffffull << shift));
            alu(a, 1, ALU_AND, RAX, RCX);
            movImm(a, RCX, imm);
            alu(a, 1, ALU_OR, RAX, RCX);
            if (!sf) movRR(a, 0, RAX, RAX);
        } else {
            uint64_t v = opc == 0 ? ~imm : imm;
            movImm(a, RAX, sf ? v : (uint32_t)v);
        }
        setReg64(a, RAX, rd, 0);
        return OK;
    }
    case G_BITFIELD: {
        int opc = (int)field(insn, 30, 29), immr = (int)field(insn, 21, 16), imms = (int)field(insn, 15, 10);
        uint64_t wmask, tmask;
        if (opc == 3 || !decodeBitMasks((int)field(insn, 22, 22), imms, immr, sf, &wmask, &tmask)) return NO;
        if (!emit) return OK;
        getReg64(a, RAX, rn, 0);
        if (opc == 0) movRR(a, 1, RDX, RAX);                  // sbfm needs the source's bit imms
        if (immr) shiftImm(a, sf, SH_ROR, RAX, immr % (sf ? 64 : 32));
        else if (!sf) movRR(a, 0, RAX, RAX);                  // rax = rotated (32-bit: upper half 0)
        if (opc == 2) {                                       // ubfm: rotated & wmask & tmask
            movImm(a, RCX, wmask & tmask);
            alu(a, 1, ALU_AND, RAX, RCX);
        } else if (opc == 0) {                                // sbfm: (top & ~tmask) | (rotated & wmask & tmask)
            movImm(a, RCX, wmask & tmask);
            alu(a, 1, ALU_AND, RAX, RCX);
            shiftImm(a, 1, SH_SHL, RDX, 63 - imms);           // top = the bit imms, everywhere
            shiftImm(a, 1, SH_SAR, RDX, 63);
            movImm(a, RCX, ~tmask);
            alu(a, 1, ALU_AND, RDX, RCX);
            alu(a, 1, ALU_OR, RAX, RDX);
        } else {                                              // bfm: insert into the destination
            getReg64(a, RDX, rd, 0);                          // dst
            movImm(a, RCX, wmask);
            alu(a, 1, ALU_AND, RAX, RCX);                     // rotated & wmask
            notR(a, 1, RCX);
            movRR(a, 1, RSI, RDX);
            alu(a, 1, ALU_AND, RSI, RCX);                     // dst & ~wmask
            alu(a, 1, ALU_OR, RAX, RSI);                      // bottom
            movImm(a, RCX, tmask);
            alu(a, 1, ALU_AND, RAX, RCX);                     // bottom & tmask
            notR(a, 1, RCX);
            alu(a, 1, ALU_AND, RDX, RCX);                     // dst & ~tmask
            alu(a, 1, ALU_OR, RAX, RDX);
        }
        if (!sf) movRR(a, 0, RAX, RAX);
        setReg64(a, RAX, rd, 0);
        return OK;
    }
    case G_EXTR: {
        int lsb = (int)field(insn, 15, 10);
        if (!sf && lsb >= 32) return NO;
        if (!emit) return OK;
        getReg64(a, RAX, rm, 0);                              // lo
        if (lsb) {
            getReg64(a, RCX, rn, 0);                          // hi
            opRR(a, sf, 0x0f, 0xac, RCX, RAX);                // shrd rax, rcx, lsb
            byte(a, (uint8_t)lsb);
        } else if (!sf) movRR(a, 0, RAX, RAX);
        setReg64(a, RAX, rd, 0);
        return OK;
    }
    case G_LOGIC_REG: {
        int type = (int)field(insn, 23, 22), amount = (int)field(insn, 15, 10), opc = (int)field(insn, 30, 29);
        if (!sf && amount >= 32) return NO;
        if (!emit) return OK;
        static const int ops[4] = {ALU_AND, ALU_OR, ALU_XOR, ALU_AND};
        getReg64(a, RCX, rm, 0);
        shiftReg(a, RCX, type, amount, sf);
        if (insn & 0x00200000) notR(a, sf, RCX);              // bic, orn, eon, bics
        getReg64(a, RAX, rn, 0);
        alu(a, sf, ops[opc], RAX, RCX);
        if (opc == 3) storeFlags(a, 0);
        if (!sf && opc != 3) movRR(a, 0, RAX, RAX);
        setReg64(a, RAX, rd, 0);
        return OK;
    }
    case G_ADD_SHIFTED: {
        int type = (int)field(insn, 23, 22), amount = (int)field(insn, 15, 10);
        if (!sf && amount >= 32) return NO;
        if (!emit) return OK;
        int sub = (int)field(insn, 30, 30), setFlags = (int)field(insn, 29, 29);
        getReg64(a, RCX, rm, 0);
        shiftReg(a, RCX, type, amount, sf);
        getReg64(a, RAX, rn, 0);
        alu(a, sf, sub ? ALU_SUB : ALU_ADD, RAX, RCX);
        if (setFlags) storeFlags(a, sub);
        setReg64(a, RAX, rd, 0);
        return OK;
    }
    case G_ADD_EXTENDED: {
        if (!emit) return OK;
        int sub = (int)field(insn, 30, 30), setFlags = (int)field(insn, 29, 29);
        getReg64(a, RCX, rm, 0);
        extendReg(a, (int)field(insn, 15, 13), (int)field(insn, 12, 10));
        getReg64(a, RAX, rn, 1);
        alu(a, sf, sub ? ALU_SUB : ALU_ADD, RAX, RCX);
        if (setFlags) storeFlags(a, sub);
        setReg64(a, RAX, rd, !setFlags);
        return OK;
    }
    case G_CSEL: {
        if (!emit) return OK;
        getReg64(a, RCX, rm, 0);                              // the "else" value: rm, inverted and/or + 1
        if (insn & 0x40000000) notR(a, 1, RCX);
        if (insn & 0x00000400) aluImm(a, 1, ALU_ADD, RCX, 1);
        getReg64(a, RDX, rn, 0);
        condition(a, (int)field(insn, 15, 12));
        testRR(a, 0, RAX, RAX);
        cmov(a, CC_NE, RCX, RDX);
        if (!sf) movRR(a, 0, RCX, RCX);
        setReg64(a, RCX, rd, 0);
        return OK;
    }
    case G_MULTIPLY: {
        int op31 = (int)field(insn, 23, 21), o0 = (int)field(insn, 15, 15), ra = (int)field(insn, 14, 10);
        if (op31 != 0 && op31 != 1 && op31 != 5 && op31 != 2 && op31 != 6) return NO;
        if (!emit) return OK;
        getReg64(a, RAX, rn, 0);
        getReg64(a, RCX, rm, 0);
        if (op31 == 2 || op31 == 6) {                         // smulh / umulh: the high half, in rdx
            opRR(a, 1, 0xf7, -1, op31 == 2 ? 5 : 4, RCX);     // imul rcx / mul rcx
        } else {
            if (op31 == 1) { opRR(a, 1, 0x63, -1, RAX, RAX); opRR(a, 1, 0x63, -1, RCX, RCX); }   // smaddl: sign-extend
            if (op31 == 5) { movRR(a, 0, RAX, RAX); movRR(a, 0, RCX, RCX); }                     // umaddl: zero-extend
            opRR(a, 1, 0x0f, 0xaf, RAX, RCX);                 // imul rax, rcx (the low 64 bits)
            getReg64(a, RDX, ra, 0);
            alu(a, 1, o0 ? ALU_SUB : ALU_ADD, RDX, RAX);      // acc - product / acc + product
        }
        if (!sf) movRR(a, 0, RDX, RDX);
        setReg64(a, RDX, rd, 0);
        return OK;
    }

    // ---- loads and stores (the SIMD ones, bit 26, are the interpreter's)
    case G_LDR_UIMM: {
        if (insn & 0x04000000) return NO;
        if (!emit) return OK;
        int size = (int)field(insn, 31, 30);
        getReg64(a, RAX, rn, 1);
        aluImm(a, 1, ALU_ADD, RAX, (int32_t)(field(insn, 21, 10) << size));
        loadStore(a, size, (int)field(insn, 23, 22), rd);
        return OK;
    }
    case G_LDR_UNSCALED: {
        if (insn & 0x04000000) return NO;
        if (!emit) return OK;
        int size = (int)field(insn, 31, 30), mode = (int)field(insn, 11, 10);
        int32_t offset = (int32_t)sext(field(insn, 20, 12), 9);
        getReg64(a, RDX, rn, 1);                              // the base, kept for the write-back
        movRR(a, 1, RAX, RDX);
        if (mode != 1) aluImm(a, 1, ALU_ADD, RAX, offset);    // post-index uses the old address
        loadStore(a, size, (int)field(insn, 23, 22), rd);
        if (mode == 1 || mode == 3) {                         // write the new base back (after the load)
            aluImm(a, 1, ALU_ADD, RDX, offset);
            setReg64(a, RDX, rn, 1);
        }
        return OK;
    }
    case G_LDR_REG: {
        if (insn & 0x04000000) return NO;
        if (!emit) return OK;
        int size = (int)field(insn, 31, 30);
        getReg64(a, RCX, rm, 0);
        extendReg(a, (int)field(insn, 15, 13), field(insn, 12, 12) ? size : 0);
        getReg64(a, RAX, rn, 1);
        alu(a, 1, ALU_ADD, RAX, RCX);
        loadStore(a, size, (int)field(insn, 23, 22), rd);
        return OK;
    }
    case G_LDR_LITERAL: {
        if (insn & 0x04000000) return NO;
        if (!emit) return OK;
        int opc = (int)field(insn, 31, 30);
        if (opc == 3) return OK;                              // prfm
        movImm(a, RAX, pc + (uint64_t)(sext(field(insn, 23, 5), 19) << 2));
        if (opc == 0) loadStore(a, 2, 1, rd);
        else if (opc == 1) loadStore(a, 3, 1, rd);
        else loadStore(a, 2, 2, rd);
        return OK;
    }
    case G_LDP: {
        if (insn & 0x04000000) return NO;
        if (!emit) return OK;
        int opc = (int)field(insn, 31, 30), mode = (int)field(insn, 24, 23), isLoad = (int)field(insn, 22, 22);
        int rt2 = (int)field(insn, 14, 10), size = opc == 2 ? 3 : 2, bytes = 1 << size;
        int32_t offset = (int32_t)(sext(field(insn, 21, 15), 7) * bytes);
        getReg64(a, RDX, rn, 1);
        movRR(a, 1, RAX, RDX);
        if (mode != 1) aluImm(a, 1, ALU_ADD, RAX, offset);
        if (isLoad) {
            if (size == 3) {
                opRM(a, 1, 0, 0x8b, -1, RCX, RAX, 0);         // mov rcx, [rax]
                opRM(a, 1, 0, 0x8b, -1, RSI, RAX, 8);         // mov rsi, [rax + 8]
            } else if (opc == 1) {                            // ldpsw
                opRM(a, 1, 0, 0x63, -1, RCX, RAX, 0);
                opRM(a, 1, 0, 0x63, -1, RSI, RAX, 4);
            } else {
                opRM(a, 0, 0, 0x8b, -1, RCX, RAX, 0);
                opRM(a, 0, 0, 0x8b, -1, RSI, RAX, 4);
            }
            setReg64(a, RCX, rd, 0);
            setReg64(a, RSI, rt2, 0);
        } else {
            getReg64(a, RCX, rd, 0);
            getReg64(a, RSI, rt2, 0);
            opRM(a, size == 3, 0, 0x89, -1, RCX, RAX, 0);
            opRM(a, size == 3, 0, 0x89, -1, RSI, RAX, bytes);
        }
        if (mode == 1 || mode == 3) {
            aluImm(a, 1, ALU_ADD, RDX, offset);
            setReg64(a, RDX, rn, 1);
        }
        return OK;
    }
    default:
        return NO;
    }
}

int jitTranslatable(uint32_t insn, uint64_t pc) { return translate(NULL, pc, insn, 0) != NO; }

// ------------------------------------------------------------ blocks

#define CODE_SIZE (16u << 20)        // room for translated code; when full, start over
#define BLOCK_MAX 128                // instructions per block at most
#define TABLE_BITS 18
#define TABLE_SIZE (1u << TABLE_BITS)
#define NOT_TRANSLATED ((JitFn)(uintptr_t)1)   // a table entry: the instruction there is the interpreter's

static uint8_t* code;
static size_t codeUsed;
static struct { uint64_t pc; JitFn fn; } table[TABLE_SIZE];
static uint32_t used[TABLE_SIZE];    // which table entries are in use (to clear them quickly)
static uint32_t usedCount;

#define SLOT_MULTIPLIER 0x9e3779b97f4a7c15ull
static uint32_t slotFor(uint64_t pc) { return (uint32_t)(((pc >> 2) * SLOT_MULTIPLIER) >> (64 - TABLE_BITS)); }
_Static_assert(sizeof table[0] == 16, "exitIndirect reads table entries as 16 bytes: pc, then fn");

// pc = rax: if its block is in the table (at its first slot), straight there
static void exitIndirect(Asm* a)
{
    setPc(a, RAX);
    uint8_t* tired = budgetGone(a);
    movRR(a, 1, RCX, RAX);
    shiftImm(a, 1, SH_SHR, RCX, 2);
    movImm(a, RDX, SLOT_MULTIPLIER);
    opRR(a, 1, 0x0f, 0xaf, RCX, RDX);                         // imul rcx, rdx
    shiftImm(a, 1, SH_SHR, RCX, 64 - TABLE_BITS);
    shiftImm(a, 1, SH_SHL, RCX, 4);
    movImm(a, RDX, (uint64_t)(uintptr_t)table);
    alu(a, 1, ALU_ADD, RCX, RDX);                             // rcx = &table[slot]
    opRM(a, 1, 0, 0x39, -1, RAX, RCX, 0);                     // cmp [rcx], rax: is it this pc's?
    uint8_t* other = jumpForward(a, CC_NE);
    opRM(a, 1, 0, 0x8b, -1, RCX, RCX, 8);                     // rcx = its fn
    opRR(a, 1, 0x83, -1, ALU_CMP, RCX);                       // cmp rcx, NOT_TRANSLATED
    byte(a, (uint8_t)(uintptr_t)NOT_TRANSLATED);
    uint8_t* interpreted = jumpForward(a, CC_E);
    opRR(a, 1, 0x83, -1, ALU_ADD, RCX);                       // add rcx, PROLOGUE_SIZE
    byte(a, PROLOGUE_SIZE);
    opRR(a, 0, 0xff, -1, 4, RCX);                             // jmp rcx
    landHere(a, tired);
    landHere(a, other);
    landHere(a, interpreted);
    leave(a);
}

// The 64 KB regions of ARM64 code that have translations: unmapping other
// memory (which the program's memory allocator does all the time) changes nothing
#define REGION_SHIFT 16
#define REGION_SLOTS 8192
static uint64_t regionSet[REGION_SLOTS];   // region number + 1, 0 = empty
static uint64_t regionList[REGION_SLOTS / 2];
static uint32_t regionSlot[REGION_SLOTS / 2];  // where each is in regionSet (to clear it quickly)
static uint32_t regionCount;

void jitFlush(void)
{
    for (uint32_t i = 0; i < usedCount; i++) table[used[i]].pc = 0;
    usedCount = 0;
    codeUsed = 0;
    for (uint32_t i = 0; i < regionCount; i++) regionSet[regionSlot[i]] = 0;
    regionCount = 0;
    jitFlushes++;
}

// Remembers that code from pc .. end-1 was translated; 0 if the set is full
static int addRegions(uint64_t pc, uint64_t end)
{
    for (uint64_t r = pc >> REGION_SHIFT; r <= (end - 1) >> REGION_SHIFT; r++) {
        uint32_t k = (uint32_t)((r * 0x9e3779b97f4a7c15ull) >> 51);
        while (regionSet[k] && regionSet[k] != r + 1) k = (k + 1) & (REGION_SLOTS - 1);
        if (regionSet[k]) continue;
        if (regionCount >= REGION_SLOTS / 2) return 0;
        regionSet[k] = r + 1;
        regionSlot[regionCount] = k;
        regionList[regionCount++] = r;
    }
    return 1;
}

void jitMemoryChanged(uint64_t addr, uint64_t len)
{
    if (!len) return;
    uint64_t first = addr >> REGION_SHIFT, last = (addr + len - 1) >> REGION_SHIFT;
    for (uint32_t i = 0; i < regionCount; i++)
        if (regionList[i] >= first && regionList[i] <= last) { jitFlush(); return; }
}

static JitFn translateBlock(uint64_t pc)
{
    Asm a = {code + codeUsed, code + CODE_SIZE, 0};
    uint8_t* start = a.p;
    byte(&a, 0x53);                                           // push rbx: also aligns the stack for calls
    movRR(&a, 1, RBX, RDI);                                   // mov rbx, rdi (the Cpu)
    // the body (other blocks jump here): count the instructions first, a
    // block always runs to its end
    opRM(&a, 1, 0, 0x81, -1, ALU_SUB, RBX, CPU_FIELD(jitBudget));   // cpu->jitBudget -= n
    uint8_t* budgetN = a.p;
    dword(&a, 0);
    opRM(&a, 1, 0, 0x81, -1, ALU_ADD, RBX, CPU_FIELD(executed));    // cpu->executed += n
    uint8_t* executedN = a.p;
    dword(&a, 0);
    int n = 0, ended = 0;
    uint64_t at = pc;
    while (n < BLOCK_MAX) {
        uint32_t insn;
        memcpy(&insn, (const void*)(uintptr_t)at, 4);
        int r = translate(&a, at, insn, 0);
        if (r == NO) break;
        translate(&a, at, insn, 1);
        n++;
        at += 4;
        if (r == END) { ended = 1; break; }
    }
    if (n == 0) return NOT_TRANSLATED;
    if (!ended) exitTo(&a, at);                               // on from here (the interpreter, or a block)
    if (a.full || !addRegions(pc, at + 4)) return NULL;
    memcpy(budgetN, &n, 4);
    memcpy(executedN, &n, 4);
    codeUsed = (size_t)(a.p - code + 15) & ~(size_t)15;
    jitBlocksTranslated++;
    return (JitFn)(void*)start;
}

JitFn jitBlock(uint64_t pc)
{
    uint32_t i = slotFor(pc);
    while (table[i].pc) {
        if (table[i].pc == pc) return table[i].fn == NOT_TRANSLATED ? NULL : table[i].fn;
        i = (i + 1) & (TABLE_SIZE - 1);
    }
    // not seen yet: translate it
    if (!code) {
        static int checked;
        if (!checked) {
            checked = 1;
            const char* e = getenv("ARM64EMU_JIT");
            if (e && strcmp(e, "0") == 0) jitEnabled = 0;
            else checkGroups();
        }
        if (!jitEnabled) return NULL;
        code = mmap(NULL, CODE_SIZE, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (code == MAP_FAILED) {
            code = NULL;
            jitEnabled = 0;
            fprintf(stderr, "arm64emu: no memory for the JIT: interpreting only\n");
            return NULL;
        }
    }
    if (usedCount >= TABLE_SIZE / 2 || codeUsed > CODE_SIZE - (64u << 10)) {
        jitFlush();
        i = slotFor(pc);
    }
    JitFn fn = translateBlock(pc);
    if (!fn) {                                                // out of room in the middle: start over
        jitFlush();
        i = slotFor(pc);
        fn = translateBlock(pc);
        if (!fn) fn = NOT_TRANSLATED;
    }
    table[i].pc = pc;
    table[i].fn = fn;
    used[usedCount++] = i;
    return fn == NOT_TRANSLATED ? NULL : fn;
}

void jitLink(Cpu* cpu)
{
    uint8_t* site = (uint8_t*)(uintptr_t)cpu->jitLinkSite;
    if (!site) return;
    cpu->jitLinkSite = 0;
    uint64_t flushes = jitFlushes;
    JitFn fn = jitBlock(cpu->pc);
    if (!fn || flushes != jitFlushes) return;                 // nothing to go to, or the jump is gone
    int32_t d = (int32_t)((uint8_t*)(void*)fn + PROLOGUE_SIZE - (site + 4));
    memcpy(site, &d, 4);
}
