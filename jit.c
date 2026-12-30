// jit.c: translates ARM64 code into x86-64 code, a block at a time.
//
// A block starts where the main loop is and runs up to and including the next
// branch (or up to the first instruction the JIT does not know: the
// interpreter runs that one). The translated code keeps the ARM64 registers
// where the interpreter keeps them, in the Cpu struct, so the two can take
// turns at any instruction: rbx points to the Cpu, and each instruction stores
// what it writes there. The registers used last are also kept in PC registers,
// to read them again quickly. Memory needs nothing special: ARM64 addresses are
// the PC's own (see cpu.h).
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
#include <pthread.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#include "jit.h"
#include "threads.h"

int jitEnabled = 1;
static int sseSupported;             // SSE 4.2 (any PC since 2009): floating point and SIMD as translated code
uint64_t jitInstructions, jitFlushes, jitBlocksTranslated;
uint64_t jitTranslateNs;              // time spent translating (only counted while profiling)

// ------------------------------------------------------------ the interpreter's groups
//
// classifyInstruction() (emu.c) numbers the groups in the order it checks them.
// The ones the JIT translates, with one instruction of each to check that the
// numbers still match (see checkGroups).
enum {
    G_B = 1, G_BCOND = 2, G_CBZ = 3, G_TBZ = 4, G_BR = 5, G_RET = 6, G_SVC = 7, G_HINT = 8, G_BARRIER = 9,
    G_ADR = 21, G_ADD_IMM = 22, G_LOGIC_IMM = 23, G_MOVE_WIDE = 24, G_BITFIELD = 25, G_EXTR = 26,
    G_LOGIC_REG = 27, G_ADD_SHIFTED = 28, G_ADD_EXTENDED = 29, G_ADC = 30, G_CSEL = 31, G_CCMP = 32,
    G_TWO_SOURCE = 33, G_ONE_SOURCE = 34, G_MULTIPLY = 35, G_EXCLUSIVE = 36, G_LSE = 37,
    G_READ_TPIDR = 10, G_WRITE_TPIDR = 11,
    G_LDR_UIMM = 38, G_LDR_UNSCALED = 39, G_LDR_REG = 40, G_LDR_LITERAL = 41, G_LDP = 42,
    G_FPSIMD = 43,
};

static void checkGroups(void)
{
    static const struct { int group; uint32_t insn; } samples[] = {
        {G_B, 0x14000000}, {G_BCOND, 0x54000000}, {G_CBZ, 0x34000000}, {G_TBZ, 0x36000000},
        {G_BR, 0xd61f0000}, {G_BR, 0xd65f03c0} /* ret: br's pattern takes it too */, {G_HINT, 0xd503201f}, {G_SVC, 0xd4000021},
        {G_BARRIER, 0xd5033bbf},
        {G_ADR, 0x10000000}, {G_ADD_IMM, 0x91000000}, {G_LOGIC_IMM, 0x12000000}, {G_MOVE_WIDE, 0xd2800000},
        {G_BITFIELD, 0xd3400000}, {G_EXTR, 0x93c00000}, {G_LOGIC_REG, 0xaa0003e0}, {G_ADD_SHIFTED, 0x8b000000},
        {G_ADD_EXTENDED, 0x8b206000}, {G_CSEL, 0x9a800000}, {G_MULTIPLY, 0x9b007c00}, {G_LDR_UIMM, 0xf9400000},
        {G_LDR_UNSCALED, 0xf8400000}, {G_LDR_REG, 0xf8606800}, {G_LDR_LITERAL, 0x58000000}, {G_LDP, 0xa9400000},
        {G_READ_TPIDR, 0xd53bd040}, {G_WRITE_TPIDR, 0xd51bd040}, {G_ADC, 0x9a000000}, {G_CCMP, 0xfa400000},
        {G_TWO_SOURCE, 0x9ac02000}, {G_ONE_SOURCE, 0xdac01000}, {G_EXCLUSIVE, 0xc85f7c00}, {G_LSE, 0xf8200000},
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

#define X_SLOTS 5                    // rbp, r12-r15: copies of ARM64 general registers
#define V_SLOTS 12                   // xmm4-xmm15: copies of v registers

typedef struct {
    uint8_t* p;
    uint8_t* end;
    int full;            // ran out of room: the block is thrown away
    // Register copies: which ARM64 register each PC register holds (its number + 1, 0 = none)
    uint8_t x[X_SLOTS], v[V_SLOTS];
    uint32_t xUsed[X_SLOTS], vUsed[V_SLOTS], clock;      // when each was last used
    int hostFlags;       // the x86 flags hold the last instruction's condition flags (FLAGS_...)
    int room;            // how many instructions can still follow this one in the block
} Asm;

enum { RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8, R9, R10, R11, R12, R13, R14, R15 };
// x86 condition codes (the low nibble of jcc / setcc / cmovcc)
enum { CC_O = 0, CC_NO = 1, CC_B = 2, CC_AE = 3, CC_E = 4, CC_NE = 5, CC_BE = 6, CC_A = 7, CC_S = 8, CC_NS = 9,
       CC_P = 10, CC_NP = 11, CC_GE = 13, CC_G = 15 };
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

// ---- copies of ARM64 registers in PC registers
//
// Within a block, the registers used last also stay in PC registers, so reading
// one again needs no memory access. Every write goes to the Cpu struct as well:
// it is always right, a block can end (or call C code) at any instruction, and
// a block starts with no copies. C code that changes an ARM64 register must be
// followed by forgetX / forgetV.

static const uint8_t xSlotReg[X_SLOTS] = {RBP, R12, R13, R14, R15};   // a called C function keeps these
#define SP_ID 32                                                      // sp, where 31 is the zero register

static int32_t xOffset(int id) { return id == SP_ID ? CPU_FIELD(sp) : CPU_X(id); }

static int oldest(const uint32_t* usedAt, int n)
{
    int best = 0;
    for (int i = 1; i < n; i++) if (usedAt[i] < usedAt[best]) best = i;
    return best;
}

// The PC register that holds (or from now on will hold) an ARM64 register
static int xSlot(Asm* a, int id, int* hit)
{
    int i = 0;
    while (i < X_SLOTS && a->x[i] != id + 1) i++;
    *hit = i < X_SLOTS;
    if (!*hit) { i = oldest(a->xUsed, X_SLOTS); a->x[i] = (uint8_t)(id + 1); }
    a->xUsed[i] = ++a->clock;
    return xSlotReg[i];
}
static void forgetX(Asm* a, int id)
{
    for (int i = 0; i < X_SLOTS; i++) if (a->x[i] == id + 1) { a->x[i] = 0; a->xUsed[i] = 0; }
}

// A PC register with the ARM64 register's value, to read only (31: sp if isSp;
// the zero register is put into scratch). Never touches the flags.
static int readReg(Asm* a, int scratch, int r, int isSp)
{
    if (r == 31 && !isSp) { movImm(a, scratch, 0); return scratch; }
    int hit, id = r == 31 ? SP_ID : r, slot = xSlot(a, id, &hit);
    if (!hit) opRM(a, 1, 0, 0x8b, -1, slot, RBX, xOffset(id));
    return slot;
}

// host register = ARM64 register (31: sp if isSp, else the zero register)
static void getReg64(Asm* a, int host, int r, int isSp)
{
    int slot = readReg(a, host, r, isSp);
    if (slot != host) movRR(a, 1, host, slot);
}

// ARM64 register = host register (31: sp if isSp, else nowhere)
static void setReg64(Asm* a, int host, int r, int isSp)
{
    if (r == 31 && !isSp) return;
    int hit, id = r == 31 ? SP_ID : r, slot = xSlot(a, id, &hit);
    movRR(a, 1, slot, host);
    opRM(a, 1, 0, 0x89, -1, host, RBX, xOffset(id));
}

// ---- condition flags
//
// cpu->n, z, c, v are ints that are always 0 or 1, so writing and reading their
// lowest byte is enough. Two things make compares cheap:
//   - a branch or csel right after a compare uses the x86 flags themselves
//     (condCode)
//   - the flags are not written to the Cpu at all when the code that follows
//     sets them again before anything reads them (flagsLive)

enum { FLAGS_NONE, FLAGS_SUB, FLAGS_ADD, FLAGS_LOGIC, FLAGS_FP };   // which instruction set the x86 flags

// The x86 condition for an ARM64 one, or -1 if there is no single one
static int condCode(int hostFlags, int cond)
{
    int cc = -1;
    if (hostFlags == FLAGS_FP) {                              // ucomiss/ucomisd: unordered sets ZF, PF and CF
        switch (cond >> 1) {
        case 3: cc = CC_P; break;                             // vs: unordered
        case 5: cc = CC_AE; break;                            // ge
        case 6: cc = CC_A; break;                             // gt
        default: break;
        }
    } else if (hostFlags != FLAGS_NONE) {
        switch (cond >> 1) {
        case 0: cc = CC_E; break;                             // eq
        case 1: cc = hostFlags == FLAGS_SUB ? CC_AE : CC_B; break;        // hs (ARM's carry of a subtraction: inverted)
        case 2: cc = CC_S; break;                             // mi
        case 3: cc = CC_O; break;                             // vs
        case 4: cc = hostFlags == FLAGS_SUB ? CC_A : -1; break;           // hi
        case 5: cc = CC_GE; break;                            // ge
        case 6: cc = CC_G; break;                             // gt
        default: break;
        }
    }
    return cc < 0 ? -1 : cc ^ (cond & 1);                     // both number the opposite condition next to it
}

static int isFcsel(uint32_t insn) { return (insn & 0xffa00c00) == 0x1e200c00; }   // float or double

static int64_t sext(uint64_t v, int width) { return (int64_t)(v << (64 - width)) >> (64 - width); }
static uint32_t field(uint32_t insn, int hi, int lo) { return (insn >> lo) & ((1u << (hi - lo + 1)) - 1); }

// Whether the code from pc on may read the condition flags set before it. Looks
// only at the 4 KB page of `origin` (code that is there for sure); "yes" when
// in doubt. hostFlags/room: a branch or csel that directly follows uses the
// x86 flags, not the ones in the Cpu.
static int flagsLive(uint64_t origin, uint64_t pc, int hostFlags, int room, int depth)
{
    for (int i = 0; i < 24; i++, pc += 4) {
        if ((pc ^ origin) >> 12) return 1;
        uint32_t insn;
        memcpy(&insn, (const void*)(uintptr_t)pc, 4);
        int group = classifyInstruction(insn);
        if (i >= room) hostFlags = FLAGS_NONE;
        switch (group) {
        case G_BCOND:
            if (condCode(hostFlags, (int)(insn & 15)) < 0 || depth >= 3) return 1;
            return flagsLive(origin, pc + 4, 0, 0, depth + 1) ||
                   flagsLive(origin, pc + (uint64_t)(sext(field(insn, 23, 5), 19) << 2), 0, 0, depth + 1);
        case G_CSEL:
            if (condCode(hostFlags, (int)field(insn, 15, 12)) < 0) return 1;
            continue;                                         // and the x86 flags are still there after it
        case G_B:
            if (insn & 0x80000000) return 1;
            pc += (uint64_t)(sext(field(insn, 25, 0), 26) << 2) - 4;
            break;
        case G_CBZ: case G_TBZ: {
            if (depth >= 3) return 1;
            int64_t offset = group == G_CBZ ? sext(field(insn, 23, 5), 19) : sext(field(insn, 18, 5), 14);
            return flagsLive(origin, pc + 4, 0, 0, depth + 1) || flagsLive(origin, pc + (uint64_t)(offset << 2), 0, 0, depth + 1);
        }
        case G_ADD_IMM: case G_ADD_SHIFTED: case G_ADD_EXTENDED:
            if (insn & 0x20000000) return 0;                  // sets all four
            break;
        case G_LOGIC_IMM: case G_LOGIC_REG:
            if (field(insn, 30, 29) == 3) return 0;
            break;
        case G_HINT: case G_BARRIER: case G_READ_TPIDR: case G_WRITE_TPIDR: case G_ADR: case G_MOVE_WIDE: case G_BITFIELD:
        case G_EXTR: case G_TWO_SOURCE: case G_ONE_SOURCE: case G_MULTIPLY: case G_EXCLUSIVE: case G_LSE:
        case G_LDR_UIMM: case G_LDR_UNSCALED: case G_LDR_REG: case G_LDR_LITERAL: case G_LDP:
            break;
        case G_FPSIMD:
            if (isFcsel(insn)) {
                if (condCode(hostFlags, (int)field(insn, 15, 12)) < 0) return 1;
                continue;
            }
            if ((insn & 0xff20fc07) == 0x1e202000) return 0;  // fcmp
            if ((insn & 0xff200400) == 0x1e200400) return 1;  // fccmp, fcsel
            break;
        default: return 1;                                    // ccmp, adc (they read them); calls, returns, unknown
        }
        hostFlags = FLAGS_NONE;
    }
    return 1;
}

// After an x86 add/sub/and that did what the ARM64 instruction at pc does:
// its condition flags (kind: FLAGS_SUB, _ADD or _LOGIC). Keeps the x86 flags.
static void storeFlags(Asm* a, int kind, uint64_t pc)
{
    static const int fields[4] = {offsetof(Cpu, n), offsetof(Cpu, z), offsetof(Cpu, c), offsetof(Cpu, v)};
    int codes[4] = {CC_S, CC_E, kind == FLAGS_SUB ? CC_AE : CC_B, CC_O};
    a->hostFlags = kind;
    if (!flagsLive(pc, pc + 4, kind, a->room, 0)) return;
    for (int i = 0; i < 4; i++) opRM(a, 0, 0, 0x0f, 0x90 + codes[i], 0, RBX, fields[i]);   // setcc [cpu->flag]
}

// eax = 1 if the condition holds (as conditionHolds() in emu.c), else 0
static void condition(Asm* a, int cond)
{
#define LOAD(f) opRM(a, 0, 0, 0x0f, 0xb6, RAX, RBX, CPU_FIELD(f))   // movzx eax, byte [cpu->f]
#define WITH(op, f) opRM(a, 0, 0, op, -1, RAX, RBX, CPU_FIELD(f))   // op al, [cpu->f]
    switch (cond >> 1) {
    case 0: LOAD(z); break;
    case 1: LOAD(c); break;
    case 2: LOAD(n); break;
    case 3: LOAD(v); break;
    case 4: LOAD(z); aluImm(a, 0, ALU_XOR, RAX, 1); WITH(0x22, c); break;                // c && !z
    case 5: LOAD(n); WITH(0x32, v); aluImm(a, 0, ALU_XOR, RAX, 1); break;                // n == v
    case 6: LOAD(n); WITH(0x32, v); WITH(0x0a, z); aluImm(a, 0, ALU_XOR, RAX, 1); break; // n == v && !z
    default: movImm(a, RAX, 1); break;
    }
    if ((cond & 1) && cond != 15) aluImm(a, 0, ALU_XOR, RAX, 1);
#undef LOAD
#undef WITH
}

// The x86 condition to use for an ARM64 one: from the x86 flags if they still
// hold it (hostFlags), else worked out from the Cpu's (uses eax)
static int testCondition(Asm* a, int hostFlags, int cond)
{
    int cc = condCode(hostFlags, cond);
    if (cc >= 0) return cc;
    condition(a, cond);
    testRR(a, 0, RAX, RAX);
    return CC_NE;
}

static void setPc(Asm* a, int host) { opRM(a, 1, 0, 0x89, -1, host, RBX, CPU_FIELD(pc)); }

// ---- leaving a block
//
// Every block starts with the same bytes (save the registers it uses, rbx = the
// Cpu): a jump from another block goes past them, to the block's body.
#define PROLOGUE_SIZE 17

static void prologue(Asm* a)
{
    byte(a, 0x53); byte(a, 0x55);                             // push rbx, rbp
    for (int r = 4; r < 8; r++) { byte(a, 0x41); byte(a, (uint8_t)(0x50 + r)); }   // push r12-r15
    opRR(a, 1, 0x83, -1, ALU_SUB, RSP); byte(a, 8);           // aligns the stack for calls
    movRR(a, 1, RBX, RDI);
}
static void leave(Asm* a)                    // back to the main loop
{
    alu(a, 0, ALU_XOR, RAX, RAX);
    opRR(a, 1, 0x83, -1, ALU_ADD, RSP); byte(a, 8);
    for (int r = 7; r >= 4; r--) { byte(a, 0x41); byte(a, (uint8_t)(0x58 + r)); }
    byte(a, 0x5d); byte(a, 0x5b);                             // pop rbp, rbx
    byte(a, 0xc3);                                            // ret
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
    // jitLink changes the jump while other threads may be running it: its
    // distance (4 bytes) must lie within 8 aligned bytes to change in one piece
    switch (((uintptr_t)a->p + 1) & 7) {
    case 5: byte(a, 0x0f); byte(a, 0x1f); byte(a, 0x00); break;   // nop, 3 bytes
    case 6: byte(a, 0x66); byte(a, 0x90); break;                  // nop, 2 bytes
    case 7: byte(a, 0x90); break;                                 // nop
    default: break;
    }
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
static void jitAtomic(Cpu* cpu, uint32_t insn, uint64_t pc)
{
    cpu->pc = pc;
    executeAtomic(cpu, insn);
}
// Calls one of the two for this instruction. Forgets the register copies the
// instruction can change: its register fields, and all v registers (a C
// function may use every xmm register).
static void callC(Asm* a, void (*fn)(Cpu*, uint32_t, uint64_t), uint32_t insn, uint64_t pc)
{
    movRR(a, 1, RDI, RBX);                                    // the Cpu
    movImm(a, RSI, insn);
    movImm(a, RDX, pc);
    movImm(a, RAX, (uint64_t)(uintptr_t)fn);
    opRR(a, 0, 0xff, -1, 2, RAX);                             // call rax (the stack is aligned: see prologue)
    int rd = (int)(insn & 31), rn = (int)((insn >> 5) & 31), rt2 = (int)((insn >> 10) & 31), rs = (int)((insn >> 16) & 31);
    forgetX(a, rd); forgetX(a, rd + 1); forgetX(a, rn); forgetX(a, rt2); forgetX(a, rs); forgetX(a, rs + 1);
    forgetX(a, SP_ID);
    memset(a->v, 0, sizeof a->v);
    memset(a->vUsed, 0, sizeof a->vUsed);
}

static void jitHostCall(Cpu* cpu, uint32_t insn, uint64_t pc)
{
    cpu->pc = pc + 4;
    hostCallQuick(cpu, (int)field(insn, 20, 5) - 1);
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

// A load or store at [base + disp], as loadStore() in emu.c (opc 0: store,
// 1: load, 2: load sign-extended to 64 bits, 3: to 32 bits). Uses rcx.
static void loadStore(Asm* a, int size, int opc, int rt, int base, int32_t disp)
{
    if (opc == 0) {
        // (bytes need rcx: without a REX prefix, rbp's number would mean ch)
        int v = size == 0 ? (getReg64(a, RCX, rt, 0), RCX) : readReg(a, RCX, rt, 0);
        opRM(a, size == 3, size == 1, size == 0 ? 0x88 : 0x89, -1, v, base, disp);
        return;
    }
    if (size == 3 && opc >= 2) return;                        // prfm: a hint, nothing to do
    switch (size * 4 + opc) {
    case 0 * 4 + 1: opRM(a, 0, 0, 0x0f, 0xb6, RCX, base, disp); break;   // movzx ecx, byte
    case 0 * 4 + 2: opRM(a, 1, 0, 0x0f, 0xbe, RCX, base, disp); break;   // movsx rcx, byte
    case 0 * 4 + 3: opRM(a, 0, 0, 0x0f, 0xbe, RCX, base, disp); break;   // movsx ecx, byte
    case 1 * 4 + 1: opRM(a, 0, 0, 0x0f, 0xb7, RCX, base, disp); break;   // movzx ecx, word
    case 1 * 4 + 2: opRM(a, 1, 0, 0x0f, 0xbf, RCX, base, disp); break;   // movsx rcx, word
    case 1 * 4 + 3: opRM(a, 0, 0, 0x0f, 0xbf, RCX, base, disp); break;   // movsx ecx, word
    case 2 * 4 + 2: opRM(a, 1, 0, 0x63, -1, RCX, base, disp); break;     // movsxd rcx, dword
    case 2 * 4 + 1: case 2 * 4 + 3: opRM(a, 0, 0, 0x8b, -1, RCX, base, disp); break;   // mov ecx
    default: opRM(a, 1, 0, 0x8b, -1, RCX, base, disp); break;            // mov rcx
    }
    setReg64(a, RCX, rt, 0);
}

// ------------------------------------------------------------ one instruction

enum { NO = 0, OK = 1, END = 2 };   // cannot translate / translated / translated and it ends the block

// ------------------------------------------------------------ floating point and SIMD
//
// The common instructions, as SSE code (up to SSE 4.2). The PC follows the same
// IEEE 754 rules, so the results are the interpreter's, bit for bit. xmm0-xmm3
// are scratch; xmm4-xmm15 hold copies of v registers, like the ones of the
// general registers: writes go to the Cpu too.

#define CPU_V(n) ((int32_t)(offsetof(Cpu, vr) + 16 * (n)))
enum { PNONE = 0, P66 = 0x66, PF2 = 0xf2, PF3 = 0xf3 };       // an SSE instruction's prefix byte

// op: the opcode after 0f; 0x38xx and 0x3axx are the three-byte ones
static void sseOpcode(Asm* a, int op)
{
    byte(a, 0x0f);
    if (op > 0xff) byte(a, (uint8_t)(op >> 8));
    byte(a, (uint8_t)op);
}
static void sse(Asm* a, int prefix, int op, int reg, int rm)  // op reg, rm (both registers)
{
    if (prefix) byte(a, (uint8_t)prefix);
    rex(a, 0, reg, rm);
    sseOpcode(a, op);
    byte(a, (uint8_t)(0xc0 | ((reg & 7) << 3) | (rm & 7)));
}
static void sseW(Asm* a, int prefix, int op, int reg, int rm, int w)   // w: the general register in it is 64 bits
{
    byte(a, (uint8_t)prefix);
    rex(a, w, reg, rm);
    sseOpcode(a, op);
    byte(a, (uint8_t)(0xc0 | ((reg & 7) << 3) | (rm & 7)));
}
static void sseImm(Asm* a, int prefix, int op, int reg, int rm, int imm) { sse(a, prefix, op, reg, rm); byte(a, (uint8_t)imm); }
static void sseMem(Asm* a, int prefix, int op, int reg, int base, int32_t disp)
{
    if (prefix) byte(a, (uint8_t)prefix);
    opRM(a, 0, 0, 0x0f, op, reg, base, disp);
}

static int vSlot(Asm* a, int r, int* hit)
{
    int i = 0;
    while (i < V_SLOTS && a->v[i] != r + 1) i++;
    *hit = i < V_SLOTS;
    if (!*hit) { i = oldest(a->vUsed, V_SLOTS); a->v[i] = (uint8_t)(r + 1); }
    a->vUsed[i] = ++a->clock;
    return 4 + i;
}
static int readV(Asm* a, int r)                              // an xmm register with v<r>, to read only
{
    int hit, slot = vSlot(a, r, &hit);
    if (!hit) sseMem(a, PNONE, 0x10, slot, RBX, CPU_V(r));    // movups
    return slot;
}
static void getV(Asm* a, int host, int r) { sse(a, PNONE, 0x28, host, readV(a, r)); }   // movaps
static void setV(Asm* a, int host, int r)
{
    int hit, slot = vSlot(a, r, &hit);
    sse(a, PNONE, 0x28, slot, host);
    sseMem(a, PNONE, 0x11, host, RBX, CPU_V(r));
}
// Clears all but the lowest 4 or 8 bytes (16: nothing)
static void keepLow(Asm* a, int host, int bytes)
{
    if (bytes == 8) sse(a, PF3, 0x7e, host, host);            // movq
    else if (bytes == 4) sseImm(a, P66, 0x3a21, host, host, 0x0e);   // insertps, clearing lanes 1-3
}
static void setVLow(Asm* a, int host, int r, int bytes) { keepLow(a, host, bytes); setV(a, host, r); }

static void allOnes(Asm* a, int host) { sse(a, P66, 0x76, host, host); }   // pcmpeqd with itself
static void gprToXmm(Asm* a, int xmm, int gpr, int w) { sseW(a, P66, 0x6e, xmm, gpr, w); }   // movd / movq
static void constant(Asm* a, int host, uint64_t lo, int both)  // both: in the upper half too
{
    if (!lo) { sse(a, PNONE, 0x57, host, host); return; }     // xorps
    movImm(a, RAX, lo);
    gprToXmm(a, host, RAX, 1);
    if (both) sse(a, P66, 0x6c, host, host);                  // punpcklqdq
}

// rax = lane `index` of an xmm register (size 0-3: bytes ... doublewords), zero-extended
static void laneToRax(Asm* a, int xmm, int size, int index)
{
    if (size == 1) { sse(a, P66, 0xc5, RAX, xmm); byte(a, (uint8_t)index); }   // pextrw
    else { sseW(a, P66, size == 0 ? 0x3a14 : 0x3a16, xmm, RAX, size == 3); byte(a, (uint8_t)index); }
}
static void raxToLane(Asm* a, int xmm, int size, int index)
{
    static const int ops[4] = {0x3a20, 0xc4, 0x3a22, 0x3a22};
    sseW(a, P66, ops[size], xmm, RAX, size == 3);             // pinsrb/w/d/q
    byte(a, (uint8_t)index);
}
static void raxToAllLanes(Asm* a, int xmm, int size)
{
    if (size == 0) { opRR(a, 0, 0x0f, 0xb6, RAX, RAX); opRR(a, 0, 0x69, -1, RAX, RAX); dword(a, 0x01010101); }   // imul eax, eax, ...
    if (size == 1) { opRR(a, 0, 0x0f, 0xb7, RAX, RAX); opRR(a, 0, 0x69, -1, RAX, RAX); dword(a, 0x00010001); }
    gprToXmm(a, xmm, RAX, size == 3);
    sseImm(a, P66, 0x70, xmm, xmm, size == 3 ? 0x44 : 0);     // pshufd
}

// A load or store of 1 << lg bytes of v<rt> at [base + disp]
static void loadStoreV(Asm* a, int lg, int isLoad, int rt, int base, int32_t disp)
{
    if (isLoad) {                                             // clears the rest of the register
        switch (lg) {
        case 4: sseMem(a, PNONE, 0x10, 0, base, disp); break;
        case 3: sseMem(a, PF3, 0x7e, 0, base, disp); break;
        case 2: sseMem(a, PF3, 0x10, 0, base, disp); break;
        default: opRM(a, 0, 0, 0x0f, lg ? 0xb7 : 0xb6, RCX, base, disp); gprToXmm(a, 0, RCX, 0); break;
        }
        setV(a, 0, rt);
        return;
    }
    int v = readV(a, rt);
    switch (lg) {
    case 4: sseMem(a, PNONE, 0x11, v, base, disp); break;
    case 3: sseMem(a, P66, 0xd6, v, base, disp); break;
    case 2: sseMem(a, PF3, 0x11, v, base, disp); break;
    default:
        sseW(a, P66, 0x7e, v, RCX, 0);                        // movd ecx, v
        opRM(a, 0, lg == 1, lg ? 0x89 : 0x88, -1, RCX, base, disp);
        break;
    }
}

static int translateFpLoadStore(Asm* a, uint64_t pc, uint32_t insn, int group)
{
    int rt = (int)field(insn, 4, 0), rn = (int)field(insn, 9, 5), isLoad = (int)field(insn, 22, 22);
    int lg = (int)field(insn, 31, 30);
    if (group <= G_LDR_REG && (insn & 0x00800000)) { if (lg) return NO; lg = 4; }
    switch (group) {
    case G_LDR_UIMM:
        loadStoreV(a, lg, isLoad, rt, readReg(a, RAX, rn, 1), (int32_t)(field(insn, 21, 10) << lg));
        return OK;
    case G_LDR_UNSCALED: {
        int mode = (int)field(insn, 11, 10);
        int32_t offset = (int32_t)sext(field(insn, 20, 12), 9);
        if (mode == 2) return NO;
        getReg64(a, RDX, rn, 1);
        loadStoreV(a, lg, isLoad, rt, RDX, mode == 1 ? 0 : offset);
        if (mode) { aluImm(a, 1, ALU_ADD, RDX, offset); setReg64(a, RDX, rn, 1); }
        return OK;
    }
    case G_LDR_REG: {
        int option = (int)field(insn, 15, 13);
        if (!(option & 2)) return NO;
        getReg64(a, RCX, (int)field(insn, 20, 16), 0);
        extendReg(a, option, field(insn, 12, 12) ? lg : 0);
        getReg64(a, RAX, rn, 1);
        alu(a, 1, ALU_ADD, RAX, RCX);
        loadStoreV(a, lg, isLoad, rt, RAX, 0);
        return OK;
    }
    case G_LDR_LITERAL:
        if (lg == 3) return NO;
        movImm(a, RAX, pc + (uint64_t)(sext(field(insn, 23, 5), 19) << 2));
        loadStoreV(a, 2 + lg, 1, rt, RAX, 0);
        return OK;
    default: {                                                // ldp, stp
        if (lg == 3) return NO;
        int mode = (int)field(insn, 24, 23);
        int32_t bytes = 4 << lg, offset = (int32_t)sext(field(insn, 21, 15), 7) * bytes;
        getReg64(a, RDX, rn, 1);
        loadStoreV(a, 2 + lg, isLoad, rt, RDX, mode == 1 ? 0 : offset);
        loadStoreV(a, 2 + lg, isLoad, (int)field(insn, 14, 10), RDX, (mode == 1 ? 0 : offset) + bytes);
        if (mode == 1 || mode == 3) { aluImm(a, 1, ALU_ADD, RDX, offset); setReg64(a, RDX, rn, 1); }
        return OK;
    }
    }
}

// One float or double in a register
static int translateScalarFp(Asm* a, uint64_t pc, uint32_t insn, int hostFlags)
{
    int rd = (int)field(insn, 4, 0), rn = (int)field(insn, 9, 5), rm = (int)field(insn, 20, 16);
    int type = (int)field(insn, 23, 22), sf = (int)(insn >> 31);

    if ((insn & 0x7f20fc00) == 0x1e200000) {                  // to and from general registers
        int rmode = (int)field(insn, 20, 19), opcode = (int)field(insn, 18, 16);
        if (type == 2 && rmode == 1 && opcode >= 6 && sf) {   // fmov x, v.d[1] / fmov v.d[1], x
            if (opcode == 6) { laneToRax(a, readV(a, rn), 3, 1); setReg64(a, RAX, rd, 0); }
            else { getReg64(a, RAX, rn, 0); getV(a, 0, rd); raxToLane(a, 0, 3, 1); setV(a, 0, rd); }
            return OK;
        }
        if (type > 1) return NO;
        if (opcode >= 6) {                                    // fmov
            if (rmode || sf != type) return NO;
            if (opcode == 6) { sseW(a, P66, 0x7e, readV(a, rn), RAX, sf); setReg64(a, RAX, rd, 0); }
            else { gprToXmm(a, 0, readReg(a, RAX, rn, 0), sf); setV(a, 0, rd); }
            return OK;
        }
        int scalar = type ? PF2 : PF3;
        if (rmode == 0 && (opcode == 2 || opcode == 3)) {     // scvtf, ucvtf
            if (opcode == 3 && sf) return NO;
            int r = readReg(a, RAX, rn, 0);
            if (opcode == 3) { movRR(a, 0, RAX, r); r = RAX; }   // an unsigned word: a positive 64-bit number
            sse(a, PNONE, 0x57, 0, 0);
            sseW(a, scalar, 0x2a, 0, r, sf || opcode == 3);   // cvtsi2ss/sd
            setV(a, 0, rd);
            return OK;
        }
        if (opcode > 1) return NO;
        int v = readV(a, rn);                                 // fcvtns/ps/ms/zs and the unsigned ones
        if (rmode != 3) {
            static const int modes[3] = {8, 10, 9};           // nearest, up, down
            sseImm(a, P66, type ? 0x3a0b : 0x3a0a, 0, v, modes[rmode]);   // roundss/sd
            v = 0;
        }
        sseW(a, scalar, 0x2c, RAX, v, sf || opcode == 1);     // cvttss2si/cvttsd2si
        // NaN and what does not fit give the smallest number: the interpreter then works out ARM's answer
        uint8_t* fits;
        if (opcode == 0) {
            opRR(a, sf, 0x83, -1, ALU_CMP, RAX); byte(a, 1);  // overflows for the smallest number only
            fits = jumpForward(a, CC_NO);
        } else if (sf) {
            testRR(a, 1, RAX, RAX);
            fits = jumpForward(a, CC_NS);
        } else {
            movRR(a, 0, RCX, RAX);
            alu(a, 1, ALU_CMP, RCX, RAX);
            fits = jumpForward(a, CC_E);
        }
        callC(a, jitFpSimd, insn, pc);
        if (rd != 31) opRM(a, 1, 0, 0x8b, -1, RAX, RBX, CPU_X(rd));
        landHere(a, fits);
        setReg64(a, RAX, rd, 0);
        return OK;
    }
    if (type > 1) return NO;
    int bytes = type ? 8 : 4, scalar = type ? PF2 : PF3, packed = type ? P66 : PNONE;
    uint64_t sign = type ? 1ull << 63 : 1ull << 31;

    if ((insn & 0xff207c00) == 0x1e204000) {                  // one source
        int opcode = (int)field(insn, 20, 15);
        switch (opcode) {
        case 0: getV(a, 0, rn); break;                        // fmov
        case 1: constant(a, 0, sign - 1, 0); sse(a, PNONE, 0x54, 0, readV(a, rn)); break;   // fabs: andps
        case 2: constant(a, 0, sign, 0); sse(a, PNONE, 0x57, 0, readV(a, rn)); break;       // fneg: xorps
        case 3: sse(a, scalar, 0x51, 0, readV(a, rn)); break;  // fsqrt
        case 4: case 5:                                       // fcvt between float and double
            if (opcode == 4 + type) return NO;
            opcode = readV(a, rn);
            sse(a, scalar, 0x5a, 0, opcode);
            bytes = 12 - bytes;
            break;
        case 8: case 9: case 10: case 11: case 14: case 15: { // frintn/p/m/z/x/i
            static const int modes[8] = {8, 10, 9, 11, 0, 0, 8, 8};
            sseImm(a, P66, type ? 0x3a0b : 0x3a0a, 0, readV(a, rn), modes[opcode - 8]);
            break;
        }
        default: return NO;
        }
        setVLow(a, 0, rd, bytes);
        return OK;
    }
    if ((insn & 0xff20fc07) == 0x1e202000) {                  // fcmp, fcmpe
        int x = readV(a, rn), y = 1;
        if (insn & 8) sse(a, PNONE, 0x57, 1, 1);              // against 0.0
        else y = readV(a, rm);
        sse(a, packed, 0x2e, x, y);                           // ucomiss/ucomisd
        a->hostFlags = FLAGS_FP;
        if (!flagsLive(pc, pc + 4, FLAGS_FP, a->room, 0)) return OK;
        // unordered: ZF = PF = CF = 1 and ARM's c, v; else less: CF (n), equal: ZF (z, c), greater: none (c)
        static const int regs[5] = {RAX, RDX, RCX, R8, R9}, codes[5] = {CC_P, CC_NP, CC_B, CC_E, CC_AE};
        for (int i = 0; i < 5; i++) opRR(a, 0, 0x0f, 0x90 + codes[i], 0, regs[i]);
        opRR(a, 0, 0x20, -1, RDX, RCX);                       // and cl, dl
        opRR(a, 0, 0x20, -1, RDX, R8);
        opRR(a, 0, 0x08, -1, RAX, R9);                        // or r9b, al
        opRM(a, 0, 0, 0x88, -1, RCX, RBX, CPU_FIELD(n));
        opRM(a, 0, 0, 0x88, -1, R8, RBX, CPU_FIELD(z));
        opRM(a, 0, 0, 0x88, -1, R9, RBX, CPU_FIELD(c));
        opRM(a, 0, 0, 0x88, -1, RAX, RBX, CPU_FIELD(v));
        sse(a, packed, 0x2e, x, y);                           // the flags again, for a branch that follows
        return OK;
    }
    if ((insn & 0xff201fe0) == 0x1e201000) {                  // fmov d0, #1.5
        uint64_t imm8 = field(insn, 20, 13), b = (imm8 >> 6) & 1;
        uint64_t v = type ? ((imm8 >> 7) << 63) | ((b ? 0x0ffull : 0x100ull) << 54) | ((imm8 & 63) << 48)
                          : ((imm8 >> 7) << 31) | ((b ? 0x1full : 0x20ull) << 25) | ((imm8 & 63) << 19);
        constant(a, 0, v, 0);
        setV(a, 0, rd);
        return OK;
    }
    if (isFcsel(insn)) {
        int cond = (int)field(insn, 15, 12), yes = readV(a, rn);
        getV(a, 0, rm);
        if (condCode(hostFlags, cond) >= 0) a->hostFlags = hostFlags;
        uint8_t* no = jumpForward(a, testCondition(a, hostFlags, cond) ^ 1);
        sse(a, PNONE, 0x28, 0, yes);
        landHere(a, no);
        setVLow(a, 0, rd, bytes);
        return OK;
    }
    if ((insn & 0xff200c00) == 0x1e200800) {                  // two sources
        static const int ops[4] = {0x59, 0x5e, 0x58, 0x5c};   // fmul, fdiv, fadd, fsub
        int opcode = (int)field(insn, 15, 12);
        if (opcode > 3 && opcode != 8) return NO;
        int y = readV(a, rm);
        getV(a, 0, rn);
        sse(a, scalar, ops[opcode & 3], 0, y);
        if (opcode == 8) { constant(a, 1, sign, 0); sse(a, PNONE, 0x57, 0, 1); }   // fnmul
        setVLow(a, 0, rd, bytes);
        return OK;
    }
    return NO;
}

// Two registers in, one out, lane by lane
static int translateThreeSame(Asm* a, uint32_t insn)
{
    int q = (int)field(insn, 30, 30), u = (int)field(insn, 29, 29), size = (int)field(insn, 23, 22), opcode = (int)field(insn, 15, 11);
    int rd = (int)field(insn, 4, 0), rn = (int)field(insn, 9, 5), rm = (int)field(insn, 20, 16);
    int bytes = q ? 16 : 8;
#define N readV(a, rn)
#define M readV(a, rm)
    if (opcode >= 0x18) {                                     // floating point
        int dbl = size & 1, packed = dbl ? P66 : PNONE, op = 0, compare = -1;
        if (dbl && !q) return NO;
        switch ((u << 6) | ((size & 2) << 4) | opcode) {
        case 0x1a: op = 0x58; break;                          // fadd
        case 0x3a: op = 0x5c; break;                          // fsub
        case 0x5b: op = 0x59; break;                          // fmul
        case 0x5f: op = 0x5e; break;                          // fdiv
        case 0x1c: compare = 0; break;                        // fcmeq
        case 0x5c: compare = 2; break;                        // fcmge: m <= n
        case 0x7c: compare = 1; break;                        // fcmgt: m < n
        default: return NO;
        }
        if (compare >= 0) { getV(a, 0, rm); sseImm(a, packed, 0xc2, 0, N, compare); }
        else { getV(a, 0, rn); sse(a, packed, op, 0, M); }
        setVLow(a, 0, rd, bytes);
        return OK;
    }
    if (opcode == 0x03) {                                     // logic on the whole register
        switch ((u << 2) | size) {
        case 0: getV(a, 0, rn); sse(a, PNONE, 0x54, 0, M); break;             // and
        case 1: getV(a, 0, rm); sse(a, PNONE, 0x55, 0, N); break;             // bic: andnps
        case 2: getV(a, 0, rn); if (rm != rn) sse(a, PNONE, 0x56, 0, M); break;   // orr, mov
        case 3: allOnes(a, 0); sse(a, PNONE, 0x57, 0, M); sse(a, PNONE, 0x56, 0, N); break;   // orn
        case 4: getV(a, 0, rn); sse(a, PNONE, 0x57, 0, M); break;             // eor
        case 5:                                               // bsl: m ^ ((m ^ n) & d)
            getV(a, 0, rn); sse(a, PNONE, 0x57, 0, M); sse(a, PNONE, 0x54, 0, readV(a, rd)); sse(a, PNONE, 0x57, 0, M);
            break;
        case 6:                                               // bit: d ^ ((d ^ n) & m)
            getV(a, 0, rn); sse(a, PNONE, 0x57, 0, readV(a, rd)); sse(a, PNONE, 0x54, 0, M); sse(a, PNONE, 0x57, 0, readV(a, rd));
            break;
        default:                                              // bif: d ^ ((d ^ n) & ~m)
            getV(a, 1, rn); sse(a, PNONE, 0x57, 1, readV(a, rd)); getV(a, 0, rm); sse(a, PNONE, 0x55, 0, 1);
            sse(a, PNONE, 0x57, 0, readV(a, rd));
            break;
        }
        setVLow(a, 0, rd, bytes);
        return OK;
    }
    if (size == 3 && !q) return NO;
    static const int equal[4] = {0x74, 0x75, 0x76, 0x3829}, greater[4] = {0x64, 0x65, 0x66, 0x3837};
    static const int add[4] = {0xfc, 0xfd, 0xfe, 0xd4}, sub[4] = {0xf8, 0xf9, 0xfa, 0xfb};
    static const int smax[3] = {0x383c, 0xee, 0x383d}, umax[3] = {0xde, 0x383e, 0x383f};
    static const int smin[3] = {0x3838, 0xea, 0x3839}, umin[3] = {0xda, 0x383a, 0x383b};
    int op;
    switch ((u << 5) | opcode) {
    case 0x10: op = add[size]; break;
    case 0x30: op = sub[size]; break;
    case 0x31: op = equal[size]; break;                       // cmeq
    case 0x06: op = greater[size]; break;                     // cmgt
    case 0x0c: if (size == 3) return NO; op = smax[size]; break;
    case 0x2c: if (size == 3) return NO; op = umax[size]; break;
    case 0x0d: if (size == 3) return NO; op = smin[size]; break;
    case 0x2d: if (size == 3) return NO; op = umin[size]; break;
    case 0x13: case 0x12: case 0x32:                          // mul, mla, mls
        if (size != 1 && size != 2) return NO;
        op = size == 1 ? 0xd5 : 0x3840;
        if (opcode == 0x12) {
            getV(a, 1, rn);
            sse(a, P66, op, 1, M);
            getV(a, 0, rd);
            sse(a, P66, u ? sub[size] : add[size], 0, 1);
            setVLow(a, 0, rd, bytes);
            return OK;
        }
        break;
    case 0x07:                                                // cmge: not m > n
        getV(a, 0, rm);
        sse(a, P66, greater[size], 0, N);
        allOnes(a, 1);
        sse(a, PNONE, 0x57, 0, 1);
        setVLow(a, 0, rd, bytes);
        return OK;
    case 0x27:                                                // cmhs: max(n, m) == n
        if (size == 3) return NO;
        getV(a, 0, rm);
        sse(a, P66, umax[size], 0, N);
        sse(a, P66, equal[size], 0, N);
        setVLow(a, 0, rd, bytes);
        return OK;
    case 0x26:                                                // cmhi: not max(n, m) == m
        if (size == 3) return NO;
        getV(a, 0, rn);
        sse(a, P66, umax[size], 0, M);
        sse(a, P66, equal[size], 0, M);
        allOnes(a, 1);
        sse(a, PNONE, 0x57, 0, 1);
        setVLow(a, 0, rd, bytes);
        return OK;
    default: return NO;
    }
    getV(a, 0, rn);
    sse(a, P66, op, 0, M);
    setVLow(a, 0, rd, bytes);
    return OK;
#undef N
#undef M
}

static int translateTwoMisc(Asm* a, uint32_t insn)
{
    int q = (int)field(insn, 30, 30), u = (int)field(insn, 29, 29), size = (int)field(insn, 23, 22), opcode = (int)field(insn, 16, 12);
    int rd = (int)field(insn, 4, 0), rn = (int)field(insn, 9, 5), bytes = q ? 16 : 8;
    static const int equal[4] = {0x74, 0x75, 0x76, 0x3829}, greater[4] = {0x64, 0x65, 0x66, 0x3837}, sub[4] = {0xf8, 0xf9, 0xfa, 0xfb};
    if (size == 3 && !q) return NO;
    uint64_t signs = size & 1 ? 1ull << 63 : 0x8000000080000000ull;
    switch ((u << 5) | opcode) {
    case 0x0f: case 0x2f:                                     // fabs, fneg
        if (size < 2) return NO;
        constant(a, 0, u ? signs : ~signs, 1);
        sse(a, PNONE, u ? 0x57 : 0x54, 0, readV(a, rn));
        break;
    case 0x3f:                                                // fsqrt
        if (size < 2) return NO;
        sse(a, size & 1 ? P66 : PNONE, 0x51, 0, readV(a, rn));
        break;
    case 0x1d:                                                // scvtf .2s/.4s
        if (size != 0) return NO;
        sse(a, PNONE, 0x5b, 0, readV(a, rn));
        break;
    case 0x25:                                                // not
        if (size != 0) return NO;
        allOnes(a, 0);
        sse(a, PNONE, 0x57, 0, readV(a, rn));
        break;
    case 0x08:                                                // cmgt #0
        getV(a, 0, rn);
        sse(a, PNONE, 0x57, 1, 1);
        sse(a, P66, greater[size], 0, 1);
        break;
    case 0x09: case 0x0a: case 0x2b:                          // cmeq #0, cmlt #0, neg: 0 == n, 0 > n, 0 - n
        sse(a, PNONE, 0x57, 0, 0);
        sse(a, P66, opcode == 0x09 ? equal[size] : u ? sub[size] : greater[size], 0, readV(a, rn));
        break;
    default: return NO;
    }
    setVLow(a, 0, rd, bytes);
    return OK;
}

static int translateFp(Asm* a, uint64_t pc, uint32_t insn, int group, int hostFlags)
{
    if (group != G_FPSIMD) return translateFpLoadStore(a, pc, insn, group);
    if ((insn & 0x0a000000) == 0x08000000) return NO;         // ld1, st2 ...
    if ((insn & 0x5e000000) == 0x1e000000) {
        if ((insn & 0x7f000000) != 0x1e000000) return NO;
        return translateScalarFp(a, pc, insn, hostFlags);
    }
    int q = (int)field(insn, 30, 30), u = (int)field(insn, 29, 29), bytes = q ? 16 : 8;
    int rd = (int)field(insn, 4, 0), rn = (int)field(insn, 9, 5), rm = (int)field(insn, 20, 16);

    if ((insn & 0x9ff80400) == 0x0f000400) {                  // movi, mvni, fmov (not orr, bic)
        int cmode = (int)field(insn, 15, 12);
        if ((cmode < 12 && (cmode & 1)) || (insn & 0x800)) return NO;
        uint64_t v = expandSimdImm(u, cmode, (int)((field(insn, 18, 16) << 5) | field(insn, 9, 5)));
        if (cmode < 14 && u) v = ~v;
        if (v == ~0ull && q) allOnes(a, 0);
        else constant(a, 0, v, q);
        setV(a, 0, rd);
        return OK;
    }
    if ((insn & 0x9f800400) == 0x0f000400) {                  // shifts by a constant
        int immhb = (int)field(insn, 22, 16), opcode = (int)field(insn, 15, 11);
        int size = 31 - __builtin_clz(field(insn, 22, 19)), esize = 8 << size, right = 2 * esize - immhb, left = immhb - esize;
        static const int op[4] = {0, 0x71, 0x72, 0x73};       // psllw/d/q and friends: the operation is in the reg field
        if (opcode == 0x14) {                                 // sshll, ushll
            static const int widen[2][3] = {{0x3820, 0x3823, 0x3825}, {0x3830, 0x3833, 0x3835}};
            if (size == 3) return NO;
            int v = readV(a, rn);
            if (q) { sseImm(a, P66, 0x70, 0, v, 0xee); v = 0; }   // the upper half
            sse(a, P66, widen[u][size], 0, v);
            if (left) sseImm(a, P66, op[size + 1], 6, 0, left);
            setV(a, 0, rd);
            return OK;
        }
        if (size == 0 || (size == 3 && !q)) return NO;
        int which;
        if (opcode == 0x0a && !u) which = 6;                  // shl
        else if (opcode == 0 && u) which = 2;                 // ushr
        else if (opcode == 0 && size < 3) which = 4;          // sshr
        else return NO;
        getV(a, 0, rn);
        sseImm(a, P66, op[size], which, 0, which == 6 ? left : right);
        setVLow(a, 0, rd, bytes);
        return OK;
    }
    if ((insn & 0x9f000400) == 0x0f000000 || (insn & 0xdf000400) == 0x5f000000) {   // fmul by element
        int size = (int)field(insn, 23, 22), H = (int)field(insn, 11, 11), L = (int)field(insn, 21, 21);
        int scalar = (insn & 0x10000000) && q && (insn & 0x40000000) && (insn & 0xdf000000) == 0x5f000000;
        if (u || field(insn, 15, 12) != 9 || size < 2 || (size == 3 && !q)) return NO;
        sseImm(a, P66, 0x70, 1, readV(a, rm), size == 3 ? (H ? 0xee : 0x44) : ((H << 1) | L) * 0x55);   // the element, everywhere
        getV(a, 0, rn);
        sse(a, size == 3 ? (scalar ? PF2 : P66) : (scalar ? PF3 : PNONE), 0x59, 0, 1);
        setVLow(a, 0, rd, scalar ? (size == 3 ? 8 : 4) : bytes);
        return OK;
    }
    if ((insn & 0x9f200400) == 0x0e200400) return translateThreeSame(a, insn);
    if ((insn & 0x9f3e0c00) == 0x0e200800) return translateTwoMisc(a, insn);
    int scalarCopy = (insn & 0xffe0fc00) == 0x5e000400;       // mov s0, v1.s[2]
    if ((insn & 0x9fe08400) == 0x0e000400 || scalarCopy) {    // dup, ins, umov
        int imm4 = (int)field(insn, 14, 11), size = __builtin_ctz((unsigned)rm | 0x10);
        if (size > 3) return NO;
        int index = rm >> (size + 1);
        if (scalarCopy) {
            laneToRax(a, readV(a, rn), size, index);
            gprToXmm(a, 0, RAX, 1);
            setV(a, 0, rd);
        } else if (u) {                                       // ins v0.s[1], v1.s[3]
            if (!q) return NO;
            laneToRax(a, readV(a, rn), size, imm4 >> size);
            getV(a, 0, rd);
            raxToLane(a, 0, size, index);
            setV(a, 0, rd);
        } else if (imm4 == 0 || imm4 == 1) {                  // dup
            if (imm4 == 0 && size >= 2) sseImm(a, P66, 0x70, 0, readV(a, rn), size == 3 ? (index ? 0xee : 0x44) : index * 0x55);
            else {
                if (imm4 == 0) laneToRax(a, readV(a, rn), size, index);
                else getReg64(a, RAX, rn, 0);
                raxToAllLanes(a, 0, size);
            }
            setVLow(a, 0, rd, bytes);
        } else if (imm4 == 3) {                               // ins v0.s[1], w1
            if (!q) return NO;
            getReg64(a, RAX, rn, 0);
            getV(a, 0, rd);
            raxToLane(a, 0, size, index);
            setV(a, 0, rd);
        } else if (imm4 == 7) {                               // umov
            if ((size == 3) != q) return NO;
            laneToRax(a, readV(a, rn), size, index);
            setReg64(a, RAX, rd, 0);
        } else return NO;
        return OK;
    }
    if ((insn & 0xbf208c00) == 0x0e000800 && q) {             // zip, uzp, trn
        int size = (int)field(insn, 23, 22), opcode = (int)field(insn, 14, 12), v;
        static const int low[4] = {0x60, 0x61, 0x62, 0x6c}, high[4] = {0x68, 0x69, 0x6a, 0x6d};   // punpckl, punpckh
        if (opcode == 0 || opcode == 4) return NO;
        if (size == 3 || (opcode & 3) == 3) {
            v = readV(a, rm);
            getV(a, 0, rn);
            sse(a, P66, opcode >= 4 ? high[size] : low[size], 0, v);
        } else if (size == 2 && (opcode & 3) == 1) {          // uzp1/uzp2 .4s: shufps
            v = readV(a, rm);
            getV(a, 0, rn);
            sseImm(a, PNONE, 0xc6, 0, v, opcode == 1 ? 0x88 : 0xdd);
        } else return NO;
        setV(a, 0, rd);
        return OK;
    }
    if ((insn & 0xbfe08400) == 0x2e000000 && q) {             // ext
        int v = readV(a, rn);
        getV(a, 0, rm);
        sseImm(a, P66, 0x3a0f, 0, v, (int)field(insn, 14, 11));   // palignr
        setV(a, 0, rd);
        return OK;
    }
    return NO;
}

// Translates one instruction. Decides first, emits after: NO emits nothing.
static int translate(Asm* a, uint64_t pc, uint32_t insn, int emit)
{
    int sf = (int)(insn >> 31);
    int rd = (int)field(insn, 4, 0), rn = (int)field(insn, 9, 5), rm = (int)field(insn, 20, 16);
    uint64_t next = pc + 4;

    int group = classifyInstruction(insn);
    int hostFlags = FLAGS_NONE;                               // what the x86 flags hold from the instruction before
    if (emit) { hostFlags = a->hostFlags; a->hostFlags = FLAGS_NONE; }
    if (group == G_FPSIMD || (group >= G_LDR_UIMM && group <= G_LDP && (insn & 0x04000000))) {
        if (!emit) return OK;
        if (!sseSupported || translateFp(a, pc, insn, group, hostFlags) == NO) callC(a, jitFpSimd, insn, pc);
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
        uint8_t* taken = jumpForward(a, testCondition(a, hostFlags, (int)(insn & 15)));
        exitTo(a, next);
        landHere(a, taken);
        exitTo(a, target);
        return END;
    }
    case G_CBZ: {
        if (!emit) return END;
        uint64_t target = pc + (uint64_t)(sext(field(insn, 23, 5), 19) << 2);
        int r = readReg(a, RAX, rd, 0);
        testRR(a, sf, r, r);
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
        opRR(a, 1, 0x0f, 0xba, 4, readReg(a, RAX, rd, 0));    // bt reg, bit: CF = the bit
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
    case G_SVC: {                                             // a host function's stub (loader.c)
        int imm = (int)field(insn, 20, 5);
        if (imm == 0 || imm == 0xffff || !hostCallIsQuick(imm - 1)) return NO;
        if (!emit) return OK;
        callC(a, jitHostCall, insn, pc);
        memset(a->x, 0, sizeof a->x);                         // it may change any register
        memset(a->xUsed, 0, sizeof a->xUsed);
        return OK;
    }
    case G_BARRIER:
        // A PC only lets a store be overtaken by a later load, which the full
        // barriers forbid (dmb/dsb with "ish", "sy" ...: the low two bits of
        // the option set); the others (ishld, ishst, isb) need nothing
        if (emit && (insn & 0xff) != 0xdf && (insn & 0x300) == 0x300) {
            static const uint8_t lockAdd[] = {0xf0, 0x83, 0x04, 0x24, 0x00};   // lock add dword [rsp], 0
            for (size_t i = 0; i < sizeof lockAdd; i++) byte(a, lockAdd[i]);
        }
        return OK;
    case G_HINT:                                              // nothing to do (as in the interpreter)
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
        if (imm || setFlags || !sf) aluImm(a, sf, sub ? ALU_SUB : ALU_ADD, RAX, imm);
        if (setFlags) storeFlags(a, sub ? FLAGS_SUB : FLAGS_ADD, pc);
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
        if (opc == 3) storeFlags(a, FLAGS_LOGIC, pc);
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
        int top = sf ? 63 : 31, usual = (int)field(insn, 22, 22) == sf && immr <= top && imms <= top;
        if (usual && opc == 2 && (imms == top || imms + 1 == immr)) {  // lsr / lsl
            getReg64(a, RAX, rn, 0);
            if (imms == top) { if (immr || !sf) shiftImm(a, sf, SH_SHR, RAX, immr); }
            else shiftImm(a, sf, SH_SHL, RAX, top + 1 - immr);
            if (!sf) movRR(a, 0, RAX, RAX);
            setReg64(a, RAX, rd, 0);
            return OK;
        }
        if (usual && opc == 0 && imms == top) {                        // asr
            getReg64(a, RAX, rn, 0);
            shiftImm(a, sf, SH_SAR, RAX, immr);
            if (!sf) movRR(a, 0, RAX, RAX);
            setReg64(a, RAX, rd, 0);
            return OK;
        }
        if (usual && opc != 1 && immr == 0 && (imms == 31 || imms == 15 || imms == 7)) {   // sxtw, sxth, uxtb ...
            getReg64(a, RAX, rn, 0);
            if (imms == 31) opc == 0 ? opRR(a, 1, 0x63, -1, RAX, RAX) : movRR(a, 0, RAX, RAX);
            else opRR(a, opc == 0 && sf, 0x0f, (opc == 0 ? 0xbe : 0xb6) + (imms == 15), RAX, RAX);
            setReg64(a, RAX, rd, 0);
            return OK;
        }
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
        if (opc == 1 && rn == 31 && !amount && !(insn & 0x00200000)) {   // mov
            int src = readReg(a, RAX, rm, 0);
            if (!sf) { movRR(a, 0, RAX, src); src = RAX; }
            setReg64(a, src, rd, 0);
            return OK;
        }
        int b = RCX;
        if (amount || (insn & 0x00200000)) {
            getReg64(a, RCX, rm, 0);
            shiftReg(a, RCX, type, amount, sf);
            if (insn & 0x00200000) notR(a, sf, RCX);          // bic, orn, eon, bics
        } else b = readReg(a, RCX, rm, 0);
        getReg64(a, RAX, rn, 0);
        alu(a, sf, ops[opc], RAX, b);
        if (opc == 3) storeFlags(a, FLAGS_LOGIC, pc);
        if (!sf && opc != 3) movRR(a, 0, RAX, RAX);
        setReg64(a, RAX, rd, 0);
        return OK;
    }
    case G_ADD_SHIFTED: {
        int type = (int)field(insn, 23, 22), amount = (int)field(insn, 15, 10);
        if (!sf && amount >= 32) return NO;
        if (!emit) return OK;
        int sub = (int)field(insn, 30, 30), setFlags = (int)field(insn, 29, 29);
        int b = RCX;
        if (amount) { getReg64(a, RCX, rm, 0); shiftReg(a, RCX, type, amount, sf); }
        else b = readReg(a, RCX, rm, 0);
        getReg64(a, RAX, rn, 0);
        alu(a, sf, sub ? ALU_SUB : ALU_ADD, RAX, b);
        if (setFlags) storeFlags(a, sub ? FLAGS_SUB : FLAGS_ADD, pc);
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
        if (setFlags) storeFlags(a, sub ? FLAGS_SUB : FLAGS_ADD, pc);
        setReg64(a, RAX, rd, !setFlags);
        return OK;
    }
    case G_CSEL: {
        if (!emit) return OK;
        getReg64(a, RCX, rm, 0);                              // the "else" value: rm, inverted and/or + 1
        if (insn & 0x40000000) notR(a, 1, RCX);
        if (insn & 0x00000400) opRM(a, 1, 0, 0x8d, -1, RCX, RCX, 1);   // lea rcx, [rcx + 1]: keeps the flags
        int yes = readReg(a, RDX, rn, 0), cond = (int)field(insn, 15, 12);
        if (condCode(hostFlags, cond) >= 0) a->hostFlags = hostFlags;  // nothing here changes them
        cmov(a, testCondition(a, hostFlags, cond), RCX, yes);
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
        loadStore(a, size, (int)field(insn, 23, 22), rd, readReg(a, RAX, rn, 1), (int32_t)(field(insn, 21, 10) << size));
        return OK;
    }
    case G_LDR_UNSCALED: {
        if (insn & 0x04000000) return NO;
        if (!emit) return OK;
        int size = (int)field(insn, 31, 30), mode = (int)field(insn, 11, 10);
        int32_t offset = (int32_t)sext(field(insn, 20, 12), 9);
        getReg64(a, RDX, rn, 1);                              // the base, kept for the write-back
        loadStore(a, size, (int)field(insn, 23, 22), rd, RDX, mode != 1 ? offset : 0);   // post-index: the old address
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
        loadStore(a, size, (int)field(insn, 23, 22), rd, RAX, 0);
        return OK;
    }
    case G_LDR_LITERAL: {
        if (insn & 0x04000000) return NO;
        if (!emit) return OK;
        int opc = (int)field(insn, 31, 30);
        if (opc == 3) return OK;                              // prfm
        movImm(a, RAX, pc + (uint64_t)(sext(field(insn, 23, 5), 19) << 2));
        loadStore(a, opc == 1 ? 3 : 2, opc == 2 ? 2 : 1, rd, RAX, 0);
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
    // ---- the rest
    case G_READ_TPIDR:
        if (!emit) return OK;
        opRM(a, 1, 0, 0x8b, -1, RAX, RBX, CPU_FIELD(tpidr));
        setReg64(a, RAX, rd, 0);
        return OK;
    case G_WRITE_TPIDR:
        if (!emit) return OK;
        getReg64(a, RAX, rd, 0);
        opRM(a, 1, 0, 0x89, -1, RAX, RBX, CPU_FIELD(tpidr));
        return OK;
    case G_EXCLUSIVE: case G_LSE:
        if (emit) callC(a, jitAtomic, insn, pc);
        return OK;
    case G_ADC: {
        if (insn & 0xfc00) return NO;
        if (!emit) return OK;
        int sub = (int)field(insn, 30, 30);
        getReg64(a, RCX, rm, 0);
        getReg64(a, RAX, rn, 0);
        opRM(a, 0, 0, 0x80, -1, ALU_CMP, RBX, CPU_FIELD(c));  // cmp byte [cpu->c], 1: CF = !c, a subtraction's borrow
        byte(a, 1);
        if (!sub) byte(a, 0xf5);                              // cmc: CF = c
        opRR(a, sf, sub ? 0x19 : 0x11, -1, RCX, RAX);         // sbb / adc rax, rcx
        if (field(insn, 29, 29)) storeFlags(a, sub ? FLAGS_SUB : FLAGS_ADD, pc);
        setReg64(a, RAX, rd, 0);
        return OK;
    }
    case G_CCMP: {
        if (!emit) return OK;
        getReg64(a, RDX, rn, 0);
        if (insn & 0x800) movImm(a, RCX, (uint64_t)rm);       // an immediate
        else getReg64(a, RCX, rm, 0);
        uint8_t* no = jumpForward(a, testCondition(a, hostFlags, (int)field(insn, 15, 12)) ^ 1);
        int sub = (int)field(insn, 30, 30);
        alu(a, sf, sub ? ALU_SUB : ALU_ADD, RDX, RCX);
        static const int fields[4] = {offsetof(Cpu, v), offsetof(Cpu, c), offsetof(Cpu, z), offsetof(Cpu, n)};
        const int codes[4] = {CC_O, sub ? CC_AE : CC_B, CC_E, CC_S};
        for (int i = 0; i < 4; i++) opRM(a, 0, 0, 0x0f, 0x90 + codes[i], 0, RBX, fields[i]);
        uint8_t* done = jumpForward(a, -1);
        landHere(a, no);
        for (int i = 0; i < 4; i++) {                         // the condition does not hold: the flags given
            opRM(a, 0, 0, 0xc6, -1, 0, RBX, fields[i]);
            byte(a, (uint8_t)((insn >> i) & 1));
        }
        landHere(a, done);
        return OK;
    }
    case G_TWO_SOURCE: {
        int op = (int)field(insn, 15, 10);
        if (op != 2 && op != 3 && (op < 8 || op > 11)) return NO;
        if (!emit) return OK;
        getReg64(a, RCX, rm, 0);
        getReg64(a, RAX, rn, 0);
        if (op >= 8) {                                        // lslv, lsrv, asrv, rorv: x86 takes the count modulo 32/64 too
            static const int ops[4] = {SH_SHL, SH_SHR, SH_SAR, SH_ROR};
            if (!sf) movRR(a, 0, RAX, RAX);
            opRR(a, sf, 0xd3, -1, ops[op - 8], RAX);
        } else {
            testRR(a, sf, RCX, RCX);
            uint8_t* zero = jumpForward(a, CC_E);             // x / 0 = 0
            uint8_t* minusOne = NULL;
            if (op == 3) {                                    // sdiv by -1 is neg: x86 cannot divide the smallest number by it
                opRR(a, sf, 0x83, -1, ALU_CMP, RCX); byte(a, 0xff);
                minusOne = jumpForward(a, CC_E);
                if (sf) byte(a, 0x48);
                byte(a, 0x99);                                // cqo / cdq
            } else alu(a, 0, ALU_XOR, RDX, RDX);
            opRR(a, sf, 0xf7, -1, op == 3 ? 7 : 6, RCX);      // idiv / div
            uint8_t* done = jumpForward(a, -1);
            landHere(a, zero);
            alu(a, 0, ALU_XOR, RAX, RAX);
            uint8_t* done2 = jumpForward(a, -1);
            if (op == 3) { landHere(a, minusOne); opRR(a, sf, 0xf7, -1, 3, RAX); }   // neg
            landHere(a, done);
            landHere(a, done2);
            if (!sf) movRR(a, 0, RAX, RAX);
        }
        setReg64(a, RAX, rd, 0);
        return OK;
    }
    case G_ONE_SOURCE: {
        int op = (int)field(insn, 15, 10);
        if (rm || op > 4 || (op == 3 && !sf) || (op == 1 && sf)) return NO;
        if (!emit) return OK;
        getReg64(a, RAX, rn, 0);
        if (op == 4) {                                        // clz: from the highest 1 bit (bsr)
            movImm(a, RCX, sf ? 127 : 63);
            opRR(a, sf, 0x0f, 0xbd, RDX, RAX);                // bsr rdx, rax: ZF if rax is 0
            cmov(a, CC_E, RDX, RCX);
            movRR(a, 0, RAX, RDX);
            aluImm(a, 0, ALU_XOR, RAX, sf ? 63 : 31);
        } else {                                              // rev, and what it takes to make the others from it
            rex(a, sf, 0, RAX); byte(a, 0x0f); byte(a, 0xc8); // bswap rax
            if (op == 1) shiftImm(a, 0, SH_ROL, RAX, 16);     // rev16 w
            if (op == 2 && sf) shiftImm(a, 1, SH_ROL, RAX, 32);   // rev32 x
            if (op == 0) {                                    // rbit: then swap the bits inside each byte
                static const uint64_t masks[3] = {0x0f0f0f0f0f0f0f0full, 0x3333333333333333ull, 0x5555555555555555ull};
                for (int i = 0; i < 3; i++) {
                    movImm(a, RDX, sf ? masks[i] : (uint32_t)masks[i]);
                    movRR(a, 1, RCX, RAX);
                    shiftImm(a, 1, SH_SHR, RCX, 4 >> i);
                    alu(a, 1, ALU_AND, RCX, RDX);
                    alu(a, 1, ALU_AND, RAX, RDX);
                    shiftImm(a, 1, SH_SHL, RAX, 4 >> i);
                    alu(a, 1, ALU_OR, RAX, RCX);
                }
            }
        }
        setReg64(a, RAX, rd, 0);
        return OK;
    }
    default:
        return NO;
    }
}

int jitTranslatable(uint32_t insn, uint64_t pc) { return translate(NULL, pc, insn, 0) != NO; }

// ------------------------------------------------------------ blocks

// Room for translated code; when full, start over. Big programs need a lot: with
// 16 MB, Roblox filled it 10 to 18 times in 30 seconds while starting, and
// translated the same code again each time. The memory is only used as far as
// it is filled. ARM64EMU_JIT_CACHE=<megabytes, 1 to 1024> overrides it.
#define DEFAULT_CODE_MB 128
static size_t codeSize = (size_t)DEFAULT_CODE_MB << 20;
#define BLOCK_MAX 128                // instructions per block at most
#define TABLE_BITS 20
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

// All changes to the translations happen under this lock. Finding a block and
// running it need no lock.
static pthread_mutex_t jitLock = PTHREAD_MUTEX_INITIALIZER;

static void jitFlush(void)      // with jitLock held, and outside translated code
{
    closeCode();
    for (uint32_t i = 0; i < usedCount; i++) table[used[i]].pc = 0;
    usedCount = 0;
    codeUsed = 0;
    for (uint32_t i = 0; i < regionCount; i++) regionSet[regionSlot[i]] = 0;
    regionCount = 0;
    jitFlushes++;
    openCode();
}

void jitForget(void)
{
    pthread_mutex_lock(&jitLock);
    jitFlush();
    pthread_mutex_unlock(&jitLock);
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
    pthread_mutex_lock(&jitLock);
    for (uint32_t i = 0; i < regionCount; i++)
        if (regionList[i] >= first && regionList[i] <= last) { jitFlush(); break; }
    pthread_mutex_unlock(&jitLock);
}

static JitFn translateBlock(uint64_t pc)
{
    Asm a = {.p = code + codeUsed, .end = code + codeSize};
    uint8_t* start = a.p;
    prologue(&a);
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
        a.room = BLOCK_MAX - n - 1;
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

// The table entry for pc, or the empty one where it belongs
static uint32_t findSlot(uint64_t pc)
{
    uint32_t i = slotFor(pc);
    uint64_t there;
    while ((there = __atomic_load_n(&table[i].pc, __ATOMIC_ACQUIRE)) != 0 && there != pc) i = (i + 1) & (TABLE_SIZE - 1);
    return i;
}

static JitFn addBlock(uint64_t pc);

JitFn jitBlock(Cpu* cpu, uint64_t pc)
{
    uint32_t i = findSlot(pc);
    if (__atomic_load_n(&table[i].pc, __ATOMIC_ACQUIRE) != pc) {     // not seen yet: translate it
        // (outside, so that a flush never waits for a thread that waits for jitLock)
        do {
            leaveCode(cpu);
            pthread_mutex_lock(&jitLock);
            JitFn fn = addBlock(pc);
            pthread_mutex_unlock(&jitLock);
            enterCode(cpu);
            if (!fn) return NULL;
            i = findSlot(pc);                                 // (again: it may have been flushed meanwhile)
        } while (__atomic_load_n(&table[i].pc, __ATOMIC_ACQUIRE) != pc);
    }
    JitFn fn = table[i].fn;
    return fn == NOT_TRANSLATED ? NULL : fn;
}

// Translates the block at pc (with jitLock held). NULL: the JIT does not work.
static JitFn addBlock(uint64_t pc)
{
    uint32_t i = findSlot(pc);
    if (table[i].pc == pc) return table[i].fn;                // another thread was quicker
    if (!code) {
        static int checked;
        if (!checked) {
            checked = 1;
            const char* e = getenv("ARM64EMU_JIT");
            if (e && strcmp(e, "0") == 0) jitEnabled = 0;
            const char* mb = getenv("ARM64EMU_JIT_CACHE");
            if (mb && atoi(mb) >= 1 && atoi(mb) <= 1024) codeSize = (size_t)atoi(mb) << 20;
            if (jitEnabled) { checkGroups(); sseSupported = __builtin_cpu_supports("sse4.2"); }
        }
        if (!jitEnabled) return NULL;
        code = mmap(NULL, codeSize, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (code == MAP_FAILED) {
            code = NULL;
            jitEnabled = 0;
            fprintf(stderr, "arm64emu: no memory for the JIT: interpreting only\n");
            return NULL;
        }
    }
    if (usedCount >= TABLE_SIZE / 2 || codeUsed > codeSize - (64u << 10)) {
        jitFlush();
        i = slotFor(pc);
    }
    struct timespec t0, t1;
    int timed = profileEnabled();
    if (timed) clock_gettime(CLOCK_MONOTONIC, &t0);
    JitFn fn = translateBlock(pc);
    if (!fn) {                                                // out of room in the middle: start over
        jitFlush();
        i = slotFor(pc);
        fn = translateBlock(pc);
        if (!fn) fn = NOT_TRANSLATED;
    }
    if (timed) {
        clock_gettime(CLOCK_MONOTONIC, &t1);
        jitTranslateNs += (uint64_t)((t1.tv_sec - t0.tv_sec) * 1000000000l + (t1.tv_nsec - t0.tv_nsec));
    }
    table[i].fn = fn;
    __atomic_store_n(&table[i].pc, pc, __ATOMIC_RELEASE);     // last: other threads look without a lock
    used[usedCount++] = i;
    return fn;
}

void jitLink(Cpu* cpu)
{
    uint8_t* site = (uint8_t*)(uintptr_t)cpu->jitLinkSite;
    if (!site) return;
    cpu->jitLinkSite = 0;
    uint64_t flushes = jitFlushes;
    JitFn fn = jitBlock(cpu, cpu->pc);
    if (!fn || flushes != jitFlushes) return;                 // nothing to go to, or the jump is gone
    int32_t d = (int32_t)((uint8_t*)(void*)fn + PROLOGUE_SIZE - (site + 4));
    __atomic_store_n((Mem32*)site, (uint32_t)d, __ATOMIC_RELEASE);   // in one piece: see exitTo
}
