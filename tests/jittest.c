// The JIT against the interpreter: random instructions of every kind the JIT
// translates, with random registers, flags and memory. Each runs once
// interpreted and once translated; registers, flags, memory and where it
// ended must be the same. Then random sequences of them, up to a branch: they
// test what the JIT carries from one instruction to the next (register copies,
// condition flags). Deterministic (a fixed seed), so a failure repeats.
//
//   tests/native/jittest [cases per group]
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include "../arm64emu.h"
#include "../jit.h"

#define SLOTS 4096                 // the code area: instructions, all "svc #0xffff" but one
#define MIDDLE 2048                // where the instruction under test goes
#define DATA_SIZE (128 << 10)      // memory for loads and stores; bases point to its middle
#define SVC_RETURN 0xd41fffe1u     // svc #0xffff: ends a64_debug_run
// what the instructions can reach around the base (the largest offsets: ldr's
// 4095 * 8 above, a register index of -512 * 8 below)
#define WINDOW_LO (DATA_SIZE / 2 - (8 << 10))
#define WINDOW_SIZE (48 << 10)

static uint64_t seed = 0x243f6a8885a308d3ull;
static uint64_t rnd(void)
{
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;
    return seed;
}
static int64_t rndRange(int64_t lo, int64_t hi) { return lo + (int64_t)(rnd() % (uint64_t)(hi - lo + 1)); }
// a branch offset in slots, never 0 (a branch to itself would loop forever)
static int64_t rndOffset(void) { int64_t o = rndRange(-1500, 1499); return o >= 0 ? o + 1 : o; }

// The groups the JIT translates: the pattern from emu.c's classifyInstruction and how to make good cases
enum { PLAIN, BRANCH26, BRANCH19, BRANCH14, BRANCH_REG, MEM_BASE, MEM_INDEX, LITERAL, ATOMIC, FP, FP_BASE, FP_INDEX, FP_LITERAL };
static const struct { const char* name; int group; uint32_t mask, value; int kind; } groups[] = {
    {"b, bl", 1, 0x7c000000, 0x14000000, BRANCH26},
    {"b.cond", 2, 0xff000010, 0x54000000, BRANCH19},
    {"cbz, cbnz", 3, 0x7e000000, 0x34000000, BRANCH19},
    {"tbz, tbnz", 4, 0x7e000000, 0x36000000, BRANCH14},
    {"br, blr, ret", 5, 0xff9ffc1f, 0xd61f0000, BRANCH_REG},
    {"adr, adrp", 21, 0x1f000000, 0x10000000, PLAIN},
    {"add/sub immediate", 22, 0x1f000000, 0x11000000, PLAIN},
    {"logic immediate", 23, 0x1f800000, 0x12000000, PLAIN},
    {"movz, movn, movk", 24, 0x1f800000, 0x12800000, PLAIN},
    {"sbfm, bfm, ubfm", 25, 0x1f800000, 0x13000000, PLAIN},
    {"extr", 26, 0x7fa00000, 0x13800000, PLAIN},
    {"logic shifted register", 27, 0x1f000000, 0x0a000000, PLAIN},
    {"add/sub shifted register", 28, 0x1f200000, 0x0b000000, PLAIN},
    {"add/sub extended register", 29, 0x1f200000, 0x0b200000, PLAIN},
    {"csel, csinc, csinv, csneg", 31, 0x1fe00000, 0x1a800000, PLAIN},
    {"madd, msub, smulh ...", 35, 0x1f000000, 0x1b000000, PLAIN},
    {"ldr/str unsigned offset", 38, 0x3b000000, 0x39000000, MEM_BASE},
    {"ldur/stur, pre/post-index", 39, 0x3b200000, 0x38000000, MEM_BASE},
    {"ldr/str register offset", 40, 0x3b200c00, 0x38200800, MEM_INDEX},
    {"ldr literal", 41, 0x3b000000, 0x18000000, LITERAL},
    {"ldp/stp", 42, 0x3a000000, 0x28000000, MEM_BASE},
    {"adc, sbc", 30, 0x1fe0fc00, 0x1a000000, PLAIN},
    {"ccmp, ccmn", 32, 0x3fe00410, 0x3a400000, PLAIN},
    {"div, variable shifts", 33, 0x7fe0c000, 0x1ac00000, PLAIN},
    {"rbit, rev, clz", 34, 0x7ffff000, 0x5ac00000, PLAIN},
    {"mrs tpidr_el0", 10, 0xffffffe0, 0xd53bd040, PLAIN},
    {"msr tpidr_el0", 11, 0xffffffe0, 0xd51bd040, PLAIN},
    {"ldxr, stxr, cas ...", 36, 0x3f000000, 0x08000000, ATOMIC},
    {"ldadd, swp ...", 37, 0x3f200c00, 0x38200000, ATOMIC},
    {"fp ldr/str unsigned offset", 38, 0x3f300000, 0x3d000000, FP_BASE},
    {"fp ldur/stur, pre/post", 39, 0x3f200000, 0x3c000000, FP_BASE},
    {"fp ldr/str register offset", 40, 0x3f200c00, 0x3c200800, FP_INDEX},
    {"fp ldr literal", 41, 0x3f000000, 0x1c000000, FP_LITERAL},
    {"fp ldp/stp", 42, 0x3e000000, 0x2c000000, FP_BASE},
    {"fp <-> general registers", 43, 0x7f20fc00, 0x1e200000, FP},
    {"fp one source", 43, 0xff207c00, 0x1e204000, FP},
    {"fcmp", 43, 0xff20fc07, 0x1e202000, FP},
    {"fmov immediate", 43, 0xff201fe0, 0x1e201000, FP},
    {"fccmp", 43, 0xff200c00, 0x1e200400, FP},
    {"fcsel", 43, 0xff200c00, 0x1e200c00, FP},
    {"fp two sources", 43, 0xff200c00, 0x1e200800, FP},
    {"fmadd ...", 43, 0xff000000, 0x1f000000, FP},
    {"simd three same", 43, 0x9f200400, 0x0e200400, FP},
    {"simd three same, fp", 43, 0x9f20c400, 0x0e20c400, FP},
    {"simd two-register", 43, 0x9f3e0c00, 0x0e200800, FP},
    {"simd movi", 43, 0x9ff80400, 0x0f000400, FP},
    {"simd shift immediate", 43, 0x9f800400, 0x0f000400, FP},
    {"simd by element", 43, 0x9f000400, 0x0f000000, FP},
    {"simd scalar by element", 43, 0xdf000400, 0x5f000000, FP},
    {"simd dup, ins, umov", 43, 0x9fe08400, 0x0e000400, FP},
    {"simd scalar dup", 43, 0xffe0fc00, 0x5e000400, FP},
    {"simd zip, uzp, trn", 43, 0xbf208c00, 0x0e000800, FP},
    {"simd ext", 43, 0xbfe08400, 0x2e000000, FP},
    {"simd tbl, tbx", 43, 0xbfe08c00, 0x0e000000, FP},
    {"simd three different", 43, 0x9f200c00, 0x0e200000, FP},
    {"simd across lanes", 43, 0x9f3e0c00, 0x0e300800, FP},
    {"simd scalar pairwise", 43, 0xdf3e0c00, 0x5e300800, FP},
    {"simd scalar three same", 43, 0xdf200400, 0x5e200400, FP},
    {"simd scalar two-register", 43, 0xdf3e0c00, 0x5e200800, FP},
    {"simd scalar shift immediate", 43, 0xdf800400, 0x5f000400, FP},
};

static uint32_t* code;
static uint8_t* data;
static uint8_t data0[DATA_SIZE], dataInterp[DATA_SIZE];

typedef struct { uint64_t x[31], sp, pc; int n, z, c, v; uint64_t executed, tpidr; uint32_t fpsr; Vreg vr[32]; } State;

static State capture(Cpu* cpu, uint64_t endPc)
{
    State s;
    s.tpidr = cpu->tpidr; s.fpsr = cpu->fpsr;
    memcpy(s.vr, cpu->vr, sizeof s.vr);
    memcpy(s.x, cpu->x, sizeof s.x);
    s.sp = cpu->sp;
    s.pc = endPc;
    s.n = cpu->n; s.z = cpu->z; s.c = cpu->c; s.v = cpu->v;
    s.executed = cpu->executed;
    return s;
}

static void setup(Cpu* cpu, const State* s)
{
    memcpy(cpu->x, s->x, sizeof s->x);
    cpu->sp = s->sp;
    cpu->n = s->n; cpu->z = s->z; cpu->c = s->c; cpu->v = s->v;
    cpu->executed = 0;
    cpu->exclusiveAddr = 0;
    cpu->tpidr = s->tpidr; cpu->fpsr = s->fpsr;
    memcpy(cpu->vr, s->vr, sizeof s->vr);
}

static void report(const char* group, uint32_t insn, const State* a, const State* b, int memDiff)
{
    printf("DIFFERENT: %s, instruction %08x\n", group, insn);
    for (int i = 0; i < 31; i++)
        if (a->x[i] != b->x[i]) printf("  x%d: interpreter %016llx, JIT %016llx\n", i, (unsigned long long)a->x[i], (unsigned long long)b->x[i]);
    for (int i = 0; i < 32; i++)
        if (memcmp(&a->vr[i], &b->vr[i], 16) != 0)
            printf("  v%d: interpreter %016llx%016llx, JIT %016llx%016llx\n", i, (unsigned long long)a->vr[i].d[1], (unsigned long long)a->vr[i].d[0],
                   (unsigned long long)b->vr[i].d[1], (unsigned long long)b->vr[i].d[0]);
    if (a->sp != b->sp) printf("  sp: interpreter %llx, JIT %llx\n", (unsigned long long)a->sp, (unsigned long long)b->sp);
    if (a->pc != b->pc) printf("  ended at: interpreter %llx, JIT %llx\n", (unsigned long long)a->pc, (unsigned long long)b->pc);
    if (a->n != b->n || a->z != b->z || a->c != b->c || a->v != b->v)
        printf("  flags nzcv: interpreter %d%d%d%d, JIT %d%d%d%d\n", a->n, a->z, a->c, a->v, b->n, b->z, b->c, b->v);
    if (a->executed != b->executed) printf("  instructions: interpreter %llu, JIT %llu\n", (unsigned long long)a->executed, (unsigned long long)b->executed);
    if (memDiff >= 0) printf("  memory differs at data + %d\n", memDiff);
}

// Numbers with the cases that matter: zeros, infinities, NaN, limits of the integer types, plain ones
static uint32_t rndFloat(void)
{
    static const uint32_t special[] = {0, 0x80000000, 0x7f800000, 0xff800000, 0x7fc00000, 0x7fa00001, 0xffc12345, 1, 0x3f800000, 0x3f000000,
                                       0xbf000000, 0x40200000, 0x4f000000, 0xcf000000, 0x4f800000, 0x5f000000, 0xdf000000, 0x5f800000};
    union { float f; uint32_t u; } v = { (float)rndRange(-100000, 100000) / 16 };
    uint64_t k = rnd() % 8;
    return k == 0 ? special[rnd() % (sizeof special / 4)] : k == 1 ? (uint32_t)rnd() : v.u;
}
static uint64_t rndDouble(void)
{
    static const double special[] = {0.0, -0.0, 1e300, -1e-310, 0.5, -0.5, 2.5, 2147483647.5, -2147483648.5, 4294967295.5, 9223372036854775808.0,
                                     -9223372036854775808.0, 18446744073709551616.0, 1e-40};
    union { double f; uint64_t u; } v = { (double)rndRange(-100000, 100000) / 16 };
    uint64_t k = rnd() % 8;
    if (k == 0) v.f = special[rnd() % (sizeof special / 8)];
    if (k == 1) return rnd();
    if (k == 2) return (rnd() & 1) << 63 | 0x7ff0000000000000ull | (rnd() & 1 ? rnd() & 0xfffffffffffffull : 0);
    return v.u;
}

static State rndState(uint64_t base)
{
    State s;
    memset(&s, 0, sizeof s);
    for (int i = 0; i < 31; i++) s.x[i] = rnd();
    // small values often: they make carries, zero results and equal compares likely
    for (int i = 0; i < 31; i++) if (rnd() % 4 == 0) s.x[i] = (uint64_t)rndRange(-3, 3);
    for (int i = 0; i < 32; i++) {
        uint64_t kind = rnd() % 3;
        for (int k = 0; k < 2; k++)
            s.vr[i].d[k] = kind == 0 ? rnd() : kind == 1 ? (uint64_t)rndFloat() << 32 | rndFloat() : rndDouble();
        if (i && rnd() % 8 == 0) s.vr[i] = s.vr[i - 1];
    }
    s.sp = base;
    s.tpidr = rnd();
    s.n = (int)(rnd() & 1); s.z = (int)(rnd() & 1); s.c = (int)(rnd() & 1); s.v = (int)(rnd() & 1);
    return s;
}

int executeFpSimd(Cpu* cpu, uint32_t insn);
// Whether the interpreter knows a floating point instruction (an unknown one ends the program)
static int knownFp(Cpu* cpu, uint32_t insn)
{
    Cpu keep = *cpu;
    int ok = executeFpSimd(cpu, insn);
    *cpu = keep;
    return ok;
}

static int isFpKind(int kind) { return kind >= FP; }
static int isBaseKind(int kind) { return kind == MEM_BASE || kind == FP_BASE || kind == ATOMIC; }
static int isIndexKind(int kind) { return kind == MEM_INDEX || kind == FP_INDEX; }
static int isLiteralKind(int kind) { return kind == LITERAL || kind == FP_LITERAL; }

// A random instruction of group g for address at; 0 if this try gave none
static uint32_t rndInsn(Cpu* cpu, size_t g, uint64_t at)
{
    uint32_t insn = ((uint32_t)rnd() & ~groups[g].mask) | groups[g].value;
    int kind = groups[g].kind;
    // keep branch targets and literal loads inside the code area
    if (kind == BRANCH26) insn = (insn & ~0x03ffffffu) | ((uint32_t)rndOffset() & 0x03ffffff);
    if (kind == BRANCH19 || isLiteralKind(kind)) insn = (insn & ~(0x7ffffu << 5)) | (((uint32_t)rndOffset() & 0x7ffff) << 5);
    if (kind == BRANCH14) insn = (insn & ~(0x3fffu << 5)) | (((uint32_t)rndOffset() & 0x3fff) << 5);
    if (kind == BRANCH_REG) insn = (insn & ~(31u << 5)) | ((uint32_t)rndRange(0, 30) << 5);   // not xzr: address 0
    int rn = (insn >> 5) & 31, rm = (insn >> 16) & 31;
    if (kind == FP_INDEX && !(insn & 0x4000)) return 0;      // not an extension of 32 or 64 bits
    if (isIndexKind(kind) && rm == rn) return 0;             // one register can't be both base and small index
    if (classifyInstruction(insn) != groups[g].group || !jitTranslatable(insn, at)) return 0;
    if ((kind == MEM_BASE || kind == MEM_INDEX || kind == LITERAL) && (insn & 0x04000000)) return 0;   // the FP_ kinds test these
    if (kind == ATOMIC && groups[g].group == 36) {
        int size = insn >> 30, o2 = (insn >> 23) & 1, o1 = (insn >> 21) & 1;
        if (!o2 && o1 && size < 2 && (((insn >> 10) & 31) != 31 || (rm & 1) || (insn & 1))) return 0;   // casp: even registers
        if (!o2 && o1 && size < 2 && (rm == 30 || (insn & 31) == 30)) return 0;                       // ... and not x31
    }
    if (isFpKind(kind)) {
        // loads and stores: with an address that is valid (what they do is undone)
        Cpu keep = *cpu;
        if (kind != FP) {
            if (rm != 31) cpu->x[rm] = 0;
            if (rn != 31) cpu->x[rn] = (uint64_t)(uintptr_t)data + DATA_SIZE / 2;
            cpu->sp = (uint64_t)(uintptr_t)data + DATA_SIZE / 2;
            cpu->pc = at;
        }
        int ok = knownFp(cpu, insn);
        *cpu = keep;
        if (!ok) return 0;
    }
    return insn;
}

// Runs the code at `at` both ways from the same start and compares. Prints the first differences.
static int compare(Cpu* cpu, const char* name, uint32_t insn, const State* start, uint64_t at, int count, int quiet)
{
    a64_set_jit(0);
    setup(cpu, start);
    memcpy(data + WINDOW_LO, data0 + WINDOW_LO, WINDOW_SIZE);
    State interp = capture(cpu, a64_debug_run(cpu, at));
    memcpy(dataInterp + WINDOW_LO, data + WINDOW_LO, WINDOW_SIZE);

    a64_set_jit(1);
    a64_jit_flush();
    setup(cpu, start);
    memcpy(data + WINDOW_LO, data0 + WINDOW_LO, WINDOW_SIZE);
    uint64_t before = jitInstructions;
    State jit = capture(cpu, a64_debug_run(cpu, at));
    if (jitInstructions != before + (uint64_t)count) {       // it must really have run as translated code
        if (!quiet) printf("NOT TRANSLATED: %s, instruction %08x\n", name, insn);
        return 1;
    }
    int memDiff = -1;
    if (memcmp(data + WINDOW_LO, dataInterp + WINDOW_LO, WINDOW_SIZE) != 0)
        for (int i = WINDOW_LO; i < WINDOW_LO + WINDOW_SIZE; i++) if (data[i] != dataInterp[i]) { memDiff = i; break; }
    if (memcmp(interp.x, jit.x, sizeof jit.x) != 0 || interp.sp != jit.sp || interp.pc != jit.pc ||
        interp.n != jit.n || interp.z != jit.z || interp.c != jit.c || interp.v != jit.v ||
        interp.tpidr != jit.tpidr || interp.fpsr != jit.fpsr || memcmp(interp.vr, jit.vr, sizeof jit.vr) != 0 ||
        interp.executed != jit.executed || memDiff >= 0) {
        if (!quiet) report(name, insn, &interp, &jit, memDiff);
        return 1;
    }
    return 0;
}

#define BASE_REG 27      // in a sequence: the only base of loads and stores; nothing else writes it

// One sequence: 2-14 instructions, then (usually) a branch. Returns the number of instructions.
static int rndSequence(Cpu* cpu, size_t groupCount)
{
    int want = (int)rndRange(2, 14), n = 0, flagsOnly = rnd() % 3 == 0;   // many compares and conditions close together
    while (n < want) {
        size_t g = rnd() % groupCount;
        int kind = groups[g].kind, group = groups[g].group;
        if ((kind >= BRANCH26 && kind <= BRANCH_REG) || isIndexKind(kind)) continue;
        if (flagsOnly && group != 22 && group != 28 && group != 23 && group != 31 && group != 32 && group != 30 &&
            !(kind == FP && (groups[g].mask == 0xff20fc07 || groups[g].value == 0x1e200c00))) continue;
        uint32_t insn = rndInsn(cpu, g, (uint64_t)(uintptr_t)&code[MIDDLE + n]);
        if (!insn) continue;
        if (isBaseKind(kind)) insn = (insn & ~(31u << 5)) | (BASE_REG << 5);
        if (group == 36 && (insn & 0x00a00000) == 0x00200000) continue;   // pairs must be aligned, but loads and stores move the base
        uint32_t rd = insn & 31, rt2 = (insn >> 10) & 31, rs = (insn >> 16) & 31;
        if (rd == BASE_REG || rd == BASE_REG - 1 || (isBaseKind(kind) && (rt2 == BASE_REG || rs == BASE_REG || rs == BASE_REG - 1))) continue;
        // few registers: the instructions then depend on each other
        if (kind == PLAIN && group != 23 && group != 24 && group != 25 && group != 21) insn &= ~(0x18u << 5);
        if (kind == PLAIN && rd != 31) insn &= ~0x10u;
        if (kind == FP) insn &= ~0x210u;
        if (classifyInstruction(insn) != group || !jitTranslatable(insn, 0) || (kind == FP && !knownFp(cpu, insn))) continue;
        if ((insn & 31) == BASE_REG || (insn & 31) == BASE_REG - 1) continue;
        code[MIDDLE + n++] = insn;
    }
    static const uint32_t branches[3] = {0x54000000, 0x54000000, 0x34000000};
    if (rnd() % 4) code[MIDDLE + n++] = branches[rnd() % 3] | (100u << 5) | (uint32_t)(rnd() & 15);
    return n;
}

int main(int argc, char** argv)
{
    int perGroup = argc > 1 ? atoi(argv[1]) : 3000;
    code = mmap(NULL, SLOTS * 4, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    data = mmap(NULL, DATA_SIZE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    for (int i = 0; i < SLOTS; i++) code[i] = SVC_RETURN;
    uint64_t at = (uint64_t)(uintptr_t)&code[MIDDLE];
    uint64_t base = (uint64_t)(uintptr_t)data + DATA_SIZE / 2;
    Cpu* cpu = a64_new_thread(0);
    size_t groupCount = sizeof groups / sizeof groups[0];
    int failures = 0;
    for (int i = 0; i < DATA_SIZE; i += 8) { uint64_t r = rnd(); memcpy(&data0[i], &r, 8); }

    for (size_t g = 0; g < groupCount; g++) {
        int tested = 0, tries = 0, kind = groups[g].kind;
        while (tested < perGroup && tries < perGroup * 50) {
            tries++;
            State start = rndState(base);
            uint32_t insn = rndInsn(cpu, g, at);
            if (!insn) continue;
            int rn = (insn >> 5) & 31, rm = (insn >> 16) & 31;
            if (kind == BRANCH_REG) start.x[rn] = (uint64_t)(uintptr_t)&code[MIDDLE + rndOffset()];
            if (isBaseKind(kind) || isIndexKind(kind)) {
                if (rn != 31) start.x[rn] = base + (uint64_t)rndRange(0, 64);
                else start.sp = base + (uint64_t)rndRange(0, 64) * 16;
                if (kind == ATOMIC && rn != 31) start.x[rn] &= ~15ull;   // atomics must be aligned
            }
            if (isIndexKind(kind) && rm != 31) {
                int option = (insn >> 13) & 7;
                uint64_t index = (uint64_t)rndRange(-512, 1023);
                // 32-bit extends look at the low half only: random upper bits test that
                start.x[rm] = (option & 3) == 3 ? index : ((rnd() << 32) | (uint32_t)index);
                if ((option & 3) != 3 && (option & 4) == 0) start.x[rm] = (rnd() << 32) | (uint32_t)rndRange(0, 1023);
            }
            // a compare-and-swap that finds what it expects, half of the time
            if (kind == ATOMIC && rm != 31 && rm != rn && (rnd() & 1)) memcpy(&start.x[rm], data0 + (rn == 31 ? start.sp : start.x[rn]) - (uint64_t)(uintptr_t)data, 8);
            code[MIDDLE] = insn;
            failures += compare(cpu, groups[g].name, insn, &start, at, 1, failures >= 20);
            code[MIDDLE] = SVC_RETURN;
            tested++;
        }
        printf("%-28s %5d cases%s\n", groups[g].name, tested, tested < perGroup ? " (fewer: few valid encodings)" : "");
    }

    int sequences = perGroup * 20;
    for (int k = 0; k < sequences; k++) {
        State start = rndState(base);
        start.x[BASE_REG] = base + (uint64_t)rndRange(0, 64);
        int n = rndSequence(cpu, groupCount), quiet = failures >= 20;
        int bad = compare(cpu, "a sequence", code[MIDDLE], &start, at, n, quiet);
        if (bad && !quiet) {
            printf("  the sequence:");
            for (int i = 0; i < n; i++) printf(" %08x", code[MIDDLE + i]);
            printf("\n");
        }
        failures += bad;
        for (int i = 0; i < n; i++) code[MIDDLE + i] = SVC_RETURN;
    }
    printf("%-28s %5d cases\n", "sequences", sequences);
    printf(failures ? "JIT test: %d DIFFERENT\n" : "JIT test: all the same as the interpreter\n", failures);
    return failures != 0;
}
