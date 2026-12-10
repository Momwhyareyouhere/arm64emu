// The JIT against the interpreter: random instructions of every kind the JIT
// translates, with random registers, flags and memory. Each runs once
// interpreted and once translated; registers, flags, memory and where it
// ended must be the same. Deterministic (a fixed seed), so a failure repeats.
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
enum { PLAIN, BRANCH26, BRANCH19, BRANCH14, BRANCH_REG, MEM_BASE, MEM_INDEX, LITERAL };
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
};

static uint32_t* code;
static uint8_t* data;
static uint8_t data0[DATA_SIZE], dataInterp[DATA_SIZE];

typedef struct { uint64_t x[31], sp, pc; int n, z, c, v; uint64_t executed; } State;

static State capture(Cpu* cpu, uint64_t endPc)
{
    State s;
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
}

static void report(const char* group, uint32_t insn, const State* a, const State* b, int memDiff)
{
    printf("DIFFERENT: %s, instruction %08x\n", group, insn);
    for (int i = 0; i < 31; i++)
        if (a->x[i] != b->x[i]) printf("  x%d: interpreter %016llx, JIT %016llx\n", i, (unsigned long long)a->x[i], (unsigned long long)b->x[i]);
    if (a->sp != b->sp) printf("  sp: interpreter %llx, JIT %llx\n", (unsigned long long)a->sp, (unsigned long long)b->sp);
    if (a->pc != b->pc) printf("  ended at: interpreter %llx, JIT %llx\n", (unsigned long long)a->pc, (unsigned long long)b->pc);
    if (a->n != b->n || a->z != b->z || a->c != b->c || a->v != b->v)
        printf("  flags nzcv: interpreter %d%d%d%d, JIT %d%d%d%d\n", a->n, a->z, a->c, a->v, b->n, b->z, b->c, b->v);
    if (a->executed != b->executed) printf("  instructions: interpreter %llu, JIT %llu\n", (unsigned long long)a->executed, (unsigned long long)b->executed);
    if (memDiff >= 0) printf("  memory differs at data + %d\n", memDiff);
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
    int failures = 0;
    for (int i = 0; i < DATA_SIZE; i += 8) { uint64_t r = rnd(); memcpy(&data0[i], &r, 8); }

    for (size_t g = 0; g < sizeof groups / sizeof groups[0]; g++) {
        int tested = 0, tries = 0;
        while (tested < perGroup && tries < perGroup * 50) {
            tries++;
            uint32_t insn = ((uint32_t)rnd() & ~groups[g].mask) | groups[g].value;
            int kind = groups[g].kind;
            // keep branch targets and literal loads inside the code area
            if (kind == BRANCH26) insn = (insn & ~0x03ffffffu) | ((uint32_t)rndOffset() & 0x03ffffff);
            if (kind == BRANCH19 || kind == LITERAL) insn = (insn & ~(0x7ffffu << 5)) | (((uint32_t)rndOffset() & 0x7ffff) << 5);
            if (kind == BRANCH14) insn = (insn & ~(0x3fffu << 5)) | (((uint32_t)rndOffset() & 0x3fff) << 5);
            if (kind == BRANCH_REG) insn = (insn & ~(31u << 5)) | ((uint32_t)rndRange(0, 30) << 5);   // not xzr: address 0
            int rn = (insn >> 5) & 31, rm = (insn >> 16) & 31;
            if (kind == MEM_INDEX && rm == rn) continue;      // one register can't be both base and small index
            if (classifyInstruction(insn) != groups[g].group || !jitTranslatable(insn, at)) continue;
            // SIMD loads/stores: the JIT calls the interpreter's own function for them
            if ((kind == MEM_BASE || kind == MEM_INDEX || kind == LITERAL) && (insn & 0x04000000)) continue;

            State start;
            for (int i = 0; i < 31; i++) start.x[i] = rnd();
            // small values often: they make carries, zero results and equal compares likely
            for (int i = 0; i < 31; i++) if (rnd() % 4 == 0) start.x[i] = (uint64_t)rndRange(-3, 3);
            start.sp = base;
            start.n = (int)(rnd() & 1); start.z = (int)(rnd() & 1); start.c = (int)(rnd() & 1); start.v = (int)(rnd() & 1);
            if (kind == BRANCH_REG) start.x[rn] = (uint64_t)(uintptr_t)&code[MIDDLE + rndOffset()];
            if (kind == MEM_BASE || kind == MEM_INDEX) {
                if (rn != 31) start.x[rn] = base + (uint64_t)rndRange(0, 64);
                else start.sp = base + (uint64_t)rndRange(0, 64) * 16;
            }
            if (kind == MEM_INDEX) {
                int option = (insn >> 13) & 7;
                uint64_t index = (uint64_t)rndRange(-512, 1023);
                // 32-bit extends look at the low half only: random upper bits test that
                start.x[rm] = (option & 3) == 3 ? index : ((rnd() << 32) | (uint32_t)index);
                if ((option & 3) != 3 && (option & 4) == 0) start.x[rm] = (rnd() << 32) | (uint32_t)rndRange(0, 1023);
            }
            code[MIDDLE] = insn;

            a64_set_jit(0);
            setup(cpu, &start);
            memcpy(data + WINDOW_LO, data0 + WINDOW_LO, WINDOW_SIZE);
            State interp = capture(cpu, a64_debug_run(cpu, at));
            memcpy(dataInterp + WINDOW_LO, data + WINDOW_LO, WINDOW_SIZE);

            a64_set_jit(1);
            a64_jit_flush();
            setup(cpu, &start);
            memcpy(data + WINDOW_LO, data0 + WINDOW_LO, WINDOW_SIZE);
            uint64_t before = jitInstructions;
            State jit = capture(cpu, a64_debug_run(cpu, at));
            if (jitInstructions != before + 1) {             // it must really have run as translated code
                if (failures < 20) printf("NOT TRANSLATED: %s, instruction %08x\n", groups[g].name, insn);
                failures++;
            }

            int memDiff = -1;
            if (memcmp(data + WINDOW_LO, dataInterp + WINDOW_LO, WINDOW_SIZE) != 0)
                for (int i = WINDOW_LO; i < WINDOW_LO + WINDOW_SIZE; i++) if (data[i] != dataInterp[i]) { memDiff = i; break; }
            if (memcmp(interp.x, jit.x, sizeof jit.x) != 0 || interp.sp != jit.sp || interp.pc != jit.pc ||
                interp.n != jit.n || interp.z != jit.z || interp.c != jit.c || interp.v != jit.v ||
                interp.executed != jit.executed || memDiff >= 0) {
                if (failures < 20) report(groups[g].name, insn, &interp, &jit, memDiff);
                failures++;
            }
            code[MIDDLE] = SVC_RETURN;
            tested++;
        }
        printf("%-28s %5d cases%s\n", groups[g].name, tested, tested < perGroup ? " (fewer: few valid encodings)" : "");
    }
    printf(failures ? "JIT test: %d DIFFERENT\n" : "JIT test: all the same as the interpreter\n", failures);
    return failures != 0;
}
