// fpsimd.c: floating point and SIMD ("NEON") instructions for arm64emu.
//
// ARM64 has 32 registers of 128 bits (v0..v31) for these. They are used in
// two ways:
//   - Floating point: one float (s0, 32 bits) or double (d0, 64 bits) in the
//     lowest bits of a register, for normal decimal maths.
//   - SIMD ("single instruction, multiple data"): the register is cut into
//     lanes, for example 4 x 32 bits or 16 x 8 bits, and one instruction works
//     on all lanes at once. Compilers use this for fast loops and copying.
//
// The PC's own floating point unit follows the same IEEE 754 standard as ARM,
// so additions, divisions and square roots give the same bits.
//
// Covered: floating point loads/stores, scalar float/double maths,
// conversions, compares, and the common SIMD integer, logic, compare,
// permute, shift, float and structure load/store instructions. Rarer ones
// (half precision, crypto, saturating/rounding variants, dot products...)
// end in a clear "unknown instruction" message.

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "cpu.h"

// ------------------------------------------------------------------ helpers

static uint64_t laneMask(int esize) { return esize == 64 ? ~0ull : (1ull << esize) - 1; }

static uint64_t getLane(const Vreg* v, int i, int esize)
{
    switch (esize) {
    case 8: return v->b[i];
    case 16: return v->h[i];
    case 32: return v->s[i];
    default: return v->d[i];
    }
}

static int64_t getLaneSigned(const Vreg* v, int i, int esize) { return signExtend(getLane(v, i, esize), esize); }

static void setLane(Vreg* v, int i, int esize, uint64_t x)
{
    switch (esize) {
    case 8: v->b[i] = (uint8_t)x; break;
    case 16: v->h[i] = (uint16_t)x; break;
    case 32: v->s[i] = (uint32_t)x; break;
    default: v->d[i] = x; break;
    }
}

// Writes a result register; a 64-bit operation (q = 0) clears the upper half
static void writeVec(Cpu* cpu, int rd, const Vreg* r, int q)
{
    cpu->vr[rd] = *r;
    if (!q) cpu->vr[rd].d[1] = 0;
}

// Scalar float/double reads and writes. Writing a scalar clears the rest of the register.
static float getS(Cpu* cpu, int r) { return cpu->vr[r].f[0]; }
static double getD(Cpu* cpu, int r) { return cpu->vr[r].df[0]; }
static void setS(Cpu* cpu, int r, float v)
{
    memset(&cpu->vr[r], 0, sizeof(Vreg));
    cpu->vr[r].f[0] = v;
}
static void setD(Cpu* cpu, int r, double v)
{
    memset(&cpu->vr[r], 0, sizeof(Vreg));
    cpu->vr[r].df[0] = v;
}
static void setScalarBits(Cpu* cpu, int r, uint64_t v, int bytes)
{
    memset(&cpu->vr[r], 0, sizeof(Vreg));
    memcpy(cpu->vr[r].b, &v, (size_t)bytes);
}

static uint32_t floatToBits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static uint64_t doubleToBits(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }

// a + b and a * b. When both are NaN the result is the first one's (ARM's rule,
// and SSE's), but a C compiler may swap the two: hence the instructions themselves.
#define SSE_OPERATION(name, type, instruction) \
    static inline type name(type a, type b) { __asm__(instruction " %1, %0" : "+x"(a) : "x"(b)); return a; }
SSE_OPERATION(addS, float, "addss")
SSE_OPERATION(addD, double, "addsd")
SSE_OPERATION(mulS, float, "mulss")
SSE_OPERATION(mulD, double, "mulsd")

// FCMP's result as condition flags: less = N, equal = ZC, greater = C, unordered (NaN) = CV
static void compareFlags(Cpu* cpu, double a, double b)
{
    if (isnan(a) || isnan(b)) { cpu->n = 0; cpu->z = 0; cpu->c = 1; cpu->v = 1; }
    else if (a == b) { cpu->n = 0; cpu->z = 1; cpu->c = 1; cpu->v = 0; }
    else if (a < b) { cpu->n = 1; cpu->z = 0; cpu->c = 0; cpu->v = 0; }
    else { cpu->n = 0; cpu->z = 0; cpu->c = 1; cpu->v = 0; }
}

// ARM's max/min: a NaN wins (fmax/fmin), and +0 counts as bigger than -0
static double armMax(double a, double b)
{
    if (isnan(a) || isnan(b)) return a + b;
    if (a == 0 && b == 0) return (signbit(a) && signbit(b)) ? -0.0 : 0.0;
    return a > b ? a : b;
}
static double armMin(double a, double b)
{
    if (isnan(a) || isnan(b)) return a + b;
    if (a == 0 && b == 0) return (signbit(a) || signbit(b)) ? -0.0 : 0.0;
    return a < b ? a : b;
}
// The "NM" versions prefer the number when only one side is a NaN
static double armMaxNum(double a, double b)
{
    if (isnan(a) && !isnan(b)) return b;
    if (isnan(b) && !isnan(a)) return a;
    return armMax(a, b);
}
static double armMinNum(double a, double b)
{
    if (isnan(a) && !isnan(b)) return b;
    if (isnan(b) && !isnan(a)) return a;
    return armMin(a, b);
}

// x * y + z with one rounding, as fmaf(). The C library's fmaf() is slow on PCs
// without FMA instructions; this does it in doubles: the product is exact there,
// and the sum is rounded "to odd" (if it was not exact, its last bit becomes 1),
// which keeps the final rounding to float from rounding a second time.
float fusedMulAdd(float x, float y, float z)
{
    double p = (double)x * y, s = p + z;
    if (!isfinite(s)) return fmaf(x, y, z);                  // infinities and NaN: the library's rules
    double zPart = s - p, error = (p - (s - zPart)) + (z - zPart);   // s + error is the exact sum
    if (error != 0) {
        uint64_t u;
        memcpy(&u, &s, 8);
        if (!(u & 1)) u += (error > 0) == (s > 0) ? 1 : -1ull;   // towards the exact sum
        memcpy(&s, &u, 8);
    }
    return (float)s;
}

// Rounding modes used by conversions and frint*: nearest-even, +infinity, -infinity, zero, away from zero
enum { ROUND_N, ROUND_P, ROUND_M, ROUND_Z, ROUND_A };

static double roundWith(double v, int mode)
{
    switch (mode) {
    case ROUND_N: return nearbyint(v);  // the default mode is nearest-even
    case ROUND_P: return ceil(v);
    case ROUND_M: return floor(v);
    case ROUND_Z: return trunc(v);
    default: return round(v);
    }
}

// Float -> integer, with ARM's rules: NaN becomes 0, too big values saturate
static uint64_t toInteger(double v, int mode, int isUnsigned, int width)
{
    if (isnan(v)) return 0;
    double r = roundWith(v, mode);
    if (isUnsigned) {
        double limit = width == 64 ? 18446744073709551616.0 : 4294967296.0;
        if (r <= 0) return 0;
        if (r >= limit) return laneMask(width);
        return (uint64_t)r;
    }
    double limit = width == 64 ? 9223372036854775808.0 : (width == 32 ? 2147483648.0 : 32768.0);
    int64_t maxV = width == 64 ? INT64_MAX : (width == 32 ? INT32_MAX : INT16_MAX);
    if (r >= limit) return (uint64_t)maxV & laneMask(width);
    if (r < -limit) return (uint64_t)(-maxV - 1) & laneMask(width);
    return (uint64_t)(int64_t)r & laneMask(width);
}

// The 8-bit floating point constants of FMOV #imm (VFPExpandImm in the ARM manual)
static uint64_t expandFloatImm(int imm8, int isDouble)
{
    int a = imm8 >> 7, b = (imm8 >> 6) & 1, cd = (imm8 >> 4) & 3, efgh = imm8 & 15;
    if (isDouble) {
        uint64_t exp = ((uint64_t)!b << 10) | ((b ? 0xffull : 0) << 2) | (uint64_t)cd;
        return ((uint64_t)a << 63) | (exp << 52) | ((uint64_t)efgh << 48);
    }
    uint32_t exp = ((uint32_t)!b << 7) | ((b ? 0x1fu : 0) << 2) | (uint32_t)cd;
    return ((uint32_t)a << 31) | (exp << 23) | ((uint32_t)efgh << 19);
}

// ----------------------------------------------- floating point loads/stores

static void vecAccess(Cpu* cpu, int t, uint64_t addr, int bytes, int isLoad)
{
    if (isLoad) {
        memset(&cpu->vr[t], 0, sizeof(Vreg));
        memcpy(cpu->vr[t].b, (void*)(uintptr_t)addr, (size_t)bytes);
    } else {
        memcpy((void*)(uintptr_t)addr, cpu->vr[t].b, (size_t)bytes);
    }
}

// The size of one floating point load/store: b, h, s, d (size 0-3), or q (128 bits)
static int accessLog2(uint32_t insn)
{
    int size = (int)bits(insn, 31, 30), opc = (int)bits(insn, 23, 22);
    if (opc & 2) return size == 0 ? 4 : -1;
    return size;
}

static int fpLoadStore(Cpu* cpu, uint32_t insn)
{
    int rt = (int)bits(insn, 4, 0), rn = (int)bits(insn, 9, 5);
    if ((insn & 0x3b000000) == 0x39000000) {                 // ldr/str q/d/s/h/b, unsigned offset
        int lg = accessLog2(insn);
        if (lg < 0) return 0;
        uint64_t addr = getReg(cpu, rn, 1) + ((uint64_t)bits(insn, 21, 10) << lg);
        vecAccess(cpu, rt, addr, 1 << lg, (int)bits(insn, 22, 22));
        return 1;
    }
    if ((insn & 0x3b200000) == 0x38000000) {                 // ldur/stur and pre/post-indexed
        int lg = accessLog2(insn), mode = (int)bits(insn, 11, 10);
        if (lg < 0 || mode == 2) return 0;
        int64_t off = signExtend(bits(insn, 20, 12), 9);
        uint64_t base = getReg(cpu, rn, 1);
        vecAccess(cpu, rt, mode == 1 ? base : base + (uint64_t)off, 1 << lg, (int)bits(insn, 22, 22));
        if (mode == 1 || mode == 3) setReg(cpu, rn, base + (uint64_t)off, 1, 1);
        return 1;
    }
    if ((insn & 0x3b200c00) == 0x38200800) {                 // register offset
        int lg = accessLog2(insn);
        if (lg < 0) return 0;
        int option = (int)bits(insn, 15, 13);
        uint64_t m = getReg(cpu, (int)bits(insn, 20, 16), 0);
        switch (option) {
        case 2: m = (uint32_t)m; break;
        case 6: m = (uint64_t)(int64_t)(int32_t)m; break;
        default: break;
        }
        if (bits(insn, 12, 12)) m <<= lg;
        vecAccess(cpu, rt, getReg(cpu, rn, 1) + m, 1 << lg, (int)bits(insn, 22, 22));
        return 1;
    }
    if ((insn & 0x3b000000) == 0x18000000) {                 // ldr s/d/q from a literal
        int opc = (int)bits(insn, 31, 30);
        if (opc == 3) return 0;
        uint64_t addr = cpu->pc + (uint64_t)(signExtend(bits(insn, 23, 5), 19) << 2);
        vecAccess(cpu, rt, addr, 4 << opc, 1);
        return 1;
    }
    if ((insn & 0x3a000000) == 0x28000000) {                 // ldp/stp s/d/q
        int opc = (int)bits(insn, 31, 30), mode = (int)bits(insn, 24, 23), isLoad = (int)bits(insn, 22, 22);
        if (opc == 3) return 0;
        int bytes = 4 << opc, rt2 = (int)bits(insn, 14, 10);
        int64_t off = signExtend(bits(insn, 21, 15), 7) * bytes;
        uint64_t base = getReg(cpu, rn, 1);
        uint64_t addr = mode == 1 ? base : base + (uint64_t)off;
        vecAccess(cpu, rt, addr, bytes, isLoad);
        vecAccess(cpu, rt2, addr + (uint64_t)bytes, bytes, isLoad);
        if (mode == 1 || mode == 3) setReg(cpu, rn, base + (uint64_t)off, 1, 1);
        return 1;
    }
    return 0;
}

// ld1/st1/ld2/st2/ld3/ld4 with several registers: whole registers, or lanes
// interleaved (ld2 puts even elements in the first register, odd in the second)
static int structLoadStore(Cpu* cpu, uint32_t insn)
{
    int q = (int)bits(insn, 30, 30), isLoad = (int)bits(insn, 22, 22);
    int rt = (int)bits(insn, 4, 0), rn = (int)bits(insn, 9, 5), rm = (int)bits(insn, 20, 16);
    int postIndex = (int)bits(insn, 23, 23);
    uint64_t addr = getReg(cpu, rn, 1);
    int total;

    if ((insn & 0xbfbf0000) == 0x0c000000 || (insn & 0xbfa00000) == 0x0c800000) {   // multiple structures
        int opcode = (int)bits(insn, 15, 12), esize = 8 << bits(insn, 11, 10);
        int regs, interleave;
        switch (opcode) {
        case 0x7: regs = 1; interleave = 1; break;
        case 0xa: regs = 2; interleave = 1; break;
        case 0x6: regs = 3; interleave = 1; break;
        case 0x2: regs = 4; interleave = 1; break;
        case 0x8: regs = 2; interleave = 2; break;
        case 0x4: regs = 3; interleave = 3; break;
        case 0x0: regs = 4; interleave = 4; break;
        default: return 0;
        }
        int lanes = (q ? 128 : 64) / esize, ebytes = esize / 8;
        total = regs * lanes * ebytes;
        if (isLoad)
            for (int r = 0; r < regs; r++)
                if (!q) cpu->vr[(rt + r) % 32].d[1] = 0;
        if (interleave == 1) {
            for (int r = 0; r < regs; r++) {
                uint64_t a = addr + (uint64_t)(r * lanes * ebytes);
                if (isLoad) memcpy(cpu->vr[(rt + r) % 32].b, (void*)(uintptr_t)a, (size_t)(lanes * ebytes));
                else memcpy((void*)(uintptr_t)a, cpu->vr[(rt + r) % 32].b, (size_t)(lanes * ebytes));
            }
        } else {
            uint64_t a = addr;
            for (int e = 0; e < lanes; e++)
                for (int r = 0; r < regs; r++, a += (uint64_t)ebytes) {
                    Vreg* v = &cpu->vr[(rt + r) % 32];
                    if (isLoad) setLane(v, e, esize, load(a, ebytes));
                    else store(a, getLane(v, e, esize), ebytes);
                }
        }
    } else if ((insn & 0xbf9f0000) == 0x0d000000 || (insn & 0xbf800000) == 0x0d800000) {   // single structure
        int opcode = (int)bits(insn, 15, 13), s = (int)bits(insn, 12, 12), size = (int)bits(insn, 11, 10);
        int selem = (int)(((opcode & 1) << 1) | bits(insn, 21, 21)) + 1;
        int scale = opcode >> 1, index;
        if (scale == 3) {                                    // ld1r..ld4r: load and copy into every lane
            if (!isLoad || s) return 0;
            int esize = 8 << size, lanes = (q ? 128 : 64) / esize;
            for (int r = 0; r < selem; r++) {
                uint64_t v = load(addr + (uint64_t)(r * esize / 8), esize / 8);
                Vreg out;
                memset(&out, 0, sizeof out);
                for (int e = 0; e < lanes; e++) setLane(&out, e, esize, v);
                writeVec(cpu, (rt + r) % 32, &out, q);
            }
            total = selem * esize / 8;
        } else {
            switch (scale) {
            case 0: index = (q << 3) | (s << 2) | size; break;
            case 1: if (size & 1) return 0; index = (q << 2) | (s << 1) | (size >> 1); break;
            default:
                if (size == 0) { index = (q << 1) | s; }
                else if (size == 1 && !s) { index = q; scale = 3; }
                else return 0;
                break;
            }
            int esize = 8 << scale, ebytes = esize / 8;
            for (int r = 0; r < selem; r++) {
                uint64_t a = addr + (uint64_t)(r * ebytes);
                Vreg* v = &cpu->vr[(rt + r) % 32];
                if (isLoad) setLane(v, index, esize, load(a, ebytes));
                else store(a, getLane(v, index, esize), ebytes);
            }
            total = selem * ebytes;
        }
    } else {
        return 0;
    }
    if (postIndex) setReg(cpu, rn, addr + (rm == 31 ? (uint64_t)total : getReg(cpu, rm, 0)), 1, 1);
    return 1;
}

// ------------------------------------------------------ scalar floating point

static int scalarFloat(Cpu* cpu, uint32_t insn)
{
    int rd = (int)bits(insn, 4, 0), rn = (int)bits(insn, 9, 5), rm = (int)bits(insn, 20, 16);
    int type = (int)bits(insn, 23, 22);   // 0 = float (s), 1 = double (d), 3 = half (h, not supported)

    // Conversions between floating point and integer registers (scvtf, fcvtzs, fmov x0, d0 ...)
    if ((insn & 0x7f20fc00) == 0x1e200000) {
        int sf = (int)bits(insn, 31, 31), rmode = (int)bits(insn, 20, 19), opcode = (int)bits(insn, 18, 16);
        int width = sf ? 64 : 32;
        if (opcode == 6 || opcode == 7) {                    // fmov: copy the bits unchanged
            if (type == 2 && rmode == 1) {                   // fmov x, v.d[1] / fmov v.d[1], x
                if (opcode == 6) setReg(cpu, rd, cpu->vr[rn].d[1], 0, 1);
                else cpu->vr[rd].d[1] = getReg(cpu, rn, 0);
                return 1;
            }
            if (rmode != 0) return 0;
            int bytes = type == 0 ? 4 : type == 1 ? 8 : type == 3 ? 2 : 0;
            if (!bytes) return 0;
            if (opcode == 6) setReg(cpu, rd, load((uint64_t)(uintptr_t)cpu->vr[rn].b, bytes), 0, sf);
            else setScalarBits(cpu, rd, getReg(cpu, rn, 0), bytes);
            return 1;
        }
        if (type > 1) return 0;
        if (rmode == 0 && (opcode == 2 || opcode == 3)) {    // scvtf, ucvtf: integer -> float
            uint64_t iv = getReg(cpu, rn, 0);
            if (!sf) iv = (uint32_t)iv;
            int isSigned = opcode == 2;
            if (type == 0) {
                float f = isSigned ? (sf ? (float)(int64_t)iv : (float)(int32_t)iv) : (sf ? (float)iv : (float)(uint32_t)iv);
                setS(cpu, rd, f);
            } else {
                double d = isSigned ? (sf ? (double)(int64_t)iv : (double)(int32_t)iv) : (sf ? (double)iv : (double)(uint32_t)iv);
                setD(cpu, rd, d);
            }
            return 1;
        }
        int mode, isUnsigned;
        if (opcode <= 1) { mode = rmode; isUnsigned = opcode; }               // fcvtn*, fcvtp*, fcvtm*, fcvtz*
        else if ((opcode == 4 || opcode == 5) && rmode == 0) { mode = ROUND_A; isUnsigned = opcode - 4; }  // fcvta*
        else return 0;
        double v = type == 0 ? getS(cpu, rn) : getD(cpu, rn);
        setReg(cpu, rd, toInteger(v, mode, isUnsigned, width), 0, sf);
        return 1;
    }

    // Conversions with a fixed point (scvtf d0, x0, #16 ...)
    if ((insn & 0x7f200000) == 0x1e000000) {
        int sf = (int)bits(insn, 31, 31), rmode = (int)bits(insn, 20, 19), opcode = (int)bits(insn, 18, 16);
        int fbits = 64 - (int)bits(insn, 15, 10), width = sf ? 64 : 32;
        if (type > 1) return 0;
        double scale = ldexp(1.0, fbits);
        if (rmode == 0 && (opcode == 2 || opcode == 3)) {
            uint64_t iv = getReg(cpu, rn, 0);
            if (!sf) iv = (uint32_t)iv;
            double d = opcode == 2 ? (sf ? (double)(int64_t)iv : (double)(int32_t)iv) : (double)iv;
            if (type == 0) setS(cpu, rd, (float)(d / scale));
            else setD(cpu, rd, d / scale);
            return 1;
        }
        if (rmode == 3 && opcode <= 1) {
            double v = type == 0 ? getS(cpu, rn) : getD(cpu, rn);
            setReg(cpu, rd, toInteger(v * scale, ROUND_Z, opcode, width), 0, sf);
            return 1;
        }
        return 0;
    }

    if (type > 1) return 0;   // everything below: float or double only

    if ((insn & 0xff207c00) == 0x1e204000) {                 // one source: fmov, fabs, fneg, fsqrt, fcvt, frint*
        int opcode = (int)bits(insn, 20, 15);
        if (type == 0) {
            float a = getS(cpu, rn);
            uint32_t u = floatToBits(a);
            switch (opcode) {
            case 0: setScalarBits(cpu, rd, u, 4); return 1;
            case 1: setScalarBits(cpu, rd, u & 0x7fffffffu, 4); return 1;
            case 2: setScalarBits(cpu, rd, u ^ 0x80000000u, 4); return 1;
            case 3: setS(cpu, rd, sqrtf(a)); return 1;
            case 5: setD(cpu, rd, (double)a); return 1;
            case 8: setS(cpu, rd, nearbyintf(a)); return 1;
            case 9: setS(cpu, rd, ceilf(a)); return 1;
            case 10: setS(cpu, rd, floorf(a)); return 1;
            case 11: setS(cpu, rd, truncf(a)); return 1;
            case 12: setS(cpu, rd, roundf(a)); return 1;
            case 14: case 15: setS(cpu, rd, nearbyintf(a)); return 1;
            default: return 0;
            }
        }
        double a = getD(cpu, rn);
        uint64_t u = doubleToBits(a);
        switch (opcode) {
        case 0: setScalarBits(cpu, rd, u, 8); return 1;
        case 1: setScalarBits(cpu, rd, u & 0x7fffffffffffffffull, 8); return 1;
        case 2: setScalarBits(cpu, rd, u ^ 0x8000000000000000ull, 8); return 1;
        case 3: setD(cpu, rd, sqrt(a)); return 1;
        case 4: setS(cpu, rd, (float)a); return 1;
        case 8: setD(cpu, rd, nearbyint(a)); return 1;
        case 9: setD(cpu, rd, ceil(a)); return 1;
        case 10: setD(cpu, rd, floor(a)); return 1;
        case 11: setD(cpu, rd, trunc(a)); return 1;
        case 12: setD(cpu, rd, round(a)); return 1;
        case 14: case 15: setD(cpu, rd, nearbyint(a)); return 1;
        default: return 0;
        }
    }
    if ((insn & 0xff20fc07) == 0x1e202000) {                 // fcmp, fcmpe (also against #0.0)
        int withZero = (int)bits(insn, 3, 3);
        double a = type == 0 ? getS(cpu, rn) : getD(cpu, rn);
        double b = withZero ? 0.0 : (type == 0 ? getS(cpu, rm) : getD(cpu, rm));
        compareFlags(cpu, a, b);
        return 1;
    }
    if ((insn & 0xff201fe0) == 0x1e201000) {                 // fmov d0, #1.5
        uint64_t v = expandFloatImm((int)bits(insn, 20, 13), type == 1);
        setScalarBits(cpu, rd, v, type == 1 ? 8 : 4);
        return 1;
    }
    if ((insn & 0xff200c00) == 0x1e200400) {                 // fccmp, fccmpe
        if (conditionHolds(cpu, (int)bits(insn, 15, 12))) {
            double a = type == 0 ? getS(cpu, rn) : getD(cpu, rn);
            double b = type == 0 ? getS(cpu, rm) : getD(cpu, rm);
            compareFlags(cpu, a, b);
        } else {
            int nzcv = (int)bits(insn, 3, 0);
            cpu->n = (nzcv >> 3) & 1; cpu->z = (nzcv >> 2) & 1; cpu->c = (nzcv >> 1) & 1; cpu->v = nzcv & 1;
        }
        return 1;
    }
    if ((insn & 0xff200c00) == 0x1e200800) {                 // two sources: fmul, fdiv, fadd, fsub, fmax, fmin, fnmul
        int opcode = (int)bits(insn, 15, 12);
        if (type == 0) {
            float a = getS(cpu, rn), b = getS(cpu, rm), r;
            switch (opcode) {
            case 0: r = mulS(a, b); break;
            case 1: r = a / b; break;
            case 2: r = addS(a, b); break;
            case 3: r = a - b; break;
            case 4: r = (float)armMax(a, b); break;
            case 5: r = (float)armMin(a, b); break;
            case 6: r = (float)armMaxNum(a, b); break;
            case 7: r = (float)armMinNum(a, b); break;
            case 8: r = -mulS(a, b); break;
            default: return 0;
            }
            setS(cpu, rd, r);
        } else {
            double a = getD(cpu, rn), b = getD(cpu, rm), r;
            switch (opcode) {
            case 0: r = mulD(a, b); break;
            case 1: r = a / b; break;
            case 2: r = addD(a, b); break;
            case 3: r = a - b; break;
            case 4: r = armMax(a, b); break;
            case 5: r = armMin(a, b); break;
            case 6: r = armMaxNum(a, b); break;
            case 7: r = armMinNum(a, b); break;
            case 8: r = -mulD(a, b); break;
            default: return 0;
            }
            setD(cpu, rd, r);
        }
        return 1;
    }
    if ((insn & 0xff200c00) == 0x1e200c00) {                 // fcsel
        int src = conditionHolds(cpu, (int)bits(insn, 15, 12)) ? rn : rm;
        Vreg v = cpu->vr[src];
        setScalarBits(cpu, rd, type == 0 ? v.s[0] : v.d[0], type == 0 ? 4 : 8);
        return 1;
    }
    if ((insn & 0xff000000) == 0x1f000000) {                 // fmadd, fmsub, fnmadd, fnmsub (fused: one rounding)
        int o1 = (int)bits(insn, 21, 21), o0 = (int)bits(insn, 15, 15), ra = (int)bits(insn, 14, 10);
        if (type == 0) {
            float n = getS(cpu, rn), m = getS(cpu, rm), a = getS(cpu, ra);
            if (o0 != o1) n = -n;                            // fmsub, fnmadd
            if (o1) a = -a;
            setS(cpu, rd, fusedMulAdd(n, m, a));
        } else {
            double n = getD(cpu, rn), m = getD(cpu, rm), a = getD(cpu, ra);
            if (o0 != o1) n = -n;                            // fmsub, fnmadd
            if (o1) a = -a;
            setD(cpu, rd, fma(n, m, a));
        }
        return 1;
    }
    return 0;
}

// --------------------------------------------------------------------- SIMD

// The constants of movi/mvni/orr/bic/fmov (vector, immediate): AdvSIMDExpandImm
uint64_t expandSimdImm(int op, int cmode, int imm8)
{
    uint64_t i = (uint64_t)imm8;
    switch (cmode >> 1) {
    case 0: return (i << 0) * 0x0000000100000001ull;
    case 1: return (i << 8) * 0x0000000100000001ull;
    case 2: return (i << 16) * 0x0000000100000001ull;
    case 3: return (i << 24) * 0x0000000100000001ull;
    case 4: return (i << 0) * 0x0001000100010001ull;
    case 5: return (i << 8) * 0x0001000100010001ull;
    case 6:
        if (cmode & 1) return ((i << 16) | 0xffff) * 0x0000000100000001ull;
        return ((i << 8) | 0xff) * 0x0000000100000001ull;
    default:
        if (!(cmode & 1)) {
            if (!op) return i * 0x0101010101010101ull;
            uint64_t r = 0;
            for (int b = 0; b < 8; b++)
                if (i & (1u << b)) r |= 0xffull << (8 * b);
            return r;
        }
        if (!op) return expandFloatImm(imm8, 0) * 0x0000000100000001ull;
        return expandFloatImm(imm8, 1);
    }
}

// Float or double lane arithmetic for the vector float instructions
static double laneFloat(const Vreg* v, int i, int dbl) { return dbl ? v->df[i] : (double)v->f[i]; }
static void setLaneFloat(Vreg* v, int i, int dbl, double x)
{
    if (dbl) v->df[i] = x;
    else v->f[i] = (float)x;
}

// Saturating add/subtract, for sqadd/uqadd/sqsub/uqsub
// (128-bit: the sum of two 64-bit lanes does not fit in 64)
static uint64_t saturate(__int128 signedValue, unsigned __int128 unsignedValue, int isUnsigned, int esize, int isSub)
{
    if (isUnsigned) {
        uint64_t max = laneMask(esize);
        (void)signedValue;
        if (isSub) return (__int128)unsignedValue < 0 ? 0 : (uint64_t)unsignedValue;
        return unsignedValue > max ? max : (uint64_t)unsignedValue;
    }
    int64_t max = (int64_t)(laneMask(esize) >> 1), min = -max - 1;
    if (signedValue > max) signedValue = max;
    if (signedValue < min) signedValue = min;
    return (uint64_t)signedValue & laneMask(esize);
}

// ---- reciprocal estimates (frecpe, frsqrte)
//
// The estimates are not 1/x and 1/sqrt(x) rounded: the chip computes them
// from a 9-bit piece of the number with a fixed method (ARM's pseudocode:
// RecipEstimate, RecipSqrtEstimate), about 8 bits exact. Programs refine them
// with frecps/frsqrts steps, and the final result depends on the exact
// estimate - so it is computed the same way here, bit for bit.

static uint32_t recipEstimate9(uint32_t a)        // a: 256..511
{
    a = a * 2 + 1;
    uint32_t b = (1u << 19) / a;
    return (b + 1) / 2;                           // 256..511
}

static uint32_t recipSqrtEstimate9(uint32_t a)    // a: 128..511
{
    if (a < 256) a = a * 2 + 1;
    else { a = (a >> 1) << 1; a = (a + 1) * 2; }
    uint32_t b = 512;
    while ((uint64_t)a * (b + 1) * (b + 1) < (1ull << 28)) b++;
    return (b + 1) / 2;                           // 256..511
}

#define FRACTION52 ((1ull << 52) - 1)

// Splits a float or double into sign, exponent and a 52-bit fraction
static void fpParts(uint64_t raw, int dbl, int* sign, int64_t* exp, uint64_t* fraction)
{
    if (dbl) { *sign = (int)(raw >> 63); *exp = (int64_t)((raw >> 52) & 0x7ff); *fraction = raw & FRACTION52; }
    else { *sign = (int)(raw >> 31) & 1; *exp = (int64_t)((raw >> 23) & 0xff); *fraction = (raw & 0x7fffff) << 29; }
}

static uint64_t fpInfinity(int sign, int dbl) { return dbl ? ((uint64_t)sign << 63) | 0x7ff0000000000000ull : ((uint64_t)sign << 31) | 0x7f800000u; }
static uint64_t fpZero(int sign, int dbl) { return dbl ? (uint64_t)sign << 63 : (uint64_t)sign << 31; }
static uint64_t fpDefaultNaN(int dbl) { return dbl ? 0x7ff8000000000000ull : 0x7fc00000u; }
static uint64_t fpQuiet(uint64_t raw, int dbl) { return raw | (dbl ? 1ull << 51 : 1u << 22); }

static uint64_t frecpeBits(uint64_t raw, int dbl)
{
    int sign;
    int64_t exp;
    uint64_t fraction;
    fpParts(raw, dbl, &sign, &exp, &fraction);
    int64_t maxExp = dbl ? 0x7ff : 0xff;
    if (exp == maxExp) return fraction ? fpQuiet(raw, dbl) : fpZero(sign, dbl);   // NaN; 1/inf = 0
    if (exp == 0 && fraction == 0) return fpInfinity(sign, dbl);                   // 1/0 = inf
    if (exp == 0 && fraction < (1ull << 50)) return fpInfinity(sign, dbl);         // so small that 1/x overflows
    if (exp == 0) {                                                                // subnormal: normalize
        if (!(fraction & (1ull << 51))) { exp = -1; fraction = (fraction << 2) & FRACTION52; }
        else fraction = (fraction << 1) & FRACTION52;
    }
    uint32_t scaled = 0x100 | (uint32_t)((fraction >> 44) & 0xff);
    int64_t resultExp = (dbl ? 2045 : 253) - exp;
    uint64_t f = (uint64_t)(recipEstimate9(scaled) & 0xff) << 44;
    if (resultExp == 0) f = (1ull << 51) | (f >> 1);                              // the result is subnormal
    else if (resultExp == -1) { f = (1ull << 50) | (f >> 2); resultExp = 0; }
    if (dbl) return ((uint64_t)sign << 63) | ((uint64_t)(resultExp & 0x7ff) << 52) | f;
    return ((uint64_t)sign << 31) | ((uint64_t)(resultExp & 0xff) << 23) | (f >> 29);
}

static uint64_t frsqrteBits(uint64_t raw, int dbl)
{
    int sign;
    int64_t exp;
    uint64_t fraction;
    fpParts(raw, dbl, &sign, &exp, &fraction);
    int64_t maxExp = dbl ? 0x7ff : 0xff;
    if (exp == maxExp && fraction) return fpQuiet(raw, dbl);                       // NaN
    if (exp == 0 && fraction == 0) return fpInfinity(sign, dbl);                   // 1/sqrt(+-0) = +-inf
    if (sign) return fpDefaultNaN(dbl);                                            // negative: no root
    if (exp == maxExp) return fpZero(0, dbl);                                      // 1/sqrt(inf) = 0
    if (exp == 0) {                                                                // subnormal: normalize
        while (!(fraction & (1ull << 51))) { fraction <<= 1; exp--; }
        fraction = (fraction << 1) & FRACTION52;
    }
    uint32_t scaled = !(exp & 1) ? 0x100 | (uint32_t)((fraction >> 44) & 0xff)    // even exponent
                                 : 0x80 | (uint32_t)((fraction >> 45) & 0x7f);    // odd exponent
    int64_t resultExp = ((dbl ? 3068 : 380) - exp) / 2;
    uint64_t est = recipSqrtEstimate9(scaled) & 0xff;
    if (dbl) return ((uint64_t)(resultExp & 0x7ff) << 52) | (est << 44);
    return ((uint64_t)(resultExp & 0xff) << 23) | (est << 15);
}

// frecps: 2 - a*b, frsqrts: (3 - a*b) / 2, each with one rounding; inf*0 gives 2 and 1.5
static double recipStep(double x, double y, int dbl, int sqrtStep)
{
    if ((isinf(x) && y == 0) || (x == 0 && isinf(y))) return sqrtStep ? 1.5 : 2.0;
    if (sqrtStep) {
        // halving first when 3 - x*y alone would be too big (one of them is then big enough to halve exactly)
        double r = dbl ? fma(-x, y, 3.0) / 2 : (double)(fusedMulAdd(-(float)x, (float)y, 3.0f) / 2);
        if (!isinf(r) || isinf(x) || isinf(y)) return r;
        if (fabs(x) < fabs(y)) { double t = x; x = y; y = t; }
        return dbl ? fma(-x / 2, y, 1.5) : (double)fusedMulAdd(-(float)x / 2, (float)y, 1.5f);
    }
    return dbl ? fma(-x, y, 2.0) : (double)fusedMulAdd(-(float)x, (float)y, 2.0f);
}

static int simdThreeSame(Cpu* cpu, uint32_t insn, int scalar)
{
    int q = scalar ? 0 : (int)bits(insn, 30, 30), u = (int)bits(insn, 29, 29), size = (int)bits(insn, 23, 22);
    int opcode = (int)bits(insn, 15, 11);
    int rd = (int)bits(insn, 4, 0), rn = (int)bits(insn, 9, 5), rm = (int)bits(insn, 20, 16);
    const Vreg* n = &cpu->vr[rn];
    const Vreg* m = &cpu->vr[rm];
    Vreg r;
    memset(&r, 0, sizeof r);

    if (opcode >= 0x18) {                                    // floating point lanes
        int a = (int)bits(insn, 23, 23), dbl = (int)bits(insn, 22, 22);
        int lanes = scalar ? 1 : (q ? 128 : 64) / (dbl ? 64 : 32);
        if (dbl && !q && !scalar) return 0;
        for (int i = 0; i < lanes; i++) {
            double x = laneFloat(n, i, dbl), y = laneFloat(m, i, dbl), z;
            uint64_t all = laneMask(dbl ? 64 : 32);
            int key = (u << 6) | (a << 5) | opcode;
            switch (key) {
            case (0 << 6) | (0 << 5) | 0x1a: z = dbl ? addD(x, y) : (double)addS((float)x, (float)y); break;   // fadd
            case (0 << 6) | (1 << 5) | 0x1a: z = dbl ? x - y : (double)((float)x - (float)y); break;   // fsub
            case (1 << 6) | (0 << 5) | 0x1b: z = dbl ? mulD(x, y) : (double)mulS((float)x, (float)y); break;   // fmul
            case (1 << 6) | (0 << 5) | 0x1f: z = dbl ? x / y : (double)((float)x / (float)y); break;   // fdiv
            case (0 << 6) | (0 << 5) | 0x19:                                                          // fmla
                z = dbl ? fma(x, y, laneFloat(&cpu->vr[rd], i, 1)) : (double)fusedMulAdd((float)x, (float)y, (float)laneFloat(&cpu->vr[rd], i, 0));
                break;
            case (0 << 6) | (1 << 5) | 0x19:                                                          // fmls
                z = dbl ? fma(-x, y, laneFloat(&cpu->vr[rd], i, 1)) : (double)fusedMulAdd(-(float)x, (float)y, (float)laneFloat(&cpu->vr[rd], i, 0));
                break;
            case (0 << 6) | (0 << 5) | 0x1f: z = recipStep(x, y, dbl, 0); break;                      // frecps
            case (0 << 6) | (1 << 5) | 0x1f: z = recipStep(x, y, dbl, 1); break;                      // frsqrts
            case (0 << 6) | (0 << 5) | 0x1e: z = armMax(x, y); break;
            case (0 << 6) | (1 << 5) | 0x1e: z = armMin(x, y); break;
            case (0 << 6) | (0 << 5) | 0x18: z = armMaxNum(x, y); break;
            case (0 << 6) | (1 << 5) | 0x18: z = armMinNum(x, y); break;
            case (1 << 6) | (1 << 5) | 0x1a: z = dbl ? fabs(x - y) : (double)fabsf((float)x - (float)y); break;  // fabd
            case (0 << 6) | (0 << 5) | 0x1c: setLane(&r, i, dbl ? 64 : 32, x == y ? all : 0); continue;  // fcmeq
            case (1 << 6) | (0 << 5) | 0x1c: setLane(&r, i, dbl ? 64 : 32, x >= y ? all : 0); continue;  // fcmge
            case (1 << 6) | (1 << 5) | 0x1c: setLane(&r, i, dbl ? 64 : 32, x > y ? all : 0); continue;   // fcmgt
            case (1 << 6) | (0 << 5) | 0x1d: setLane(&r, i, dbl ? 64 : 32, fabs(x) >= fabs(y) ? all : 0); continue;  // facge
            case (1 << 6) | (1 << 5) | 0x1d: setLane(&r, i, dbl ? 64 : 32, fabs(x) > fabs(y) ? all : 0); continue;   // facgt
            case (0 << 6) | (0 << 5) | 0x1b:                                                          // fmulx: 0 * inf = +-2
                if ((isinf(x) && y == 0) || (x == 0 && isinf(y))) z = (signbit(x) != signbit(y)) ? -2.0 : 2.0;
                else z = dbl ? x * y : (double)((float)x * (float)y);
                break;
            case (1 << 6) | (0 << 5) | 0x1e: case (1 << 6) | (1 << 5) | 0x1e:                          // fmaxp, fminp
            case (1 << 6) | (0 << 5) | 0x18: case (1 << 6) | (1 << 5) | 0x18: {                        // fmaxnmp, fminnmp
                if (scalar) return 0;
                const Vreg* from = i < lanes / 2 ? n : m;
                int k = (i % (lanes / 2)) * 2;
                double p = laneFloat(from, k, dbl), next = laneFloat(from, k + 1, dbl);
                if (opcode == 0x1e) z = a ? armMin(p, next) : armMax(p, next);
                else z = a ? armMinNum(p, next) : armMaxNum(p, next);
                break;
            }
            case (1 << 6) | (0 << 5) | 0x1a: {                                                         // faddp
                if (scalar) return 0;
                int half = lanes / 2;
                const Vreg* src = i < half ? n : m;
                int j = (i % half) * 2;
                double p = laneFloat(src, j, dbl), s2 = laneFloat(src, j + 1, dbl);
                z = dbl ? p + s2 : (double)((float)p + (float)s2);
                break;
            }
            default: return 0;
            }
            setLaneFloat(&r, i, dbl, z);
        }
        writeVec(cpu, rd, &r, q);
        if (scalar) cpu->vr[rd].d[1] = 0, (dbl ? (void)0 : (void)(cpu->vr[rd].s[1] = 0));
        return 1;
    }

    int esize = 8 << size;
    if (scalar && size != 3 && opcode != 0x01 && opcode != 0x05) return 0;  // scalar integer ops are 64-bit
    int lanes = scalar ? 1 : (q ? 128 : 64) / esize;
    // (for the logic group, opcode 0x03, "size" picks the operation, not the lanes)
    if (esize == 64 && !q && !scalar && opcode != 0x03) return 0;
    uint64_t mask = laneMask(esize);

    if (opcode == 0x03) {                                    // logic works on all 128 bits at once
        Vreg d = cpu->vr[rd];
        for (int i = 0; i < 2; i++) {
            uint64_t x = n->d[i], y = m->d[i], z;
            switch ((u << 2) | size) {
            case 0: z = x & y; break;                         // and
            case 1: z = x & ~y; break;                        // bic
            case 2: z = x | y; break;                         // orr (mov when n == m)
            case 3: z = x | ~y; break;                        // orn
            case 4: z = x ^ y; break;                         // eor
            case 5: z = (d.d[i] & x) | (~d.d[i] & y); break;  // bsl
            case 6: z = (d.d[i] & ~y) | (x & y); break;       // bit
            default: z = (d.d[i] & y) | (x & ~y); break;      // bif
            }
            r.d[i] = z;
        }
        writeVec(cpu, rd, &r, q);
        return 1;
    }

    for (int i = 0; i < lanes; i++) {
        uint64_t x = getLane(n, i, esize), y = getLane(m, i, esize), z;
        int64_t sx = getLaneSigned(n, i, esize), sy = getLaneSigned(m, i, esize);
        switch ((u << 5) | opcode) {
        case 0x10: z = x + y; break;                                      // add
        case 0x30: z = x - y; break;                                      // sub
        case 0x11: z = (x & y) ? mask : 0; break;                         // cmtst
        case 0x31: z = x == y ? mask : 0; break;                          // cmeq
        case 0x06: z = sx > sy ? mask : 0; break;                         // cmgt
        case 0x26: z = x > y ? mask : 0; break;                           // cmhi
        case 0x07: z = sx >= sy ? mask : 0; break;                        // cmge
        case 0x27: z = x >= y ? mask : 0; break;                          // cmhs
        case 0x0c: z = (uint64_t)(sx > sy ? sx : sy); break;              // smax
        case 0x2c: z = x > y ? x : y; break;                              // umax
        case 0x0d: z = (uint64_t)(sx < sy ? sx : sy); break;              // smin
        case 0x2d: z = x < y ? x : y; break;                              // umin
        case 0x13: z = x * y; break;                                      // mul
        case 0x12: z = getLane(&cpu->vr[rd], i, esize) + x * y; break;    // mla: add the product to the lane
        case 0x32: z = getLane(&cpu->vr[rd], i, esize) - x * y; break;    // mls: subtract it
        case 0x0e: z = (uint64_t)(sx > sy ? sx - sy : sy - sx); break;    // sabd: absolute difference
        case 0x2e: z = x > y ? x - y : y - x; break;                      // uabd
        case 0x0f: z = getLane(&cpu->vr[rd], i, esize) + (uint64_t)(sx > sy ? sx - sy : sy - sx); break;   // saba
        case 0x2f: z = getLane(&cpu->vr[rd], i, esize) + (x > y ? x - y : y - x); break;                   // uaba
        case 0x00: z = (uint64_t)((sx + sy) >> 1); break;                 // shadd: halving add
        case 0x20: z = (uint64_t)(((unsigned __int128)x + y) >> 1); break;  // uhadd
        case 0x02: z = (uint64_t)((sx + sy + 1) >> 1); break;             // srhadd: rounding halving add
        case 0x22: z = (uint64_t)(((unsigned __int128)x + y + 1) >> 1); break;  // urhadd
        case 0x04: z = (uint64_t)((sx - sy) >> 1); break;                 // shsub
        case 0x24: z = (uint64_t)(((__int128)x - (__int128)y) >> 1); break;     // uhsub
        case 0x16: case 0x36: {                                           // sqdmulh, sqrdmulh: high half of 2*x*y
            __int128 p = (__int128)sx * sy * 2 + (u ? ((__int128)1 << (esize - 1)) : 0);
            __int128 hi = p >> esize, top = ((__int128)1 << (esize - 1)) - 1;
            if (hi > top) { hi = top; cpu->fpsr |= 1u << 27; }           // only -1 * -1 overflows
            z = (uint64_t)hi;
            break;
        }
        case 0x01: z = saturate((__int128)sx + sy, 0, 0, esize, 0); break;      // sqadd
        case 0x21: z = saturate(0, (unsigned __int128)x + y, 1, esize, 0); break;            // uqadd
        case 0x05: z = saturate((__int128)sx - sy, 0, 0, esize, 1); break;      // sqsub
        case 0x25: z = x < y ? 0 : x - y; break;                          // uqsub
        case 0x08: case 0x28: {                                           // sshl, ushl: shift by a signed amount
            int sh = (int)(int8_t)(y & 0xff);
            if (sh >= 0) z = sh >= esize ? 0 : x << sh;
            else if (u) z = -sh >= esize ? 0 : x >> -sh;
            else z = (uint64_t)(-sh >= esize ? (sx < 0 ? -1 : 0) : sx >> -sh);
            break;
        }
        case 0x17: case 0x14: case 0x34: case 0x15: case 0x35: {          // addp, smaxp, umaxp, sminp, uminp
            if (scalar) return 0;
            int half = lanes / 2;
            const Vreg* src = i < half ? n : m;
            int j = (i % half) * 2;
            uint64_t a = getLane(src, j, esize), b = getLane(src, j + 1, esize);
            int64_t sa = getLaneSigned(src, j, esize), sb = getLaneSigned(src, j + 1, esize);
            switch ((u << 5) | opcode) {
            case 0x17: z = a + b; break;
            case 0x14: z = (uint64_t)(sa > sb ? sa : sb); break;
            case 0x34: z = a > b ? a : b; break;
            case 0x15: z = (uint64_t)(sa < sb ? sa : sb); break;
            default: z = a < b ? a : b; break;
            }
            break;
        }
        default: return 0;
        }
        setLane(&r, i, esize, z & mask);
    }
    writeVec(cpu, rd, &r, q);
    return 1;
}

static int simdTwoMisc(Cpu* cpu, uint32_t insn, int scalar)
{
    int q = scalar ? 0 : (int)bits(insn, 30, 30), u = (int)bits(insn, 29, 29), size = (int)bits(insn, 23, 22);
    int opcode = (int)bits(insn, 16, 12), rd = (int)bits(insn, 4, 0), rn = (int)bits(insn, 9, 5);
    const Vreg* n = &cpu->vr[rn];
    Vreg r;
    memset(&r, 0, sizeof r);

    // Floating point lanes: opcodes 0x0c-0x0f and 0x16-0x1f
    if ((opcode >= 0x0c && opcode <= 0x0f) || opcode >= 0x16) {
        int a = (int)bits(insn, 23, 23), dbl = (int)bits(insn, 22, 22);
        if (opcode == 0x16 || opcode == 0x17) {              // fcvtn/fcvtl: double <-> float lanes
            if (a || u) return 0;
            if (opcode == 0x16 && dbl) {                     // fcvtn: 2 doubles -> 2 floats (fcvtn2: upper half)
                Vreg d = cpu->vr[rd];
                for (int i = 0; i < 2; i++) d.f[(q ? 2 : 0) + i] = (float)n->df[i];
                if (!q) d.d[1] = 0;
                cpu->vr[rd] = d;
                return 1;
            }
            if (opcode == 0x17 && dbl) {                     // fcvtl: 2 floats -> 2 doubles
                for (int i = 0; i < 2; i++) r.df[i] = (double)n->f[(q ? 2 : 0) + i];
                cpu->vr[rd] = r;
                return 1;
            }
            return 0;
        }
        int esize = dbl ? 64 : 32;
        int lanes = scalar ? 1 : (q ? 128 : 64) / esize;
        if (dbl && !q && !scalar) return 0;
        uint64_t all = laneMask(esize);
        for (int i = 0; i < lanes; i++) {
            double x = laneFloat(n, i, dbl);
            uint64_t raw = getLane(n, i, esize);
            int key = (u << 6) | (a << 5) | opcode;
            switch (key) {
            case (0 << 6) | (1 << 5) | 0x0f: setLane(&r, i, esize, raw & (all >> 1)); continue;           // fabs
            case (1 << 6) | (1 << 5) | 0x0f: setLane(&r, i, esize, raw ^ (1ull << (esize - 1))); continue; // fneg
            case (1 << 6) | (1 << 5) | 0x1f: setLaneFloat(&r, i, dbl, dbl ? sqrt(x) : (double)sqrtf((float)x)); continue;  // fsqrt
            case (0 << 6) | (1 << 5) | 0x1d: setLane(&r, i, esize, frecpeBits(raw, dbl)); continue;      // frecpe
            case (1 << 6) | (1 << 5) | 0x1d: setLane(&r, i, esize, frsqrteBits(raw, dbl)); continue;     // frsqrte
            case (0 << 6) | (0 << 5) | 0x1d: {                                                             // scvtf
                int64_t v = signExtend(raw, esize);
                setLaneFloat(&r, i, dbl, dbl ? (double)v : (double)(float)v);
                continue;
            }
            case (1 << 6) | (0 << 5) | 0x1d: setLaneFloat(&r, i, dbl, dbl ? (double)raw : (double)(float)raw); continue;  // ucvtf
            case (0 << 6) | (1 << 5) | 0x1b: setLane(&r, i, esize, toInteger(x, ROUND_Z, 0, esize)); continue;  // fcvtzs
            case (1 << 6) | (1 << 5) | 0x1b: setLane(&r, i, esize, toInteger(x, ROUND_Z, 1, esize)); continue;  // fcvtzu
            case (0 << 6) | (0 << 5) | 0x1a: setLane(&r, i, esize, toInteger(x, ROUND_N, 0, esize)); continue;  // fcvtns
            case (0 << 6) | (0 << 5) | 0x1c: setLane(&r, i, esize, toInteger(x, ROUND_A, 0, esize)); continue;  // fcvtas
            case (0 << 6) | (0 << 5) | 0x18: setLaneFloat(&r, i, dbl, nearbyint(x)); continue;                 // frintn
            case (0 << 6) | (1 << 5) | 0x18: setLaneFloat(&r, i, dbl, ceil(x)); continue;                      // frintp
            case (0 << 6) | (0 << 5) | 0x19: setLaneFloat(&r, i, dbl, floor(x)); continue;                     // frintm
            case (0 << 6) | (1 << 5) | 0x19: setLaneFloat(&r, i, dbl, trunc(x)); continue;                     // frintz
            case (1 << 6) | (0 << 5) | 0x18: setLaneFloat(&r, i, dbl, round(x)); continue;                     // frinta
            case (0 << 6) | (1 << 5) | 0x0c: setLane(&r, i, esize, x > 0 ? all : 0); continue;                  // fcmgt #0
            case (1 << 6) | (1 << 5) | 0x0c: setLane(&r, i, esize, x >= 0 ? all : 0); continue;                 // fcmge #0
            case (0 << 6) | (1 << 5) | 0x0d: setLane(&r, i, esize, x == 0 ? all : 0); continue;                 // fcmeq #0
            case (1 << 6) | (1 << 5) | 0x0d: setLane(&r, i, esize, x <= 0 ? all : 0); continue;                 // fcmle #0
            case (0 << 6) | (1 << 5) | 0x0e: setLane(&r, i, esize, x < 0 ? all : 0); continue;                  // fcmlt #0
            default: return 0;
            }
        }
        writeVec(cpu, rd, &r, q);
        return 1;
    }

    int esize = 8 << size;
    int lanes = scalar ? 1 : (q ? 128 : 64) / esize;
    uint64_t mask = laneMask(esize);

    // Saturating narrows: each lane shrinks to half its size, clamped to what
    // fits (sets FPSR.QC when it clamps). sqxtn: signed -> signed,
    // uqxtn: unsigned -> unsigned, sqxtun: signed -> unsigned.
    // Vector form: like xtn (the "2" form fills the upper half). Scalar form:
    // one lane, the rest of the register is cleared.
    if ((opcode == 0x14 || (opcode == 0x12 && u)) && size != 3) {
        int toSigned = opcode == 0x14 && !u, fromSigned = !(opcode == 0x14 && u);
        int64_t lo = toSigned ? -((int64_t)1 << (esize - 1)) : 0;
        int64_t hi = toSigned ? ((int64_t)1 << (esize - 1)) - 1 : (int64_t)mask;
        int outLanes = scalar ? 1 : 64 / esize;
        Vreg d = scalar ? (Vreg){0} : cpu->vr[rd];
        for (int i = 0; i < outLanes; i++) {
            int64_t v;
            if (fromSigned) v = getLaneSigned(n, i, esize * 2);
            else {
                uint64_t uv = getLane(n, i, esize * 2);
                v = uv > (uint64_t)hi ? hi + 1 : (int64_t)uv;   // only needs "too big" (esize * 2 <= 64)
            }
            if (v < lo) { v = lo; cpu->fpsr |= 1u << 27; }
            if (v > hi) { v = hi; cpu->fpsr |= 1u << 27; }
            setLane(&d, (!scalar && q ? outLanes : 0) + i, esize, (uint64_t)v & mask);
        }
        if (!scalar && !q) d.d[1] = 0;
        cpu->vr[rd] = d;
        return 1;
    }
    if (scalar && size != 3) return 0;

    if (opcode == 0x13 && u) {                               // shll/shll2: widen each lane, shift left by its old size
        int inLanes = 64 / esize;
        for (int i = 0; i < inLanes; i++)
            setLane(&r, i, esize * 2, getLane(n, (q ? inLanes : 0) + i, esize) << esize);
        cpu->vr[rd] = r;
        return 1;
    }
    if (opcode == 0x12 && !u) {                              // xtn/xtn2: keep the lower half of each lane
        Vreg d = cpu->vr[rd];
        int outLanes = 64 / esize;
        for (int i = 0; i < outLanes; i++) setLane(&d, (q ? outLanes : 0) + i, esize, getLane(n, i, esize * 2));
        if (!q) d.d[1] = 0;
        cpu->vr[rd] = d;
        return 1;
    }
    if (opcode == 0x02 || opcode == 0x06) {                  // saddlp/uaddlp (+sadalp/uadalp): add neighbours, wider result
        int outLanes = lanes / 2;
        for (int i = 0; i < outLanes; i++) {
            uint64_t s = u ? getLane(n, 2 * i, esize) + getLane(n, 2 * i + 1, esize)
                           : (uint64_t)(getLaneSigned(n, 2 * i, esize) + getLaneSigned(n, 2 * i + 1, esize));
            if (opcode == 0x06) s += getLane(&cpu->vr[rd], i, esize * 2);
            setLane(&r, i, esize * 2, s & laneMask(esize * 2));
        }
        writeVec(cpu, rd, &r, q);
        return 1;
    }
    for (int i = 0; i < lanes; i++) {
        uint64_t x = getLane(n, i, esize), z;
        int64_t sx = getLaneSigned(n, i, esize);
        switch ((u << 5) | opcode) {
        case 0x05:                                            // cnt: count the 1 bits of each byte
            if (size) return 0;
            z = (uint64_t)__builtin_popcount((unsigned)x);
            break;
        case 0x25:
            if (size == 0) z = ~x;                            // not (mvn)
            else if (size == 1) {                             // rbit on bytes
                z = 0;
                for (int b = 0; b < 8; b++) if (x & (1u << b)) z |= 1u << (7 - b);
                for (int k = 0; k < 16; k++) {
                    uint8_t byte = n->b[k], rb = 0;
                    for (int b = 0; b < 8; b++) if (byte & (1u << b)) rb |= (uint8_t)(1u << (7 - b));
                    r.b[k] = rb;
                }
                writeVec(cpu, rd, &r, q);
                return 1;
            } else return 0;
            break;
        case 0x08: z = sx > 0 ? mask : 0; break;              // cmgt #0
        case 0x28: z = sx >= 0 ? mask : 0; break;             // cmge #0
        case 0x09: z = x == 0 ? mask : 0; break;              // cmeq #0
        case 0x29: z = sx <= 0 ? mask : 0; break;             // cmle #0
        case 0x0a: z = sx < 0 ? mask : 0; break;              // cmlt #0
        case 0x0b: z = (uint64_t)(sx < 0 ? -sx : sx); break;  // abs
        case 0x2b: z = (uint64_t)-sx; break;                  // neg
        case 0x00: case 0x20: case 0x01: {                    // rev64, rev32, rev16: reverse lanes inside blocks
            int block = opcode == 0x01 ? 16 : (u ? 32 : 64);
            if (esize >= block) return 0;
            int per = block / esize;
            z = getLane(n, (i / per) * per + (per - 1 - i % per), esize);
            break;
        }
        default: return 0;
        }
        setLane(&r, i, esize, z & mask);
    }
    writeVec(cpu, rd, &r, q);
    return 1;
}

static int simdAcrossLanes(Cpu* cpu, uint32_t insn)
{
    int q = (int)bits(insn, 30, 30), u = (int)bits(insn, 29, 29), size = (int)bits(insn, 23, 22);
    int opcode = (int)bits(insn, 16, 12), rd = (int)bits(insn, 4, 0), rn = (int)bits(insn, 9, 5);
    int esize = 8 << size, lanes = (q ? 128 : 64) / esize;
    const Vreg* n = &cpu->vr[rn];
    if (u && (opcode == 0x0c || opcode == 0x0f)) {
        // fmaxnmv/fmaxv (size 0x), fminnmv/fminv (size 1x): only .4s (fp16 forms not supported).
        // ARM reduces as a pairwise tree: max(max(e0, e1), max(e2, e3)) - with NaNs the order matters.
        if (!q || (size & 1)) return 0;
        int isMin = size >> 1, num = opcode == 0x0c;
        double (*op)(double, double) = num ? (isMin ? armMinNum : armMaxNum) : (isMin ? armMin : armMax);
        double lo = op(n->f[0], n->f[1]), hi = op(n->f[2], n->f[3]);
        Vreg r;
        memset(&r, 0, sizeof r);
        r.f[0] = (float)op(lo, hi);
        cpu->vr[rd] = r;
        return 1;
    }
    if (esize == 64) return 0;
    uint64_t acc = getLane(n, 0, esize);
    int64_t sacc = getLaneSigned(n, 0, esize);
    int outSize = esize;
    switch ((u << 5) | opcode) {
    case 0x1b: for (int i = 1; i < lanes; i++) acc += getLane(n, i, esize); break;                       // addv
    case 0x03: for (int i = 1; i < lanes; i++) sacc += getLaneSigned(n, i, esize); acc = (uint64_t)sacc; outSize = esize * 2; break;  // saddlv
    case 0x23: for (int i = 1; i < lanes; i++) acc += getLane(n, i, esize); outSize = esize * 2; break;  // uaddlv
    case 0x0a: for (int i = 1; i < lanes; i++) { int64_t v = getLaneSigned(n, i, esize); if (v > sacc) sacc = v; } acc = (uint64_t)sacc; break;  // smaxv
    case 0x2a: for (int i = 1; i < lanes; i++) { uint64_t v = getLane(n, i, esize); if (v > acc) acc = v; } break;  // umaxv
    case 0x1a: for (int i = 1; i < lanes; i++) { int64_t v = getLaneSigned(n, i, esize); if (v < sacc) sacc = v; } acc = (uint64_t)sacc; break;  // sminv
    case 0x3a: for (int i = 1; i < lanes; i++) { uint64_t v = getLane(n, i, esize); if (v < acc) acc = v; } break;  // uminv
    default: return 0;
    }
    setScalarBits(cpu, rd, acc & laneMask(outSize), outSize / 8);
    return 1;
}

// dup, ins, umov, smov: moving single lanes between registers
static int simdCopy(Cpu* cpu, uint32_t insn, int scalar)
{
    int q = (int)bits(insn, 30, 30), op = (int)bits(insn, 29, 29);
    int imm5 = (int)bits(insn, 20, 16), imm4 = (int)bits(insn, 14, 11);
    int rd = (int)bits(insn, 4, 0), rn = (int)bits(insn, 9, 5);
    int size = __builtin_ctz((unsigned)imm5 | 0x10);
    if (size > 3) return 0;
    int esize = 8 << size, index = imm5 >> (size + 1);
    Vreg r;
    memset(&r, 0, sizeof r);
    if (scalar) {                                            // dup s0, v1.s[2] (also "mov s0, v1.s[2]")
        if (op || imm4) return 0;
        setScalarBits(cpu, rd, getLane(&cpu->vr[rn], index, esize), esize / 8);
        return 1;
    }
    if (op) {                                                // ins v0.s[1], v1.s[3]
        if (!q) return 0;
        int srcIndex = imm4 >> size;
        setLane(&cpu->vr[rd], index, esize, getLane(&cpu->vr[rn], srcIndex, esize));
        return 1;
    }
    int lanes = (q ? 128 : 64) / esize;
    switch (imm4) {
    case 0: {                                                // dup v0.4s, v1.s[2]
        uint64_t v = getLane(&cpu->vr[rn], index, esize);
        for (int i = 0; i < lanes; i++) setLane(&r, i, esize, v);
        writeVec(cpu, rd, &r, q);
        return 1;
    }
    case 1: {                                                // dup v0.4s, w1
        uint64_t v = getReg(cpu, rn, 0);
        for (int i = 0; i < lanes; i++) setLane(&r, i, esize, v);
        writeVec(cpu, rd, &r, q);
        return 1;
    }
    case 3:                                                  // ins v0.s[1], w1
        if (!q) return 0;
        setLane(&cpu->vr[rd], index, esize, getReg(cpu, rn, 0));
        return 1;
    case 5:                                                  // smov x0, v1.h[2]
        setReg(cpu, rd, (uint64_t)getLaneSigned(&cpu->vr[rn], index, esize), 0, q);
        return 1;
    case 7:                                                  // umov w0, v1.b[3] (also "mov x0, v1.d[1]")
        setReg(cpu, rd, getLane(&cpu->vr[rn], index, esize), 0, q);
        return 1;
    default:
        return 0;
    }
}

// zip, uzp, trn: interleave or split the lanes of two registers
static int simdPermute(Cpu* cpu, uint32_t insn)
{
    int q = (int)bits(insn, 30, 30), size = (int)bits(insn, 23, 22), opcode = (int)bits(insn, 14, 12);
    int rd = (int)bits(insn, 4, 0), rn = (int)bits(insn, 9, 5), rm = (int)bits(insn, 20, 16);
    int esize = 8 << size, lanes = (q ? 128 : 64) / esize, half = lanes / 2;
    if (esize == 64 && !q) return 0;
    const Vreg* n = &cpu->vr[rn];
    const Vreg* m = &cpu->vr[rm];
    Vreg r;
    memset(&r, 0, sizeof r);
    for (int i = 0; i < lanes; i++) {
        uint64_t v;
        switch (opcode) {
        case 1: case 5: {                                    // uzp1 (even lanes), uzp2 (odd lanes)
            int j = 2 * i + (opcode == 5);
            v = j < lanes ? getLane(n, j, esize) : getLane(m, j - lanes, esize);
            break;
        }
        case 2: case 6: {                                    // trn1, trn2
            int base = (i & ~1) + (opcode == 6);
            v = (i & 1) ? getLane(m, base, esize) : getLane(n, base, esize);
            break;
        }
        case 3: case 7: {                                    // zip1 (lower halves), zip2 (upper halves)
            int j = (opcode == 7 ? half : 0) + i / 2;
            v = (i & 1) ? getLane(m, j, esize) : getLane(n, j, esize);
            break;
        }
        default: return 0;
        }
        setLane(&r, i, esize, v);
    }
    writeVec(cpu, rd, &r, q);
    return 1;
}

// Shifts by a constant: shl, sshr, ushr, ssra, usra, sshll/ushll (uxtl, sxtl), shrn
static int simdShiftImm(Cpu* cpu, uint32_t insn, int scalar)
{
    int q = scalar ? 0 : (int)bits(insn, 30, 30), u = (int)bits(insn, 29, 29);
    int immh = (int)bits(insn, 22, 19), immhb = (int)bits(insn, 22, 16), opcode = (int)bits(insn, 15, 11);
    int rd = (int)bits(insn, 4, 0), rn = (int)bits(insn, 9, 5);
    int top = 31 - __builtin_clz((unsigned)immh);
    int esize = 8 << top;
    int right = 2 * esize - immhb, left = immhb - esize;
    const Vreg* n = &cpu->vr[rn];
    Vreg r;
    memset(&r, 0, sizeof r);
    if (scalar && esize != 64) return 0;
    if (esize == 64 && !q && !scalar && opcode != 0x14 && opcode != 0x10) return 0;
    uint64_t mask = laneMask(esize);

    if (opcode == 0x14) {                                    // sshll/ushll: widen the lower (or upper, "2") half
        int lanes = 64 / esize;
        for (int i = 0; i < lanes; i++) {
            int src = (q ? lanes : 0) + i;
            uint64_t v = u ? getLane(n, src, esize) : (uint64_t)getLaneSigned(n, src, esize);
            setLane(&r, i, esize * 2, (v << left) & laneMask(esize * 2));
        }
        cpu->vr[rd] = r;
        return 1;
    }
    if (opcode >= 0x10 && opcode <= 0x13) {
        // Narrowing shifts right (all with a "2" form that fills the upper half):
        //   u=0: 0x10 shrn, 0x11 rshrn (rounded), 0x12 sqshrn, 0x13 sqrshrn
        //   u=1: 0x10 sqshrun, 0x11 sqrshrun, 0x12 uqshrn, 0x13 uqrshrn
        // Here immh names the size of the result lanes; the source lanes are twice
        // as wide. shrn/rshrn just keep the lower bits, the others saturate
        // (and set FPSR.QC when they clamp).
        if (scalar || esize == 64) return 0;
        int srcEsize = esize * 2, outLanes = 64 / esize, rounded = opcode & 1;
        int plain = !u && opcode <= 0x11;
        int fromSigned = !(u && opcode >= 0x12), toSigned = !u;
        __int128 lo = toSigned ? -((__int128)1 << (esize - 1)) : 0;
        __int128 hi = toSigned ? ((__int128)1 << (esize - 1)) - 1 : (__int128)mask;
        Vreg d = cpu->vr[rd];
        for (int i = 0; i < outLanes; i++) {
            __int128 v = fromSigned ? (__int128)getLaneSigned(n, i, srcEsize) : (__int128)getLane(n, i, srcEsize);
            if (rounded) v += (__int128)1 << (right - 1);
            v >>= right;                                     // arithmetic: v is signed and wide enough
            if (!plain) {
                if (v < lo) { v = lo; cpu->fpsr |= 1u << 27; }
                if (v > hi) { v = hi; cpu->fpsr |= 1u << 27; }
            }
            setLane(&d, (q ? outLanes : 0) + i, esize, (uint64_t)v & mask);
        }
        if (!q) d.d[1] = 0;
        cpu->vr[rd] = d;
        return 1;
    }
    int lanes = scalar ? 1 : (q ? 128 : 64) / esize;
    for (int i = 0; i < lanes; i++) {
        uint64_t x = getLane(n, i, esize), z;
        int64_t sx = getLaneSigned(n, i, esize);
        switch ((u << 5) | opcode) {
        case 0x00: z = (uint64_t)(right >= esize ? (sx < 0 ? -1 : 0) : sx >> right); break;      // sshr
        case 0x20: z = right >= esize ? 0 : x >> right; break;                                    // ushr
        case 0x02: z = getLane(&cpu->vr[rd], i, esize) + (uint64_t)(right >= esize ? (sx < 0 ? -1 : 0) : sx >> right); break;  // ssra
        case 0x22: z = getLane(&cpu->vr[rd], i, esize) + (right >= esize ? 0 : x >> right); break;  // usra
        // Rounding shifts: add half of the last bit shifted out first (128-bit, so a
        // 64-bit lane shifted by 64 cannot overflow)
        case 0x04: case 0x06:                                                                     // srshr/srsra
            z = (uint64_t)(((__int128)sx + ((__int128)1 << (right - 1))) >> right);
            if (opcode == 0x06) z += getLane(&cpu->vr[rd], i, esize);
            break;
        case 0x24: case 0x26:                                                                     // urshr/ursra
            z = (uint64_t)(((unsigned __int128)x + ((unsigned __int128)1 << (right - 1))) >> right);
            if (opcode == 0x06) z += getLane(&cpu->vr[rd], i, esize);
            break;
        case 0x1c: case 0x3c: {                                                                   // scvtf/ucvtf #fbits
            if (esize < 32) return 0;
            double v = u ? (double)x : (double)sx, scale = ldexp(1.0, right);
            Vreg t;
            memset(&t, 0, sizeof t);
            setLaneFloat(&t, 0, esize == 64, esize == 64 ? v / scale : (double)(float)(v / scale));
            z = getLane(&t, 0, esize);
            break;
        }
        case 0x1f: case 0x3f: {                                                                   // fcvtzs/fcvtzu #fbits
            if (esize < 32) return 0;
            double v = laneFloat(n, i, esize == 64) * ldexp(1.0, right);
            z = toInteger(v, ROUND_Z, u, esize);
            break;
        }
        case 0x0a: z = x << left; break;                                                          // shl
        case 0x2a: z = (x << left) | (getLane(&cpu->vr[rd], i, esize) & ((1ull << left) - 1)); break;  // sli
        case 0x28: {                                                                              // sri
            uint64_t keep = right >= esize ? mask : ~(mask >> right) & mask;
            z = (getLane(&cpu->vr[rd], i, esize) & keep) | (right >= esize ? 0 : x >> right);
            break;
        }
        default: return 0;
        }
        setLane(&r, i, esize, z & mask);
    }
    writeVec(cpu, rd, &r, q);
    return 1;
}

// "Three different": the result lanes are twice as wide as the inputs
// (saddl, uaddl, ssubl, saddw, smull, umull, smlal, ...). The "2" versions
// (q = 1) take the upper half of the input registers.
static int simdThreeDiff(Cpu* cpu, uint32_t insn)
{
    int q = (int)bits(insn, 30, 30), u = (int)bits(insn, 29, 29), size = (int)bits(insn, 23, 22);
    int opcode = (int)bits(insn, 15, 12);
    int rd = (int)bits(insn, 4, 0), rn = (int)bits(insn, 9, 5), rm = (int)bits(insn, 20, 16);
    if (size == 3) return 0;
    int esize = 8 << size, wide = esize * 2, lanes = 64 / esize, half = q ? lanes : 0;
    const Vreg* n = &cpu->vr[rn];
    const Vreg* m = &cpu->vr[rm];
    const Vreg* d = &cpu->vr[rd];
    Vreg r;
    memset(&r, 0, sizeof r);
    if (opcode == 4 || opcode == 6) {                        // addhn, subhn: keep the upper half of each sum
        Vreg out = *d;
        for (int i = 0; i < lanes; i++) {
            uint64_t a = getLane(n, i, wide), b = getLane(m, i, wide);
            uint64_t v = opcode == 4 ? a + b : a - b;
            if (u) v += 1ull << (esize - 1);                 // raddhn, rsubhn: rounded
            setLane(&out, half + i, esize, (v & laneMask(wide)) >> esize);
        }
        if (!q) out.d[1] = 0;
        cpu->vr[rd] = out;
        return 1;
    }
    for (int i = 0; i < lanes; i++) {
        int64_t a, b;
        int wideFirst = opcode == 1 || opcode == 3;          // saddw/ssubw: the first input is already wide
        if (wideFirst) a = u ? (int64_t)getLane(n, i, wide) : getLaneSigned(n, i, wide);
        else a = u ? (int64_t)getLane(n, half + i, esize) : getLaneSigned(n, half + i, esize);
        b = u ? (int64_t)getLane(m, half + i, esize) : getLaneSigned(m, half + i, esize);
        uint64_t acc = getLane(d, i, wide), z;
        switch (opcode) {
        case 0: case 1: z = (uint64_t)(a + b); break;                     // addl, addw
        case 2: case 3: z = (uint64_t)(a - b); break;                     // subl, subw
        case 5: z = acc + (uint64_t)(a > b ? a - b : b - a); break;       // abal
        case 7: z = (uint64_t)(a > b ? a - b : b - a); break;             // abdl
        case 8: z = acc + (uint64_t)(a * b); break;                       // mlal
        case 10: z = acc - (uint64_t)(a * b); break;                      // mlsl
        case 12: z = (uint64_t)(a * b); break;                            // mull
        default: return 0;
        }
        setLane(&r, i, wide, z & laneMask(wide));
    }
    cpu->vr[rd] = r;
    return 1;
}

// "By element": the second input is one chosen lane of a register, used for
// every lane (fmul v0.4s, v1.4s, v2.s[3]). Common in 3D maths (matrix * vector).
static int simdByElement(Cpu* cpu, uint32_t insn, int scalar)
{
    int q = scalar ? 0 : (int)bits(insn, 30, 30), u = (int)bits(insn, 29, 29), size = (int)bits(insn, 23, 22);
    int L = (int)bits(insn, 21, 21), M = (int)bits(insn, 20, 20), H = (int)bits(insn, 11, 11);
    int opcode = (int)bits(insn, 15, 12), rd = (int)bits(insn, 4, 0), rn = (int)bits(insn, 9, 5);
    const Vreg* n = &cpu->vr[rn];
    Vreg r;
    memset(&r, 0, sizeof r);
    int isFloat = (opcode == 1 || opcode == 5 || opcode == 9) && !(u && opcode != 9);
    if (isFloat) {                                           // fmla, fmls, fmul, fmulx
        int dbl = size & 1;
        if (size < 2) return 0;                              // half precision is not supported
        int index = dbl ? H : (H << 1) | L;
        int rm = (M << 4) | (int)bits(insn, 19, 16);
        double e = laneFloat(&cpu->vr[rm], index, dbl);
        int lanes = scalar ? 1 : (q ? 128 : 64) / (dbl ? 64 : 32);
        for (int i = 0; i < lanes; i++) {
            double x = laneFloat(n, i, dbl), acc = laneFloat(&cpu->vr[rd], i, dbl), z;
            if (dbl) z = opcode == 9 ? mulD(x, e) : fma(opcode == 5 ? -x : x, e, acc);
            else {
                float fx = (float)x, fe = (float)e, fa = (float)acc;
                z = opcode == 9 ? (double)mulS(fx, fe) : (double)fusedMulAdd(opcode == 5 ? -fx : fx, fe, fa);
            }
            setLaneFloat(&r, i, dbl, z);
        }
        writeVec(cpu, rd, &r, q);
        if (scalar) { Vreg t; memset(&t, 0, sizeof t); setLaneFloat(&t, 0, dbl, laneFloat(&r, 0, dbl)); cpu->vr[rd] = t; }
        return 1;
    }
    // Integer versions: 16-bit or 32-bit lanes
    int esize = 8 << size, index, rm;
    if (size == 1) { index = (H << 2) | (L << 1) | M; rm = (int)bits(insn, 19, 16); }
    else if (size == 2) { index = (H << 1) | L; rm = (M << 4) | (int)bits(insn, 19, 16); }
    else return 0;
    uint64_t e = getLane(&cpu->vr[rm], index, esize);
    int64_t se = getLaneSigned(&cpu->vr[rm], index, esize);
    if ((opcode == 12 || opcode == 13) && !u) {              // sqdmulh, sqrdmulh (by element; vector or scalar)
        // high half of 2*x*e (sqrdmulh rounds first); only -1 * -1 overflows (saturates, sets QC)
        int lanes = scalar ? 1 : (q ? 128 : 64) / esize;
        for (int i = 0; i < lanes; i++) {
            __int128 p = (__int128)getLaneSigned(n, i, esize) * se * 2 + (opcode == 13 ? ((__int128)1 << (esize - 1)) : 0);
            __int128 hi = p >> esize, top = ((__int128)1 << (esize - 1)) - 1;
            if (hi > top) { hi = top; cpu->fpsr |= 1u << 27; }
            setLane(&r, i, esize, (uint64_t)hi & laneMask(esize));
        }
        if (scalar) cpu->vr[rd] = r;                         // scalar: the rest of the register is cleared
        else writeVec(cpu, rd, &r, q);
        return 1;
    }
    if (scalar) return 0;
    if (opcode == 8 || opcode == 0 || opcode == 4) {         // mul, mla, mls (same width)
        if ((opcode == 8 && u) || (opcode != 8 && !u)) return 0;
        int lanes = (q ? 128 : 64) / esize;
        for (int i = 0; i < lanes; i++) {
            uint64_t p = getLane(n, i, esize) * e, acc = getLane(&cpu->vr[rd], i, esize);
            uint64_t z = opcode == 8 ? p : opcode == 0 ? acc + p : acc - p;
            setLane(&r, i, esize, z & laneMask(esize));
        }
        writeVec(cpu, rd, &r, q);
        return 1;
    }
    if (opcode == 10 || opcode == 2 || opcode == 6) {        // smull/umull, smlal/umlal, smlsl/umlsl (wider result)
        int lanes = 64 / esize, half = q ? lanes : 0;
        for (int i = 0; i < lanes; i++) {
            int64_t p = u ? (int64_t)(getLane(n, half + i, esize) * e) : getLaneSigned(n, half + i, esize) * se;
            uint64_t acc = getLane(&cpu->vr[rd], i, esize * 2);
            uint64_t z = opcode == 10 ? (uint64_t)p : opcode == 2 ? acc + (uint64_t)p : acc - (uint64_t)p;
            setLane(&r, i, esize * 2, z & laneMask(esize * 2));
        }
        cpu->vr[rd] = r;
        return 1;
    }
    return 0;
}

int executeFpSimd(Cpu* cpu, uint32_t insn)
{
    // Loads and stores of v registers
    if ((insn & 0x0a000000) == 0x08000000 && (insn & 0x04000000)) {
        if (fpLoadStore(cpu, insn)) return 1;
        if (structLoadStore(cpu, insn)) return 1;
        return 0;
    }
    // Scalar floating point (bits 28..24 = 11110 or 11111, bit 30 = 0)
    if ((insn & 0x5e000000) == 0x1e000000) return scalarFloat(cpu, insn);

    int rd = (int)bits(insn, 4, 0), rn = (int)bits(insn, 9, 5), rm = (int)bits(insn, 20, 16);

    // ---- vector ("v0.4s") instructions: bits 28..24 = 01110 or 01111
    if ((insn & 0x9ff80400) == 0x0f000400) {                 // movi, mvni, orr, bic, fmov (vector, immediate)
        int q = (int)bits(insn, 30, 30), op = (int)bits(insn, 29, 29), cmode = (int)bits(insn, 15, 12);
        int imm8 = (int)((bits(insn, 18, 16) << 5) | bits(insn, 9, 5));
        if (bits(insn, 11, 11)) return 0;                    // fmov v.8h: half precision
        uint64_t imm = expandSimdImm(op, cmode, imm8);
        Vreg r = cpu->vr[rd];
        int isShifted32 = (cmode & 8) == 0, isShifted16 = (cmode & 0xc) == 8;
        for (int i = 0; i < 2; i++) {
            if ((isShifted32 || isShifted16) && (cmode & 1)) r.d[i] = op ? (r.d[i] & ~imm) : (r.d[i] | imm);  // bic / orr
            else if ((isShifted32 || isShifted16 || (cmode & 0xe) == 0xc) && op) r.d[i] = ~imm;            // mvni
            else r.d[i] = imm;                                                                             // movi, fmov
        }
        writeVec(cpu, rd, &r, q);
        return 1;
    }
    if ((insn & 0x9f800400) == 0x0f000400) return simdShiftImm(cpu, insn, 0);
    if ((insn & 0x9f000400) == 0x0f000000) return simdByElement(cpu, insn, 0);
    if ((insn & 0x9f200400) == 0x0e200400) return simdThreeSame(cpu, insn, 0);
    if ((insn & 0x9f3e0c00) == 0x0e200800) return simdTwoMisc(cpu, insn, 0);
    if ((insn & 0x9f200c00) == 0x0e200000) return simdThreeDiff(cpu, insn);
    if ((insn & 0x9f3e0c00) == 0x0e300800) return simdAcrossLanes(cpu, insn);
    if ((insn & 0x9fe08400) == 0x0e000400) return simdCopy(cpu, insn, 0);
    if ((insn & 0xbf208c00) == 0x0e000800) return simdPermute(cpu, insn);
    if ((insn & 0xbfe08400) == 0x2e000000) {                 // ext: bytes from the joined pair n:m
        int q = (int)bits(insn, 30, 30), pos = (int)bits(insn, 14, 11), len = q ? 16 : 8;
        if (pos >= len) return 0;
        uint8_t joined[32];
        memcpy(joined, cpu->vr[rn].b, (size_t)len);
        memcpy(joined + len, cpu->vr[rm].b, (size_t)len);
        Vreg r;
        memset(&r, 0, sizeof r);
        memcpy(r.b, joined + pos, (size_t)len);
        writeVec(cpu, rd, &r, q);
        return 1;
    }
    if ((insn & 0xbfe08c00) == 0x0e000000) {                 // tbl, tbx: look up bytes in a table of 1-4 registers
        int q = (int)bits(insn, 30, 30), regs = (int)bits(insn, 14, 13) + 1, isTbx = (int)bits(insn, 12, 12);
        uint8_t table[64];
        for (int i = 0; i < regs; i++) memcpy(table + 16 * i, cpu->vr[(rn + i) % 32].b, 16);
        Vreg r = cpu->vr[rd];
        Vreg idx = cpu->vr[rm];
        for (int i = 0; i < (q ? 16 : 8); i++) {
            int k = idx.b[i];
            if (k < 16 * regs) r.b[i] = table[k];
            else if (!isTbx) r.b[i] = 0;
        }
        writeVec(cpu, rd, &r, q);
        return 1;
    }

    // ---- scalar SIMD instructions on one lane ("add d0, d1, d2"): bits 30 = 1, 28 = 1
    if ((insn & 0xdf200400) == 0x5e200400) return simdThreeSame(cpu, insn, 1);
    if ((insn & 0xdf3e0c00) == 0x5e200800) return simdTwoMisc(cpu, insn, 1);
    if ((insn & 0xdfe08400) == 0x5e000400) return simdCopy(cpu, insn, 1);
    if ((insn & 0xdf800400) == 0x5f000400 && bits(insn, 22, 19)) return simdShiftImm(cpu, insn, 1);
    if ((insn & 0xdf000400) == 0x5f000000) return simdByElement(cpu, insn, 1);
    if ((insn & 0xdf3e0c00) == 0x5e300800) {                 // scalar pairwise: addp d0, v1.2d / faddp s0, v1.2s
        int u = (int)bits(insn, 29, 29), size = (int)bits(insn, 23, 22), opcode = (int)bits(insn, 16, 12);
        const Vreg* n = &cpu->vr[rn];
        if (!u && opcode == 0x1b && size == 3) { setScalarBits(cpu, rd, n->d[0] + n->d[1], 8); return 1; }
        if (u && opcode == 0x0d) {
            if (size & 1) setD(cpu, rd, n->df[0] + n->df[1]);
            else setS(cpu, rd, n->f[0] + n->f[1]);
            return 1;
        }
        if (u && (opcode == 0x0f || opcode == 0x0c)) {        // fmaxp/fminp/fmaxnmp/fminnmp (scalar)
            int isMin = (int)bits(insn, 23, 23), dbl = (int)bits(insn, 22, 22);
            double a = laneFloat(n, 0, dbl), b = laneFloat(n, 1, dbl);
            double r = opcode == 0x0f ? (isMin ? armMin(a, b) : armMax(a, b)) : (isMin ? armMinNum(a, b) : armMaxNum(a, b));
            if (dbl) setD(cpu, rd, r);
            else setS(cpu, rd, (float)r);
            return 1;
        }
        return 0;
    }
    (void)rm;
    return 0;
}
