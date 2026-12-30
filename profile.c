// Profiler (opt-in: ARM64EMU_PROFILE=1). Answers "where does the time go?"
// without perf or valgrind:
//
//  - PC samples: the run loop calls profileSample() every 4096 instructions
//    (its turn point), so each sample stands for about 4096 instructions.
//    Hot spots show up as guest addresses (library + offset; disassemble with
//    llvm-objdump). A thread spinning while it waits shows up as one address.
//  - host calls: how often each imported function is called.
//  - the process's CPU use (of one core: with four busy threads 400%).
//
// Every 30 seconds a report goes to stderr. All emulated threads call these
// functions at the same time: host calls are counted with atomics, samples
// under a mutex.

#define _GNU_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#include "jit.h"
#include "cpu.h"
#include "threads.h"

int profiling = -1;                     // -1: not decided yet (reads the environment once)

#define SLOTS (1 << 16)                 // PC sample table (open addressing)
static uint64_t slotPc[SLOTS];
static uint32_t slotCount[SLOTS];
static uint64_t samples, lostSamples;

#define MAX_HOST_STUBS 4096
static uint64_t hostCalls[MAX_HOST_STUBS], hostCallsTotal;

static double lastReport, lastCpu;
static uint64_t lastInstructions, lastHostCalls;

static double wallNow(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
static double cpuNow(void)
{
    struct rusage u;
    getrusage(RUSAGE_SELF, &u);
    return (double)u.ru_utime.tv_sec + (double)u.ru_utime.tv_usec * 1e-6 +
           (double)u.ru_stime.tv_sec + (double)u.ru_stime.tv_usec * 1e-6;
}

int profileEnabled(void)
{
    if (profiling < 0) {
        profiling = getenv("ARM64EMU_PROFILE") != NULL;
        if (profiling) { lastReport = wallNow(); lastCpu = cpuNow(); }
    }
    return profiling;
}

void profileHostCall(int stub)
{
    if (stub >= 0 && stub < MAX_HOST_STUBS) __atomic_fetch_add(&hostCalls[stub], 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&hostCallsTotal, 1, __ATOMIC_RELAXED);
}

static void report(double now)
{
    extern volatile uint64_t totalInstructions;
    double wall = now - lastReport, cpu = cpuNow();
    fprintf(stderr, "\n=== arm64emu profile (last %.0f s) ===\n", wall);
    fprintf(stderr, "  %.1f M instructions/s, %.0f host calls/s, process CPU %.0f%% (of one core)\n",
            (double)(totalInstructions - lastInstructions) / wall / 1e6,
            (double)(hostCallsTotal - lastHostCalls) / wall,
            100.0 * (cpu - lastCpu) / wall);
    {
        static uint64_t lastJit, lastTotal, lastFlushes, lastBlocks, lastNs;
        uint64_t total = totalInstructions;
        fprintf(stderr, "  JIT: %.0f%% of the instructions, %lu blocks translated in %.1f s, %lu flushes\n",
                total > lastTotal ? 100.0 * (double)(jitInstructions - lastJit) / (double)(total - lastTotal) : 0.0,
                (unsigned long)(jitBlocksTranslated - lastBlocks), (double)(jitTranslateNs - lastNs) / 1e9, (unsigned long)(jitFlushes - lastFlushes));
        lastJit = jitInstructions; lastTotal = total; lastFlushes = jitFlushes; lastBlocks = jitBlocksTranslated; lastNs = jitTranslateNs;
    }

    // Top PCs (all time). Selection by repeated scans: fine for a report.
    fprintf(stderr, "  hottest guest code (%lu samples, each ~4096 instructions%s):\n",
            (unsigned long)samples, lostSamples ? ", table full: some lost" : "");
    static uint8_t shown[SLOTS];
    memset(shown, 0, sizeof shown);
    for (int k = 0; k < 15; k++) {
        int best = -1;
        for (int i = 0; i < SLOTS; i++)
            if (slotCount[i] && !shown[i] && (best < 0 || slotCount[i] > slotCount[best])) best = i;
        if (best < 0) break;
        shown[best] = 1;
        char where[160];
        describeGuestAddress(slotPc[best], where, sizeof where);
        fprintf(stderr, "    %5.1f%%  %s\n", 100.0 * slotCount[best] / (double)samples, where);
    }

    // Top host calls (all time)
    fprintf(stderr, "  most called host functions (%lu calls):\n", (unsigned long)hostCallsTotal);
    static uint8_t shownStub[MAX_HOST_STUBS];
    memset(shownStub, 0, sizeof shownStub);
    for (int k = 0; k < 12; k++) {
        int best = -1;
        for (int i = 0; i < MAX_HOST_STUBS; i++)
            if (hostCalls[i] && !shownStub[i] && (best < 0 || hostCalls[i] > hostCalls[best])) best = i;
        if (best < 0) break;
        shownStub[best] = 1;
        fprintf(stderr, "    %12lu  %s\n", (unsigned long)hostCalls[best], stubName(best));
    }
    lastReport = now;
    lastCpu = cpu;
    lastInstructions = totalInstructions;
    lastHostCalls = hostCallsTotal;
}

void profileSample(Cpu* cpu)
{
    static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    uint64_t pc = cpu->pc;
    pthread_mutex_lock(&lock);
    uint32_t i = (uint32_t)((pc >> 2) * 0x9e3779b1u) & (SLOTS - 1);
    for (int probe = 0; probe < 64; probe++, i = (i + 1) & (SLOTS - 1)) {
        if (slotPc[i] == pc) { slotCount[i]++; break; }
        if (slotPc[i] == 0) { slotPc[i] = pc; slotCount[i] = 1; break; }
        if (probe == 63) lostSamples++;
    }
    if ((++samples & 255) == 0) {
        double now = wallNow();
        if (now - lastReport >= 30.0) report(now);
    }
    pthread_mutex_unlock(&lock);
}
