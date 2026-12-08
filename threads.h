// threads.h: threads for ARM64 code (threads.c)
#pragma once
#include <stddef.h>
#include <time.h>
#include "cpu.h"

#define MAX_KEYS 1024

typedef struct { const char* name; void (*fn)(Cpu* cpu); } ThreadFn;
extern const ThreadFn threadFunctions[];   // pthread_* and friends, ends with {NULL, NULL}

// The global lock: only the thread holding it runs ARM64 code
void globalLock(void);
void globalUnlock(void);
void globalYield(void);
extern volatile int threadsWaiting;
extern uint64_t lockHandovers;

// For host functions that may block for a while
void blockingBegin(void);
void blockingEnd(void);

long threadsFutex(uint64_t addr, int op, uint32_t value, const struct timespec* timeout);

// emu.c: crash messages for the ARM64 code running on this PC thread
void catchCrashesHere(Cpu* cpu);
int threadsTid(Cpu* cpu);              // the thread id the ARM64 code sees

// A thread state with its own stack, for a caller the emulator did not create
Cpu* threadsNewCpu(size_t stackSize);
