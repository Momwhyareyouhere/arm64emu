// threads.h: threads for ARM64 code (threads.c)
#pragma once
#include <stddef.h>
#include <time.h>
#include "cpu.h"

#define MAX_KEYS 1024

typedef struct { const char* name; void (*fn)(Cpu* cpu); } ThreadFn;
extern const ThreadFn threadFunctions[];   // pthread_* and friends, ends with {NULL, NULL}

// Around running translated code; closeCode waits until every thread is outside
void enterCode(Cpu* cpu);
void leaveCode(Cpu* cpu);
void closeCode(void);
void openCode(void);

long threadsFutex(uint64_t addr, uint64_t op, uint64_t value, uint64_t timeout, uint64_t addr2, uint64_t value3);

// emu.c: crash messages for the ARM64 code running on this PC thread
void catchCrashesHere(Cpu* cpu);
int threadsTid(Cpu* cpu);              // the thread id the ARM64 code sees

// A thread state with its own stack, for a caller the emulator did not create
Cpu* threadsNewCpu(size_t stackSize);
