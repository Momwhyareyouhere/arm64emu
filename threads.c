// threads.c: threads for ARM64 code.
//
// Every ARM64 thread is a real thread on the PC, with its own registers (Cpu)
// and stack, and they all run at the same time, on as many processor cores as
// the PC has. That works because
// - ARM64's atomic instructions become the PC's atomic instructions (emu.c),
// - a PC keeps memory accesses in a stricter order than ARM64 asks for; only
//   the full barriers (dmb ish) need an instruction of their own,
// - locks, conditions and semaphores wait with the PC's futex system call.
// Only when the translated code is thrown away (jitFlush, rare) do all threads
// have to leave it first: see "running translated code" below.
//
// The ARM64 code's pthread objects (mutexes, conditions ...) live in its own
// memory. Their layout here is our own; only the "zero = ready to use" rule
// and bionic's static initializers for recursive/error-checking mutexes
// (type in bits 14-15 of the first word) are kept.

#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <linux/futex.h>
#include <time.h>
#include <unistd.h>

#include "cpu.h"
#include "threads.h"

#define X(n) (cpu->x[n])
#define PTR(n) ((void*)(uintptr_t)cpu->x[n])
#define RET(v) (cpu->x[0] = (uint64_t)(v))

// ------------------------------------------------------------ waiting

// Waits while *addr is `value`, until another thread wakes this address (or
// until `deadline` on `clock`). 0, or the error (ETIMEDOUT, EAGAIN, EINTR).
static int futexWait(uint32_t* addr, uint32_t value, const struct timespec* deadline, int clock)
{
    int op = FUTEX_WAIT_BITSET | FUTEX_PRIVATE_FLAG | (clock == CLOCK_REALTIME ? FUTEX_CLOCK_REALTIME : 0);
    int saved = errno;
    int r = syscall(SYS_futex, addr, op, value, deadline, NULL, FUTEX_BITSET_MATCH_ANY) < 0 ? errno : 0;
    errno = saved;
    return r;
}
static void futexWake(uint32_t* addr, int count)
{
    int saved = errno;
    syscall(SYS_futex, addr, FUTEX_WAKE | FUTEX_PRIVATE_FLAG, count, NULL, NULL, 0);
    errno = saved;
}

#define LOAD(p) __atomic_load_n(p, __ATOMIC_SEQ_CST)
#define STORE(p, v) __atomic_store_n(p, v, __ATOMIC_SEQ_CST)
#define CAS(p, old, new) __sync_bool_compare_and_swap(p, old, new)

// ------------------------------------------------- running translated code
//
// A thread marks itself (cpu->inCode) while it runs translated code. jitFlush
// must not write over code that someone still runs: it asks all threads to
// stay out and waits until they have left, which each does after at most ~4096
// instructions. Never wait for anything while inCode is set.

static pthread_mutex_t listLock = PTHREAD_MUTEX_INITIALIZER;
static int codeClosed;                       // set while the translations are being thrown away
static pthread_mutex_t doorLock = PTHREAD_MUTEX_INITIALIZER;   // held for as long as codeClosed is set

void enterCode(Cpu* cpu)
{
    for (;;) {
        STORE(&cpu->inCode, 1);
        if (!LOAD(&codeClosed)) return;
        STORE(&cpu->inCode, 0);
        pthread_mutex_lock(&doorLock);       // until it is open again
        pthread_mutex_unlock(&doorLock);
    }
}
void leaveCode(Cpu* cpu) { __atomic_store_n(&cpu->inCode, 0, __ATOMIC_RELEASE); }

// --------------------------------------------------------------- threads

typedef struct Thread {
    Cpu cpu;
    uint64_t start, arg, result;
    int tid, detached;
    uint32_t finished;
    uint64_t keyValues[MAX_KEYS];
    void* stack;
    size_t stackSize;
    // Android's per-thread slots (bionic): TPIDR_EL0 points at slot 0, and
    // slot -1 sits just before it. Code compiled for Android reads its stack
    // guard from slot 5 at the start of most functions.
    uint64_t tlsSlots[16];
    struct Thread *listNext, *listPrevious;

    // signals (see "signals" below)
    pthread_mutex_t sigLock;     // held while a handler runs for this thread
    uint64_t pending, blocked;   // sets of signals: bit n-1 is signal n
    uint32_t suspended;          // a handler runs or waits: the thread itself must not go on
    int parked;                  // the handler waits in sigsuspend, with this mask:
    uint64_t parkedMask, maskBefore;
    uint32_t delivered;          // counts the handlers that ran (for a sigsuspend outside a handler)
    Cpu sigCpu;                  // the registers of the handler
} Thread;

// A thread is found from its registers (cpu->thread): its own, or those of a
// signal handler that runs for it.
// (Not from the PC thread: when rbxrt calls in, Go may move a goroutine
// between PC threads, but its Cpu stays the same.)
static int nextTid = 1000;
static Thread mainThread;

static Thread* me(Cpu* cpu) { return cpu->thread; }

extern uint64_t stackGuard;   // hostlib.c: the value of __stack_chk_guard

// All threads that exist, for a64_dump_threads and jitFlush
static Thread* allThreads;

// Closes the door to the translated code and waits until everyone is out.
// The caller holds the JIT's lock and is outside itself.
void closeCode(void)
{
    pthread_mutex_lock(&doorLock);
    STORE(&codeClosed, 1);
    pthread_mutex_lock(&listLock);
    for (Thread* t = allThreads; t; t = t->listNext)
        for (int i = 0; LOAD(&t->cpu.inCode) || LOAD(&t->sigCpu.inCode); i++) {
            if (i < 100) __builtin_ia32_pause();
            else usleep(20);
        }
    pthread_mutex_unlock(&listLock);
}
void openCode(void)
{
    STORE(&codeClosed, 0);
    pthread_mutex_unlock(&doorLock);
}

// Fills the Android thread slots and points TPIDR_EL0 at them
static void setupTls(Thread* t)
{
    t->cpu.thread = t;
    t->cpu.outside = 1;                         // it runs nothing yet
    pthread_mutex_init(&t->sigLock, NULL);
    pthread_mutex_lock(&listLock);
    t->listNext = allThreads;
    if (allThreads) allThreads->listPrevious = t;
    allThreads = t;
    pthread_mutex_unlock(&listLock);
    uint64_t* slot0 = &t->tlsSlots[1];          // slots -1 .. 14
    slot0[1] = (uint64_t)(uintptr_t)t;          // TLS_SLOT_THREAD_ID: the thread
    slot0[5] = stackGuard;                      // TLS_SLOT_STACK_GUARD
    t->cpu.tpidr = (uint64_t)(uintptr_t)slot0;
}

static void forgetThread(Thread* t)
{
    pthread_mutex_lock(&listLock);
    if (t->listPrevious) t->listPrevious->listNext = t->listNext; else allThreads = t->listNext;
    if (t->listNext) t->listNext->listPrevious = t->listPrevious;
    pthread_mutex_unlock(&listLock);
}

// The thread id the ARM64 code sees (gettid)
int threadsTid(Cpu* cpu) { return me(cpu)->tid; }

Cpu* threadsMainCpu(void)
{
    if (!mainThread.tid) {
        mainThread.tid = getpid();
        setupTls(&mainThread);
    }
    return &mainThread.cpu;
}

// An ARM64 stack: `size` usable bytes with a guard area below it. A thread
// that uses more stack than it has then stops at the guard (a crash report
// with its ARM64 position) instead of silently overwriting whatever memory
// lies below - often the PC thread's own glibc data, right next to it.
#define STACK_GUARD (64 << 10)
static void* mapStack(size_t* size)
{
    size_t total = *size + STACK_GUARD;
    uint8_t* m = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return MAP_FAILED;
    mprotect(m, STACK_GUARD, PROT_NONE);
    *size = total;                        // stack + stackSize is the whole mapping (for munmap)
    return m;
}

// A new thread state with its own stack, for a thread that the emulator did
// not create itself (a goroutine in rbxrt that calls ARM64 code)
Cpu* threadsNewCpu(size_t stackSize)
{
    Thread* t = calloc(1, sizeof *t);
    t->stackSize = stackSize ? stackSize : 1 << 20;
    t->stack = mapStack(&t->stackSize);
    if (t->stack == MAP_FAILED) { free(t); return NULL; }
    t->cpu.sp = ((uint64_t)(uintptr_t)t->stack + t->stackSize) & ~15ull;
    t->tid = __atomic_add_fetch(&nextTid, 1, __ATOMIC_RELAXED);
    setupTls(t);
    return &t->cpu;
}

static void runKeyDestructors(Thread* t);

static void* threadMain(void* p)
{
    Thread* t = p;
    // This PC thread only carries ARM64 code: it must never be cancelled
    // (glibc would unwind through the emulator's frames, which cannot work).
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, NULL);
    catchCrashesHere(&t->cpu);
    uint64_t arg = t->arg;
    t->result = callGuest(&t->cpu, t->start, &arg, 1);
    runKeyDestructors(t);
    STORE(&t->finished, 1);               // (after this, pthread_join may free it)
    futexWake(&t->finished, 1000);
    return NULL;
}

// bionic's pthread_attr_t: flags (bit 0 = detached), stack base, stack size, ...
static void t_attr_init(Cpu* cpu)
{
    uint8_t* a = PTR(0);
    memset(a, 0, 56);
    *(uint64_t*)(a + 16) = 1 << 20;       // default stack: 1 MB, like Android
    RET(0);
}
static void t_attr_setstacksize(Cpu* cpu) { *(uint64_t*)((uint8_t*)PTR(0) + 16) = X(1); RET(0); }
static void t_attr_getstacksize(Cpu* cpu) { *(uint64_t*)PTR(1) = *(uint64_t*)((uint8_t*)PTR(0) + 16); RET(0); }
// The real stack of a thread: garbage collectors search it for pointers
static void t_getattr_np(Cpu* cpu)        // pthread_getattr_np(thread, attr)
{
    Thread* t = PTR(0);
    uint8_t* a = PTR(1);
    if (!t->stack) { RET(ENOENT); return; }   // the command-line program's first thread
    memset(a, 0, 56);
    *(uint32_t*)a = (uint32_t)(t->detached != 0);
    *(uint64_t*)(a + 8) = (uint64_t)(uintptr_t)t->stack + STACK_GUARD;
    *(uint64_t*)(a + 16) = t->stackSize - STACK_GUARD;
    *(uint64_t*)(a + 24) = STACK_GUARD;
    RET(0);
}
static void t_attr_getstack(Cpu* cpu)     // (attr, void** lowest address, size_t* size)
{
    uint8_t* a = PTR(0);
    *(uint64_t*)PTR(1) = *(uint64_t*)(a + 8);
    *(uint64_t*)PTR(2) = *(uint64_t*)(a + 16);
    RET(0);
}
static void t_attr_destroy(Cpu* cpu) { RET(0); }
static void t_attr_setdetachstate(Cpu* cpu)
{
    uint32_t* flags = PTR(0);
    if (X(1)) *flags |= 1; else *flags &= ~1u;
    RET(0);
}

static void t_create(Cpu* cpu)            // pthread_create(pthread_t* out, attr, start, arg)
{
    Thread* t = calloc(1, sizeof *t);
    uint8_t* attr = PTR(1);
    t->stackSize = attr && *(uint64_t*)(attr + 16) ? *(uint64_t*)(attr + 16) : 1 << 20;
    if (t->stackSize < (256 << 10)) t->stackSize = 256 << 10;
    t->stack = mapStack(&t->stackSize);
    if (t->stack == MAP_FAILED) { free(t); RET(EAGAIN); return; }
    t->cpu.sp = ((uint64_t)(uintptr_t)t->stack + t->stackSize) & ~15ull;
    setupTls(t);
    t->start = X(2);
    t->arg = X(3);
    t->detached = attr && (*(uint32_t*)attr & 1);
    t->tid = __atomic_add_fetch(&nextTid, 1, __ATOMIC_RELAXED);
    t->blocked = me(cpu)->blocked;        // a new thread starts with its creator's mask
    *(uint64_t*)PTR(0) = (uint64_t)(uintptr_t)t;   // the pthread_t the ARM64 code keeps
    pthread_t host;
    pthread_attr_t ha;
    pthread_attr_init(&ha);
    pthread_attr_setdetachstate(&ha, PTHREAD_CREATE_DETACHED);
    pthread_attr_setstacksize(&ha, 2 << 20);       // the PC side: native calls (graphics drivers) can need a lot
    int r = pthread_create(&host, &ha, threadMain, t);
    pthread_attr_destroy(&ha);
    if (getenv("ARM64EMU_VERBOSE")) fprintf(stderr, "arm64emu: new thread %d\n", t->tid);
    RET(r);
}

static void t_join(Cpu* cpu)              // pthread_join(thread, void** result)
{
    Thread* t = PTR(0);
    while (!LOAD(&t->finished)) futexWait(&t->finished, 0, NULL, CLOCK_MONOTONIC);
    if (X(1)) *(uint64_t*)PTR(1) = t->result;
    forgetThread(t);
    munmap(t->stack, t->stackSize);
    free(t);
    RET(0);
}
static void t_detach(Cpu* cpu) { ((Thread*)PTR(0))->detached = 1; RET(0); }
static void t_self(Cpu* cpu) { RET((uint64_t)(uintptr_t)me(cpu)); }
static void t_equal(Cpu* cpu) { RET(X(0) == X(1)); }
static void t_gettid(Cpu* cpu) { RET(me(cpu)->tid); }
static void t_exit(Cpu* cpu)              // pthread_exit(result): end this thread's ARM64 code
{
    cpu->x[0] = X(0);
    cpu->returned = 1;                    // the run loop stops; threadMain sees the result in x0
}

// ------------------------------------------------- thread-local values (keys)

static int nextKey = 1;
static uint64_t keyDestructors[MAX_KEYS];
static void t_key_create(Cpu* cpu)
{
    int k = __atomic_fetch_add(&nextKey, 1, __ATOMIC_RELAXED);
    if (k >= MAX_KEYS) { RET(EAGAIN); return; }
    keyDestructors[k] = X(1);
    *(uint32_t*)PTR(0) = (uint32_t)k;
    RET(0);
}
static void t_key_delete(Cpu* cpu)        // (its number is not used again)
{
    uint32_t k = (uint32_t)X(0);
    if (k < MAX_KEYS) keyDestructors[k] = 0;
    RET(0);
}
// A thread that ends hands its values to the keys' destructors. They may set
// values again: up to 4 rounds, as on Android.
static void runKeyDestructors(Thread* t)
{
    for (int round = 0, again = 1; round < 4 && again; round++) {
        again = 0;
        int n = __atomic_load_n(&nextKey, __ATOMIC_RELAXED);
        for (int k = 1; k < n && k < MAX_KEYS; k++) {
            uint64_t value = t->keyValues[k];
            if (!value || !keyDestructors[k]) continue;
            t->keyValues[k] = 0;
            callGuest(&t->cpu, keyDestructors[k], &value, 1);
            again = 1;
        }
    }
}
static void t_getspecific(Cpu* cpu) { uint32_t k = (uint32_t)X(0); RET(k < MAX_KEYS ? me(cpu)->keyValues[k] : 0); }
static void t_setspecific(Cpu* cpu)
{
    uint32_t k = (uint32_t)X(0);
    if (k < MAX_KEYS) me(cpu)->keyValues[k] = X(1);
    RET(0);
}

static void t_once(Cpu* cpu)              // pthread_once(int* once, void (*fn)(void))
{
    uint32_t* once = PTR(0);              // 0: not yet, 1: a thread is running it right now, 2: done
    for (;;) {
        uint32_t state = LOAD(once);
        if (state == 2) break;
        if (state == 1) { futexWait(once, 1, NULL, CLOCK_MONOTONIC); continue; }
        if (!CAS(once, 0, 1)) continue;
        callGuest(cpu, X(1), NULL, 0);
        STORE(once, 2);
        futexWake(once, 1000);
        break;
    }
    RET(0);
}

// ----------------------------------------------------------------- mutexes
//
// Word 0: type in bits 14-15 (0 normal, 1 recursive, 2 error-checking).
// Word 1: the owner's thread id. Word 2: how often a recursive mutex is locked.
// Word 3: 0 free, 1 locked, 2 locked and someone may be waiting.

static void t_mutexattr_init(Cpu* cpu) { *(uint64_t*)PTR(0) = 0; RET(0); }
static void t_mutexattr_settype(Cpu* cpu) { *(uint64_t*)PTR(0) = X(1) & 3; RET(0); }
static void t_mutex_init(Cpu* cpu)
{
    uint32_t* m = PTR(0);
    memset(m, 0, 40);
    if (X(1)) m[0] = (uint32_t)((*(uint64_t*)PTR(1) & 3) << 14);
    RET(0);
}
static int mutexType(const uint32_t* m) { return (m[0] >> 14) & 3; }

static int tryLock(Cpu* cpu, uint32_t* m)
{
    uint32_t tid = (uint32_t)me(cpu)->tid;
    if (CAS(&m[3], 0, 1)) { __atomic_store_n(&m[1], tid, __ATOMIC_RELAXED); m[2] = 1; return 0; }
    if (__atomic_load_n(&m[1], __ATOMIC_RELAXED) == tid) {   // (only this thread itself writes its id there)
        if (mutexType(m) == 1) { m[2]++; return 0; }
        if (mutexType(m) == 2) return EDEADLK;
    }
    return EBUSY;
}
// clock and deadline: for a lock that gives up at some point
static int lockMutex(Cpu* cpu, uint32_t* m, const struct timespec* deadline, int clock)
{
    int r = tryLock(cpu, m);
    if (r != EBUSY) return r;
    for (int i = 0; i < 100; i++) {       // most locks are held only for a moment
        __builtin_ia32_pause();
        if (LOAD(&m[3]) == 0 && (r = tryLock(cpu, m)) != EBUSY) return r;
    }
    while (__atomic_exchange_n(&m[3], 2, __ATOMIC_SEQ_CST) != 0)
        if (futexWait(&m[3], 2, deadline, clock) == ETIMEDOUT) return ETIMEDOUT;
    __atomic_store_n(&m[1], (uint32_t)me(cpu)->tid, __ATOMIC_RELAXED);
    m[2] = 1;
    return 0;
}
static void releaseMutex(uint32_t* m)
{
    __atomic_store_n(&m[1], 0, __ATOMIC_RELAXED);
    if (__atomic_exchange_n(&m[3], 0, __ATOMIC_SEQ_CST) == 2) futexWake(&m[3], 1);
}
static void t_mutex_lock(Cpu* cpu) { RET(lockMutex(cpu, PTR(0), NULL, CLOCK_MONOTONIC)); }
static void t_mutex_timedlock(Cpu* cpu) { RET(lockMutex(cpu, PTR(0), PTR(1), CLOCK_REALTIME)); }
static void t_mutex_trylock(Cpu* cpu)
{
    int r = tryLock(cpu, PTR(0));
    RET(r == EDEADLK ? EBUSY : r);
}
static void t_mutex_unlock(Cpu* cpu)
{
    uint32_t* m = PTR(0);
    if (LOAD(&m[3]) == 0 || __atomic_load_n(&m[1], __ATOMIC_RELAXED) != (uint32_t)me(cpu)->tid) { RET(EPERM); return; }
    if (mutexType(m) != 1 || --m[2] == 0) releaseMutex(m);
    RET(0);
}

// --------------------------------------------------------- condition variables
//
// Word 0: a counter that goes up with every signal. Word 1: the clock for
// timeouts. Word 2: how many threads wait.

static void t_condattr_init(Cpu* cpu) { *(uint64_t*)PTR(0) = CLOCK_REALTIME; RET(0); }
static void t_condattr_setclock(Cpu* cpu) { *(uint64_t*)PTR(0) = X(1); RET(0); }
static void t_cond_init(Cpu* cpu)
{
    uint32_t* c = PTR(0);
    memset(c, 0, 48);
    c[1] = X(1) ? (uint32_t)*(uint64_t*)PTR(1) : CLOCK_REALTIME;
    RET(0);
}
static int condWait(Cpu* cpu, const struct timespec* deadline)
{
    uint32_t* c = PTR(0);
    uint32_t* m = PTR(1);
    __sync_fetch_and_add(&c[2], 1);
    uint32_t seen = LOAD(&c[0]);
    uint32_t depth = m[2];
    releaseMutex(m);
    int r = futexWait(&c[0], seen, deadline, c[1] == CLOCK_MONOTONIC ? CLOCK_MONOTONIC : CLOCK_REALTIME);
    __sync_fetch_and_sub(&c[2], 1);
    lockMutex(cpu, m, NULL, CLOCK_MONOTONIC);
    m[2] = depth;
    return r == ETIMEDOUT ? ETIMEDOUT : 0;     // (waking up for no reason is allowed: programs check again)
}
static void t_cond_wait(Cpu* cpu) { RET(condWait(cpu, NULL)); }
static void t_cond_timedwait(Cpu* cpu) { RET(condWait(cpu, PTR(2))); }
static void wakeCond(uint32_t* c, int count)
{
    __sync_fetch_and_add(&c[0], 1);
    if (LOAD(&c[2])) futexWake(&c[0], count);
}
static void t_cond_signal(Cpu* cpu) { wakeCond(PTR(0), 1); RET(0); }
static void t_cond_broadcast(Cpu* cpu) { wakeCond(PTR(0), 1 << 30); RET(0); }

// ---------------------------------------------------------- read/write locks
//
// Word 0: number of readers, or WRITING. Word 1: the writer's thread id.
// Word 2: a counter that goes up when the lock becomes free. Word 3: how many wait.

#define WRITING 0x80000000u
static void t_rwlock_init(Cpu* cpu) { memset(PTR(0), 0, 56); RET(0); }
static int tryRead(Cpu* cpu, uint32_t* l)
{
    (void)cpu;
    uint32_t n = LOAD(&l[0]);
    while (!(n & WRITING)) {
        if (CAS(&l[0], n, n + 1)) return 0;
        n = LOAD(&l[0]);
    }
    return EBUSY;
}
static int tryWrite(Cpu* cpu, uint32_t* l)
{
    if (!CAS(&l[0], 0, WRITING)) return EBUSY;
    __atomic_store_n(&l[1], (uint32_t)me(cpu)->tid, __ATOMIC_RELAXED);
    return 0;
}
static int lockRw(Cpu* cpu, uint32_t* l, int (*try)(Cpu*, uint32_t*))
{
    for (int i = 0; i < 50; i++) {
        if (try(cpu, l) == 0) return 0;
        if (__atomic_load_n(&l[1], __ATOMIC_RELAXED) == (uint32_t)me(cpu)->tid) return EDEADLK;
        __builtin_ia32_pause();
    }
    __sync_fetch_and_add(&l[3], 1);
    for (;;) {
        uint32_t seen = LOAD(&l[2]);
        if (try(cpu, l) == 0) break;
        futexWait(&l[2], seen, NULL, CLOCK_MONOTONIC);
    }
    __sync_fetch_and_sub(&l[3], 1);
    return 0;
}
static void t_rwlock_rdlock(Cpu* cpu) { RET(lockRw(cpu, PTR(0), tryRead)); }
static void t_rwlock_wrlock(Cpu* cpu) { RET(lockRw(cpu, PTR(0), tryWrite)); }
static void t_rwlock_tryrdlock(Cpu* cpu) { RET(tryRead(cpu, PTR(0))); }
static void t_rwlock_trywrlock(Cpu* cpu) { RET(tryWrite(cpu, PTR(0))); }
static void t_rwlock_unlock(Cpu* cpu)
{
    uint32_t* l = PTR(0);
    uint32_t n = LOAD(&l[0]);
    if (n == 0) { RET(EPERM); return; }
    if (n & WRITING) {
        __atomic_store_n(&l[1], 0, __ATOMIC_RELAXED);
        STORE(&l[0], 0);
        n = 0;
    } else {
        n = __sync_sub_and_fetch(&l[0], 1);
    }
    if (n == 0) {
        __sync_fetch_and_add(&l[2], 1);
        if (LOAD(&l[3])) futexWake(&l[2], 1 << 30);
    }
    RET(0);
}

// --------------------------------------------------------------- semaphores

// Word 0: the count. Word 1: how many threads wait.

static void t_sem_init(Cpu* cpu)
{
    uint32_t* s = PTR(0);
    s[1] = 0;
    STORE(&s[0], (uint32_t)X(2));
    RET(0);
}
static void t_sem_post(Cpu* cpu)
{
    uint32_t* s = PTR(0);
    __sync_fetch_and_add(&s[0], 1);
    if (LOAD(&s[1])) futexWake(&s[0], 1);
    RET(0);
}
static int trySem(uint32_t* s)
{
    uint32_t n = LOAD(&s[0]);
    while (n) {
        if (CAS(&s[0], n, n - 1)) return 1;
        n = LOAD(&s[0]);
    }
    return 0;
}
static int waitSem(uint32_t* s, const struct timespec* deadline)
{
    if (trySem(s)) return 0;
    int r = 0;
    __sync_fetch_and_add(&s[1], 1);
    while (!trySem(s))
        if (futexWait(&s[0], 0, deadline, CLOCK_REALTIME) == ETIMEDOUT) { r = trySem(s) ? 0 : ETIMEDOUT; break; }
    __sync_fetch_and_sub(&s[1], 1);
    return r;
}
static void semResult(Cpu* cpu, int error) { if (error) errno = error; RET(error ? -1 : 0); }
static void t_sem_wait(Cpu* cpu) { semResult(cpu, waitSem(PTR(0), NULL)); }
static void t_sem_timedwait(Cpu* cpu) { semResult(cpu, waitSem(PTR(0), PTR(1))); }
static void t_sem_trywait(Cpu* cpu) { semResult(cpu, trySem(PTR(0)) ? 0 : EAGAIN); }
static void t_sem_getvalue(Cpu* cpu) { *(int*)PTR(1) = (int)LOAD((uint32_t*)PTR(0)); RET(0); }

// --------------------------------------------------------- waiting and sleeping

// futex(addr, op, value, timeout, addr2, value3): the Linux building block for
// locks. ARM64 and the PC number its operations alike, and ARM64 addresses are
// real addresses: the PC's own does it all. Returns the result or -errno.
long threadsFutex(uint64_t addr, uint64_t op, uint64_t value, uint64_t timeout, uint64_t addr2, uint64_t value3)
{
    long r = syscall(SYS_futex, addr, (int)op, (uint32_t)value, timeout, addr2, (uint32_t)value3);
    return r < 0 ? -errno : r;
}

static void t_usleep(Cpu* cpu) { RET(usleep((useconds_t)X(0))); }
static void t_nanosleep(Cpu* cpu) { RET(nanosleep(PTR(0), PTR(1))); }
static void t_sched_yield(Cpu* cpu) { RET(sched_yield()); }

// ----------------------------------------------------------------- signals
//
// Signals that ARM64 threads send each other with pthread_kill. Garbage
// collectors (Boehm's, in Unity games) stop all threads this way: the handler
// of the first signal reports back and waits in sigsuspend for the second.
//
// No signal of the PC is involved. A handler gets registers of its own
// (sigCpu), so any PC thread can run it:
// - a thread that runs ARM64 code looks for signals every ~4096 instructions
//   and runs its handler itself;
// - for a thread that is "outside" (in a host function, perhaps asleep, or
//   idle), the sender runs it. The thread stays asleep and notices nothing,
//   unless it wants to run ARM64 code again: goInside waits until the handler
//   is done.
// A handler that calls sigsuspend is parked: its registers are kept, and who
// sends the next signal continues it.
//
// The order that makes it safe: the thread sets `outside` and then reads
// `pending`/`suspended`; the sender sets those and then reads `outside`.

#define NSIG64 65
static struct { uint64_t handler, mask; uint32_t flags; } actions[NSIG64];
static pthread_mutex_t actionLock = PTHREAD_MUTEX_INITIALIZER;
#define BIT(sig) (1ull << ((sig) - 1))
#define A64_SIGINFO 4
#define A64_NODEFER 0x40000000u

static int isHandler(Cpu* cpu) { return cpu == &me(cpu)->sigCpu; }

// Starts `sig`'s handler on t->sigCpu and runs it until it returns or parks.
// `from`: the registers it interrupts.
static void startHandler(Thread* t, int sig, const Cpu* from)
{
    pthread_mutex_lock(&actionLock);
    uint64_t handler = actions[sig].handler, mask = actions[sig].mask;
    uint32_t flags = actions[sig].flags;
    pthread_mutex_unlock(&actionLock);
    if (handler <= 1) return;                    // default or ignored: nothing to run
    Cpu* c = &t->sigCpu;
    if (c != from) *c = *from;
    c->inCode = c->hostStub = 0;
    c->outside = 0;
    c->exclusiveAddr = 0;
    c->jitLinkSite = 0;

    // All registers go onto the thread's stack, as the kernel's do: a garbage
    // collector finds pointers there that live only in a register.
    // siginfo (128 bytes), then the ucontext: mcontext at +176 with the fault
    // address, x0-x30, sp, pc, pstate; then the SIMD registers' record.
    uint64_t frame = (from->sp - 128 - 1024 - 64) & ~15ull;
    uint8_t* info = (uint8_t*)(uintptr_t)frame;
    memset(info, 0, 128 + 1024);
    *(int32_t*)info = sig;
    *(int32_t*)(info + 8) = -6;                  // SI_TKILL
    uint8_t* uc = info + 128;
    *(uint64_t*)(uc + 40) = t->blocked;          // uc_sigmask
    uint64_t* regs = (uint64_t*)(uc + 176 + 8);
    memcpy(regs, from->x, sizeof from->x);
    regs[31] = from->sp;
    regs[32] = from->pc;
    uint32_t* fp = (uint32_t*)(uc + 176 + 288);
    fp[0] = 0x46508001;                          // FPSIMD_MAGIC, size, fpsr, fpcr
    fp[1] = 528;
    fp[2] = from->fpsr;
    fp[3] = from->fpcr;
    memcpy(fp + 4, from->vr, sizeof from->vr);

    uint64_t before = t->blocked;
    t->blocked |= mask | (flags & A64_NODEFER ? 0 : BIT(sig));
    c->sp = frame;
    c->x[0] = (uint64_t)sig;
    c->x[1] = flags & A64_SIGINFO ? frame : 0;
    c->x[2] = flags & A64_SIGINFO ? frame + 128 : 0;
    c->x[30] = guestReturnAddress;
    c->pc = handler;
    resumeGuest(c);
    if (t->parked) t->maskBefore = before;
    else t->blocked = before;
    __sync_fetch_and_add(&t->delivered, 1);
    futexWake(&t->delivered, 1000);
}

// Runs what is pending. The caller holds t->sigLock, and t->suspended is set.
static void deliver(Thread* t)
{
    for (;;) {
        uint64_t ready = LOAD(&t->pending) & ~t->blocked;
        if (!ready) break;
        int sig = __builtin_ctzll(ready) + 1;
        __sync_fetch_and_and(&t->pending, ~BIT(sig));
        if (!t->parked) { startHandler(t, sig, &t->cpu); continue; }

        // It waits in sigsuspend: this signal's handler runs, then the wait is over
        Cpu waiting = t->sigCpu;
        uint64_t mask = t->parkedMask, outer = t->maskBefore;
        t->parked = 0;
        startHandler(t, sig, &waiting);
        if (t->parked) {
            fprintf(stderr, "arm64emu: a signal handler waits inside another one: not supported\n");
            abort();
        }
        waiting.executed = t->sigCpu.executed;
        t->sigCpu = waiting;
        t->sigCpu.x[0] = (uint64_t)-1;           // sigsuspend returns -1, EINTR
        t->sigCpu.errnoValue = EINTR;
        t->blocked = mask;                       // what was blocked before sigsuspend
        resumeGuest(&t->sigCpu);
        if (t->parked) t->maskBefore = outer;
        else t->blocked = outer;
    }
    if (!t->parked) {
        STORE(&t->suspended, 0);
        futexWake(&t->suspended, 1000);
    }
}

// Runs t's handlers here, if t stands still
static void tryDeliver(Thread* t)
{
    pthread_mutex_lock(&t->sigLock);
    int already = LOAD(&t->suspended) != 0;      // parked in sigsuspend
    if (!already) STORE(&t->suspended, 1);
    if (already || LOAD(&t->cpu.outside)) deliver(t);
    else { STORE(&t->suspended, 0); futexWake(&t->suspended, 1000); }   // it will look itself
    pthread_mutex_unlock(&t->sigLock);
}

static int hasSignal(Thread* t) { return (LOAD(&t->pending) & ~__atomic_load_n(&t->blocked, __ATOMIC_RELAXED)) != 0; }

void goOutside(Cpu* cpu)
{
    if (isHandler(cpu)) return;
    STORE(&cpu->outside, 1);
    if (hasSignal(me(cpu))) tryDeliver(me(cpu));
}
void goInside(Cpu* cpu)
{
    if (isHandler(cpu)) return;
    Thread* t = me(cpu);
    STORE(&cpu->outside, 0);
    while (LOAD(&t->suspended)) futexWait(&t->suspended, 1, NULL, CLOCK_MONOTONIC);
}
void checkSignals(Cpu* cpu)
{
    if (isHandler(cpu) || !hasSignal(me(cpu))) return;
    goOutside(cpu);
    goInside(cpu);
}

static void t_kill(Cpu* cpu)              // pthread_kill(thread, sig)
{
    Thread* t = PTR(0);
    int sig = (int)X(1);
    if (sig < 0 || sig >= NSIG64) { RET(EINVAL); return; }
    if (LOAD(&t->finished)) { RET(ESRCH); return; }
    if (sig && LOAD(&actions[sig].handler) > 1) {
        __sync_fetch_and_or(&t->pending, BIT(sig));
        if (cpu != &t->sigCpu) tryDeliver(t);    // (a handler's own thread: `deliver` sees it when this handler ends)
    }
    RET(0);
}

// bionic's struct sigaction: int flags, handler (+8), mask (+16), restorer (+24)
static void t_sigaction(Cpu* cpu)
{
    int sig = (int)X(0);
    uint8_t *new = PTR(1), *old = PTR(2);
    if (sig < 1 || sig >= NSIG64) { errno = EINVAL; RET(-1); return; }
    pthread_mutex_lock(&actionLock);
    uint64_t handler = actions[sig].handler, mask = actions[sig].mask;
    uint32_t flags = actions[sig].flags;
    if (new) {
        actions[sig].flags = *(uint32_t*)new;
        actions[sig].mask = *(uint64_t*)(new + 16);
        STORE(&actions[sig].handler, *(uint64_t*)(new + 8));
    }
    pthread_mutex_unlock(&actionLock);
    if (old) {
        memset(old, 0, 32);
        *(uint32_t*)old = flags;
        *(uint64_t*)(old + 8) = handler;
        *(uint64_t*)(old + 16) = mask;
    }
    RET(0);
}
static void t_signal(Cpu* cpu)
{
    int sig = (int)X(0);
    if (sig < 1 || sig >= NSIG64) { errno = EINVAL; RET(-1); return; }
    pthread_mutex_lock(&actionLock);
    uint64_t old = actions[sig].handler;
    actions[sig].flags = 0;
    actions[sig].mask = 0;
    STORE(&actions[sig].handler, X(1));
    pthread_mutex_unlock(&actionLock);
    RET(old);
}

static int changeMask(Cpu* cpu)           // (how, set, old)
{
    Thread* t = me(cpu);
    const uint64_t* set = PTR(1);
    uint64_t before = t->blocked;
    if (set) {
        uint64_t v = *set & ~(BIT(9) | BIT(19));     // SIGKILL and SIGSTOP cannot be blocked
        switch ((int)X(0)) {
        case 0: v = before | v; break;               // SIG_BLOCK
        case 1: v = before & ~v; break;              // SIG_UNBLOCK
        case 2: break;                               // SIG_SETMASK
        default: return EINVAL;
        }
        STORE(&t->blocked, v);
    }
    if (X(2)) *(uint64_t*)PTR(2) = before;
    return 0;
}
static void t_sigmask(Cpu* cpu)           // pthread_sigmask, sigprocmask
{
    int r = changeMask(cpu);
    if (!isHandler(cpu) && hasSignal(me(cpu))) tryDeliver(me(cpu));   // (this thread is outside: hostCall)
    RET(r);
}
static void t_sigprocmask(Cpu* cpu)
{
    t_sigmask(cpu);
    if (X(0)) { errno = (int)X(0); RET(-1); }
}

// Sets of signals (sigset_t: 64 bits)
static void t_sigemptyset(Cpu* cpu) { *(uint64_t*)PTR(0) = 0; RET(0); }
static void t_sigfillset(Cpu* cpu) { *(uint64_t*)PTR(0) = ~0ull; RET(0); }
static int goodSignal(Cpu* cpu)
{
    if (X(1) - 1 < 64) return 1;
    errno = EINVAL;
    RET(-1);
    return 0;
}
static void t_sigaddset(Cpu* cpu) { if (goodSignal(cpu)) { *(uint64_t*)PTR(0) |= BIT(X(1)); RET(0); } }
static void t_sigdelset(Cpu* cpu) { if (goodSignal(cpu)) { *(uint64_t*)PTR(0) &= ~BIT(X(1)); RET(0); } }
static void t_sigismember(Cpu* cpu) { if (goodSignal(cpu)) RET((*(uint64_t*)PTR(0) & BIT(X(1))) != 0); }

static void t_sigsuspend(Cpu* cpu)        // waits until a signal's handler has run
{
    Thread* t = me(cpu);
    uint64_t mask = *(uint64_t*)PTR(0);
    if (isHandler(cpu)) {                 // park: resumeGuest returns, `deliver` goes on later
        t->parkedMask = t->blocked;
        t->blocked = mask;
        t->parked = 1;
        cpu->returned = 1;
        return;
    }
    uint32_t seen = LOAD(&t->delivered);
    uint64_t before = t->blocked;
    STORE(&t->blocked, mask);
    if (hasSignal(t)) tryDeliver(t);
    while (LOAD(&t->delivered) == seen) futexWait(&t->delivered, seen, NULL, CLOCK_MONOTONIC);
    while (LOAD(&t->suspended)) futexWait(&t->suspended, 1, NULL, CLOCK_MONOTONIC);
    STORE(&t->blocked, before);
    errno = EINTR;
    RET(-1);
}

// ------------------------------------------------------------------- table

const ThreadFn threadFunctions[] = {
    {"pthread_create", t_create}, {"pthread_join", t_join}, {"pthread_detach", t_detach},
    {"pthread_self", t_self}, {"pthread_equal", t_equal}, {"pthread_exit", t_exit}, {"gettid", t_gettid},
    {"pthread_attr_init", t_attr_init}, {"pthread_attr_setstacksize", t_attr_setstacksize},
    {"pthread_attr_getstacksize", t_attr_getstacksize}, {"pthread_attr_setdetachstate", t_attr_setdetachstate},
    {"pthread_getattr_np", t_getattr_np}, {"pthread_attr_getstack", t_attr_getstack},
    {"pthread_attr_destroy", t_attr_destroy}, {"pthread_kill", t_kill}, {"sigaction", t_sigaction},
    {"signal", t_signal}, {"pthread_sigmask", t_sigmask}, {"sigprocmask", t_sigprocmask},
    {"sigemptyset", t_sigemptyset}, {"sigfillset", t_sigfillset}, {"sigaddset", t_sigaddset},
    {"sigdelset", t_sigdelset}, {"sigismember", t_sigismember},
    {"sigsuspend", t_sigsuspend}, {"pthread_key_delete", t_key_delete},
    {"pthread_key_create", t_key_create}, {"pthread_getspecific", t_getspecific},
    {"pthread_setspecific", t_setspecific}, {"pthread_once", t_once},
    {"pthread_mutexattr_init", t_mutexattr_init}, {"pthread_mutexattr_settype", t_mutexattr_settype},
    {"pthread_mutex_init", t_mutex_init}, {"pthread_mutex_lock", t_mutex_lock},
    {"pthread_mutex_trylock", t_mutex_trylock}, {"pthread_mutex_unlock", t_mutex_unlock},
    {"pthread_condattr_init", t_condattr_init}, {"pthread_condattr_setclock", t_condattr_setclock},
    {"pthread_cond_init", t_cond_init}, {"pthread_cond_wait", t_cond_wait},
    {"pthread_cond_timedwait", t_cond_timedwait}, {"pthread_cond_signal", t_cond_signal},
    {"pthread_cond_broadcast", t_cond_broadcast},
    {"pthread_rwlock_init", t_rwlock_init}, {"pthread_rwlock_rdlock", t_rwlock_rdlock},
    {"pthread_rwlock_wrlock", t_rwlock_wrlock}, {"pthread_rwlock_unlock", t_rwlock_unlock},
    {"pthread_mutex_timedlock", t_mutex_timedlock},
    {"pthread_rwlock_tryrdlock", t_rwlock_tryrdlock}, {"pthread_rwlock_trywrlock", t_rwlock_trywrlock},
    {"sem_timedwait", t_sem_timedwait}, {"sem_trywait", t_sem_trywait}, {"sem_getvalue", t_sem_getvalue},
    {"sem_init", t_sem_init}, {"sem_post", t_sem_post}, {"sem_wait", t_sem_wait},
    {"usleep", t_usleep}, {"nanosleep", t_nanosleep}, {"sched_yield", t_sched_yield},
    {NULL, NULL},
};

// Prints where every emulated thread is: for finding out what a hung program
// waits for. Reads the registers while the threads run (a snapshot; a running
// thread's values may be a moment old).
void a64_dump_threads(void)
{
    pthread_mutex_lock(&listLock);
    int n = 0;
    for (Thread* t = allThreads; t; t = t->listNext) n++;
    fprintf(stderr, "arm64emu: %d threads\n", n);
    for (Thread* t = allThreads; t; t = t->listNext) {
        Cpu* c = &t->cpu;
        char pcAt[160], lrAt[160];
        describeGuestAddress(c->pc, pcAt, sizeof pcAt);
        describeGuestAddress(c->x[30], lrAt, sizeof lrAt);
        if (t->finished) { fprintf(stderr, "  tid %d: finished\n", t->tid); continue; }
        fprintf(stderr, "  tid %d: %s%s, %lu instructions\n      pc %s\n      lr %s\n      x0 %#lx x1 %#lx x2 %#lx\n",
                t->tid, c->hostStub ? "in host function " : "running ARM64 code",
                c->hostStub ? stubName(c->hostStub - 1) : "", (unsigned long)c->executed, pcAt, lrAt,
                (unsigned long)c->x[0], (unsigned long)c->x[1], (unsigned long)c->x[2]);
    }
    pthread_mutex_unlock(&listLock);
}
