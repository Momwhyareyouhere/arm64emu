// threads.c: threads for ARM64 code.
//
// Every ARM64 thread is a real thread on the PC, with its own registers (Cpu)
// and stack. But only one of them runs ARM64 code at a time: it has to hold
// the "global lock". Every few thousand instructions the running thread
// passes the lock on, so all threads make progress. Threads that wait (for a
// lock, a condition, sleep or a file) give the lock away while waiting.
//
// Why only one at a time? The emulated memory is shared, and ARM64's atomic
// instructions must not be interrupted halfway. With one runner, the
// emulator's simple atomics stay correct, and locks can be built on plain
// memory. (Many cores at once would be a later speed-up.)
//
// The lock is a "ticket lock": like a ticket machine at a counter, threads are
// served in the order they asked, so no thread waits forever.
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
#include <time.h>
#include <unistd.h>

#include "cpu.h"
#include "threads.h"

#define X(n) (cpu->x[n])
#define PTR(n) ((void*)(uintptr_t)cpu->x[n])
#define RET(v) (cpu->x[0] = (uint64_t)(v))

// ------------------------------------------------------------ the global lock

static pthread_mutex_t gm = PTHREAD_MUTEX_INITIALIZER;
// One wake-up slot per ticket (modulo TURN_SLOTS): a handover wakes only the
// thread whose ticket is next, not every waiting thread (with ~50 threads,
// a broadcast woke dozens of them per handover, and all but one went back to
// sleep at once). Two waiters share a slot only when 64 tickets apart.
#define TURN_SLOTS 64
static pthread_cond_t turnChanged[TURN_SLOTS];
static pthread_once_t turnOnce = PTHREAD_ONCE_INIT;
static void initTurnSlots(void) { for (int i = 0; i < TURN_SLOTS; i++) pthread_cond_init(&turnChanged[i], NULL); }
static pthread_cond_t somethingHappened = PTHREAD_COND_INITIALIZER;  // an unlock, signal, post or thread end
static uint64_t nextTicket, nowServing, events;
volatile int threadsWaiting;          // read by the run loop: does anyone want a turn?
uint64_t lockHandovers;               // counts turns; used for exclusive load/store (ldxr/stxr)

// Called with gm held: wait for our turn
static void takeTurnLocked(void)
{
    uint64_t t = nextTicket++;
    __atomic_add_fetch(&threadsWaiting, 1, __ATOMIC_RELAXED);
    while (nowServing != t) pthread_cond_wait(&turnChanged[t % TURN_SLOTS], &gm);
    __atomic_sub_fetch(&threadsWaiting, 1, __ATOMIC_RELAXED);
    lockHandovers++;
}
static void giveTurnLocked(void)
{
    nowServing++;
    pthread_cond_broadcast(&turnChanged[nowServing % TURN_SLOTS]);   // (usually exactly one waiter)
}

void globalLock(void)
{
    pthread_once(&turnOnce, initTurnSlots);
    pthread_mutex_lock(&gm);
    takeTurnLocked();
    pthread_mutex_unlock(&gm);
}
void globalUnlock(void)
{
    pthread_mutex_lock(&gm);
    giveTurnLocked();
    pthread_mutex_unlock(&gm);
}
// Let a waiting thread run (called from the run loop now and then)
void globalYield(void)
{
    pthread_mutex_lock(&gm);
    giveTurnLocked();
    takeTurnLocked();
    pthread_mutex_unlock(&gm);
}

// Something other threads may wait for has happened (a mutex was unlocked ...)
static void announce(void)
{
    pthread_mutex_lock(&gm);
    events++;
    pthread_cond_broadcast(&somethingHappened);
    pthread_mutex_unlock(&gm);
}

// Gives up the turn until something happens (or until `deadline`, if given),
// then waits for a turn again. Returns 0, or ETIMEDOUT.
static int waitForEvent(const struct timespec* deadline)
{
    int result = 0;
    pthread_mutex_lock(&gm);
    uint64_t seen = events;
    giveTurnLocked();
    while (events == seen) {
        if (!deadline) pthread_cond_wait(&somethingHappened, &gm);
        else if (pthread_cond_timedwait(&somethingHappened, &gm, deadline) == ETIMEDOUT) { result = ETIMEDOUT; break; }
    }
    takeTurnLocked();
    pthread_mutex_unlock(&gm);
    return result;
}

// --------------------------------------------------------------- threads

typedef struct Thread {
    Cpu cpu;
    uint64_t start, arg, result;
    int tid, finished, detached;
    uint64_t keyValues[MAX_KEYS];
    void* stack;
    size_t stackSize;
    // Android's per-thread slots (bionic): TPIDR_EL0 points at slot 0, and
    // slot -1 sits just before it. Code compiled for Android reads its stack
    // guard from slot 5 at the start of most functions.
    uint64_t tlsSlots[16];
} Thread;

// A thread is found from its registers: the Cpu is the first member of Thread.
// (Not from the PC thread: when rbxrt calls in, Go may move a goroutine
// between PC threads, but its Cpu stays the same.)
static int nextTid = 1000;
static Thread mainThread;

static Thread* me(Cpu* cpu) { return (Thread*)cpu; }

extern uint64_t stackGuard;   // hostlib.c: the value of __stack_chk_guard

// Fills the Android thread slots and points TPIDR_EL0 at them
// Every thread, for a64_dump_threads (never removed: a finished thread just says so)
#define MAX_LISTED 1024
static Thread* allThreads[MAX_LISTED];
static int allThreadCount;

static void setupTls(Thread* t)
{
    int slot = __atomic_fetch_add(&allThreadCount, 1, __ATOMIC_RELAXED);
    if (slot < MAX_LISTED) __atomic_store_n(&allThreads[slot], t, __ATOMIC_RELEASE);
    uint64_t* slot0 = &t->tlsSlots[1];          // slots -1 .. 14
    slot0[1] = (uint64_t)(uintptr_t)t;          // TLS_SLOT_THREAD_ID: the thread
    slot0[5] = stackGuard;                      // TLS_SLOT_STACK_GUARD
    t->cpu.tpidr = (uint64_t)(uintptr_t)slot0;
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

static void* threadMain(void* p)
{
    Thread* t = p;
    // This PC thread only carries ARM64 code: it must never be cancelled
    // (glibc would unwind through the emulator's frames, which cannot work).
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, NULL);
    globalLock();
    catchCrashesHere(&t->cpu);
    uint64_t arg = t->arg;
    t->result = callGuest(&t->cpu, t->start, &arg, 1);
    t->finished = 1;
    globalUnlock();
    announce();                           // wake up pthread_join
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
    while (!t->finished) waitForEvent(NULL);
    if (X(1)) *(uint64_t*)PTR(1) = t->result;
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
static void t_key_create(Cpu* cpu)
{
    int k = __atomic_fetch_add(&nextKey, 1, __ATOMIC_RELAXED);
    if (k >= MAX_KEYS) { RET(EAGAIN); return; }
    *(uint32_t*)PTR(0) = (uint32_t)k;
    RET(0);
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
    int* once = PTR(0);
    while (*once == 1) waitForEvent(NULL);   // another thread is running it right now
    if (*once == 0) {
        *once = 1;
        callGuest(cpu, X(1), NULL, 0);
        *once = 2;
        announce();
    }
    RET(0);
}

// ----------------------------------------------------------------- mutexes
//
// Word 0: type in bits 14-15 (0 normal, 1 recursive, 2 error-checking), bit 0 = locked
// Word 1: the owner's thread id. Word 2: how often a recursive mutex is locked.

static void t_mutexattr_init(Cpu* cpu) { *(uint64_t*)PTR(0) = 0; RET(0); }
static void t_mutexattr_settype(Cpu* cpu) { *(uint64_t*)PTR(0) = X(1) & 3; RET(0); }
static void t_mutex_init(Cpu* cpu)
{
    uint32_t* m = PTR(0);
    memset(m, 0, 40);
    if (X(1)) m[0] = (uint32_t)((*(uint64_t*)PTR(1) & 3) << 14);
    RET(0);
}
static int tryLock(Cpu* cpu, uint32_t* m)
{
    int tid = me(cpu)->tid, type = (m[0] >> 14) & 3;
    if (!(m[0] & 1)) { m[0] |= 1; m[1] = (uint32_t)tid; m[2] = 1; return 0; }
    if ((int)m[1] == tid) {
        if (type == 1) { m[2]++; return 0; }
        if (type == 2) return EDEADLK;
    }
    return EBUSY;
}
static void t_mutex_lock(Cpu* cpu)
{
    uint32_t* m = PTR(0);
    int r;
    while ((r = tryLock(cpu, m)) == EBUSY) waitForEvent(NULL);
    RET(r);
}
static void t_mutex_trylock(Cpu* cpu) { RET(tryLock(cpu, PTR(0))); }
static void unlockMutex(uint32_t* m)
{
    if (((m[0] >> 14) & 3) == 1 && --m[2] > 0) return;
    m[0] &= ~1u;
    m[1] = 0;
    announce();
}
static void t_mutex_unlock(Cpu* cpu)
{
    uint32_t* m = PTR(0);
    if (!(m[0] & 1) || (int)m[1] != me(cpu)->tid) { RET(EPERM); return; }
    unlockMutex(m);
    RET(0);
}

// --------------------------------------------------------- condition variables
//
// Word 0: a counter that goes up with every signal. Word 1: the clock for timeouts.

static void t_condattr_init(Cpu* cpu) { *(uint64_t*)PTR(0) = CLOCK_REALTIME; RET(0); }
static void t_condattr_setclock(Cpu* cpu) { *(uint64_t*)PTR(0) = X(1); RET(0); }
static void t_cond_init(Cpu* cpu)
{
    uint32_t* c = PTR(0);
    memset(c, 0, 48);
    c[1] = X(1) ? (uint32_t)*(uint64_t*)PTR(1) : CLOCK_REALTIME;
    RET(0);
}
static int condWait(Cpu* cpu, const struct timespec* guestDeadline)
{
    uint32_t* c = PTR(0);
    uint32_t* m = PTR(1);
    uint32_t seen = c[0];
    struct timespec deadline;
    if (guestDeadline) {
        // The PC waits with CLOCK_REALTIME: turn a monotonic deadline into a real-time one
        deadline = *guestDeadline;
        if (c[1] == CLOCK_MONOTONIC) {
            struct timespec mono, real;
            clock_gettime(CLOCK_MONOTONIC, &mono);
            clock_gettime(CLOCK_REALTIME, &real);
            int64_t ns = (deadline.tv_sec - mono.tv_sec) * 1000000000ll + (deadline.tv_nsec - mono.tv_nsec);
            int64_t t = real.tv_sec * 1000000000ll + real.tv_nsec + ns;
            deadline.tv_sec = t / 1000000000ll;
            deadline.tv_nsec = t % 1000000000ll;
        }
    }
    int type = (m[0] >> 14) & 3;
    uint32_t depth = m[2];
    m[2] = 1;
    unlockMutex(m);
    int r = 0;
    while (c[0] == seen && r == 0) r = waitForEvent(guestDeadline ? &deadline : NULL);
    while (tryLock(cpu, m) == EBUSY) waitForEvent(NULL);
    if (type == 1) m[2] = depth;
    return r;
}
static void t_cond_wait(Cpu* cpu) { RET(condWait(cpu, NULL)); }
static void t_cond_timedwait(Cpu* cpu) { RET(condWait(cpu, PTR(2))); }
static void t_cond_signal(Cpu* cpu) { ((uint32_t*)PTR(0))[0]++; announce(); RET(0); }

// ---------------------------------------------------------- read/write locks
//
// Word 0: number of readers. Word 1: the writer's thread id (0 = none).

static void t_rwlock_init(Cpu* cpu) { memset(PTR(0), 0, 56); RET(0); }
static void t_rwlock_rdlock(Cpu* cpu)
{
    uint32_t* l = PTR(0);
    while (l[1] && (int)l[1] != me(cpu)->tid) waitForEvent(NULL);
    l[0]++;
    RET(0);
}
static void t_rwlock_wrlock(Cpu* cpu)
{
    uint32_t* l = PTR(0);
    while (l[1] || l[0]) waitForEvent(NULL);
    l[1] = (uint32_t)me(cpu)->tid;
    RET(0);
}
static void t_rwlock_unlock(Cpu* cpu)
{
    uint32_t* l = PTR(0);
    if (l[1] == (uint32_t)me(cpu)->tid && l[0] == 0) l[1] = 0;
    else if (l[0]) l[0]--;
    announce();
    RET(0);
}

// --------------------------------------------------------------- semaphores

static void t_sem_init(Cpu* cpu) { *(uint32_t*)PTR(0) = (uint32_t)X(2); RET(0); }
static void t_sem_post(Cpu* cpu) { (*(uint32_t*)PTR(0))++; announce(); RET(0); }
static void t_sem_wait(Cpu* cpu)
{
    uint32_t* s = PTR(0);
    while (*s == 0) waitForEvent(NULL);
    (*s)--;
    RET(0);
}

// --------------------------------------------------------- waiting and sleeping

// futex(addr, op, value, ...): the Linux building block for locks
long threadsFutex(uint64_t addr, int op, uint32_t value, const struct timespec* timeout)
{
    int cmd = op & 0x7f;
    if (cmd == 0 || cmd == 9) {           // FUTEX_WAIT, FUTEX_WAIT_BITSET
        if (*(volatile uint32_t*)(uintptr_t)addr != value) return -EAGAIN;
        struct timespec deadline, *dl = NULL;
        if (timeout) {
            // FUTEX_WAIT gives a duration, FUTEX_WAIT_BITSET a point in time (on the
            // monotonic clock, unless FUTEX_CLOCK_REALTIME is set). Taking the second
            // for a duration sleeps for as long as the PC has been running: Roblox's
            // picture stopped as soon as no other event happened to wake its threads.
            int64_t ns = timeout->tv_sec * 1000000000ll + timeout->tv_nsec;
            struct timespec now;
            if (cmd == 9) {
                clock_gettime(op & 0x100 ? CLOCK_REALTIME : CLOCK_MONOTONIC, &now);
                ns -= now.tv_sec * 1000000000ll + now.tv_nsec;
                if (ns < 0) ns = 0;
            }
            clock_gettime(CLOCK_REALTIME, &now);      // the clock waitForEvent uses
            ns += now.tv_sec * 1000000000ll + now.tv_nsec;
            deadline.tv_sec = ns / 1000000000ll;
            deadline.tv_nsec = ns % 1000000000ll;
            dl = &deadline;
        }
        return waitForEvent(dl) == ETIMEDOUT ? -ETIMEDOUT : 0;
    }
    if (cmd == 1 || cmd == 10) { announce(); return value; }   // FUTEX_WAKE(_BITSET)
    return -ENOSYS;
}

// For host functions that block (sleep, read ...): let other threads run meanwhile
void blockingBegin(void) { globalUnlock(); }
void blockingEnd(void) { globalLock(); }

static void t_usleep(Cpu* cpu) { blockingBegin(); int r = usleep((useconds_t)X(0)); blockingEnd(); RET(r); }
static void t_nanosleep(Cpu* cpu) { blockingBegin(); int r = nanosleep(PTR(0), PTR(1)); blockingEnd(); RET(r); }
static void t_sched_yield(Cpu* cpu) { globalYield(); RET(0); }

// ------------------------------------------------------------------- table

const ThreadFn threadFunctions[] = {
    {"pthread_create", t_create}, {"pthread_join", t_join}, {"pthread_detach", t_detach},
    {"pthread_self", t_self}, {"pthread_equal", t_equal}, {"pthread_exit", t_exit}, {"gettid", t_gettid},
    {"pthread_attr_init", t_attr_init}, {"pthread_attr_setstacksize", t_attr_setstacksize},
    {"pthread_attr_getstacksize", t_attr_getstacksize}, {"pthread_attr_setdetachstate", t_attr_setdetachstate},
    {"pthread_key_create", t_key_create}, {"pthread_getspecific", t_getspecific},
    {"pthread_setspecific", t_setspecific}, {"pthread_once", t_once},
    {"pthread_mutexattr_init", t_mutexattr_init}, {"pthread_mutexattr_settype", t_mutexattr_settype},
    {"pthread_mutex_init", t_mutex_init}, {"pthread_mutex_lock", t_mutex_lock},
    {"pthread_mutex_trylock", t_mutex_trylock}, {"pthread_mutex_unlock", t_mutex_unlock},
    {"pthread_condattr_init", t_condattr_init}, {"pthread_condattr_setclock", t_condattr_setclock},
    {"pthread_cond_init", t_cond_init}, {"pthread_cond_wait", t_cond_wait},
    {"pthread_cond_timedwait", t_cond_timedwait}, {"pthread_cond_signal", t_cond_signal},
    {"pthread_cond_broadcast", t_cond_signal},
    {"pthread_rwlock_init", t_rwlock_init}, {"pthread_rwlock_rdlock", t_rwlock_rdlock},
    {"pthread_rwlock_wrlock", t_rwlock_wrlock}, {"pthread_rwlock_unlock", t_rwlock_unlock},
    {"sem_init", t_sem_init}, {"sem_post", t_sem_post}, {"sem_wait", t_sem_wait},
    {"usleep", t_usleep}, {"nanosleep", t_nanosleep}, {"sched_yield", t_sched_yield},
    {NULL, NULL},
};

// Prints where every emulated thread is: for finding out what a hung program
// waits for. Reads the registers without the global lock (a snapshot; a
// running thread's values may be a moment old).
void a64_dump_threads(void)
{
    int n = allThreadCount < MAX_LISTED ? allThreadCount : MAX_LISTED;
    fprintf(stderr, "arm64emu: %d threads, %d waiting for the global lock\n", n, threadsWaiting);
    for (int i = 0; i < n; i++) {
        Thread* t = __atomic_load_n(&allThreads[i], __ATOMIC_ACQUIRE);
        if (!t) continue;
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
}
