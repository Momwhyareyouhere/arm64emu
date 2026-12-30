// Thread test for the emulator, built as a shared library for ARM64 and for
// the PC. Everything it prints is the same no matter how the threads are
// scheduled, so both must print exactly the same.
typedef unsigned long pthread_t;
typedef struct { long data[7]; } pthread_attr_t;
typedef struct { int data[10]; } pthread_mutex_t;
typedef struct { int data[12]; } pthread_cond_t;
typedef long pthread_mutexattr_t;
int pthread_create(pthread_t* t, const pthread_attr_t* attr, void* (*fn)(void*), void* arg);
int pthread_join(pthread_t t, void** result);
int pthread_mutex_init(pthread_mutex_t* m, const void* attr);
int pthread_mutex_lock(pthread_mutex_t* m);
int pthread_mutex_unlock(pthread_mutex_t* m);
int pthread_cond_init(pthread_cond_t* c, const void* attr);
int pthread_cond_wait(pthread_cond_t* c, pthread_mutex_t* m);
int pthread_cond_signal(pthread_cond_t* c);
int pthread_cond_broadcast(pthread_cond_t* c);
int pthread_key_create(unsigned* key, void (*destructor)(void*));
int pthread_setspecific(unsigned key, const void* value);
void* pthread_getspecific(unsigned key);
int pthread_once(int* once, void (*fn)(void));
int printf(const char* fmt, ...);
struct timespec { long tv_sec, tv_nsec; };
int clock_gettime(int clock, struct timespec* t);
long syscall(long number, ...);

typedef struct { int data[14]; } pthread_rwlock_t;
typedef struct { int data[8]; } sem_t;
int pthread_rwlock_init(pthread_rwlock_t* l, const void* attr);
int pthread_rwlock_rdlock(pthread_rwlock_t* l);
int pthread_rwlock_wrlock(pthread_rwlock_t* l);
int pthread_rwlock_unlock(pthread_rwlock_t* l);
int sem_init(sem_t* s, int shared, unsigned value);
int sem_wait(sem_t* s);
int sem_post(sem_t* s);
int mprotect(void* addr, unsigned long len, int prot);

#define THREADS 4
#define ROUNDS 20000

static pthread_mutex_t lock;
static long withLock;              // counted under a mutex
static long withAtomics;           // counted with atomic instructions
static unsigned key;
static int once;
static int onceRuns;

// A queue between one producer and the workers, guarded by a condition variable
static pthread_cond_t notEmpty, notFull;
static int queue[8], head, tail, count, done;
static long consumedSum;

static void onceFunction(void) { onceRuns++; }

static void* counter(void* arg)
{
    long id = (long)arg;
    pthread_once(&once, onceFunction);
    pthread_setspecific(key, (void*)(id * 100));   // each thread its own value
    for (int i = 0; i < ROUNDS; i++) {
        pthread_mutex_lock(&lock);
        withLock++;
        pthread_mutex_unlock(&lock);
        __atomic_fetch_add(&withAtomics, 1, __ATOMIC_SEQ_CST);
    }
    long mine = (long)pthread_getspecific(key);
    return (void*)(mine + id);                       // 101, 202, 303, 404 if each kept its own
}

static void* consumer(void* arg)
{
    (void)arg;
    long sum = 0;
    for (;;) {
        pthread_mutex_lock(&lock);
        while (count == 0 && !done) pthread_cond_wait(&notEmpty, &lock);
        if (count == 0 && done) { pthread_mutex_unlock(&lock); break; }
        int v = queue[head];
        head = (head + 1) % 8;
        count--;
        pthread_cond_signal(&notFull);
        pthread_mutex_unlock(&lock);
        sum += v;
    }
    pthread_mutex_lock(&lock);
    consumedSum += sum;
    pthread_mutex_unlock(&lock);
    return 0;
}

// futex timeouts: FUTEX_WAIT takes a duration, FUTEX_WAIT_BITSET a point in time
// (monotonic, or real time with FUTEX_CLOCK_REALTIME). Nobody wakes these waits.
#ifdef __aarch64__
#define SYS_FUTEX 98
#else
#define SYS_FUTEX 202
#endif
static long nowMs(int clock) { struct timespec t; clock_gettime(clock, &t); return t.tv_sec * 1000 + t.tv_nsec / 1000000; }
static void futexTimeout(const char* what, int op, int clock, long ms)
{
    static int word;
    struct timespec t = {0, 0};
    if (clock >= 0) clock_gettime(clock, &t);         // a point in time
    long ns = t.tv_sec * 1000000000 + t.tv_nsec + ms * 1000000;
    t.tv_sec = ns / 1000000000;
    t.tv_nsec = ns % 1000000000;
    long start = nowMs(1);
    long r = syscall(SYS_FUTEX, &word, op, 0, &t, (void*)0, 0xffffffffu);
    long took = nowMs(1) - start, atLeast = ms > 0 ? ms - 5 : 0;
    printf("futex, %s: returned %ld, %s\n", what, r, took < atLeast ? "too early" : took > ms + 5000 ? "too late" : "in time");
}

// Read/write lock: writers change two counters together, readers must never
// see them differ
static pthread_rwlock_t rw;
static long pairA, pairB, tornReads;
static void* rwThread(void* arg)
{
    long id = (long)arg;
    for (int i = 0; i < 5000; i++) {
        if ((i + id) % 4 == 0) {
            pthread_rwlock_wrlock(&rw);
            pairA++;
            pairB++;
            pthread_rwlock_unlock(&rw);
        } else {
            pthread_rwlock_rdlock(&rw);
            if (__atomic_load_n(&pairA, __ATOMIC_RELAXED) != __atomic_load_n(&pairB, __ATOMIC_RELAXED))
                __atomic_fetch_add(&tornReads, 1, __ATOMIC_RELAXED);
            pthread_rwlock_unlock(&rw);
        }
    }
    return 0;
}

// Semaphores: two threads take turns
static sem_t ping, pong;
static long turns;
static void* pongThread(void* arg)
{
    (void)arg;
    for (int i = 0; i < 2000; i++) { sem_wait(&ping); turns++; sem_post(&pong); }
    return 0;
}

// A full barrier: each side writes its own flag, then reads the other's. With
// the barrier in between, at least one of them must see the other's write.
static long flagA, flagB, sawA, sawB, bothMissed;
static sem_t goA, goB, doneAB;
static void* barrierThread(void* arg)
{
    int isA = (long)arg == 0;
    for (int i = 0; i < 3000; i++) {
        sem_wait(isA ? &goA : &goB);
        __atomic_store_n(isA ? &flagA : &flagB, 1, __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        long other = __atomic_load_n(isA ? &flagB : &flagA, __ATOMIC_RELAXED);
        *(isA ? &sawB : &sawA) = other;
        sem_post(&doneAB);
    }
    return 0;
}

// All other atomic operations, in four sizes
static unsigned char bits8;
static unsigned short count16;
static unsigned bits32;
static long highest;
static void* mixedAtomics(void* arg)
{
    long id = (long)arg;
    for (int i = 0; i < 5000; i++) {
        __atomic_fetch_xor(&bits8, (unsigned char)(1 << id), __ATOMIC_SEQ_CST);     // an even number of times: 0 at the end
        __atomic_fetch_add(&count16, 1, __ATOMIC_SEQ_CST);
        __atomic_fetch_or(&bits32, 1u << (id * 8 + i % 8), __ATOMIC_SEQ_CST);
        long h = __atomic_load_n(&highest, __ATOMIC_RELAXED);
        while (h < i * 10 + id && !__atomic_compare_exchange_n(&highest, &h, i * 10 + id, 1, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) {}
    }
    return 0;
}

// The emulator forgets its translations when code changes: do that all the
// time while other threads run the same code
static int stopFlushing;
static void* flusher(void* arg)
{
    (void)arg;
    unsigned long page = (unsigned long)&counter & ~4095ul;
    while (!__atomic_load_n(&stopFlushing, __ATOMIC_RELAXED)) mprotect((void*)page, 4096, 1 | 4);   // read, execute (as it is)
    return 0;
}

// ---- stopping all threads, the way a garbage collector does it (Boehm's, in
// Unity games): a signal whose handler reports and waits for a second one
int pthread_kill(pthread_t t, int sig);
pthread_t pthread_self(void);
int pthread_getattr_np(pthread_t t, pthread_attr_t* attr);
int pthread_attr_getstack(const pthread_attr_t* attr, void** low, unsigned long* size);
int pthread_sigmask(int how, const void* set, void* old);
int sigsuspend(const void* set);
int sigfillset(void* set);
int sigdelset(void* set, int sig);
int sigemptyset(void* set);
int sigaddset(void* set, int sig);
int usleep(unsigned us);
void qsort(void* base, unsigned long n, unsigned long size, int (*cmp)(const void*, const void*));
#if defined(__aarch64__)
struct sigaction { int flags; void (*handler)(int); unsigned long mask; void* restorer; };        // bionic's
#else
struct sigaction { void (*handler)(int); unsigned long mask[16]; int flags; void* restorer; };    // glibc's
#endif
int sigaction(int sig, const struct sigaction* a, struct sigaction* old);

#define STOP 30
#define GO 24
#define KINDS 5
#define STOPPED (2 * KINDS)
static sem_t stopAck, never;
static unsigned stopKey;
static volatile int stopRound, stopEnd, wrongStack, restarts, destroyed, ready;
static struct { volatile long count; char* volatile sp; char *low, *high; long secret; char pad[64]; } stopped[STOPPED];
static pthread_mutex_t busyLock;

static void onStop(int sig)
{
    (void)sig;
    long* me = pthread_getspecific(stopKey);
    long i = *me;
    char here;
    char* volatile sp = &here;
    stopped[i].sp = sp;
    int round = stopRound;
    unsigned long waitMask[16];
    sigfillset(waitMask);
    sigdelset(waitMask, GO);
    sem_post(&stopAck);
    while (stopRound == round) sigsuspend(waitMask);
    __sync_fetch_and_add(&restarts, 1);
    sem_post(&stopAck);
}
static void onGo(int sig) { (void)sig; }
static void keyGone(void* p) { (void)p; __sync_fetch_and_add(&destroyed, 1); }

static int compareCounting(const void* a, const void* b)
{
    stopped[*(long*)pthread_getspecific(stopKey)].count++;
    return *(const int*)a - *(const int*)b;
}

static void* stoppedThread(void* arg)
{
    long i = (long)arg;
    pthread_attr_t attr;
    void* low;
    unsigned long size;
    pthread_getattr_np(pthread_self(), &attr);
    pthread_attr_getstack(&attr, &low, &size);
    stopped[i].low = low;
    stopped[i].high = (char*)low + size;
    if ((char*)&i < stopped[i].low || (char*)&i >= stopped[i].high) wrongStack = 1;
    pthread_setspecific(stopKey, &i);
    register long secret = stopped[i].secret;
    __sync_fetch_and_add(&ready, 1);
    int numbers[64];
    while (!stopEnd) {
        switch (i % KINDS) {
        case 0: for (int k = 0; k < 1000; k++) { stopped[i].count++; __asm__ volatile("" : "+r"(secret)); } break;   // only computes
        case 1: stopped[i].count++; usleep(300); break;                                 // mostly asleep
        case 2: stopped[i].count++; sem_wait(&never); break;                            // asleep all the time
        case 3: pthread_mutex_lock(&busyLock); stopped[i].count++; pthread_mutex_unlock(&busyLock); break;
        default:                                                                        // called back by a host function
            for (int k = 0; k < 64; k++) numbers[k] = (k * 37) % 64;
            qsort(numbers, 64, sizeof numbers[0], compareCounting);
        }
        __asm__ volatile("" : "+r"(secret));
    }
    return (void*)secret;
}

static void stopTheWorld(void)
{
    pthread_t t[STOPPED];
    struct sigaction a, old;
    for (unsigned k = 0; k < sizeof a; k++) ((char*)&a)[k] = 0;
    sigfillset(&a.mask);
    a.handler = onStop;
    a.flags = 0x10000000;       // SA_RESTART
    sigaction(STOP, &a, 0);
    a.handler = onGo;
    sigaction(GO, &a, 0);
    sigaction(GO, 0, &old);
    printf("stop the world: handler kept: %d\n", old.handler == onGo);
    sem_init(&stopAck, 0, 0);
    sem_init(&never, 0, 0);
    pthread_mutex_init(&busyLock, 0);
    pthread_key_create(&stopKey, keyGone);
    for (long i = 0; i < STOPPED; i++) {
        stopped[i].secret = 0x5ec4e70000000000 + i * 0x1111;
        pthread_create(&t[i], 0, stoppedThread, (void*)i);
    }
    while (ready < STOPPED) usleep(100);
    long moved = 0, notFound = 0, stuck = 0, first[STOPPED];
    for (int i = 0; i < STOPPED; i++) first[i] = stopped[i].count;
    for (int round = 0; round < 200; round++) {
        for (int i = 0; i < STOPPED; i++) pthread_kill(t[i], STOP);
        for (int i = 0; i < STOPPED; i++) sem_wait(&stopAck);
        long before[STOPPED];
        for (int i = 0; i < STOPPED; i++) before[i] = stopped[i].count;
        for (int i = 0; i < STOPPED; i++) {            // what a collector looks for: pointers on the stacks
            int found = 0;
            for (char* p = (char*)((unsigned long)stopped[i].sp & ~7ul); p < stopped[i].high; p += 8)
                if (*(volatile long*)p == stopped[i].secret) { found = 1; break; }
            if (!found) notFound++;
        }
        if (round % 20 == 0) usleep(500);
        for (int i = 0; i < STOPPED; i++) if (stopped[i].count != before[i]) moved++;
        stopRound++;
        for (int i = 0; i < STOPPED; i++) pthread_kill(t[i], GO);
        for (int i = 0; i < STOPPED; i++) sem_wait(&stopAck);
        if (round % 10 == 0) usleep(200);
    }
    usleep(2000);
    for (int i = 0; i < STOPPED; i++) if (i % KINDS != 2 && stopped[i].count == first[i]) stuck++;
    stopEnd = 1;
    for (int i = 0; i < STOPPED; i++) sem_post(&never);
    long wrongResults = 0;
    for (int i = 0; i < STOPPED; i++) {
        void* r;
        pthread_join(t[i], &r);
        if ((long)r != stopped[i].secret) wrongResults++;
    }
    printf("stop the world: %d handlers finished, %ld threads moved while stopped, %ld never went on\n", restarts, moved, stuck);
    printf("stop the world: %ld values not on the stacks, %ld registers lost, wrong stack: %d, %d keys cleaned up\n",
           notFound, wrongResults, wrongStack, destroyed);
}

static void parallelTests(void)
{
    pthread_t t[THREADS], f;
    pthread_rwlock_init(&rw, 0);
    for (long i = 0; i < THREADS; i++) pthread_create(&t[i], 0, rwThread, (void*)i);
    for (int i = 0; i < THREADS; i++) pthread_join(t[i], 0);
    printf("read/write lock: %ld and %ld, %ld torn reads\n", pairA, pairB, tornReads);

    sem_init(&ping, 0, 0);
    sem_init(&pong, 0, 0);
    pthread_create(&t[0], 0, pongThread, 0);
    for (int i = 0; i < 2000; i++) { sem_post(&ping); sem_wait(&pong); }
    pthread_join(t[0], 0);
    printf("semaphores: %ld turns\n", turns);

    sem_init(&goA, 0, 0);
    sem_init(&goB, 0, 0);
    sem_init(&doneAB, 0, 0);
    for (long i = 0; i < 2; i++) pthread_create(&t[i], 0, barrierThread, (void*)i);
    for (int i = 0; i < 3000; i++) {
        flagA = flagB = 0;
        sem_post(&goA);
        sem_post(&goB);
        sem_wait(&doneAB);
        sem_wait(&doneAB);
        if (!sawA && !sawB) bothMissed++;
    }
    for (int i = 0; i < 2; i++) pthread_join(t[i], 0);
    printf("barrier: both sides missed the other's write %ld times\n", bothMissed);

    for (long i = 0; i < THREADS; i++) pthread_create(&t[i], 0, mixedAtomics, (void*)i);
    for (int i = 0; i < THREADS; i++) pthread_join(t[i], 0);
    printf("other atomics: %d %d %#x %ld\n", bits8, count16, bits32, highest);

    withLock = withAtomics = 0;
    pthread_create(&f, 0, flusher, 0);
    for (long i = 0; i < THREADS; i++) pthread_create(&t[i], 0, counter, (void*)(i + 1));
    for (int i = 0; i < THREADS; i++) pthread_join(t[i], 0);
    __atomic_store_n(&stopFlushing, 1, __ATOMIC_RELAXED);
    pthread_join(f, 0);
    printf("while code changes: %ld with a mutex, %ld with atomics\n", withLock, withAtomics);
}

long thread_main(long n)
{
    (void)n;
    pthread_mutex_init(&lock, 0);
    pthread_cond_init(&notEmpty, 0);
    pthread_cond_init(&notFull, 0);
    pthread_key_create(&key, 0);

    pthread_t t[THREADS];
    for (long i = 0; i < THREADS; i++) pthread_create(&t[i], 0, counter, (void*)(i + 1));
    long results = 0;
    for (int i = 0; i < THREADS; i++) {
        void* r;
        pthread_join(t[i], &r);
        printf("thread %d returned %ld\n", i + 1, (long)r);
        results += (long)r;
    }
    printf("counted with a mutex: %ld (expected %d)\n", withLock, THREADS * ROUNDS);
    printf("counted with atomics: %ld (expected %d)\n", withAtomics, THREADS * ROUNDS);
    printf("pthread_once ran %d time(s)\n", onceRuns);

    // producer / consumers
    pthread_t c[3];
    for (int i = 0; i < 3; i++) pthread_create(&c[i], 0, consumer, 0);
    long produced = 0;
    for (int v = 1; v <= 1000; v++) {
        pthread_mutex_lock(&lock);
        while (count == 8) pthread_cond_wait(&notFull, &lock);
        queue[tail] = v;
        tail = (tail + 1) % 8;
        count++;
        produced += v;
        pthread_cond_signal(&notEmpty);
        pthread_mutex_unlock(&lock);
    }
    pthread_mutex_lock(&lock);
    done = 1;
    pthread_cond_broadcast(&notEmpty);
    pthread_mutex_unlock(&lock);
    for (int i = 0; i < 3; i++) pthread_join(c[i], 0);
    printf("queue: produced %ld, consumed %ld\n", produced, consumedSum);
    futexTimeout("duration", 0x80, -1, 50);
    futexTimeout("monotonic time", 0x89, 1, 50);
    futexTimeout("real time", 0x189, 0, 50);
    futexTimeout("time already past", 0x89, 1, -50);
    parallelTests();
    stopTheWorld();
    return results;
}
