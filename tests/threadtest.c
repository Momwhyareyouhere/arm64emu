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
    return results;
}
