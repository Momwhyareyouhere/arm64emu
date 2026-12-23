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
    return results;
}
