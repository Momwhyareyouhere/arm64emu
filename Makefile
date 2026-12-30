# arm64emu: build the emulator (for the PC) and the test programs (for ARM64)
CC      ?= cc
CFLAGS  ?= -O2 -g -Wall -Wextra -std=c11
TESTCC   = clang --target=aarch64-linux-gnu
TESTFLAGS = -O2 -ffreestanding -fno-builtin -fno-stack-protector -mgeneral-regs-only \
            -nostdlib -static -fuse-ld=lld -Wl,-e,_start

# The floating point test: -O3 so the compiler uses SIMD for loops,
# -ffp-contract=off so no side merges a*b+c into one rounding the other lacks
FPFLAGS = -O3 -ffreestanding -fno-stack-protector -fno-math-errno -ffp-contract=off \
          -nostdlib -static -fuse-ld=lld -Wl,-e,_start

LIBTESTS = tests/arm64/libhelper.so tests/arm64/libdemo.so tests/native/libhelper.so tests/native/libdemo.so tests/native/rundemo \
           tests/arm64/libthreadtest.so tests/arm64/libthreadtest81.so tests/native/libthreadtest.so tests/arm64/libapitest.so tests/native/apitest

all: arm64emu libarm64emu.a tests/hello tests/fptest-v80 tests/fptest-v81 tests/fptest-native $(LIBTESTS)

SOURCES = emu.c fpsimd.c loader.c hostlib.c threads.c api.c profile.c jit.c nativecall.S
HEADERS = cpu.h threads.h arm64emu.h jit.h

arm64emu: $(SOURCES) $(HEADERS)
	$(CC) $(CFLAGS) -o $@ $(SOURCES) -lm -lpthread

# The same as a library for programs that embed the emulator (rbxrt): no main()
libarm64emu.a: $(SOURCES) $(HEADERS)
	rm -rf build/lib && mkdir -p build/lib
	for f in $(SOURCES); do $(CC) $(CFLAGS) -fPIC -DARM64EMU_LIBRARY -c $$f -o build/lib/$$f.o || exit 1; done
	ar rcs $@ build/lib/*.o

# Shared libraries for the loader test, for ARM64 and for the PC
SOFLAGS = -O2 -shared -fPIC -ffp-contract=off -fno-stack-protector
tests/arm64/libhelper.so: tests/libhelper.c
	mkdir -p tests/arm64
	$(TESTCC) $(SOFLAGS) -nostdlib -fuse-ld=lld -Wl,-soname,libhelper.so -o $@ $<
tests/arm64/libdemo.so: tests/libdemo.c tests/arm64/libhelper.so
	$(TESTCC) $(SOFLAGS) -nostdlib -fuse-ld=lld -Wl,-soname,libdemo.so -o $@ $< tests/arm64/libhelper.so
tests/native/libhelper.so: tests/libhelper.c
	mkdir -p tests/native
	clang $(SOFLAGS) -Wl,-soname,libhelper.so -o $@ $<
tests/native/libdemo.so: tests/libdemo.c tests/native/libhelper.so
	clang $(SOFLAGS) -Wl,-soname,libdemo.so -Wl,-rpath,'$$ORIGIN' -o $@ $< tests/native/libhelper.so -lm -ldl
# -march=armv8-a: atomics as ldaxr/stlxr loops, which tests the exclusive monitor across threads
tests/arm64/libthreadtest.so: tests/threadtest.c
	mkdir -p tests/arm64
	$(TESTCC) -march=armv8-a $(SOFLAGS) -nostdlib -fuse-ld=lld -o $@ $<
# The same with the single-instruction atomics (ARMv8.1)
tests/arm64/libthreadtest81.so: tests/threadtest.c
	mkdir -p tests/arm64
	$(TESTCC) -march=armv8.1-a $(SOFLAGS) -nostdlib -fuse-ld=lld -o $@ $<
tests/native/libthreadtest.so: tests/threadtest.c
	mkdir -p tests/native
	clang $(SOFLAGS) -o $@ $< -lpthread
tests/arm64/libapitest.so: tests/libapitest.c
	mkdir -p tests/arm64
	$(TESTCC) $(SOFLAGS) -nostdlib -fuse-ld=lld -o $@ $<
tests/native/apitest: tests/apitest.c libarm64emu.a
	mkdir -p tests/native
	$(CC) -O2 -o $@ $< libarm64emu.a -lm -lpthread
tests/native/rundemo: tests/rundemo.c
	clang -O2 -o $@ $<

tests/hello: tests/hello.c
	$(TESTCC) $(TESTFLAGS) -o $@ $<

# ARMv8.0: atomics as load-exclusive / store-exclusive loops
tests/fptest-v80: tests/fptest.c
	$(TESTCC) -march=armv8-a $(FPFLAGS) -o $@ $<
# ARMv8.1: the single-instruction "LSE" atomics (ldadd, cas, swp ...)
tests/fptest-v81: tests/fptest.c
	$(TESTCC) -march=armv8.1-a $(FPFLAGS) -o $@ $<
# The same test for the PC itself: prints the correct answers
tests/fptest-native: tests/fptest.c
	clang -msse4.1 $(FPFLAGS) -o $@ $<

tests/native/jittest: tests/jittest.c libarm64emu.a
	mkdir -p tests/native
	$(CC) -O2 -o $@ $< libarm64emu.a -lm -lpthread

# With the JIT (the default) and once without it (ARM64EMU_JIT=0: the interpreter alone)
test: all tests/native/jittest
	./tests/native/jittest
	./arm64emu tests/hello
	./tests/fptest-native > tests/expected.txt
	./arm64emu tests/fptest-v80 > tests/out-v80.txt
	./arm64emu tests/fptest-v81 > tests/out-v81.txt
	diff tests/expected.txt tests/out-v80.txt && echo "ARMv8.0 test: same as the PC"
	diff tests/expected.txt tests/out-v81.txt && echo "ARMv8.1 test: same as the PC"
	ARM64EMU_JIT=0 ./arm64emu tests/fptest-v81 > tests/out-nojit.txt
	diff tests/expected.txt tests/out-nojit.txt && echo "ARMv8.1 test without the JIT: same as the PC"
	./tests/native/rundemo ./tests/native/libdemo.so demo_main 7 > tests/lib-expected.txt
	./arm64emu --lib tests/arm64/libdemo.so --call demo_main 7 > tests/lib-out.txt
	diff tests/lib-expected.txt tests/lib-out.txt && echo "shared library test: same as the PC"
	./tests/native/rundemo ./tests/native/libthreadtest.so thread_main > tests/thread-expected.txt
	timeout 60 ./arm64emu --lib tests/arm64/libthreadtest.so --call thread_main > tests/thread-out.txt
	diff tests/thread-expected.txt tests/thread-out.txt && echo "thread test: same as the PC"
	for i in 1 2 3 4 5; do for l in libthreadtest libthreadtest81; do \
		timeout 60 ./arm64emu --lib tests/arm64/$$l.so --call thread_main > tests/thread-out.txt; \
		diff tests/thread-expected.txt tests/thread-out.txt || exit 1; done; done; echo "thread test, 10 more times: same as the PC"
	ARM64EMU_JIT=0 timeout 60 ./arm64emu --lib tests/arm64/libthreadtest.so --call thread_main > tests/thread-out.txt
	diff tests/thread-expected.txt tests/thread-out.txt && echo "thread test without the JIT: same as the PC"
	./tests/native/apitest tests/arm64/libapitest.so > tests/api-out.txt
	diff tests/api-expected.txt tests/api-out.txt && echo "library interface test: as expected"

# Only generated files: tests/api-expected.txt is written by hand and stays
clean:
	rm -f arm64emu tests/hello tests/fptest-v80 tests/fptest-v81 tests/fptest-native tests/bench-arm64 tests/bench-native
	rm -f tests/expected.txt tests/out-v80.txt tests/out-v81.txt tests/lib-expected.txt tests/lib-out.txt \
	      tests/thread-expected.txt tests/thread-out.txt tests/api-out.txt tests/out-nojit.txt
	rm -rf tests/arm64 tests/native build libarm64emu.a

.PHONY: all test clean

# Speed benchmark (tests/bench.c): the same program natively and in the
# emulator; prints both times and how many times slower the emulator is.
BENCHFLAGS = -O2 -ffreestanding -fno-builtin -fno-stack-protector -ffp-contract=off \
             -nostdlib -static -fuse-ld=lld -Wl,-e,_start
tests/bench-arm64: tests/bench.c
	$(TESTCC) $(BENCHFLAGS) -o $@ $<
tests/bench-native: tests/bench.c
	clang $(BENCHFLAGS) -o $@ $<
bench: arm64emu tests/bench-arm64 tests/bench-native
	@s=$$(date +%s%N); ./tests/bench-native; e=$$(date +%s%N); n=$$(( (e - s) / 1000000 )); \
	s=$$(date +%s%N); ARM64EMU_STATS=1 ./arm64emu tests/bench-arm64; e=$$(date +%s%N); a=$$(( (e - s) / 1000000 )); \
	echo "native: $$n ms, emulator: $$a ms, $$(( a / (n > 0 ? n : 1) ))x slower"
.PHONY: bench
