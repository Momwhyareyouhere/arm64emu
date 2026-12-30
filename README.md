# arm64emu

An ARM64 (AArch64) emulator in C for Linux on x86-64 PCs. It runs ARM64 Linux
and Android code: whole static programs, or Android shared libraries (`.so`)
that it loads, links and calls itself. It was written for
[apk-launcher](https://github.com/Momwhyareyouhere/apk-launcher), which uses it to run the
phone (arm64-v8a) engine of an Android app on a PC.

It translates ARM64 code into x86-64 code while it runs (a JIT), and interprets
the instructions the JIT does not know. Guest memory is the PC's own memory (an
ARM64 address is a real address), so loads and stores are plain memory accesses.

## What it can do

- **Integer instructions**, branches, loads/stores, system registers
- **Floating point and SIMD (NEON)**: arithmetic, conversions, compares,
  shifts (also rounding and saturating ones), narrowing/widening, lane moves,
  across-lane reductions
- **Atomics**: load-exclusive/store-exclusive and the ARMv8.1 LSE instructions
  (`cas`, `casp`, `ldadd`, `swp`, ...)
- **Threads**: every ARM64 thread is a real PC thread. They run in
  parallel on all cores; ARM's atomics and barriers become the PC's, and
  mutexes, condition variables and semaphores wait with futexes
- **A loader for Android libraries**: ELF `ET_DYN`, Android's packed `APS2` and
  `RELR` relocations, constructors, `dlopen`/`dlsym`/`dl_iterate_phdr`
- **Signals between threads**: `pthread_kill`, `sigaction`, `sigsuspend` and
  signal masks, which garbage collectors use to pause every thread
- **A small Android C library**: the libc, math and pthread functions such
  libraries import run natively on the PC (`hostlib.c`, `threads.c`)

Not supported: crypto and CRC32 instructions, half-precision (fp16), SVE.
`getauxval(AT_HWCAP)` reports only what is there (FP, ASIMD, atomics), so
libraries pick code paths the emulator can run.

## Building and testing

Needs a C compiler, and clang with lld for the ARM64 test programs.

```sh
make            # the arm64emu program, libarm64emu.a and the tests
make test       # runs the tests
make bench      # speed: the same program natively and in the emulator
```

The tests build the same C sources twice, for the PC and for ARM64, and the
emulator's output must match the PC's bit for bit (floats are printed as raw
bits). Every new instruction gets a case in `tests/fptest.c`, with the edge
cases that matter: saturation, NaN, -0, shifts by the full lane width.

`tests/jittest.c` checks the JIT against the interpreter: 3000 random
instructions of each kind, then 60000 random sequences of them, with random
registers, flags and memory, run both ways; registers, flags, memory and the
next pc must match. `tests/native/jittest 60000` runs 20 times as many.
`make test` also runs the floating point test once with `ARM64EMU_JIT=0`.

## Using it

```sh
./arm64emu program                          # a static ARM64 Linux program
./arm64emu --lib libfoo.so --call foo 1 2   # load a library, call a function
```

As a library (`libarm64emu.a`, see `arm64emu.h`), a program embeds the
emulator, loads a library and calls into it. It can supply the imports itself
(`a64_set_resolver`): as callbacks into its own code, or as native functions
that the ARM64 code then calls directly.

```c
a64_set_resolver(resolve, gocall);
Cpu* cpu = a64_new_thread(0);
a64_load(cpu, "libfoo.so");
uint64_t r = a64_call(cpu, a64_symbol("foo"), args, 2);
```

`a64_call` passes integers and pointers only. `a64_call_args` passes any
arguments the ARM64 calling convention allows (floating-point values in
v0-v7, the rest on the stack) and returns the floating-point result too.
`a64_open` gives a loaded library, and `a64_library_symbol` looks up that
library's own exports. Users: [apk-launcher](https://github.com/Momwhyareyouhere/apk-launcher),
and [dexvm](https://github.com/Momwhyareyouhere/dexvm) for JNI.

## Finding problems

| Setting | What it does |
| --- | --- |
| `ARM64EMU_PROFILE=1` | every 30 s: instructions/s, CPU use, the hottest guest code (library + offset) and the most called imports |
| `ARM64EMU_STATS=1` | the number of instructions at the end, and how many ran as JIT code |
| `ARM64EMU_JIT=0` | no JIT: the interpreter runs everything (to tell whether a problem is the JIT's) |
| `ARM64EMU_TRACE=1` | every instruction (very slow, very long; turns the JIT off) |
| `ARM64EMU_VERBOSE=1` | loader messages: missing imports, `dlopen`, `dlsym` |
| `ARM64EMU_BACKTRACE=1` | the PC-side call chain on a crash |

A crash prints the ARM64 `pc` and `lr` as library + offset;
`a64_dump_threads()` prints where every thread is and which import it is
inside. For a stripped library, disassemble around an offset with
`llvm-objdump -d --start-address=0x... --stop-address=0x... libfoo.so`.
An unknown instruction stops the emulator with its encoding and address.

## Files

| File | Contents |
| --- | --- |
| `emu.c` | the main loop, integer and memory instructions, atomics, system calls, crash reports |
| `fpsimd.c` | floating point and SIMD |
| `loader.c` | loading, relocating and linking libraries |
| `hostlib.c` | the C library functions, run natively |
| `threads.c` | threads, mutexes, semaphores, condition variables, signals between threads |
| `jit.c`, `jit.h` | the JIT: ARM64 blocks translated into x86-64 code |
| `profile.c` | the profiler (`ARM64EMU_PROFILE`) |
| `api.c`, `arm64emu.h`, `nativecall.S` | the library interface |
| `tests/` | test programs, built for both processors |

## Speed

About 3.5 times slower than the PC running the same code natively (`make
bench`, on a Pentium Silver N6000; 9 times before JIT stage 3). Real programs are
slower than that. The Roblox 2.750 engine in rbxrt on the same PC, signed out:
the landing page after 18 s and about 33-38 frames a second there (before JIT stage
3: 38 s and 24), at about 120 million instructions a second.

- **JIT** (`jit.c`). A block of ARM64 code, up to the next branch, is
  translated once into x86-64 code, which then runs instead of the
  interpreter. It knows nearly all integer instructions, and the common
  floating point and SIMD ones, which become SSE code (up to SSE 4.2). For
  atomics and the rarer floating point and SIMD instructions the translated
  code calls the interpreter's own function, so they don't end a block; the same
  goes for short host functions (`hostCallIsQuick`: `pthread_getspecific`,
  `strlen`, `memcpy` ...). A block
  ends before an instruction it does not know (system calls, some system
  registers): the interpreter runs that one. Translations are dropped when
  memory they came from is unmapped or made executable again.
- **Register copies.** Within a block, the 5 general and 12 SIMD registers used
  last stay in PC registers, so reading them again needs no memory access.
  Writes always go to the `Cpu` struct too, so it is right at every
  instruction and the JIT and the interpreter can take turns anywhere.
- **Condition flags.** A branch or `csel` right after a compare uses the x86
  flags directly, and flags that are set again before anything reads them are
  not stored (`flagsLive`).
- **Block chaining.** A block leaves by a jump that, the first time, goes back
  to the main loop; the loop then points that jump straight at the next block
  (`jitLink`). `ret`, `br` and `blr` look their target up in the block table
  from the translated code. `cpu->jitBudget` makes translated code return to
  the main loop every ~4096 instructions, so other threads and signals still
  get their turn.
- **Decode cache.** For the interpreter: `classifyInstruction()` finds an
  instruction's group by checking ~40 bit patterns in order. A table
  remembers the answer for each address, together with the instruction word;
  a hit needs the same word, so the answer is right even when code changes.
- **Threaded dispatch.** Each interpreter group ends with its own jump to the
  next instruction (GNU C's labels as values), not one shared `switch`: the
  processor predicts many jumps much better than one.

Next for the JIT: `fmadd`/`fmla` with the PC's FMA instructions where it has
them, the SIMD instructions that still call the interpreter (max/min, narrowing,
`ld1`/`st1`, `tbl`), and keeping registers across blocks.

## License

arm64emu is free software under the [GNU General Public License v3.0](LICENSE).
