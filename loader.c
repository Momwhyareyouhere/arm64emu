// loader.c: loads ARM64 shared libraries (.so files), like the ones inside an
// Android APK, into the emulator.
//
// A shared library is not ready to run straight from the file:
//   1. Its parts (segments) are copied into memory at some free address.
//   2. "Relocations" are fixed: places in the library that must hold real
//      addresses (pointers to its own data, or to functions in other
//      libraries) only get them now, once we know where everything sits.
//   3. "Imports" are connected: functions the library uses but does not
//      contain (malloc, printf, strlen ...). They come either from another
//      ARM64 library we loaded, or from a "host function": real C code in
//      the emulator itself (see hostlib.c).
//   4. Its constructors (the "init_array") run, like at a normal start.
//
// Host functions are reached through small stubs of two ARM64 instructions:
//     svc #n     <- the emulator sees the number n and calls host function n
//     ret        <- back to the ARM64 code that called it
// so to the ARM64 code they look like any other function.

#define _GNU_SOURCE
#include <pthread.h>
#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "cpu.h"
#include "arm64emu.h"

extern A64Resolver a64Resolve;

// Relocation types for ARM64 (from the "ELF for the Arm 64-bit Architecture" document)
#ifndef R_AARCH64_ABS64
#define R_AARCH64_ABS64 257
#endif
#define R_AARCH64_COPY_ 1024
#define R_AARCH64_GLOB_DAT_ 1025
#define R_AARCH64_JUMP_SLOT_ 1026
#define R_AARCH64_RELATIVE_ 1027
#define R_AARCH64_TLS_DTPMOD64_ 1028
#define R_AARCH64_TLS_TPREL64_ 1030
#define R_AARCH64_TLSDESC_ 1031
#define R_AARCH64_IRELATIVE_ 1032

typedef struct Library {
    char name[256];
    uint64_t base;           // added to every address in the file
    uint64_t lo, size;       // the memory area it occupies
    Elf64_Sym* symtab;
    const char* strtab;
    uint32_t symbolCount;
    uint64_t initArray, initArraySize, init;
    uint64_t phdr;           // the program headers in memory (for dl_iterate_phdr)
    int phnum;
    char path[4096];
    struct Library* next;
} Library;

static Library* libraries;          // everything loaded so far, in load order
// One thread at a time loads libraries or makes stubs (recursive: a library's
// constructors may load others)
static pthread_mutex_t loaderLock = PTHREAD_RECURSIVE_MUTEX_INITIALIZER_NP;
static int verbose;

// ------------------------------------------------------------- host stubs

#define MAX_STUBS 4096
static uint32_t* stubArea;           // pairs of instructions: svc #n, ret
static int stubCount;
static char* stubNames[MAX_STUBS];   // for messages about missing functions
uint64_t guestReturnAddress;         // where a function called by the emulator returns to

static void makeStubArea(void)
{
    if (stubArea) return;
    stubArea = mmap(NULL, (MAX_STUBS + 1) * 8, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (stubArea == MAP_FAILED) { perror("stubs"); exit(1); }
    // The last slot: "svc #0xffff" tells the emulator that a call it started has finished
    stubArea[2 * MAX_STUBS] = 0xd4000001 | (0xffffu << 5);
    guestReturnAddress = (uint64_t)(uintptr_t)&stubArea[2 * MAX_STUBS];
}

// Returns the address of a stub named `name` that runs: a host function
// (kind STUB_HOST, value = its index), a callback into the embedding program
// (STUB_CALLBACK, value = id), a native x86-64 function (STUB_NATIVE, value =
// address), or nothing (STUB_MISSING: stops with a message when called).
static uint64_t makeStubKind(int kind, uint64_t value, const char* name)
{
    makeStubArea();
    for (int i = 0; i < stubCount; i++)
        if (strcmp(stubNames[i], name) == 0) return (uint64_t)(uintptr_t)&stubArea[2 * i];
    if (stubCount >= MAX_STUBS - 1) { fprintf(stderr, "arm64emu: too many imported functions\n"); exit(1); }
    int s = stubCount++;
    stubNames[s] = strdup(name);
    stubArea[2 * s] = 0xd4000001 | ((uint32_t)(s + 1) << 5);   // svc #(s + 1)
    stubArea[2 * s + 1] = 0xd65f03c0;                           // ret
    hostStubSet(s, kind, value);
    return (uint64_t)(uintptr_t)&stubArea[2 * s];
}

static uint64_t makeStub(int index, const char* name)
{
    return index == HOST_MISSING ? makeStubKind(STUB_MISSING, 0, name) : makeStubKind(STUB_HOST, (uint64_t)index, name);
}

uint64_t a64_callback_stub(int64_t id, const char* name) { return makeStubKind(STUB_CALLBACK, (uint64_t)id, name); }
uint64_t a64_native_stub(uint64_t fn, const char* name) { return makeStubKind(STUB_NATIVE, fn, name); }

const char* stubName(int stub) { return stub >= 0 && stub < stubCount ? stubNames[stub] : "?"; }

// The host function whose stub is at pc, or NULL (for crash reports)
const char* stubNameAt(uint64_t pc)
{
    uint64_t base = (uint64_t)(uintptr_t)stubArea;
    if (!stubArea || pc < base || pc >= base + 8ull * (uint64_t)stubCount) return NULL;
    return stubNames[(pc - base) / 8];
}

// ---------------------------------------------------------------- symbols

static uint32_t countSymbols(uint64_t base, Elf64_Dyn* dyn)
{
    uint64_t hash = 0, gnuHash = 0;
    for (Elf64_Dyn* d = dyn; d->d_tag != DT_NULL; d++) {
        if (d->d_tag == DT_HASH) hash = base + d->d_un.d_ptr;
        if (d->d_tag == DT_GNU_HASH) gnuHash = base + d->d_un.d_ptr;
    }
    if (hash) return ((uint32_t*)(uintptr_t)hash)[1];   // nchain = number of symbols
    if (!gnuHash) return 0;
    // GNU hash table: find the highest symbol index in the buckets, then follow its chain to the end
    uint32_t* h = (uint32_t*)(uintptr_t)gnuHash;
    uint32_t nbuckets = h[0], symoffset = h[1], bloomSize = h[2];
    uint32_t* buckets = (uint32_t*)((uint64_t*)(h + 4) + bloomSize);
    uint32_t* chain = buckets + nbuckets;
    uint32_t last = 0;
    for (uint32_t i = 0; i < nbuckets; i++)
        if (buckets[i] > last) last = buckets[i];
    if (last < symoffset) return symoffset;
    while (!(chain[last - symoffset] & 1)) last++;
    return last + 1;
}

static uint64_t findInLibrary(Library* lib, const char* name);
uint64_t librarySymbol(Library* lib, const char* name) { return findInLibrary(lib, name); }

// Looks up a symbol the library itself defines (exports)
static uint64_t findInLibrary(Library* lib, const char* name)
{
    for (uint32_t i = 1; i < lib->symbolCount; i++) {
        Elf64_Sym* s = &lib->symtab[i];
        if (s->st_shndx == SHN_UNDEF || s->st_name == 0) continue;
        int bind = ELF64_ST_BIND(s->st_info);
        if (bind != STB_GLOBAL && bind != STB_WEAK) continue;
        if (strcmp(lib->strtab + s->st_name, name) == 0) return lib->base + s->st_value;
    }
    return 0;
}

// Describes a guest address for crash messages: "libX.so+0x1234 (nearest_symbol+0x10)".
// Only walks memory that already exists, so it is safe enough in a crash handler.
int describeGuestAddress(uint64_t addr, char* out, int size)
{
    for (Library* l = libraries; l; l = l->next) {
        if (addr < l->lo || addr >= l->lo + l->size) continue;
        const char* best = NULL; uint64_t bestAt = 0;
        for (uint32_t i = 1; i < l->symbolCount; i++) {
            Elf64_Sym* s = &l->symtab[i];
            if (s->st_shndx == SHN_UNDEF || s->st_name == 0 || ELF64_ST_TYPE(s->st_info) != STT_FUNC) continue;
            uint64_t at = l->base + s->st_value;
            if (at <= addr && at >= bestAt) { best = l->strtab + s->st_name; bestAt = at; }
        }
        if (best) return snprintf(out, size, "%s+%#lx (%s+%#lx)", l->name, (unsigned long)(addr - l->base), best, (unsigned long)(addr - bestAt));
        return snprintf(out, size, "%s+%#lx", l->name, (unsigned long)(addr - l->base));
    }
    return snprintf(out, size, "%#lx (outside the loaded libraries)", (unsigned long)addr);
}

uint64_t findSymbol(const char* name)
{
    for (Library* l = libraries; l; l = l->next) {
        uint64_t a = findInLibrary(l, name);
        if (a) return a;
    }
    return 0;
}

// The n-th defined global symbol over all loaded libraries (counted from 0),
// for listing the exports. Returns 0 past the end.
uint64_t exportAt(uint64_t n, const char** name)
{
    for (Library* l = libraries; l; l = l->next)
        for (uint32_t i = 1; i < l->symbolCount; i++) {
            Elf64_Sym* s = &l->symtab[i];
            int bind = ELF64_ST_BIND(s->st_info);
            if (s->st_shndx == SHN_UNDEF || s->st_name == 0 || (bind != STB_GLOBAL && bind != STB_WEAK)) continue;
            if (n-- == 0) {
                *name = l->strtab + s->st_name;
                return l->base + s->st_value;
            }
        }
    return 0;
}

// Where an imported name points:
//   1. another ARM64 library we loaded
//   2. the emulator's thread functions
//   3. with an embedding program (rbxrt): the functions whose arguments ARM64
//      passes differently from x86-64 (printf & co.) stay with the emulator,
//      everything else is asked from the program first
//   4. the emulator's own host functions
// Unknown functions get a stub that stops with a clear message if it is ever called.
static uint64_t resolveImport(Library* self, const char* name, int isWeak)
{
    uint64_t a = findSymbol(name);
    if (a) return a;
    int index = hostFunctionIndex(name);
    if (a64Resolve && !hostIsThreadFunction(index) && !hostKeepsName(name)) {
        uint64_t value = 0;
        switch (a64Resolve(name, &value)) {
        case A64_CALLBACK: return makeStubKind(STUB_CALLBACK, value, name);
        case A64_NATIVE: return makeStubKind(STUB_NATIVE, value, name);
        case A64_DATA: return value;
        default: break;
        }
    }
    if (index == HOST_DATA) return hostDataAddress(name);   // a variable, like __stack_chk_guard
    if (index >= 0) return makeStub(index, name);
    if (isWeak) return 0;   // a weak symbol may stay missing: the library checks for 0
    if (verbose) fprintf(stderr, "arm64emu: %s imports %s, which nobody provides\n", self->name, name);
    return makeStub(HOST_MISSING, name);
}

// ------------------------------------------------------------- relocations

static void relocate(Library* lib, Elf64_Rela* rela, uint64_t bytes)
{
    for (uint64_t i = 0; i < bytes / sizeof(Elf64_Rela); i++) {
        Elf64_Rela* r = &rela[i];
        uint64_t* where = (uint64_t*)(uintptr_t)(lib->base + r->r_offset);
        uint32_t type = ELF64_R_TYPE(r->r_info), symIndex = ELF64_R_SYM(r->r_info);
        uint64_t symbolAddress = 0;
        if (symIndex) {
            Elf64_Sym* s = &lib->symtab[symIndex];
            const char* name = lib->strtab + s->st_name;
            if (s->st_shndx != SHN_UNDEF && ELF64_ST_BIND(s->st_info) == STB_LOCAL) symbolAddress = lib->base + s->st_value;
            else symbolAddress = resolveImport(lib, name, ELF64_ST_BIND(s->st_info) == STB_WEAK);
        }
        switch (type) {
        case R_AARCH64_RELATIVE_: *where = lib->base + (uint64_t)r->r_addend; break;      // own address
        case R_AARCH64_GLOB_DAT_:                                                          // address of a variable/function
        case R_AARCH64_JUMP_SLOT_:                                                         // function called through the PLT
        case R_AARCH64_ABS64: *where = symbolAddress + (uint64_t)r->r_addend; break;
        case R_AARCH64_COPY_: {
            Elf64_Sym* s = &lib->symtab[symIndex];
            if (symbolAddress) memcpy(where, (void*)(uintptr_t)symbolAddress, s->st_size);
            break;
        }
        case 0: break;
        default:
            fprintf(stderr, "arm64emu: %s: relocation type %u is not supported yet (thread-local data?)\n", lib->name, type);
            break;
        }
    }
}

// Android packs relocations tightly ("APS2"): numbers are stored as SLEB128
// (7 bits per byte), and relocations come in groups that share their type,
// their distance from each other, or their addend. This turns them back into
// normal entries. (Follows AOSP's linker_reloc_iterators.h.)
static int64_t sleb(const uint8_t** p)
{
    int64_t v = 0;
    int shift = 0;
    uint8_t b;
    do {
        b = *(*p)++;
        v |= (int64_t)(b & 0x7f) << shift;
        shift += 7;
    } while (b & 0x80);
    if (shift < 64 && (b & 0x40)) v |= -((int64_t)1 << shift);
    return v;
}

static Elf64_Rela* unpackAndroidRela(const uint8_t* data, uint64_t* countOut)
{
    if (memcmp(data, "APS2", 4) != 0) { fprintf(stderr, "arm64emu: unknown packed relocation format\n"); exit(1); }
    const uint8_t* p = data + 4;
    int64_t n = sleb(&p), offset = sleb(&p), info = 0, addend = 0;
    Elf64_Rela* out = malloc(sizeof(Elf64_Rela) * (size_t)(n > 0 ? n : 1));
    int64_t k = 0;
    while (k < n) {
        int64_t size = sleb(&p), flags = sleb(&p), delta = 0;
        if (flags & 2) delta = sleb(&p);                    // grouped by offset delta
        if (flags & 1) info = sleb(&p);                     // grouped by info (type + symbol)
        int64_t addendFlags = flags & 12;
        if (addendFlags == 12) addend += sleb(&p);          // one addend for the group
        else if (addendFlags == 0) addend = 0;
        for (int64_t i = 0; i < size && k < n; i++, k++) {
            offset += (flags & 2) ? delta : sleb(&p);
            if (!(flags & 1)) info = sleb(&p);
            if (addendFlags == 8) addend += sleb(&p);       // each has its own addend
            out[k].r_offset = (uint64_t)offset;
            out[k].r_info = (uint64_t)info;
            out[k].r_addend = addend;
        }
    }
    *countOut = (uint64_t)n;
    return out;
}

// RELR: even smaller, only for "own address" relocations. An even entry is an
// address; an odd entry is a bitmap of the following 63 words that also need it.
static void applyRelr(Library* lib, const uint64_t* relr, uint64_t bytes)
{
    uint64_t* where = NULL;
    for (uint64_t i = 0; i < bytes / 8; i++) {
        uint64_t e = relr[i];
        if (!(e & 1)) {
            where = (uint64_t*)(uintptr_t)(lib->base + e);
            *where++ += lib->base;
        } else {
            for (int b = 0; (e >>= 1) != 0; b++)
                if (e & 1) where[b] += lib->base;
            where += 63;
        }
    }
}

// ------------------------------------------------------------------ loading

static Library* findLoaded(const char* name)
{
    for (Library* l = libraries; l; l = l->next)
        if (strcmp(l->name, name) == 0) return l;
    return NULL;
}

// System libraries whose functions the emulator provides itself
static int isSystemLibrary(const char* name)
{
    static const char* sys[] = {"libc.so", "libc.so.6", "libm.so", "libm.so.6", "libdl.so", "libdl.so.2",
                                "liblog.so", "libstdc++.so", "ld-linux-aarch64.so.1", "libpthread.so.0", NULL};
    for (int i = 0; sys[i]; i++)
        if (strcmp(name, sys[i]) == 0) return 1;
    return 0;
}

static char searchDir[4096];

static void runInitializers(Cpu* cpu, Library* lib)
{
    if (lib->init) callGuest(cpu, lib->base + lib->init, NULL, 0);
    uint64_t* fns = (uint64_t*)(uintptr_t)lib->initArray;
    for (uint64_t i = 0; lib->initArray && i < lib->initArraySize / 8; i++)
        if (fns[i] && fns[i] != ~0ull) callGuest(cpu, fns[i], NULL, 0);
}

static Library* loadLibraryLocked(Cpu* cpu, const char* path)
{
    const char* slash = strrchr(path, '/');
    const char* base = slash ? slash + 1 : path;
    Library* already = findLoaded(base);
    if (already) return already;
    verbose = getenv("ARM64EMU_VERBOSE") != NULL;
    if (!searchDir[0]) {
        size_t n = slash ? (size_t)(slash - path) : 1;
        snprintf(searchDir, sizeof searchDir, "%.*s", (int)n, slash ? path : ".");
    }

    int fd = open(path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "arm64emu: cannot open %s: %s\n", path, strerror(errno)); exit(1); }
    Elf64_Ehdr eh;
    if (pread(fd, &eh, sizeof eh, 0) != sizeof eh || memcmp(eh.e_ident, ELFMAG, SELFMAG) != 0 ||
        eh.e_ident[EI_CLASS] != ELFCLASS64 || eh.e_machine != EM_AARCH64 || eh.e_type != ET_DYN) {
        fprintf(stderr, "arm64emu: %s is not a 64-bit ARM shared library\n", path);
        exit(1);
    }
    Elf64_Phdr ph[64];
    if (eh.e_phnum > 64 || pread(fd, ph, sizeof(Elf64_Phdr) * eh.e_phnum, (off_t)eh.e_phoff) < 0) {
        fprintf(stderr, "arm64emu: %s: cannot read the program headers\n", path);
        exit(1);
    }

    // 1. Reserve one free memory area for all segments and copy them in
    uint64_t lo = ~0ull, hi = 0, dynamicAddr = 0;
    for (int i = 0; i < eh.e_phnum; i++) {
        if (ph[i].p_type == PT_DYNAMIC) dynamicAddr = ph[i].p_vaddr;
        if (ph[i].p_type != PT_LOAD) continue;
        if (ph[i].p_vaddr < lo) lo = ph[i].p_vaddr;
        if (ph[i].p_vaddr + ph[i].p_memsz > hi) hi = ph[i].p_vaddr + ph[i].p_memsz;
    }
    lo &= ~0xfffull;
    hi = (hi + 0xfff) & ~0xfffull;
    char* area = mmap(NULL, hi - lo, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (area == MAP_FAILED) { perror("library memory"); exit(1); }
    Library* lib = calloc(1, sizeof *lib);
    snprintf(lib->name, sizeof lib->name, "%s", base);
    snprintf(lib->path, sizeof lib->path, "%s", path);
    lib->base = (uint64_t)(uintptr_t)area - lo;
    lib->phnum = eh.e_phnum;
    for (int i = 0; i < eh.e_phnum; i++) {      // where the program headers are once loaded
        if (ph[i].p_type == PT_PHDR) lib->phdr = lib->base + ph[i].p_vaddr;
        else if (!lib->phdr && ph[i].p_type == PT_LOAD && ph[i].p_offset == 0)
            lib->phdr = lib->base + ph[i].p_vaddr + eh.e_phoff;
    }
    lib->lo = (uint64_t)(uintptr_t)area;
    lib->size = hi - lo;
    for (int i = 0; i < eh.e_phnum; i++) {
        if (ph[i].p_type != PT_LOAD || !ph[i].p_filesz) continue;
        if (pread(fd, (void*)(uintptr_t)(lib->base + ph[i].p_vaddr), ph[i].p_filesz, (off_t)ph[i].p_offset) != (ssize_t)ph[i].p_filesz) {
            fprintf(stderr, "arm64emu: %s: cannot read segment %d\n", path, i);
            exit(1);
        }
    }
    close(fd);
    if (!dynamicAddr) { fprintf(stderr, "arm64emu: %s has no dynamic section\n", path); exit(1); }

    // 2. Read the dynamic section: where the symbols, relocations and constructors are
    Elf64_Dyn* dyn = (Elf64_Dyn*)(uintptr_t)(lib->base + dynamicAddr);
    uint64_t rela = 0, relaSize = 0, jmprel = 0, jmprelSize = 0, androidRela = 0, relr = 0, relrSize = 0;
    for (Elf64_Dyn* d = dyn; d->d_tag != DT_NULL; d++) {
        uint64_t v = d->d_un.d_val;
        switch (d->d_tag) {
        case DT_SYMTAB: lib->symtab = (Elf64_Sym*)(uintptr_t)(lib->base + v); break;
        case DT_STRTAB: lib->strtab = (const char*)(uintptr_t)(lib->base + v); break;
        case DT_RELA: rela = lib->base + v; break;
        case DT_RELASZ: relaSize = v; break;
        case DT_JMPREL: jmprel = lib->base + v; break;
        case DT_PLTRELSZ: jmprelSize = v; break;
        case 0x60000011: androidRela = lib->base + v; break;          // DT_ANDROID_RELA (packed)
        case 36: case 0x6fffe000: relr = lib->base + v; break;       // DT_RELR, DT_ANDROID_RELR
        case 35: case 0x6fffe001: relrSize = v; break;               // DT_RELRSZ, DT_ANDROID_RELRSZ
        case DT_INIT: lib->init = v; break;
        case DT_INIT_ARRAY: lib->initArray = lib->base + v; break;
        case DT_INIT_ARRAYSZ: lib->initArraySize = v; break;
        default: break;
        }
    }
    lib->symbolCount = countSymbols(lib->base, dyn);

    // 3. Load the libraries it needs first (from the same folder), so their symbols can be found
    for (Elf64_Dyn* d = dyn; d->d_tag != DT_NULL; d++) {
        if (d->d_tag != DT_NEEDED) continue;
        const char* need = lib->strtab + d->d_un.d_val;
        if (findLoaded(need)) continue;
        char full[8192];
        snprintf(full, sizeof full, "%s/%s", searchDir, need);
        if (access(full, R_OK) == 0) loadLibrary(cpu, full);
        else if (!isSystemLibrary(need) && verbose) fprintf(stderr, "arm64emu: %s needs %s, which is not there\n", base, need);
    }

    // Add to the list now, so it can find its own exported symbols
    Library** tail = &libraries;
    while (*tail) tail = &(*tail)->next;
    *tail = lib;

    // 4. Fix the relocations, then 5. run the constructors
    if (relr) applyRelr(lib, (const uint64_t*)(uintptr_t)relr, relrSize);
    if (androidRela) {
        uint64_t count;
        Elf64_Rela* unpacked = unpackAndroidRela((const uint8_t*)(uintptr_t)androidRela, &count);
        relocate(lib, unpacked, count * sizeof(Elf64_Rela));
        free(unpacked);
    }
    if (rela) relocate(lib, (Elf64_Rela*)(uintptr_t)rela, relaSize);
    if (jmprel) relocate(lib, (Elf64_Rela*)(uintptr_t)jmprel, jmprelSize);
    if (verbose)
        fprintf(stderr, "arm64emu: loaded %s at %#lx (%u symbols)\n", lib->name, (unsigned long)lib->lo, lib->symbolCount);
    if (getenv("ARM64EMU_NO_INIT")) return lib;   // load only, do not run its constructors
    runInitializers(cpu, lib);
    return lib;
}
Library* loadLibrary(Cpu* cpu, const char* path)
{
    pthread_mutex_lock(&loaderLock);
    Library* lib = loadLibraryLocked(cpu, path);
    pthread_mutex_unlock(&loaderLock);
    return lib;
}

// ------------------------------------------------- the dynamic linker (libdl)
//
// The ARM64 code asks its "dynamic linker" about the loaded libraries: the
// C++ exception unwinder looks for each library's unwind tables with
// dl_iterate_phdr, crash reporters name addresses with dladdr, and code loads
// optional libraries with dlopen/dlsym. The emulator answers these itself:
// only it knows the ARM64 libraries, and a function address from dlsym must be
// one ARM64 code can call (an ARM64 export or a stub), never a PC address.

static const char* dlLastError;
static char systemLibrary;   // the handle for system libraries: their functions come from the host

// Android's own libraries that dlopen finds: only those whose functions really
// exist here. One that is missing fails as on a device without it - the
// engine then takes another way (no Vulkan: OpenGL ES).
static int isAndroidLibrary(const char* name)
{
    static const char* always[] = {   // the C library and OpenGL ES: always provided
        "libc.so", "libm.so", "libdl.so", "liblog.so", "libEGL.so", "libGLESv2.so", "libGLESv3.so",
        "libc++.so", "libstdc++.so", NULL,
    };
    const char* slash = strrchr(name, '/');
    const char* base = slash ? slash + 1 : name;
    for (int i = 0; always[i]; i++)
        if (strcmp(base, always[i]) == 0) return 1;
    if (isSystemLibrary(base)) return 1;
    if (a64Resolve) {                 // the embedding program decides about the rest ("lib:" names)
        char query[300];
        uint64_t value = 0;
        snprintf(query, sizeof query, "lib:%s", base);
        return a64Resolve(query, &value) == A64_DATA;
    }
    return strcmp(base, "libandroid.so") == 0 || strcmp(base, "libaaudio.so") == 0 ||
           strcmp(base, "libmediandk.so") == 0;
}

static void dlOpenLocked(Cpu* cpu)                     // void* dlopen(const char* name, int flags)
{
    const char* name = (const char*)(uintptr_t)cpu->x[0];
    if (!name) { cpu->x[0] = (uint64_t)(uintptr_t)&systemLibrary; return; }   // the program itself
    const char* slash = strrchr(name, '/');
    const char* base = slash ? slash + 1 : name;
    for (Library* l = libraries; l; l = l->next)
        if (strcmp(l->name, base) == 0) { cpu->x[0] = (uint64_t)(uintptr_t)l; return; }
    if (isAndroidLibrary(name)) { cpu->x[0] = (uint64_t)(uintptr_t)&systemLibrary; return; }
    // Another ARM64 library next to the first one (the APK's lib folder)?
    char full[8192];
    snprintf(full, sizeof full, "%s/%s", searchDir, base);
    int fd = open(full, O_RDONLY);
    Elf64_Ehdr eh;
    int ok = fd >= 0 && pread(fd, &eh, sizeof eh, 0) == sizeof eh && memcmp(eh.e_ident, ELFMAG, SELFMAG) == 0 &&
             eh.e_machine == EM_AARCH64;
    if (fd >= 0) close(fd);
    if (!ok) {
        dlLastError = "library not found (arm64emu)";
        if (verbose) fprintf(stderr, "arm64emu: dlopen(%s): not found\n", name);
        cpu->x[0] = 0;
        return;
    }
    Library* l = loadLibrary(cpu, full);
    cpu->x[0] = (uint64_t)(uintptr_t)l;
}

static void dlSymLocked(Cpu* cpu)                      // void* dlsym(void* handle, const char* name)
{
    uint64_t handle = cpu->x[0];
    const char* name = (const char*)(uintptr_t)cpu->x[1];
    uint64_t a = 0;
    for (Library* l = libraries; l && !a; l = l->next)
        if (handle == (uint64_t)(uintptr_t)l) a = findInLibrary(l, name);
    if (!a) a = resolveImport(NULL, name, 1);   // like an import, but missing gives NULL
    if (!a) dlLastError = "symbol not found (arm64emu)";
    if (verbose) fprintf(stderr, "arm64emu: dlsym(%s) = %#lx\n", name, (unsigned long)a);
    cpu->x[0] = a;
}

void dlOpen(Cpu* cpu)
{
    pthread_mutex_lock(&loaderLock);
    dlOpenLocked(cpu);
    pthread_mutex_unlock(&loaderLock);
}
void dlSym(Cpu* cpu)
{
    pthread_mutex_lock(&loaderLock);
    dlSymLocked(cpu);
    pthread_mutex_unlock(&loaderLock);
}
void dlClose(Cpu* cpu) { cpu->x[0] = 0; }   // libraries stay loaded
void dlError(Cpu* cpu)
{
    cpu->x[0] = (uint64_t)(uintptr_t)dlLastError;
    dlLastError = NULL;
}

static Library* libraryAt(uint64_t a)
{
    for (Library* l = libraries; l; l = l->next)
        if (a >= l->lo && a < l->lo + l->size) return l;
    return NULL;
}

void dlAddr(Cpu* cpu)                     // int dladdr(const void* addr, Dl_info* info)
{
    uint64_t a = cpu->x[0];
    uint64_t* info = (uint64_t*)(uintptr_t)cpu->x[1];   // fname, fbase, sname, saddr
    Library* l = libraryAt(a);
    if (!l) { cpu->x[0] = 0; return; }
    info[0] = (uint64_t)(uintptr_t)l->path;
    info[1] = l->lo;
    info[2] = info[3] = 0;
    uint64_t best = 0;
    for (uint32_t i = 1; i < l->symbolCount; i++) {     // the nearest symbol at or before addr
        Elf64_Sym* s = &l->symtab[i];
        if (s->st_shndx == SHN_UNDEF || !s->st_name) continue;
        uint64_t v = l->base + s->st_value;
        if (v <= a && v > best && (!s->st_size || a < v + s->st_size || ELF64_ST_TYPE(s->st_info) == STT_FUNC)) {
            best = v;
            info[2] = (uint64_t)(uintptr_t)(l->strtab + s->st_name);
            info[3] = v;
        }
    }
    cpu->x[0] = 1;
}

// int dl_iterate_phdr(int (*callback)(struct dl_phdr_info*, size_t, void*), void* data)
// The callback is ARM64 code; it runs for each library until it returns non-zero.
void dlIteratePhdr(Cpu* cpu)
{
    uint64_t callback = cpu->x[0], data = cpu->x[1];
    uint64_t result = 0;
    for (Library* l = libraries; l && !result; l = l->next) {
        struct {                          // bionic's struct dl_phdr_info (64 bytes)
            uint64_t addr, name, phdr;
            uint16_t phnum, pad[3];
            uint64_t adds, subs, tlsModid, tlsData;
        } info = {0};
        info.addr = l->base;
        info.name = (uint64_t)(uintptr_t)l->path;
        info.phdr = l->phdr;
        info.phnum = (uint16_t)l->phnum;
        info.adds = info.subs = 1;
        uint64_t args[3] = {(uint64_t)(uintptr_t)&info, sizeof info, data};
        result = callGuest(cpu, callback, args, 3);
        result = (uint64_t)(int64_t)(int32_t)result;
    }
    cpu->x[0] = result;
}
