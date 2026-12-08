// a64_native_call: calls a native x86-64 function (System V ABI) with the
// arguments of an ARM64 call.
//
//   void a64_native_call(const uint64_t ints[6], const uint64_t* stackArgs, uint64_t nstack,
//                        const void* vecs /* 8 x 16 bytes */, uint64_t fn, uint64_t out[6]);
//
// ARM64 passes 8 whole-number arguments in registers (x0-x7), x86-64 only 6
// (rdi rsi rdx rcx r8 r9): the rest go on the stack. Both pass 8 floating
// point arguments in registers (v0-v7 / xmm0-xmm7). out receives rax, rdx,
// xmm0 (16 bytes) and xmm1 (16 bytes).
    .intel_syntax noprefix
    .text
    .globl a64_native_call
    .type a64_native_call, @function
a64_native_call:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 8                  // keep the stack 16-byte aligned
    mov r12, rdi                // ints
    mov r13, rsi                // stack arguments
    mov r14, rdx                // how many
    mov r15, r8                 // the function
    mov rbx, r9                 // out
    movdqu xmm0, [rcx]
    movdqu xmm1, [rcx + 16]
    movdqu xmm2, [rcx + 32]
    movdqu xmm3, [rcx + 48]
    movdqu xmm4, [rcx + 64]
    movdqu xmm5, [rcx + 80]
    movdqu xmm6, [rcx + 96]
    movdqu xmm7, [rcx + 112]
    mov rax, r14                // room for the stack arguments, 16-byte aligned
    shl rax, 3
    add rax, 15
    and rax, -16
    sub rsp, rax
    xor r10, r10
1:  cmp r10, r14
    jge 2f
    mov r11, [r13 + r10 * 8]
    mov [rsp + r10 * 8], r11
    inc r10
    jmp 1b
2:  mov rdi, [r12]
    mov rsi, [r12 + 8]
    mov rdx, [r12 + 16]
    mov rcx, [r12 + 24]
    mov r8, [r12 + 32]
    mov r9, [r12 + 40]
    mov eax, 8                  // for variadic functions: how many vector registers are used
    call r15
    mov [rbx], rax
    mov [rbx + 8], rdx
    movdqu [rbx + 16], xmm0
    movdqu [rbx + 32], xmm1
    lea rsp, [rbp - 40]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
    .section .note.GNU-stack,"",@progbits
