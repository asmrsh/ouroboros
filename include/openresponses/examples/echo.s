# Read a JSON request from stdin and write an Open Responses JSON body.
.include "openresponses/openresponses.inc"

.section .rodata
.Lmodel:
    .ascii "assembly-echo"
.equ MODEL_LEN, . - .Lmodel
.Ltool:
    .ascii "echo"
.equ TOOL_LEN, . - .Ltool
.Larguments:
    .ascii "{\"source\":\"stdin\"}"
.equ ARGUMENTS_LEN, . - .Larguments

.section .bss
.balign 8
request:  .skip 4096
input:    .skip 512
output:   .skip 4096
response: .skip OPENRESPONSES_RESPONSE_SIZE

.section .text
.globl _start
_start:
    # Passing an argument adds a sample function call before the message.
    cmpq $1, (%rsp)
    je .Lread_init
    leaq .Ltool(%rip), %rax
    movq %rax, response+OPENRESPONSES_TOOL(%rip)
    movq $TOOL_LEN, response+OPENRESPONSES_TOOL_LEN(%rip)
    leaq .Larguments(%rip), %rax
    movq %rax, response+OPENRESPONSES_ARGS(%rip)
    movq $ARGUMENTS_LEN, response+OPENRESPONSES_ARGS_LEN(%rip)
.Lread_init:
    xorl %r12d, %r12d
.Lread:
    xorl %eax, %eax
    xorl %edi, %edi
    leaq request(%rip), %rsi
    addq %r12, %rsi
    movl $4096, %edx
    subq %r12, %rdx
    jz .Lerror
    syscall
    cmpq $-4, %rax
    je .Lread
    testq %rax, %rax
    js .Lerror
    jz .Ldecode
    addq %rax, %r12
    jmp .Lread

.Ldecode:
    leaq request(%rip), %rdi
    movq %r12, %rsi
    leaq input(%rip), %rdx
    movl $512, %ecx
    call openresponses_input
    testq %rax, %rax
    js .Lerror
    movq %rax, response+OPENRESPONSES_TEXT_LEN(%rip)
    leaq input(%rip), %rax
    movq %rax, response+OPENRESPONSES_TEXT(%rip)
    leaq .Lmodel(%rip), %rax
    movq %rax, response+OPENRESPONSES_MODEL(%rip)
    movq $MODEL_LEN, response+OPENRESPONSES_MODEL_LEN(%rip)
    movq $1, response+OPENRESPONSES_SEQ(%rip)

    leaq output(%rip), %rdi
    movl $4096, %esi
    leaq response(%rip), %rdx
    call openresponses_encode
    testq %rax, %rax
    js .Lerror
    leaq output(%rip), %rsi
    movq %rax, %rdx
.Lwrite:
    movl $1, %eax
    movl $1, %edi
    syscall
    cmpq $-4, %rax
    je .Lwrite
    testq %rax, %rax
    jle .Lerror
    addq %rax, %rsi
    subq %rax, %rdx
    jnz .Lwrite
    xorl %edi, %edi
    jmp .Lexit
.Lerror:
    movl $1, %edi
.Lexit:
    movl $60, %eax
    syscall

.section .note.GNU-stack,"",@progbits
