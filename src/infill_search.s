.include "asmr-reuse/gas-macros/gas_pop.inc"
.include "asmr-reuse/gas-macros/gas_push.inc"
.include "include/ouroboros/mind-state.inc"

.equ INFILL_FORK_STEPS, 32
.equ INFILL_FORK_RANKS, 3

.section .text
# rdi=prompt, rsi=candidate limit, rdx=output buffer (256 bytes per candidate).
# Return the total bytes of the NUL-delimited candidates, or -1 if none finish.
.globl ouro_infill_candidates
ouro_infill_candidates:
    testq %rsi, %rsi
    jz    .Lic_invalid
    cmpq  $MIND_INFILL_CANDIDATES, %rsi
    ja    .Lic_invalid
    gas_push rbx, r12, r13, r14, r15
    subq  $32, %rsp
    movq  %rdi, %rbx
    movq  %rdx, %r12
    movq  %rsi, %r13
    movq  %rdx, %r14
    xorl  %r15d, %r15d
    movq  $-1, 0(%rsp)          # Greedy path comes before the forks.
    movq  $1, 16(%rsp)          # Next-lowest token rank.
    call  ouro_mind_infer_scored
    movq  ouro_mind_reply_len(%rip), %rdx
    movl  $(INFILL_FORK_STEPS-1), %ecx
    cmpq  %rcx, %rdx
    cmovaq %rcx, %rdx
    incq  %rdx                  # Include the step where the greedy path ends.
    movq  %rdx, 8(%rsp)
    jmp   .Lic_check

.Lic_generate:
    movq  %rbx, %rdi
    movq  0(%rsp), %rsi
    movq  16(%rsp), %rdx
    call  ouro_mind_infer_alternate
.Lic_check:
    testq %rax, %rax
    js    .Lic_next
    movq  %rax, 24(%rsp)
    leaq  ouro_mind_reply_buf(%rip), %r9
    movq  %r12, %r8
.Lic_candidate:
    cmpq  %r14, %r8
    jae   .Lic_append
    xorl  %ecx, %ecx
.Lic_compare:
    movzbl (%r8,%rcx,1), %eax
    cmpb  %al, (%r9,%rcx,1)
    jne   .Lic_skip_candidate
    testb %al, %al
    jz    .Lic_next
    incq  %rcx
    jmp   .Lic_compare
.Lic_skip_candidate:
    leaq  (%r8,%rcx), %r8
.Lic_advance_candidate:
    incq  %r8
    cmpb  $0, -1(%r8)
    jne   .Lic_advance_candidate
    jmp   .Lic_candidate
.Lic_append:
    movq  %r14, %rdi
    movq  %r9, %rsi
    movq  24(%rsp), %rcx
    incq  %rcx
    rep movsb
    movq  %rdi, %r14
    incq  %r15
    cmpq  %r13, %r15
    jae   .Lic_done
.Lic_next:
    incq  0(%rsp)
    movq  0(%rsp), %rax
    cmpq  8(%rsp), %rax
    jb    .Lic_generate
    movq  $0, 0(%rsp)
    incq  16(%rsp)
    cmpq  $INFILL_FORK_RANKS, 16(%rsp)
    jbe   .Lic_generate
.Lic_done:
    movq  %r14, %rax
    subq  %r12, %rax
    movq  $-1, %rdx
    cmovzq %rdx, %rax
    addq  $32, %rsp
    gas_pop r15, r14, r13, r12, rbx
    ret
.Lic_invalid:
    movq  $-1, %rax
    ret

.section .note.GNU-stack,"",@progbits
