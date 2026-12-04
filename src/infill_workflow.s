.include "include/ouroboros/mind-state.inc"

.section .rodata
infill_arguments_key: .asciz "arguments"
infill_fragment_key:  .asciz "fragment"
infill_path_key:      .asciz "path"
infill_prefix_key:    .asciz "prefix"
infill_suffix_key:    .asciz "suffix"
infill_args_open:     .ascii "{\"fragment\":\""
.equ INFILL_ARGS_OPEN_BYTES, . - infill_args_open
infill_args_path:     .ascii "\",\"path\":\""
.equ INFILL_ARGS_PATH_BYTES, . - infill_args_path
infill_args_prefix:   .ascii "\",\"prefix\":\""
.equ INFILL_ARGS_PREFIX_BYTES, . - infill_args_prefix
infill_args_suffix:   .ascii "\",\"suffix\":\""
.equ INFILL_ARGS_SUFFIX_BYTES, . - infill_args_suffix
infill_exhausted:     .ascii "No candidate passed verification."
.equ INFILL_EXHAUSTED_BYTES, . - infill_exhausted
infill_stale:         .ascii "Source changed before the candidate could be applied."
.equ INFILL_STALE_BYTES, . - infill_stale

.section .bss
.align 8
infill_request_context: .space MIND_CONTEXT_BYTES
infill_request_source: .space 512
infill_request_spans: .space MIND_INFILL_CANDIDATES*(MIND_REPLY_MAX+1)
infill_receipt: .space 16
infill_received_args: .space 2048
infill_received_span: .space MIND_REPLY_MAX+1
infill_received_field: .space 512

.section .text
# rdi=body, rsi=body length, rdx=user text, rcx=args destination, r8=text
# destination, r9=streaming. rax=-2 for ordinary input, -1 for invalid workflow,
# otherwise result bytes, with rdx=0 for text, 1 for verify, or 2 for apply.
.globl ouro_infill_request
ouro_infill_request:
    movabsq $0x0a3a6c6c69666e69, %rax  # "infill:\n"
    cmpq %rax, (%rdx)
    je .Lir_verify_mode
    movabsq $0x612d6c6c69666e69, %rax  # "infill-a"
    cmpq %rax, (%rdx)
    jne .Lir_learn_prefix
    cmpl $0x796c7070, 8(%rdx)         # "pply"
    jne .Lir_other
    cmpw $0x0a3a, 12(%rdx)
    jne .Lir_other
    movl $2, %r10d
    movl $14, %r11d
    jmp .Lir_setup
.Lir_learn_prefix:
    movabsq $0x6c2d6c6c69666e69, %rax  # "infill-l"
    cmpq %rax, (%rdx)
    jne .Lir_other
    cmpl $0x6e726165, 8(%rdx)          # "earn"
    jne .Lir_other
    cmpw $0x0a3a, 12(%rdx)
    jne .Lir_other
    movl $3, %r10d
    movl $14, %r11d
    jmp .Lir_setup
.Lir_verify_mode:
    movl $1, %r10d
    movl $8, %r11d
.Lir_setup:
    testq %r9, %r9
    jz .Lir_error
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq $64, %rsp
    movq %rdi, %r12
    movq %rsi, %r13
    leaq (%rdx,%r11), %r14
    movq %rcx, %r15
    movq %r8, %rbx
    movq %r10, 32(%rsp)
    movq $0, 40(%rsp)            # Path, present only in apply mode
    cmpq $2, %r10
    je .Lir_apply_available
    call ouro_infill_verifier_available
    jmp .Lir_check_available
.Lir_apply_available:
    call ouro_infill_apply_available
.Lir_check_available:
    testq %rax, %rax
    jz .Lir_bad
    movq %r14, %rsi
    leaq infill_request_source(%rip), %rdi
    movl $512, %ecx
.Lir_copy:
    lodsb
    stosb
    testb %al, %al
    jz .Lir_parse
    cmpb $32, %al
    jae .Lir_copy_next
    cmpb $9, %al
    je .Lir_copy_next
    cmpb $10, %al
    je .Lir_copy_next
    cmpb $13, %al
    je .Lir_copy_next
    cmpb $30, %al
    jne .Lir_bad
.Lir_copy_next:
    decl %ecx
    jnz .Lir_copy
    jmp .Lir_bad
.Lir_parse:
    leaq infill_request_source(%rip), %r14
    cmpq $2, 32(%rsp)
    jne .Lir_find_separator
    movq %r14, %rdi
    call infill_separator
    testq %rax, %rax
    jz .Lir_bad
    movb $0, (%rax)
    movq %r14, %rdi
    leaq 1(%rax), %r14
    cmpb $96, (%rdi)
    jne .Lir_bad
    call ouro_external_quoted_path
    testq %rax, %rax
    jz .Lir_bad
    cmpb $0, (%rcx)
    jne .Lir_bad
    movb $0, -1(%rcx)
    movq %rax, 40(%rsp)
.Lir_find_separator:
    movq %r14, %rcx
.Lir_separator:
    movzbl (%rcx), %eax
    testl %eax, %eax
    jz .Lir_bad
    cmpb $30, %al
    je .Lir_split
    incq %rcx
    jmp .Lir_separator
.Lir_split:
    movq %rcx, (%rsp)
    leaq 1(%rcx), %rdx
    movq %rdx, %r8
.Lir_suffix:
    cmpb $0, (%r8)
    je .Lir_format
    cmpb $30, (%r8)
    je .Lir_bad
    incq %r8
    jmp .Lir_suffix
.Lir_format:
    movb $0, (%rcx)
    movq %r14, %rsi
    movq %rsi, 48(%rsp)
    movq %rdx, 56(%rsp)
    leaq infill_request_context(%rip), %rdi
    call ouro_infill_prompt
    testq %rax, %rax
    js .Lir_bad
    leaq infill_request_context(%rip), %rdi
    leaq infill_request_spans(%rip), %rdx
    movl $MIND_INFILL_CANDIDATES, %esi
    call ouro_infill_candidates
    testq %rax, %rax
    js .Lir_exhausted
    leaq infill_request_spans(%rip), %r14
    addq %r14, %rax
    movq %rax, 8(%rsp)

    movq %r12, %rdi
    movq %r13, %rsi
    leaq infill_receipt(%rip), %rdx
    movl $16, %ecx
    cmpq $2, 32(%rsp)
    je .Lir_apply_result
    call ouro_infill_verifier_result
    jmp .Lir_check_receipt
.Lir_apply_result:
    call ouro_infill_apply_result
.Lir_check_receipt:
    cmpq $-1, %rax
    je .Lir_emit
    testq %rax, %rax
    js .Lir_bad
    movq %rdx, %rdi
    movq %rcx, %rsi
    movl $0, 16(%rsp)             # Failed candidate
    cmpq $4, %rax
    jne .Lir_apply_status
    movl infill_receipt(%rip), %eax
    cmpl $0x6c696166, %eax        # fail
    je .Lir_receipt
    cmpq $2, 32(%rsp)
    je .Lir_bad
    cmpl $0x73736170, %eax        # pass
    jne .Lir_bad
    jmp .Lir_accepted
.Lir_apply_status:
    cmpq $2, 32(%rsp)
    jne .Lir_bad
    cmpq $5, %rax
    je .Lir_stale_status
    cmpq $7, %rax
    jne .Lir_bad
    cmpl $0x6c707061, infill_receipt(%rip)  # appl
    jne .Lir_bad
    cmpl $0x00646569, infill_receipt+4(%rip) # ied and NUL
    jne .Lir_bad
.Lir_accepted:
    movl $1, 16(%rsp)
    jmp .Lir_receipt
.Lir_stale_status:
    cmpl $0x6c617473, infill_receipt(%rip)  # stal
    jne .Lir_bad
    cmpb $'e', infill_receipt+4(%rip)
    jne .Lir_bad
    movl $2, 16(%rsp)
.Lir_receipt:
    leaq infill_arguments_key(%rip), %rdx
    movq %rsi, 24(%rsp)
    call openresponses_find_field
    testq %rax, %rax
    jz .Lir_bad
    movq %rax, %rdi
    movq 24(%rsp), %rsi
    leaq infill_received_args(%rip), %rdx
    movl $2048, %ecx
    call openresponses_decode_text
    testq %rax, %rax
    js .Lir_bad
    leaq infill_received_args(%rip), %rdi
    leaq (%rdi,%rax), %rsi
    movq %rsi, 24(%rsp)
    cmpq $2, 32(%rsp)
    jne .Lir_get_fragment
    leaq infill_path_key(%rip), %rdi
    movq 40(%rsp), %rsi
    movq 24(%rsp), %rdx
    call infill_verify_field
    testq %rax, %rax
    jz .Lir_bad
    leaq infill_prefix_key(%rip), %rdi
    movq 48(%rsp), %rsi
    movq 24(%rsp), %rdx
    call infill_verify_field
    testq %rax, %rax
    jz .Lir_bad
    leaq infill_suffix_key(%rip), %rdi
    movq 56(%rsp), %rsi
    movq 24(%rsp), %rdx
    call infill_verify_field
    testq %rax, %rax
    jz .Lir_bad
.Lir_get_fragment:
    leaq infill_received_args(%rip), %rdi
    movq 24(%rsp), %rsi
    leaq infill_fragment_key(%rip), %rdx
    call openresponses_find_field
    testq %rax, %rax
    jz .Lir_bad
    movq %rax, %rdi
    movq 24(%rsp), %rsi
    leaq infill_received_span(%rip), %rdx
    movl $(MIND_REPLY_MAX+1), %ecx
    call openresponses_decode_text
    testq %rax, %rax
    js .Lir_bad
    movq %rax, 24(%rsp)
.Lir_find_span:
    cmpq 8(%rsp), %r14
    jae .Lir_bad
    movq %r14, %rdi
    call infill_span_length
    cmpq 24(%rsp), %rax
    jne .Lir_skip_span
    movq %r14, %rdi
    leaq infill_received_span(%rip), %rsi
    movq %rax, %rcx
    repe cmpsb
    je .Lir_found_span
.Lir_skip_span:
    leaq 1(%r14,%rax), %r14
    jmp .Lir_find_span
.Lir_found_span:
    cmpl $0, 16(%rsp)
    je .Lir_next_span
    cmpl $2, 16(%rsp)
    je .Lir_stale
    cmpq $3, 32(%rsp)
    jne .Lir_return_span
    leaq infill_request_context(%rip), %rdi
    movq %r14, %rsi
    call ouro_infill_learn_verified
    movq %r14, %rdi
    call infill_span_length
.Lir_return_span:
    movq %r14, %rsi
    movq %rax, %rcx
    jmp .Lir_text
.Lir_next_span:
    leaq 1(%r14,%rax), %r14
    cmpq 8(%rsp), %r14
    jae .Lir_exhausted
.Lir_emit:
    movq %r15, %rdi
    movq %r14, %rsi
    movq 40(%rsp), %rdx
    movq 48(%rsp), %rcx
    movq 56(%rsp), %r8
    call infill_fragment_args
    movl $1, %edx
    cmpq $2, 32(%rsp)
    jne .Lir_return
    movl $2, %edx
    jmp .Lir_return
.Lir_stale:
    leaq infill_stale(%rip), %rsi
    movl $INFILL_STALE_BYTES, %ecx
    jmp .Lir_text
.Lir_exhausted:
    leaq infill_exhausted(%rip), %rsi
    movl $INFILL_EXHAUSTED_BYTES, %ecx
.Lir_text:
    movq %rbx, %rdi
    movq %rcx, %rax
    rep movsb
    movb $0, (%rdi)
    xorl %edx, %edx
    jmp .Lir_return
.Lir_bad:
    movq $-1, %rax
.Lir_return:
    addq $64, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    ret
.Lir_other:
    movq $-2, %rax
    ret
.Lir_error:
    movq $-1, %rax
    ret

infill_separator:
    xorl %eax, %eax
.Lis_byte:
    cmpb $0, (%rdi)
    je .Lis_done
    cmpb $30, (%rdi)
    je .Lis_found
    incq %rdi
    jmp .Lis_byte
.Lis_found:
    movq %rdi, %rax
.Lis_done:
    ret

# rdi=JSON key, rsi=expected string, rdx=end of decoded arguments object.
infill_verify_field:
    pushq %r12
    pushq %r13
    subq $8, %rsp
    movq %rsi, %r12
    movq %rdx, %r13
    movq %rdi, %rdx
    leaq infill_received_args(%rip), %rdi
    movq %r13, %rsi
    call openresponses_find_field
    testq %rax, %rax
    jz .Liv_fail
    movq %rax, %rdi
    movq %r13, %rsi
    leaq infill_received_field(%rip), %rdx
    movl $512, %ecx
    call openresponses_decode_text
    testq %rax, %rax
    js .Liv_fail
    movq %rax, %r13
    movq %r12, %rdi
    call infill_span_length
    cmpq %r13, %rax
    jne .Liv_fail
    movq %r12, %rdi
    leaq infill_received_field(%rip), %rsi
    leaq 1(%rax), %rcx
    repe cmpsb
    sete %al
    movzbl %al, %eax
    jmp .Liv_done
.Liv_fail:
    xorl %eax, %eax
.Liv_done:
    addq $8, %rsp
    popq %r13
    popq %r12
    ret

infill_span_length:
    xorl %eax, %eax
.Lil_byte:
    cmpb $0, (%rdi,%rax)
    je .Lil_done
    incq %rax
    jmp .Lil_byte
.Lil_done:
    ret

# rdi=destination, rsi=fragment, rdx=optional path, rcx=prefix, r8=suffix.
infill_fragment_args:
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq %rdi, %rbx
    movq %rsi, %r12
    movq %rdx, %r13
    movq %rcx, %r14
    movq %r8, %r15
    leaq infill_args_open(%rip), %rsi
    movl $INFILL_ARGS_OPEN_BYTES, %ecx
    rep movsb
    movq %r12, %rsi
    call infill_escape_value
    testq %r13, %r13
    jz .Lifa_end
    leaq infill_args_path(%rip), %rsi
    movl $INFILL_ARGS_PATH_BYTES, %ecx
    rep movsb
    movq %r13, %rsi
    call infill_escape_value
    leaq infill_args_prefix(%rip), %rsi
    movl $INFILL_ARGS_PREFIX_BYTES, %ecx
    rep movsb
    movq %r14, %rsi
    call infill_escape_value
    leaq infill_args_suffix(%rip), %rsi
    movl $INFILL_ARGS_SUFFIX_BYTES, %ecx
    rep movsb
    movq %r15, %rsi
    call infill_escape_value
.Lifa_end:
    movw $0x7d22, (%rdi)
    leaq 2(%rdi), %rax
    subq %rbx, %rax
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    ret

infill_escape_value:
.Lifa_byte:
    lodsb
    testb %al, %al
    jz .Lifa_value_done
    cmpb $10, %al
    je .Lifa_newline
    cmpb $9, %al
    je .Lifa_tab
    cmpb $13, %al
    je .Lifa_cr
    cmpb $92, %al
    je .Lifa_escape
    cmpb $'"', %al
    je .Lifa_escape
.Lifa_write:
    stosb
    jmp .Lifa_byte
.Lifa_newline:
    movb $'n', %al
    jmp .Lifa_escape
.Lifa_tab:
    movb $'t', %al
    jmp .Lifa_escape
.Lifa_cr:
    movb $'r', %al
.Lifa_escape:
    movb $92, (%rdi)
    incq %rdi
    jmp .Lifa_write
.Lifa_value_done:
    ret

.section .note.GNU-stack,"",@progbits
