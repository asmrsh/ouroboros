# Streaming character pretraining for the native recurrent model.
.include "include/ouroboros/mind-state.inc"

.equ TEXT_READ,      0
.equ TEXT_OPEN,      2
.equ TEXT_CLOSE,     3
.equ TEXT_BLOCK,     4096
.equ TEXT_TAPE_LEN,  4
.equ TEXT_OUT,       8 + MIND_HID*4
.equ TEXT_RECORD,    TEXT_OUT + MIND_HID*4
.equ TEXT_AVERAGE_INTERVAL, 256
.equ TEXT_SGD_BITS,  10
.equ TEXT_PROB_BITS, 12
.equ TEXT_HEAD_SGD_BITS, TEXT_PROB_BITS + 4
.equ INFILL_REPLAY_COUNT, 8
.equ INFILL_REPLAY_BYTES, MIND_CONTEXT_BYTES+MIND_REPLY_MAX+1
.equ INFILL_LEARN_EPOCHS, 24
.equ INFILL_GUARD_LIMIT, 64
.equ ARCH_PROPOSAL_BRANCHES, 6
.equ RECORD_EMPTY,   0
.equ RECORD_PROMPT,  1
.equ RECORD_REPLY_START, 2
.equ RECORD_REPLAY_START, 3
.equ RECORD_REPLY,   4
.equ RECORD_TEXT,    5
.equ RECORD_EVIDENCE, 6
.equ TEXT_COPY_MARKER, 0x1d

.section .rodata
.align 4
# round(4096 * exp(-i/4)), covering logit differences in steps of 16.
text_exp:
    .long 4096, 3190, 2484, 1935, 1507, 1174, 914, 712
    .long 554, 432, 336, 262, 204, 159, 124, 96
    .long 75, 58, 46, 35, 28, 21, 17, 13
    .long 10, 8, 6, 5, 4, 3, 2, 2, 1
.equ TEXT_EXP_MAX, (. - text_exp)/4 - 1
text_infill_prefix_marker: .asciz "<prefix>\n"
text_infill_suffix_marker: .asciz "\n<suffix>\n"
text_infill_middle_marker: .asciz "\n<middle>\n"
arch_neighbors:
    .byte 0,0, 0,1, 0,2, 0,3, 0,4
    .byte 1,0, 1,1, 1,2, 1,3
    .byte 2,5, 2,6, 2,7
    .byte MIND_PROMPT_MODE_OFFSET,0, MIND_PROMPT_MODE_OFFSET,1, MIND_PROMPT_MODE_OFFSET,2
.equ ARCH_NEIGHBOR_COUNT, (. - arch_neighbors)/2
.equ ARCH_SPLIT_PROPOSALS, ARCH_PROPOSAL_BRANCHES+ARCH_NEIGHBOR_COUNT
.equ ARCH_SPLIT_NEIGHBORS, ARCH_SPLIT_PROPOSALS+ARCH_PROPOSAL_BRANCHES
.equ ARCH_REPLY_TRIALS, ARCH_SPLIT_NEIGHBORS+12
.equ ARCH_CORE_WORDS, MIND_VOCAB*MIND_HID+MIND_HID*MIND_HID
# Reject non-ReLU activations and either recurrent operator above Residual.
.equ ARCH_CORE_UNSUPPORTED, (0xfe << (MIND_REC_TAIL_OFFSET*8)) | 0xfeff

.section .bss
.align 16
text_buffer:   .space TEXT_BLOCK
text_prompt:   .space MIND_CONTEXT_BYTES
text_prompt_len: .quad 0
.globl ouro_text_evidence_records
ouro_text_evidence_records: .quad 0
text_evidence_len: .quad 0
text_evidence: .space MIND_EVIDENCE_MAX
.globl ouro_text_infill_records
ouro_text_infill_records: .quad 0
text_infill_col: .quad 0
text_infill_fields: .space 2*MIND_CONTEXT_BYTES
text_reply_len: .quad 0
text_reply_pos: .quad 0
text_reply_mismatch: .quad 0
text_reply_ended: .byte 0
.align 8
text_reply_prefix: .quad 0
text_tape:     .space TEXT_TAPE_LEN*TEXT_RECORD
text_cursor:   .quad 0
text_depth:    .quad 0
text_gradient: .space MIND_HID*4
text_previous: .space MIND_HID*4
text_rec_delta: .space MIND_HID*MIND_HID*4
text_rec_fraction: .space MIND_HID*MIND_HID*4
text_emb_fraction: .space MIND_VOCAB*MIND_HID*4
text_residual_begin: .quad 0
text_residual_end: .quad 0
text_relu_limit: .long 0
.balign 8
text_average_count: .quad 0
text_weight_sum: .space MIND_STATE_WORDS*8
text_dialogue_sum: .space MIND_HEAD_WORDS*8
.globl ouro_text_code_records
ouro_text_code_records: .quad 0
text_raw_byte: .byte 0
.align 8
.globl ouro_text_softmax
ouro_text_softmax: .quad 0
text_class_count: .quad 0
text_error: .space MIND_VOCAB*4
text_head_fraction: .space 2*MIND_HEAD_WORDS*4
.align 8
infill_replay: .space INFILL_REPLAY_COUNT*INFILL_REPLAY_BYTES
infill_replay_used: .quad 0
infill_replay_next: .quad 0
infill_readout_before: .space MIND_HEAD_BYTES
infill_fraction_before: .space MIND_HEAD_BYTES
infill_readout_trial: .space MIND_HEAD_BYTES
infill_guard_loading: .quad 0
infill_guard_used: .quad 0
infill_guard: .space INFILL_GUARD_LIMIT*INFILL_REPLAY_BYTES
arch_head_before: .space MIND_HEAD_BYTES
arch_head_best: .space MIND_HEAD_BYTES
arch_core_before: .space ARCH_CORE_WORDS*4
arch_core_best: .space ARCH_CORE_WORDS*4

.section .text
# ouro_text_corpus(rdi=path,rsi=0 token eval, 1 readout, 2 core, 3 reply eval,
#                  rdx=dialogue TSV)
# -> rax=hits, rdx=total, rcx=matching prefix bytes (reply mode only).
# Negative rax on invalid input or core topology.
.globl ouro_text_corpus
ouro_text_corpus:
    cmpq  $TEXT_REPLY_EVAL, %rsi
    jne   .Ltc_check_core
    testq %rdx, %rdx
    jz    .Ltc_unsupported
.Ltc_check_core:
    cmpq  $2, %rsi
    jne   .Ltc_open
    leaq  ouro_mind_arch_genome(%rip), %rax
    movabs $ARCH_CORE_UNSUPPORTED, %rcx
    testq %rcx, (%rax)
    jne   .Ltc_unsupported
    movzbl MIND_REC_SPLIT_OFFSET(%rax), %ecx
    movl  $MIND_HID, %r8d
    testl %ecx, %ecx
    cmovz %r8d, %ecx
    xorl  %r8d, %r8d             # no residual lanes by default
    xorl  %r9d, %r9d
    cmpb  $1, 1(%rax)
    cmove %ecx, %r9d            # residual prefix [0, split)
    cmpb  $1, MIND_REC_TAIL_OFFSET(%rax)
    jne   .Ltc_residual_range
    movl  %ecx, %r8d            # residual suffix [split, width)
    movl  $MIND_HID, %r9d
.Ltc_residual_range:
    movq  %r8, text_residual_begin(%rip)
    movq  %r9, text_residual_end(%rip)
    subq  $8, %rsp
    call  ouro_mind_relu_limit
    addq  $8, %rsp
    movl  %eax, text_relu_limit(%rip)
.Ltc_open:
    movl  $TEXT_OPEN, %eax
    movq  %rsi, %r8
    movq  %rdx, %r9
    xorl  %esi, %esi
    xorl  %edx, %edx
    syscall
    testq %rax, %rax
    js    .Ltc_open_error
    pushq %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq  $24, %rsp
    movq  %rax, %r12
    movq  %r8, %r13
    xorl  %r14d, %r14d
    xorl  %r15d, %r15d
    movq  $RECORD_EMPTY, 8(%rsp)
    movq  %r9, 16(%rsp)          # zero for flat text
    movq  $0, text_reply_prefix(%rip)
    testq %r13, %r13
    jz    .Ltc_begin
    cmpq  $TEXT_REPLY_EVAL, %r13
    je    .Ltc_begin
    movq  $0, text_average_count(%rip)
    leaq  text_weight_sum(%rip), %rdi
    xorl  %eax, %eax
    movl  $(MIND_STATE_WORDS+MIND_HEAD_WORDS), %ecx
    rep stosq
    leaq  text_rec_fraction(%rip), %rdi
    movl  $(MIND_HID*MIND_HID), %ecx
    rep stosl
    leaq  text_emb_fraction(%rip), %rdi
    movl  $(MIND_VOCAB*MIND_HID), %ecx
    rep stosl
    cmpq  $0, ouro_text_softmax(%rip)
    je    .Ltc_begin
    leaq  text_head_fraction(%rip), %rdi
    movl  $(2*MIND_HEAD_WORDS), %ecx
    rep stosl
.Ltc_begin:
    movq  %r13, %rdi
    movq  16(%rsp), %rsi
    call  text_start_line
.Ltc_read:
    cmpq  $0, ouro_stop_requested(%rip)
    jne   .Ltc_finish
    movl  $TEXT_READ, %eax
    movq  %r12, %rdi
    leaq  text_buffer(%rip), %rsi
    movl  $TEXT_BLOCK, %edx
    syscall
    cmpq  $-4, %rax
    je    .Ltc_read
    testq %rax, %rax
    js    .Ltc_read_error
    jz    .Ltc_eof
    leaq  text_buffer(%rip), %rbx
    leaq  (%rbx,%rax), %rbp
.Ltc_byte:
    cmpq  %rbp, %rbx
    jae   .Ltc_read
    movzbl (%rbx), %edi
    incq  %rbx
    cmpb  $13, %dil
    je    .Ltc_byte
    cmpq  $0, ouro_text_infill_records(%rip)
    jne   .Ltc_infill_byte
    cmpq  $0, ouro_text_code_records(%rip)
    je    .Ltc_line_byte
    cmpb  $30, %dil             # One record can span source lines.
    je    .Ltc_end_line
    jmp   .Ltc_text
.Ltc_line_byte:
    cmpb  $10, %dil
    je    .Ltc_end_line
    cmpq  $0, 16(%rsp)
    je    .Ltc_text
    cmpb  $9, %dil
    je    .Ltc_separator
    testb %dil, %dil
    jz    .Ltc_read_error
    cmpq  $RECORD_EVIDENCE, 8(%rsp)
    je    .Ltc_evidence_byte
    cmpq  $RECORD_REPLY_START, 8(%rsp)
    jae   .Ltc_target_record
    movq  $RECORD_PROMPT, 8(%rsp)
    movq  text_prompt_len(%rip), %rcx
    cmpq  $(MIND_CONTEXT_BYTES-1), %rcx
    jae   .Ltc_read_error
    cmpb  $30, %dil              # ASCII record separator encodes a history newline
    jne   .Ltc_prompt_byte
    movl  $10, %edi
.Ltc_prompt_byte:
    leaq  text_prompt(%rip), %rax
    movb  %dil, (%rax,%rcx)
    incq  text_prompt_len(%rip)
    jmp   .Ltc_byte
.Ltc_evidence_byte:
    movq  text_evidence_len(%rip), %rcx
    cmpq  $MIND_EVIDENCE_MAX, %rcx
    jae   .Ltc_read_error
    cmpb  $30, %dil
    jne   .Ltc_evidence_tab
    movl  $10, %edi
.Ltc_evidence_tab:
    cmpb  $31, %dil
    jne   .Ltc_evidence_store
    movl  $9, %edi
.Ltc_evidence_store:
    leaq  text_evidence(%rip), %rax
    movb  %dil, (%rax,%rcx)
    incq  text_evidence_len(%rip)
    jmp   .Ltc_byte
.Ltc_infill_byte:
    cmpb  $10, %dil
    je    .Ltc_end_line
    testb %dil, %dil
    jz    .Ltc_read_error
    cmpb  $9, %dil
    je    .Ltc_infill_tab
    cmpb  $30, %dil
    jne   .Ltc_infill_indent
    movl  $10, %edi
    jmp   .Ltc_infill_value
.Ltc_infill_indent:
    cmpb  $31, %dil
    jne   .Ltc_infill_value
    movl  $9, %edi
.Ltc_infill_value:
    cmpq  $2, text_infill_col(%rip)
    je    .Ltc_target_record
    movq  $RECORD_PROMPT, 8(%rsp)
    movq  text_prompt_len(%rip), %rcx
    cmpq  $(MIND_CONTEXT_BYTES-1), %rcx
    jae   .Ltc_read_error
    movq  text_infill_col(%rip), %rax
    imulq $MIND_CONTEXT_BYTES, %rax
    leaq  text_infill_fields(%rip), %rdx
    addq  %rax, %rdx
    movb  %dil, (%rdx,%rcx)
    incq  text_prompt_len(%rip)
    jmp   .Ltc_byte
.Ltc_infill_tab:
    movq  text_infill_col(%rip), %rax
    cmpq  $2, %rax
    jae   .Ltc_read_error
    imulq $MIND_CONTEXT_BYTES, %rax
    leaq  text_infill_fields(%rip), %rdx
    addq  %rax, %rdx
    movq  text_prompt_len(%rip), %rcx
    movb  $0, (%rdx,%rcx)
    incq  text_infill_col(%rip)
    movq  $0, text_prompt_len(%rip)
    cmpq  $2, text_infill_col(%rip)
    je    .Ltc_infill_prepare
    movq  $RECORD_PROMPT, 8(%rsp)
    jmp   .Ltc_byte
.Ltc_infill_prepare:
    leaq  text_prompt(%rip), %rdi
    leaq  text_infill_fields(%rip), %rsi
    leaq  text_infill_fields+MIND_CONTEXT_BYTES(%rip), %rdx
    call  ouro_infill_prompt
    testq %rax, %rax
    js    .Ltc_read_error
    leaq  text_prompt(%rip), %rdi
    jmp   .Ltc_prompt_ready
.Ltc_separator:
    cmpq  $0, ouro_text_evidence_records(%rip)
    je    .Ltc_dialogue_separator
    cmpq  $RECORD_PROMPT, 8(%rsp)
    je    .Ltc_begin_evidence
    cmpq  $RECORD_EVIDENCE, 8(%rsp)
    jne   .Ltc_read_error
    leaq  text_prompt(%rip), %rdi
    jmp   .Ltc_prompt_ready
.Ltc_begin_evidence:
    leaq  text_prompt(%rip), %rax
    movq  text_prompt_len(%rip), %rcx
    movb  $0, (%rax,%rcx)
    movq  $RECORD_EVIDENCE, 8(%rsp)
    jmp   .Ltc_byte
.Ltc_dialogue_separator:
    cmpq  $RECORD_EMPTY, 8(%rsp)
    je    .Ltc_replay
    cmpq  $RECORD_PROMPT, 8(%rsp)
    jne   .Ltc_read_error
    leaq  text_prompt(%rip), %rdi
    movq  text_prompt_len(%rip), %rcx
    movb  $0, (%rdi,%rcx)
.Ltc_prompt_ready:
    cmpq  $TEXT_REPLY_EVAL, %r13
    je    .Ltc_generate_reply
    movl  $1, %esi              # Use the live encoder and active recurrent step
    cmpq  $2, %r13
    jne   .Ltc_encode_history
    movl  $2, %esi              # Also record the final transitions for backprop
.Ltc_encode_history:
    call  ouro_mind_encode_prompt
    movq  $RECORD_REPLY_START, 8(%rsp)
    call  ouro_mind_begin_reply
    jmp   .Ltc_byte
.Ltc_generate_reply:
    cmpq  $0, ouro_text_evidence_records(%rip)
    je    .Ltc_generate_text
    leaq  text_evidence(%rip), %rsi
    movq  text_evidence_len(%rip), %rdx
    call  ouro_mind_infer_evidence_scored
    jmp   .Ltc_store_reply
.Ltc_generate_text:
    call  ouro_mind_infer_scored
.Ltc_store_reply:
    testq %rax, %rax
    setns text_reply_ended(%rip)
    movq  ouro_mind_reply_len(%rip), %rax
    movq  %rax, text_reply_len(%rip)
    movq  $0, text_reply_pos(%rip)
    movq  $0, text_reply_mismatch(%rip)
    movq  $RECORD_REPLY_START, 8(%rsp)
    jmp   .Ltc_byte
.Ltc_replay:
    cmpq  $TEXT_REPLY_EVAL, %r13
    je    .Ltc_read_error
    movq  $RECORD_REPLAY_START, 8(%rsp)
    movq  %r13, %rdi
    xorl  %esi, %esi            # Same BOS transition as plain pretraining
    call  text_start_line
    jmp   .Ltc_byte
.Ltc_target_record:
    cmpq  $RECORD_REPLY_START, 8(%rsp)
    je    .Ltc_reply
    cmpq  $RECORD_REPLY, 8(%rsp)
    jne   .Ltc_text
.Ltc_reply:
    movq  $RECORD_REPLY, 8(%rsp)
    cmpq  $0, ouro_text_evidence_records(%rip)
    je    .Ltc_reply_mode
    cmpb  $TEXT_COPY_MARKER, %dil
    je    .Ltc_copy_target
    cmpb  $30, %dil
    jne   .Ltc_reply_tab
    movl  $10, %edi
.Ltc_reply_tab:
    cmpb  $31, %dil
    jne   .Ltc_reply_mode
    movl  $9, %edi
.Ltc_reply_mode:
    cmpq  $TEXT_REPLY_EVAL, %r13
    je    .Ltc_reply_char
    jmp   .Ltc_target
.Ltc_text:
    movq  $RECORD_TEXT, 8(%rsp)
.Ltc_target:
    movb  %dil, text_raw_byte(%rip)
    call  ouro_char_to_tok
.Ltc_target_token:
    movq  %rax, (%rsp)
    movq  %rax, %rdi
    movq  %r13, %rsi
    xorl  %edx, %edx
    cmpq  $RECORD_REPLY, 8(%rsp)
    sete  %dl
    call  text_predict
    cmpq  $0, ouro_text_code_records(%rip)
    je    .Ltc_count_target
    testq %rax, %rax
    jz    .Ltc_count_target
    movq  (%rsp), %rdi
    call  ouro_tok_to_char
    cmpb  text_raw_byte(%rip), %al
    sete  %al
    movzbl %al, %eax
.Ltc_count_target:
    addq  %rax, %r14
    incq  %r15
    call  text_maybe_average
    movq  (%rsp), %rdi
    movq  %r13, %rsi
    call  ouro_text_feed
    cmpq  $RECORD_REPLY, 8(%rsp)
    jne   .Ltc_byte
    call  ouro_mind_keep_prompt
    jmp   .Ltc_byte
.Ltc_copy_target:
    cmpq  $0, text_evidence_len(%rip)
    je    .Ltc_read_error
    cmpq  $TEXT_REPLY_EVAL, %r13
    je    .Ltc_compare_evidence
    movl  $MIND_RES_TOK, %eax
    jmp   .Ltc_target_token
.Ltc_reply_char:
    cmpq  $0, text_reply_mismatch(%rip)
    jne   .Ltc_byte
    movl  %edi, %eax
    cmpq  $0, infill_guard_loading(%rip)
    jne   .Ltc_compare_reply_char
    cmpq  $0, ouro_text_evidence_records(%rip)
    jne   .Ltc_compare_reply_char
    call  ouro_char_to_tok
    movq  %rax, %rdi
    call  ouro_tok_to_char
.Ltc_compare_reply_char:
    call  text_compare_reply_byte
    jmp   .Ltc_byte
.Ltc_compare_evidence:
    leaq  text_evidence(%rip), %r8
    movq  text_evidence_len(%rip), %r9
.Ltc_compare_evidence_byte:
    cmpq  $0, text_reply_mismatch(%rip)
    jne   .Ltc_byte
    movzbl (%r8), %eax
    call  text_compare_reply_byte
    incq  %r8
    decq  %r9
    jnz   .Ltc_compare_evidence_byte
    jmp   .Ltc_byte
.Ltc_end_line:
    cmpq  $RECORD_EMPTY, 8(%rsp)
    je    .Ltc_byte
    movq  $0, (%rsp)            # Start another line after EOS
    jmp   .Ltc_score_end
.Ltc_eof:
    cmpq  $RECORD_EMPTY, 8(%rsp)
    je    .Ltc_finish
    movq  $1, (%rsp)            # Finish after EOS
.Ltc_score_end:
    cmpq  $RECORD_REPLY, 8(%rsp)
    jb    .Ltc_read_error
    cmpq  $RECORD_EVIDENCE, 8(%rsp)
    je    .Ltc_read_error
    cmpq  $TEXT_REPLY_EVAL, %r13
    je    .Ltc_score_reply
    xorl  %edi, %edi
    movq  %r13, %rsi
    xorl  %edx, %edx
    cmpq  $RECORD_REPLY, 8(%rsp)
    sete  %dl
    call  text_predict
    addq  %rax, %r14
    incq  %r15
    call  text_maybe_average
    jmp   .Ltc_next_record
.Ltc_score_reply:
    incq  %r15
    cmpq  $0, infill_guard_loading(%rip)
    je    .Ltc_check_reply
    cmpq  $INFILL_GUARD_LIMIT, %r15
    ja    .Ltc_read_error
.Ltc_check_reply:
    cmpb  $0, text_reply_ended(%rip)
    je    .Ltc_next_record
    cmpq  $0, text_reply_mismatch(%rip)
    jne   .Ltc_next_record
    movq  text_reply_pos(%rip), %rcx
    cmpq  text_reply_len(%rip), %rcx
    jne   .Ltc_next_record
    incq  %r14
    cmpq  $0, infill_guard_loading(%rip)
    je    .Ltc_next_record
    movq  infill_guard_used(%rip), %rax
    imulq $INFILL_REPLAY_BYTES, %rax
    leaq  infill_guard(%rip), %rdx
    leaq  (%rdx,%rax), %rdi
    leaq  text_prompt(%rip), %rsi
    call  text_copy_infill
    movq  infill_guard_used(%rip), %rax
    imulq $INFILL_REPLAY_BYTES, %rax
    leaq  infill_guard+MIND_CONTEXT_BYTES(%rip), %rdx
    leaq  (%rdx,%rax), %rdi
    leaq  ouro_mind_reply_buf(%rip), %rsi
    call  text_copy_infill
    incq  infill_guard_used(%rip)
.Ltc_next_record:
    cmpq  $0, (%rsp)
    jne   .Ltc_finish
    movq  $RECORD_EMPTY, 8(%rsp)
    movq  %r13, %rdi
    movq  16(%rsp), %rsi
    call  text_start_line
    jmp   .Ltc_byte
.Ltc_finish:
    testq %r15, %r15
    jz    .Ltc_read_error
    testq %r13, %r13
    jz    .Ltc_close
    cmpq  $TEXT_REPLY_EVAL, %r13
    je    .Ltc_close
    cmpq  $0, text_average_count(%rip)
    je    .Ltc_close
    testl $(TEXT_AVERAGE_INTERVAL-1), %r15d
    jz    .Ltc_average
    call  text_add_average
.Ltc_average:
    call  text_finish_average
    jmp   .Ltc_close
.Ltc_read_error:
    movq  $-1, %r14
.Ltc_close:
    movl  $TEXT_CLOSE, %eax
    movq  %r12, %rdi
    syscall
    movq  %r14, %rax
    movq  %r15, %rdx
    movq  text_reply_prefix(%rip), %rcx
    addq  $24, %rsp
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
    popq  %rbp
    ret
.Ltc_unsupported:
    movq  $-2, %rax
    ret
.Ltc_open_error:
    movq  $-1, %rax
    ret

# Compare one expanded reply byte. Preserve the parser's evidence cursor.
text_compare_reply_byte:
    movq  text_reply_pos(%rip), %rcx
    incq  text_reply_pos(%rip)
    cmpq  text_reply_len(%rip), %rcx
    jae   .Ltcr_mismatch
    leaq  ouro_mind_reply_buf(%rip), %rdx
    cmpb  %al, (%rdx,%rcx)
    jne   .Ltcr_mismatch
    incq  text_reply_prefix(%rip)
    ret
.Ltcr_mismatch:
    movq  $1, text_reply_mismatch(%rip)
    ret

# rdi=1024-byte destination, rsi=prefix, rdx=suffix. Return size or -1.
.globl ouro_infill_prompt
ouro_infill_prompt:
    pushq %r12
    pushq %r13
    pushq %r14
    movq  %rsi, %r12
    movq  %rdx, %r13
    movq  %rdi, %r14
    leaq  (MIND_CONTEXT_BYTES-1)(%rdi), %rdx
    leaq  text_infill_prefix_marker(%rip), %rsi
    call  text_infill_append
    jc    .Ltif_error
    movq  %r12, %rsi
    call  text_infill_append
    jc    .Ltif_error
    leaq  text_infill_suffix_marker(%rip), %rsi
    call  text_infill_append
    jc    .Ltif_error
    movq  %r13, %rsi
    call  text_infill_append
    jc    .Ltif_error
    leaq  text_infill_middle_marker(%rip), %rsi
    call  text_infill_append
    jc    .Ltif_error
    movb  $0, (%rdi)
    movq  %rdi, %rax
    subq  %r14, %rax
    jmp   .Ltif_done
.Ltif_error:
    movq  $-1, %rax
.Ltif_done:
    popq  %r14
    popq  %r13
    popq  %r12
    ret

text_infill_append:
    lodsb
    testb %al, %al
    jz    .Ltia_done
    cmpq  %rdx, %rdi
    jae   .Ltia_overflow
    stosb
    jmp   text_infill_append
.Ltia_overflow:
    stc
    ret
.Ltia_done:
    clc
    ret

# rdi=reward corpus, rsi=trials. Greedy search over bounded readout mutations.
# Return rax=exact matches, rdx=rows, rcx=matched prefix bytes, r8=accepted trials.
.globl ouro_reply_search
ouro_reply_search:
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq  $48, %rsp
    movq  %rdi, %r12
    movq  %rsi, %r13
    movq  $0, 32(%rsp)           # Number of accepted mutations
    movl  $TEXT_REPLY_EVAL, %esi
    movl  $1, %edx
    call  ouro_text_corpus
    testq %rax, %rax
    js    .Lrs_return
    movq  %rax, %r14             # Best exact score
    movq  %rcx, %r15             # Best prefix score
    movq  %rdx, 0(%rsp)          # Number of corpus rows
.Lrs_trial:
    testq %r13, %r13
    jz    .Lrs_finish
    cmpq  $0, ouro_stop_requested(%rip)
    jne   .Lrs_finish
    decq  %r13
    call  ouro_mind_dialogue_head
    movq  %rax, %rbx
    call  ouro_rng_next
    movq  %rax, %r8
    xorl  %edx, %edx
    movl  $MIND_HEAD_WORDS, %ecx
    testb $1, %r13b
    jz    .Lrs_pick
    movl  $MIND_VOCAB, %ecx       # Alternate weight and bias proposals.
.Lrs_pick:
    divq  %rcx
    testb $1, %r13b
    jz    .Lrs_apply
    addq  $MIND_HEAD_WEIGHTS, %rdx
.Lrs_apply:
    leaq  (%rbx,%rdx,4), %rbx
    movl  (%rbx), %eax
    movl  %eax, 8(%rsp)
    movl  $512, %r9d
    movl  $-512, %r10d
    cmpq  $MIND_HEAD_WEIGHTS, %rdx
    jb    .Lrs_step
    movl  $128, %r9d
    movl  $-128, %r10d
.Lrs_step:
    movq  %r8, %rcx
    shrq  $32, %rcx
    andl  $3, %ecx
    movl  $4, %edx
    shll  %cl, %edx
    testq %r8, %r8
    jns   .Lrs_add
    negl  %edx
.Lrs_add:
    addl  %edx, %eax
    cmpl  %r9d, %eax
    cmovgl %r9d, %eax
    cmpl  %r10d, %eax
    cmovll %r10d, %eax
    cmpl  8(%rsp), %eax
    je    .Lrs_trial
    movl  %eax, (%rbx)
    movq  %r12, %rdi
    movl  $TEXT_REPLY_EVAL, %esi
    movl  $1, %edx
    call  ouro_text_corpus
    cmpq  $0, ouro_stop_requested(%rip)
    jne   .Lrs_interrupted
    testq %rax, %rax
    js    .Lrs_error
    cmpq  0(%rsp), %rdx
    jne   .Lrs_error
    cmpq  %r14, %rax
    ja    .Lrs_accept
    jb    .Lrs_reject
    cmpq  %r15, %rcx
    jbe   .Lrs_reject
.Lrs_accept:
    movq  %rax, %r14
    movq  %rcx, %r15
    incq  32(%rsp)
    jmp   .Lrs_trial
.Lrs_reject:
    movl  8(%rsp), %eax
    movl  %eax, (%rbx)
    jmp   .Lrs_trial
.Lrs_interrupted:
    movl  8(%rsp), %eax
    movl  %eax, (%rbx)
.Lrs_finish:
    movq  %r14, %rax
    movq  0(%rsp), %rdx
    movq  %r15, %rcx
    movq  32(%rsp), %r8
    jmp   .Lrs_return
.Lrs_error:
    movl  8(%rsp), %eax
    movl  %eax, (%rbx)
    movq  $-1, %rax
.Lrs_return:
    addq  $48, %rsp
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
    ret

# rdi=train TSV, rsi=validation TSV, edx=training mode (1 readout, 2 core),
# rcx=selection TSV or 0 to rank on training TSV.
# Give the incumbent and each candidate the same starting weights and budget.
# Rank by free replies on the selection TSV, then validate the winner in the caller.
# rax=1 if a candidate was installed, 0 if none, -1 on error.
# rcx=weight-only validation hits, rdx=validation row count.
.globl ouro_reply_arch_search
ouro_reply_arch_search:
    leal  -1(%rdx), %eax
    cmpl  $1, %eax
    ja    .Lras_bad_mode
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq  $96, %rsp
    movq  %rdi, %r12
    movq  %rsi, %r13
    xorl  %r14d, %r14d
    movl  %edx, 80(%rsp)         # shared training mode
    testq %rcx, %rcx
    cmovz %rdi, %rcx
    movq  %rcx, 88(%rsp)         # selection corpus
    movq  $0, 56(%rsp)
    movq  $0, 64(%rsp)
    movq  ouro_mind_arch_genome(%rip), %rax
    movq  %rax, 0(%rsp)          # original genome
    movq  %rax, 8(%rsp)          # best genome
    movq  ouro_mind_updates(%rip), %rax
    movq  %rax, 16(%rsp)         # original update count
    movzbl ouro_mind_dialogue_enabled(%rip), %eax
    movq  %rax, 24(%rsp)
    leaq  ouro_mind_dialogue_weights(%rip), %rsi
    leaq  arch_head_before(%rip), %rdi
    movl  $MIND_HEAD_WORDS, %ecx
    rep movsl
    cmpl  $2, 80(%rsp)
    jne   .Lras_control
    movabs $ARCH_CORE_UNSUPPORTED, %rcx
    testq %rcx, 0(%rsp)
    jne   .Lras_error
    leaq  ouro_mind_w_emb(%rip), %rsi
    leaq  arch_core_before(%rip), %rdi
    movl  $ARCH_CORE_WORDS, %ecx
    rep movsl
    # Match the candidate backend even if the checkpoint has never hotplugged.
    movq  0(%rsp), %rbx
    call  .Lras_open_trial
    testq %rax, %rax
    jz    .Lras_error
    movq  %rax, %r14
.Lras_control:
    call  ouro_mind_enable_dialogue_head
    movl  80(%rsp), %esi
    call  .Lras_train
    testq %rax, %rax
    js    .Lras_trial_error
    movq  %rax, 32(%rsp)         # best selection hits
    movq  %rcx, 40(%rsp)         # best matching prefix bytes
    movq  %rdx, 48(%rsp)         # selection row count
    movq  %r13, %rdi
    movl  $TEXT_REPLY_EVAL, %esi
    movl  $1, %edx
    call  ouro_text_corpus
    testq %rax, %rax
    js    .Lras_trial_error
    movq  %rax, 56(%rsp)         # weight-only validation hits
    movq  %rdx, 64(%rsp)         # validation row count
    testq %r14, %r14
    jz    .Lras_start_candidates
    call  .Lras_close_trial
    xorl  %r14d, %r14d
.Lras_start_candidates:
    xorl  %r15d, %r15d
.Lras_next:
    cmpq  $0, ouro_stop_requested(%rip)
    jne   .Lras_none
    cmpq  $ARCH_REPLY_TRIALS, %r15
    jae   .Lras_finish
    cmpq  $ARCH_SPLIT_PROPOSALS, %r15
    jae   .Lras_split
    cmpq  $ARCH_PROPOSAL_BRANCHES, %r15
    jae   .Lras_neighbor
    movq  %r15, %rdi
    call  ouro_mind_propose_arch
    jmp   .Lras_candidate
.Lras_neighbor:
    leaq  arch_neighbors-2*ARCH_PROPOSAL_BRANCHES(%rip), %rsi
    movzbl (%rsi,%r15,2), %ecx
    shll  $3, %ecx
    movzbl 1(%rsi,%r15,2), %edx
    shlq  %cl, %rdx
    movl  $255, %eax
    shlq  %cl, %rax
    notq  %rax
    andq  0(%rsp), %rax
    orq   %rdx, %rax
    jmp   .Lras_canonical
.Lras_split:
    cmpq  $ARCH_SPLIT_NEIGHBORS, %r15
    jae   .Lras_split_neighbor
    leaq  -ARCH_SPLIT_PROPOSALS(%r15), %rdi
    call  ouro_mind_propose_arch
    movzbl %ah, %edx             # proposed alternate recurrence
    shrq  $16, %rax
    movzbl %al, %eax             # proposed shifts 5..7 select quarter 1..3
    subl  $4, %eax
    jmp   .Lras_split_make
.Lras_split_neighbor:
    leal  -ARCH_SPLIT_NEIGHBORS(%r15), %eax
    movl  %eax, %edx
    andl  $3, %edx
    shrl  $2, %eax
    incl  %eax
.Lras_split_make:
    imull $MIND_HID, %eax
    shrl  $2, %eax
    movl  $1, %ecx
    cmovz %ecx, %eax             # a two-unit build can only split once
    shlq  $(MIND_REC_SPLIT_OFFSET*8), %rax
    shlq  $(MIND_REC_TAIL_OFFSET*8), %rdx
    orq   %rdx, %rax
    movq  0(%rsp), %rdx
    shlq  $16, %rdx
    shrq  $16, %rdx
    orq   %rdx, %rax
.Lras_canonical:
    movq  %rax, %rdx
    shrq  $(MIND_REC_TAIL_OFFSET*8), %rdx
    cmpb  %dl, %ah
    jne   .Lras_candidate
    shlq  $16, %rax             # identical operators collapse to one group
    shrq  $16, %rax
.Lras_candidate:
    incq  %r15
    cmpq  0(%rsp), %rax
    je    .Lras_next
    cmpl  $2, 80(%rsp)
    jne   .Lras_open_candidate
    movabs $ARCH_CORE_UNSUPPORTED, %rcx
    testq %rcx, %rax
    jnz   .Lras_next
.Lras_open_candidate:
    movq  %rax, %rbx
    call  .Lras_open_trial
    testq %rax, %rax
    jz    .Lras_error
    movq  %rax, %r14
    leaq  arch_head_before(%rip), %rsi
    leaq  ouro_mind_w_lm(%rip), %rax
    cmpq  $0, 24(%rsp)
    cmove %rax, %rsi
    leaq  ouro_mind_dialogue_weights(%rip), %rdi
    movl  $MIND_HEAD_WORDS, %ecx
    rep movsl
    movq  16(%rsp), %rax
    movq  %rax, ouro_mind_updates(%rip)
    movl  80(%rsp), %esi
    call  .Lras_train
    testq %rax, %rax
    js    .Lras_trial_error
    cmpq  48(%rsp), %rdx
    jne   .Lras_trial_error
    cmpq  32(%rsp), %rax
    jb    .Lras_end_trial
    ja    .Lras_best
    cmpq  40(%rsp), %rcx
    jbe   .Lras_end_trial
.Lras_best:
    movq  %rbx, 8(%rsp)
    movq  %rax, 32(%rsp)
    movq  %rcx, 40(%rsp)
    movq  ouro_mind_updates(%rip), %rax
    movq  %rax, 72(%rsp)
    leaq  ouro_mind_dialogue_weights(%rip), %rsi
    leaq  arch_head_best(%rip), %rdi
    movl  $MIND_HEAD_WORDS, %ecx
    rep movsl
    cmpl  $2, 80(%rsp)
    jne   .Lras_end_trial
    leaq  ouro_mind_w_emb(%rip), %rsi
    leaq  arch_core_best(%rip), %rdi
    movl  $ARCH_CORE_WORDS, %ecx
    rep movsl
.Lras_end_trial:
    call  .Lras_close_trial
    xorl  %r14d, %r14d
    jmp   .Lras_next
.Lras_trial_error:
    testq %r14, %r14
    jz    .Lras_error
    call  .Lras_close_trial
    jmp   .Lras_error
.Lras_finish:
    movq  8(%rsp), %rax
    cmpq  0(%rsp), %rax
    je    .Lras_none
    movq  %rax, ouro_mind_arch_genome(%rip)
    call  ouro_mind_install_arch
    testq %rax, %rax
    jz    .Lras_error
    movq  32(%rsp), %rax
    movq  %rax, ouro_mind_arch_score(%rip)
    movq  72(%rsp), %rax
    movq  %rax, ouro_mind_updates(%rip)
    leaq  arch_head_best(%rip), %rsi
    leaq  ouro_mind_dialogue_weights(%rip), %rdi
    movl  $MIND_HEAD_WORDS, %ecx
    rep movsl
    cmpl  $2, 80(%rsp)
    jne   .Lras_installed
    leaq  arch_core_best(%rip), %rsi
    leaq  ouro_mind_w_emb(%rip), %rdi
    movl  $ARCH_CORE_WORDS, %ecx
    rep movsl
.Lras_installed:
    movl  $1, %eax
    jmp   .Lras_return
.Lras_none:
    xorl  %eax, %eax
    jmp   .Lras_restore
.Lras_error:
    movq  $-1, %rax
.Lras_restore:
    movq  0(%rsp), %rdx
    movq  %rdx, ouro_mind_arch_genome(%rip)
    movq  16(%rsp), %rdx
    movq  %rdx, ouro_mind_updates(%rip)
    movb  24(%rsp), %dl
    movb  %dl, ouro_mind_dialogue_enabled(%rip)
    leaq  arch_head_before(%rip), %rsi
    leaq  ouro_mind_dialogue_weights(%rip), %rdi
    movl  $MIND_HEAD_WORDS, %ecx
    rep movsl
.Lras_return:
    movq  56(%rsp), %rcx
    movq  64(%rsp), %rdx
    addq  $96, %rsp
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
    ret
.Lras_bad_mode:
    movq  $-1, %rax
    xorl  %ecx, %ecx
    xorl  %edx, %edx
    ret
.Lras_train:
    subq  $8, %rsp
    movq  %r12, %rdi
    movl  $1, %edx              # dialogue-shaped corpus
    call  ouro_text_corpus
    addq  $8, %rsp
    testq %rax, %rax
    js    .Lras_train_done
    movq  96(%rsp), %rdi         # caller's selection corpus
    movl  $TEXT_REPLY_EVAL, %esi
    movl  $1, %edx
    jmp   ouro_text_corpus
.Lras_train_done:
    ret
.Lras_open_trial:
    subq  $8, %rsp
    movq  %rbx, %rax
    movzbl %al, %edi
    shrq  $32, %rax
    movzbl %al, %esi
    call  ouro_act_jit_compile
    addq  $8, %rsp
    testq %rax, %rax
    jz    .Lras_open_done
    movq  %rdx, ouro_mind_trial_activation(%rip)
    movq  %rbx, ouro_mind_arch_genome(%rip)
.Lras_open_done:
    ret
.Lras_close_trial:
    movq  $0, ouro_mind_trial_activation(%rip)
    movq  8(%rsp), %rax          # caller's original genome
    movq  %rax, ouro_mind_arch_genome(%rip)
    cmpl  $2, 88(%rsp)           # caller's training mode
    jne   .Lras_close_jit
    leaq  arch_core_before(%rip), %rsi
    leaq  ouro_mind_w_emb(%rip), %rdi
    movl  $ARCH_CORE_WORDS, %ecx
    rep movsl
.Lras_close_jit:
    movq  %r14, %rdi
    jmp   jit_destroy

# Sample the trainable weights together without changing online training.
text_maybe_average:
    testq %r13, %r13
    jz    .Ltma_done
    testl $(TEXT_AVERAGE_INTERVAL-1), %r15d
    jz    text_add_average
.Ltma_done:
    ret

text_add_average:
    incq  text_average_count(%rip)
    subq  $8, %rsp
    call  text_average_weights
    leaq  text_weight_sum(%rip), %rsi
    call  text_sum_weights
    addq  $8, %rsp
    cmpb  $0, ouro_mind_dialogue_enabled(%rip)
    je    .Ltaa_done
    leaq  ouro_mind_dialogue_weights(%rip), %rdi
    leaq  text_dialogue_sum(%rip), %rsi
    movl  $MIND_HEAD_WORDS, %r9d
    jmp   text_sum_weights
.Ltaa_done:
    ret

text_sum_weights:
    xorl  %ecx, %ecx
.Ltaa_slot:
    movslq (%rdi,%rcx,4), %rax
    addq  %rax, (%rsi,%rcx,8)
    incq  %rcx
    cmpq  %r9, %rcx
    jb    .Ltaa_slot
    ret

text_finish_average:
    subq  $8, %rsp
    call  text_average_weights
    leaq  text_weight_sum(%rip), %rsi
    movq  text_average_count(%rip), %r8
    call  text_commit_average
    addq  $8, %rsp
    cmpb  $0, ouro_mind_dialogue_enabled(%rip)
    je    .Ltfa_done
    leaq  ouro_mind_dialogue_weights(%rip), %rdi
    leaq  text_dialogue_sum(%rip), %rsi
    movl  $MIND_HEAD_WORDS, %r9d
    jmp   text_commit_average
.Ltfa_done:
    ret

text_commit_average:
    xorl  %ecx, %ecx
.Ltfa_slot:
    movq  (%rsi,%rcx,8), %rax
    cqto
    idivq %r8
    movl  %eax, (%rdi,%rcx,4)
    incq  %rcx
    cmpq  %r9, %rcx
    jb    .Ltfa_slot
    ret

# The full checkpoint keeps the embedding, recurrence, feedback, readout and
# bias contiguous. Core training leaves feedback at its initial value.
text_average_weights:
    leaq  ouro_mind_w_lm(%rip), %rdi
    movl  $MIND_HEAD_WORDS, %r9d
    cmpq  $2, %r13
    jne   .Ltaw_done
    leaq  ouro_mind_w_emb(%rip), %rdi
    movl  $MIND_STATE_WORDS, %r9d
.Ltaw_done:
    ret

# rdi=token, rsi=mode. In core mode, record the matching recurrent transition.
.globl ouro_text_feed
ouro_text_feed:
    cmpq  $2, %rsi
    jne   ouro_mind_trial_step
    pushq %r12
    movq  text_cursor(%rip), %rax
    movq  %rax, %r12
    imulq $TEXT_RECORD, %r12
    leaq  text_tape(%rip), %rcx
    addq  %rcx, %r12
    movq  %rdi, (%r12)
    incq  %rax
    andl  $(TEXT_TAPE_LEN-1), %eax
    movq  %rax, text_cursor(%rip)
    cmpq  $TEXT_TAPE_LEN, text_depth(%rip)
    jae   .Ltf_step
    incq  text_depth(%rip)
.Ltf_step:
    call  ouro_mind_trial_step
    leaq  ouro_mind_previous_hidden(%rip), %rsi
    leaq  8(%r12), %rdi
    movl  $MIND_HID, %ecx
    rep movsl
    leaq  ouro_mind_hidden(%rip), %rsi
    movl  $MIND_HID, %ecx
    rep movsl
    popq  %r12
    ret

# rdi=target, rsi=mode, rdx=dialogue. Score before any parameter update.
text_predict:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq  $8, %rsp
    movq  %rdi, %r12
    movq  %rsi, %r13
    movq  $MIND_RES_TOK, (%rsp)
    leaq  ouro_mind_w_lm(%rip), %r15
    testq %rdx, %rdx
    jnz   .Ltp_dialogue
    call  ouro_mind_predict_text
    jmp   .Ltp_score
.Ltp_dialogue:
    movq  $MIND_VOCAB, (%rsp)
    call  ouro_mind_dialogue_head
    movq  %rax, %r15
    movq  %rax, %rdi
    call  ouro_mind_logits_at
.Ltp_score:
    movq  %rax, %r14
    testq %r13, %r13
    jz    .Ltp_count
    cmpq  $0, ouro_text_softmax(%rip)
    jne   .Ltp_softmax
    cmpq  %r12, %rax
    je    .Ltp_count
    cmpq  $2, %r13
    jne   .Ltp_readout
    movq  %r12, %rdi
    movq  %r14, %rsi
    movq  %r15, %rdx
    call  text_backprop
.Ltp_readout:
    movq  %r12, %rdi
    movq  %r14, %rsi
    movq  %r15, %rdx
    call  ouro_mind_update_readout_at
.Ltp_count:
    xorl  %eax, %eax
    cmpq  %r12, %r14
    sete  %al
    jmp   .Ltp_return
.Ltp_softmax:
    movq  %r12, %rdi
    movq  %r14, %rsi
    movq  (%rsp), %rdx
    call  text_softmax_error
    cmpq  $2, %r13
    jne   .Ltp_softmax_readout
    movq  %r15, %rdx
    call  text_backprop
.Ltp_softmax_readout:
    movq  %r15, %rdi
    call  text_softmax_readout
    jmp   .Ltp_count
.Ltp_return:
    addq  $8, %rsp
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    ret

# rdi=guard TSV path. Load the baseline's successful examples before serving.
# rax=number of anchors, or -1 on error.
.globl ouro_infill_load_guard
ouro_infill_load_guard:
    subq  $8, %rsp
    movq  $1, infill_guard_loading(%rip)
    movq  $0, infill_guard_used(%rip)
    movq  $1, ouro_text_infill_records(%rip)
    movl  $TEXT_REPLY_EVAL, %esi
    movl  $1, %edx
    call  ouro_text_corpus
    movq  $0, ouro_text_infill_records(%rip)
    movq  $0, infill_guard_loading(%rip)
    cmpq  $0, ouro_stop_requested(%rip)
    jne   .Lilg_error
    testq %rax, %rax
    jle   .Lilg_error
    addq  $8, %rsp
    ret
.Lilg_error:
    movq  $0, infill_guard_used(%rip)
    movq  $-1, %rax
    addq  $8, %rsp
    ret

# rdi=verified code context, rsi=verified fragment. Train only the dialogue
# readout. Rehearse recent spans and keep an update only if all decode exactly.
.globl ouro_infill_learn_verified
ouro_infill_learn_verified:
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq  $32, %rsp
    movq  %rdi, %r12
    movq  %rsi, %r13
    leaq  infill_replay(%rip), %rbx
    xorl  %r14d, %r14d
.Lilv_known:
    cmpq  infill_replay_used(%rip), %r14
    jae   .Lilv_check
    movq  %r12, %rdi
    movq  %rbx, %rsi
    call  text_equal_strings
    testq %rax, %rax
    jnz   .Lilv_unchanged
    addq  $INFILL_REPLAY_BYTES, %rbx
    incq  %r14
    jmp   .Lilv_known
.Lilv_check:
    movq  %r12, %rdi
    movq  %r13, %rsi
    call  text_infill_exact
    testq %rax, %rax
    jnz   .Lilv_already_correct
    movzbl ouro_mind_dialogue_enabled(%rip), %eax
    movq  %rax, (%rsp)
    movq  ouro_mind_updates(%rip), %rax
    movq  %rax, 16(%rsp)
    leaq  ouro_mind_dialogue_weights(%rip), %rsi
    leaq  infill_readout_before(%rip), %rdi
    movl  $MIND_HEAD_WORDS, %ecx
    rep movsl
    leaq  text_head_fraction+MIND_HEAD_BYTES(%rip), %rsi
    leaq  infill_fraction_before(%rip), %rdi
    movl  $MIND_HEAD_WORDS, %ecx
    rep movsl
    call  ouro_mind_enable_dialogue_head
    movl  $INFILL_LEARN_EPOCHS, %r15d
.Lilv_epoch:
    cmpq  $0, ouro_stop_requested(%rip)
    jne   .Lilv_restore
    movq  %r12, %rdi
    movq  %r13, %rsi
    call  text_infill_teach_once
    leaq  infill_replay(%rip), %rbx
    xorl  %r14d, %r14d
    movq  $0, 8(%rsp)
.Lilv_guard:
    cmpq  infill_replay_used(%rip), %r14
    jae   .Lilv_check_epoch
    movq  %rbx, %rdi
    leaq  MIND_CONTEXT_BYTES(%rbx), %rsi
    call  text_infill_exact
    testq %rax, %rax
    jnz   .Lilv_guard_next
    movq  %rbx, %rdi
    leaq  MIND_CONTEXT_BYTES(%rbx), %rsi
    call  text_infill_teach_once
    movq  $1, 8(%rsp)
.Lilv_guard_next:
    addq  $INFILL_REPLAY_BYTES, %rbx
    incq  %r14
    jmp   .Lilv_guard
.Lilv_check_epoch:
    cmpq  $0, 8(%rsp)
    jne   .Lilv_next_epoch
    movq  %r12, %rdi
    movq  %r13, %rsi
    call  text_infill_exact
    testq %rax, %rax
    jnz   .Lilv_commit
.Lilv_next_epoch:
    decq  %r15
    jnz   .Lilv_epoch
.Lilv_restore:
    leaq  infill_readout_before(%rip), %rsi
    leaq  ouro_mind_dialogue_weights(%rip), %rdi
    movl  $MIND_HEAD_WORDS, %ecx
    rep movsl
    leaq  infill_fraction_before(%rip), %rsi
    leaq  text_head_fraction+MIND_HEAD_BYTES(%rip), %rdi
    movl  $MIND_HEAD_WORDS, %ecx
    rep movsl
    movb  (%rsp), %al
    movb  %al, ouro_mind_dialogue_enabled(%rip)
    movq  16(%rsp), %rax
    movq  %rax, ouro_mind_updates(%rip)
    jmp   .Lilv_unchanged
.Lilv_commit:
    movq  $0, 24(%rsp)
.Lilv_check_anchors:
    leaq  infill_guard(%rip), %rbx
    xorl  %r14d, %r14d
.Lilv_anchor:
    cmpq  $0, ouro_stop_requested(%rip)
    jne   .Lilv_restore
    cmpq  infill_guard_used(%rip), %r14
    jae   .Lilv_keep
    movq  %rbx, %rdi
    leaq  MIND_CONTEXT_BYTES(%rbx), %rsi
    call  text_infill_exact
    testq %rax, %rax
    jz    .Lilv_try_smaller
    addq  $INFILL_REPLAY_BYTES, %rbx
    incq  %r14
    jmp   .Lilv_anchor
.Lilv_keep:
    cmpq  $0, 24(%rsp)
    je    .Lilv_commit_result
    # The fractional optimizer state belongs to the original full update.
    leaq  infill_fraction_before(%rip), %rsi
    leaq  text_head_fraction+MIND_HEAD_BYTES(%rip), %rdi
    movl  $MIND_HEAD_WORDS, %ecx
    rep movsl
.Lilv_commit_result:
    movl  $1, %r15d
    jmp   .Lilv_remember
.Lilv_try_smaller:
    cmpq  $0, 24(%rsp)
    jne   .Lilv_blend_next
    leaq  ouro_mind_dialogue_weights(%rip), %rsi
    leaq  infill_readout_trial(%rip), %rdi
    movl  $MIND_HEAD_WORDS, %ecx
    rep movsl
.Lilv_blend_next:
    cmpq  $0, ouro_stop_requested(%rip)
    jne   .Lilv_restore
    incq  24(%rsp)
    cmpq  $8, 24(%rsp)
    jae   .Lilv_restore
    movl  24(%rsp), %edi
    leaq  infill_readout_before(%rip), %rsi
    leaq  ouro_mind_w_lm(%rip), %rax
    cmpq  $0, (%rsp)
    cmove %rax, %rsi
    call  text_infill_blend
    movq  %r12, %rdi
    movq  %r13, %rsi
    call  text_infill_exact
    testq %rax, %rax
    jz    .Lilv_blend_next
    leaq  infill_replay(%rip), %rbx
    xorl  %r14d, %r14d
.Lilv_blend_replay:
    cmpq  infill_replay_used(%rip), %r14
    jae   .Lilv_check_anchors
    movq  %rbx, %rdi
    leaq  MIND_CONTEXT_BYTES(%rbx), %rsi
    call  text_infill_exact
    testq %rax, %rax
    jz    .Lilv_blend_next
    addq  $INFILL_REPLAY_BYTES, %rbx
    incq  %r14
    jmp   .Lilv_blend_replay
.Lilv_already_correct:
    xorl  %r15d, %r15d
.Lilv_remember:
    movq  infill_replay_next(%rip), %rax
    imulq $INFILL_REPLAY_BYTES, %rax
    leaq  infill_replay(%rip), %rbx
    addq  %rax, %rbx
    movq  %rbx, %rdi
    movq  %r12, %rsi
    call  text_copy_infill
    leaq  MIND_CONTEXT_BYTES(%rbx), %rdi
    movq  %r13, %rsi
    call  text_copy_infill
    incq  infill_replay_next(%rip)
    andq  $(INFILL_REPLAY_COUNT-1), infill_replay_next(%rip)
    cmpq  $INFILL_REPLAY_COUNT, infill_replay_used(%rip)
    jae   .Lilv_result
    incq  infill_replay_used(%rip)
.Lilv_result:
    movq  %r15, %rax
    jmp   .Lilv_return
.Lilv_unchanged:
    xorl  %eax, %eax
.Lilv_return:
    addq  $32, %rsp
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
    ret

# edi=eighths of the trial delta to keep, rsi=original effective output layer.
text_infill_blend:
    leaq  infill_readout_trial(%rip), %rdx
    leaq  ouro_mind_dialogue_weights(%rip), %r8
    xorl  %ecx, %ecx
.Ltib_weight:
    movl  (%rsi,%rcx,4), %r9d
    movl  (%rdx,%rcx,4), %eax
    subl  %r9d, %eax
    imull %edi, %eax
    movl  %eax, %r10d
    sarl  $31, %r10d
    andl  $7, %r10d
    addl  %r10d, %eax
    sarl  $3, %eax
    addl  %r9d, %eax
    movl  %eax, (%r8,%rcx,4)
    incq  %rcx
    cmpq  $MIND_HEAD_WORDS, %rcx
    jb    .Ltib_weight
    ret

text_copy_infill:
    lodsb
    stosb
    testb %al, %al
    jnz   text_copy_infill
    ret

text_infill_exact:
    pushq %r12
    movq  %rsi, %r12
    call  ouro_mind_infer_scored
    testq %rax, %rax
    js    .Ltie_no
    leaq  ouro_mind_reply_buf(%rip), %rdi
    movq  %r12, %rsi
    call  text_equal_strings
    popq  %r12
    ret
.Ltie_no:
    xorl  %eax, %eax
    popq  %r12
    ret

text_equal_strings:
    xorl  %ecx, %ecx
.Ltes_byte:
    movzbl (%rdi,%rcx,1), %eax
    cmpb  %al, (%rsi,%rcx,1)
    jne   .Ltes_no
    incq  %rcx
    testb %al, %al
    jnz   .Ltes_byte
    movl  $1, %eax
    ret
.Ltes_no:
    xorl  %eax, %eax
    ret

# Teacher forcing preserves the same prefix and decoder transitions as infill.
text_infill_teach_once:
    pushq %r12
    pushq %r13
    subq  $8, %rsp
    movq  %rsi, %r12
    movl  $1, %esi
    call  ouro_mind_encode_prompt
    call  ouro_mind_begin_reply
.Ltito_byte:
    movzbl (%r12), %edi
    testb %dil, %dil
    jz    .Ltito_end
    call  ouro_char_to_tok
    movq  %rax, %r13
    movq  %rax, %rdi
    movl  $1, %esi
    movl  $1, %edx
    call  text_predict
    movq  %r13, %rdi
    movl  $1, %esi
    call  ouro_text_feed
    call  ouro_mind_keep_prompt
    incq  %r12
    jmp   .Ltito_byte
.Ltito_end:
    xorl  %edi, %edi
    movl  $1, %esi
    movl  $1, %edx
    call  text_predict
    addq  $8, %rsp
    popq  %r13
    popq  %r12
    ret

# rdi=target, rsi=top token, rdx=number of classes. Store y-p in Q12.
text_softmax_error:
    movq  %rdx, text_class_count(%rip)
    movq  %rdx, %r11
    leaq  ouro_mind_logits(%rip), %r8
    movslq (%r8,%rsi,4), %r9
    leaq  text_exp(%rip), %rsi
    leaq  text_error(%rip), %rdx
    xorl  %ecx, %ecx
    xorl  %r10d, %r10d
.Ltse_mass:
    movslq (%r8,%rcx,4), %rax
    subq  %r9, %rax
    negq  %rax
    shrq  $4, %rax
    cmpq  $TEXT_EXP_MAX, %rax
    ja    .Ltse_zero
    movl  (%rsi,%rax,4), %eax
    jmp   .Ltse_store
.Ltse_zero:
    xorl  %eax, %eax
.Ltse_store:
    movl  %eax, (%rdx,%rcx,4)
    addl  %eax, %r10d
    incq  %rcx
    cmpq  %r11, %rcx
    jb    .Ltse_mass
    movq  %rdx, %r8
    xorl  %r9d, %r9d
    xorl  %ecx, %ecx
.Ltse_normalize:
    movl  (%r8,%rcx,4), %eax
    shll  $TEXT_PROB_BITS, %eax
    xorl  %edx, %edx
    divl  %r10d                   # The maximum always contributes 4096.
    addl  %eax, %r9d
    negl  %eax
    movl  %eax, (%r8,%rcx,4)
    incq  %rcx
    cmpq  %r11, %rcx
    jb    .Ltse_normalize
    addl  %r9d, (%r8,%rdi,4)       # Preserve zero sum after rounding.
    ret

# Update the selected readout and carry each weight's fractional SGD step.
text_softmax_readout:
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq  %rdi, %r12
    leaq  text_head_fraction(%rip), %r13
    leaq  ouro_mind_dialogue_weights(%rip), %rax
    cmpq  %rax, %r12
    jne   .Ltsr_head
    addq  $MIND_HEAD_BYTES, %r13
.Ltsr_head:
    movq  text_class_count(%rip), %r14
    leaq  ouro_mind_hidden(%rip), %r15
    leaq  text_error(%rip), %r10
    xorl  %ebx, %ebx
    movl  $512, %r11d
    movl  $-512, %r8d
.Ltsr_row:
    cmpq  $MIND_HID, %rbx
    je    .Ltsr_bias
    movl  (%r15,%rbx,4), %r9d
    testl %r9d, %r9d
    jz    .Ltsr_next_row
    jmp   .Ltsr_tokens
.Ltsr_bias:
    movl  $64, %r9d               # Bias steps have 4x probability scale.
    movl  $128, %r11d
    movl  $-128, %r8d
.Ltsr_tokens:
    xorl  %ecx, %ecx
.Ltsr_token:
    movl  (%r10,%rcx,4), %eax
    imull %r9d, %eax
    addl  (%r13,%rcx,4), %eax
    movl  %eax, %edx
    sarl  $TEXT_HEAD_SGD_BITS, %eax
    andl  $((1<<TEXT_HEAD_SGD_BITS)-1), %edx
    movl  %edx, (%r13,%rcx,4)
    testl %eax, %eax
    jz    .Ltsr_next_token
    addl  (%r12,%rcx,4), %eax
    cmpl  %r11d, %eax
    cmovgl %r11d, %eax
    cmpl  %r8d, %eax
    cmovll %r8d, %eax
    movl  %eax, (%r12,%rcx,4)
.Ltsr_next_token:
    incq  %rcx
    cmpq  %r14, %rcx
    jb    .Ltsr_token
.Ltsr_next_row:
    addq  $(MIND_VOCAB*4), %r12
    addq  $(MIND_VOCAB*4), %r13
    incq  %rbx
    cmpq  $(MIND_HID+1), %rbx
    jb    .Ltsr_row
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
    ret

# Flat text starts with BOS. Dialogue starts with the first prompt token as
# in the native server. rdi=mode, rsi=dialogue flag.
text_start_line:
    pushq %r12
    pushq %r13
    subq  $8, %rsp
    movq  %rdi, %r12
    movq  %rsi, %r13
    call  ouro_mind_reset_state
    movq  $0, text_depth(%rip)
    movq  $0, text_cursor(%rip)
    movq  $0, text_prompt_len(%rip)
    movq  $0, text_evidence_len(%rip)
    movq  $0, text_infill_col(%rip)
    movq  %r12, %rsi
    xorl  %edi, %edi
    testq %r13, %r13
    leaq  8(%rsp), %rsp
    popq  %r13
    popq  %r12
    jnz   .Ltsl_return
    jmp   ouro_text_feed
.Ltsl_return:
    ret

# Backpropagate the readout error through four recorded ReLU transitions.
# Quantize the SGD steps separately from propagation. W_rec stays fixed until
# all recorded gradients for this prediction have been accumulated.
text_backprop:
    pushq %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq  %rdx, %r8
    leaq  text_gradient(%rip), %r9
    xorl  %ecx, %ecx
    cmpq  $0, ouro_text_softmax(%rip)
    jne   .Ltb_weighted
.Ltb_margin:
    movl  (%r8,%rdi,4), %eax
    subl  (%r8,%rsi,4), %eax
    movl  %eax, (%r9,%rcx,4)
    addq  $(MIND_VOCAB*4), %r8
    incq  %rcx
    cmpq  $MIND_HID, %rcx
    jb    .Ltb_margin
    jmp   .Ltb_init
.Ltb_weighted:
    leaq  text_error(%rip), %rsi
    movq  text_class_count(%rip), %rdi
.Ltb_weighted_row:
    xorl  %r10d, %r10d
    xorl  %r11d, %r11d
.Ltb_weighted_token:
    movl  (%r8,%r10,4), %eax
    imull (%rsi,%r10,4), %eax
    addl  %eax, %r11d
    incq  %r10
    cmpq  %rdi, %r10
    jb    .Ltb_weighted_token
    sarl  $TEXT_PROB_BITS, %r11d
    movl  %r11d, (%r9,%rcx,4)
    addq  $(MIND_VOCAB*4), %r8
    incq  %rcx
    cmpq  $MIND_HID, %rcx
    jb    .Ltb_weighted_row
.Ltb_init:
    leaq  text_rec_delta(%rip), %rdi
    xorl  %eax, %eax
    movl  $(MIND_HID*MIND_HID), %ecx
    rep stosl
    movq  text_depth(%rip), %r12
    movq  text_cursor(%rip), %r13
    movzbl ouro_mind_arch_genome+2(%rip), %ebp
    addl  $2, %ebp                # the extra >>2 in the forward preactivation
.Ltb_transition:
    decq  %r13
    andl  $(TEXT_TAPE_LEN-1), %r13d
    movq  %r13, %r14
    imulq $TEXT_RECORD, %r14
    leaq  text_tape(%rip), %rax
    addq  %rax, %r14
    movq  0(%r14), %rax
    imulq $(MIND_HID*4), %rax
    leaq  ouro_mind_w_emb(%rip), %r8
    addq  %rax, %r8
    leaq  text_emb_fraction(%rip), %rdi
    addq  %rax, %rdi
    leaq  text_gradient(%rip), %r9
    xorl  %ebx, %ebx
.Ltb_emb:
    movl  TEXT_OUT(%r14,%rbx,4), %eax
    testl %eax, %eax
    jle   .Ltb_dead
    cmpl  text_relu_limit(%rip), %eax
    jge   .Ltb_dead
    movl  (%r9,%rbx,4), %eax
    addl  (%rdi,%rbx,4), %eax
    movl  %eax, %edx
    sarl  $TEXT_SGD_BITS, %eax
    andl  $((1 << TEXT_SGD_BITS)-1), %edx
    movl  %edx, (%rdi,%rbx,4)
    testl %eax, %eax
    jz    .Ltb_emb_next
    addl  (%r8,%rbx,4), %eax
    movl  $512, %edx
    cmpl  %edx, %eax
    cmovgl %edx, %eax
    movl  $-512, %edx
    cmpl  %edx, %eax
    cmovll %edx, %eax
    movl  %eax, (%r8,%rbx,4)
    jmp   .Ltb_emb_next
.Ltb_dead:
    movl  $0, (%r9,%rbx,4)
.Ltb_emb_next:
    incq  %rbx
    cmpq  $MIND_HID, %rbx
    jb    .Ltb_emb

    leaq  ouro_mind_w_rec(%rip), %r15
    leaq  text_rec_delta(%rip), %r8
    leaq  text_previous(%rip), %rdi
    xorl  %ebx, %ebx
.Ltb_input:
    movslq 8(%r14,%rbx,4), %rsi
    xorq  %r11, %r11
    xorl  %r10d, %r10d
.Ltb_output:
    movslq (%r9,%r10,4), %rdx
    movslq (%r15), %rax
    imulq %rdx, %rax
    addq  %rax, %r11
    imulq %rsi, %rdx
    movl  %ebp, %ecx
    subl  $3, %ecx
    testq %rdx, %rdx
    jns   .Ltb_rec_shift
    movq  $1, %rax
    shlq  %cl, %rax
    leaq  -1(%rdx,%rax), %rdx
.Ltb_rec_shift:
    sarq  %cl, %rdx
    addl  %edx, (%r8)
    addq  $4, %r8
    addq  $4, %r15
    incq  %r10
    cmpq  $MIND_HID, %r10
    jb    .Ltb_output
    cmpq  text_residual_begin(%rip), %rbx
    jb    .Ltb_prop_scale
    cmpq  text_residual_end(%rip), %rbx
    jae   .Ltb_prop_scale
    # The residual lane adds h_prev[j]/8 after the forward shifts.
    movslq (%r9,%rbx,4), %rax
    leal  -3(%rbp), %ecx
    shlq  %cl, %rax
    addq  %rax, %r11
.Ltb_prop_scale:
    movl  %ebp, %ecx
    sarq  %cl, %r11
    movl  %r11d, (%rdi,%rbx,4)
    incq  %rbx
    cmpq  $MIND_HID, %rbx
    jb    .Ltb_input
    movq  %rdi, %rsi
    movq  %r9, %rdi
    movl  $MIND_HID, %ecx
    rep movsl
    decq  %r12
    jnz   .Ltb_transition

    leaq  ouro_mind_w_rec(%rip), %rdi
    leaq  text_rec_delta(%rip), %rsi
    leaq  text_rec_fraction(%rip), %r10
    xorl  %ecx, %ecx
    movl  $128, %r8d
    movl  $-128, %r9d
.Ltb_update_rec:
    movl  (%rsi,%rcx,4), %eax
    testl %eax, %eax
    jz    .Ltb_update_next
    addl  (%r10,%rcx,4), %eax
    movl  %eax, %edx
    sarl  $TEXT_SGD_BITS, %eax
    andl  $((1 << TEXT_SGD_BITS)-1), %edx
    movl  %edx, (%r10,%rcx,4)
    testl %eax, %eax
    jz    .Ltb_update_next
    addl  (%rdi,%rcx,4), %eax
    cmpl  %r8d, %eax
    cmovgl %r8d, %eax
    cmpl  %r9d, %eax
    cmovll %r9d, %eax
    movl  %eax, (%rdi,%rcx,4)
.Ltb_update_next:
    incq  %rcx
    cmpq  $(MIND_HID*MIND_HID), %rcx
    jb    .Ltb_update_rec
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
    popq  %rbp
    ret

.section .note.GNU-stack,"",@progbits
