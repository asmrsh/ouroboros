# =============================================================================
# ouroboros v0.4.0 — Pure x86_64 Learnable Speech + Tool-Use Agent Mind
# Zero libc, zero float, hard-capped static .bss (~28 KB), self-modifying
# architecture via live .text hotplug (`ouro_active_mind_step`).
#
# Unified Autoregressive Token Vocabulary (MIND_VOCAB = 48):
#   0      : <EOS>
#   1..26  : 'a'..'z' (character-level learnable speech!)
#   27..36 : '0'..'9'
#   37     : ' '
#   38     : '='
#   39     : ':'
#   40     : '.'
#   41     : <RES>   (learned pointer token that splices last tool result)
#   42     : TOOL_JIT_EVAL   (calls live .text-hotplugged ouro_active_solver)
#   43     : TOOL_MATH_ADD   (adds extracted numeric args a + b)
#   44     : TOOL_MATH_MUL   (multiplies extracted numeric args a * b)
#   45     : TOOL_MEM_STORE  (stores arg1 into scratchpad slot arg0&7)
#   46     : TOOL_MEM_LOAD   (loads scratchpad slot arg0&7)
#   47     : TOOL_INTROSPECT (reads live ouroboros gen/hotplug/depth state)
#
# Self-Modifying Mind Architecture Genome (`ouro_mind_arch_genome[8]`):
#   [0] act_kind  : 0=ReLU, 1=ClampTanh, 2=QuadGate, 3=XorFold, 4=PopGate, 5=BasisB
#   [1] rec_kind  : 0=VanillaRNN, 1=ResidualSkip, 2=GatedGRU, 3=BilinearAttn
#   [2] norm_shift: 5..7 (fixed-point dynamic range scaling)
#   [3] ctx_mix   : 0..3 (input/recurrent blending ratio)
#   [4] basis_slot: 0..3 (which dynamically promoted Math Basis B0..B3 to use)
#   [5] prompt_mode: recurrent state, final state, or mean-pooled prompt
#   [6] rec_split : 0 for one operator, otherwise first unit of the second group
#   [7] rec_tail  : recurrent operator for units at and after rec_split
# =============================================================================

.include "include/ouroboros/mind-state.inc"
.ifndef OURO_FORCE_SCALAR
.equ OURO_FORCE_SCALAR, 0
.endif
.equ MIND_MAX_STEPS,  28
.equ MIND_CHAT_STEPS, MIND_MAX_STEPS + OURO_MIND_UTF8 * 100
.equ MIND_NUM_TASKS,  8
.equ LANG_MAGIC,      0x4d4c554f  # OULM
.equ LANG_VERSION,    1
.equ LANG_ARCH_VERSION, 2
.equ LANG_WORDS,      (MIND_VOCAB * MIND_HID * 2 + MIND_HID * MIND_HID + MIND_VOCAB)
.equ LANG_BYTES,      (8 + LANG_WORDS * 4)
.equ LANG_ARCH_BYTES, (LANG_BYTES + 8)
.equ LANG_SYS_READ,   0
.equ LANG_SYS_OPEN,   2
.equ LANG_SYS_CLOSE,  3
.equ MIND_SYS_EXIT_GROUP, 231
.equ MIND_READ_PREFIX_BYTES, 528
.equ MIND_READ_SPLIT, MIND_READ_PREFIX_BYTES
.equ MIND_READ_SNAPSHOT, MIND_READ_SPLIT + 8
.if (MIND_READ_SNAPSHOT + MIND_HID*4) > 1576
.error "The read selector snapshot does not fit its stack frame"
.endif

.section .rodata

.if OURO_MIND_UTF8
mind_utf8_min_scalar: .long 0, 0x80, 0x800, 0x10000
.endif

.if OURO_MIND_CODE
.equ MIND_CODE_BYTE_LIMIT, 128 + OURO_MIND_UTF8 * (MIND_UTF8_LAST + 1 - 128)
.equ MIND_UTF8_TOKEN_BIAS, MIND_ASCII_TOKENS - MIND_UTF8_FIRST
# Both directions share one enumeration of the additional ASCII tokens.
.macro code_alphabet reverse
    .set code_byte, 0
    .set code_next, 41
    .rept MIND_CODE_BYTE_LIMIT
        .set code_token, 37
        .set code_added, 0
        .if code_byte >= 'a' && code_byte <= 'z'
            .set code_token, code_byte - 'a' + 1
        .elseif code_byte >= '0' && code_byte <= '9'
            .set code_token, code_byte - '0' + 27
        .elseif code_byte == 32
            .set code_token, 37
        .elseif code_byte == '='
            .set code_token, 38
        .elseif code_byte == ':'
            .set code_token, 39
        .elseif code_byte == '.'
            .set code_token, 40
        .elseif (code_byte >= 32 && code_byte <= 126) || code_byte == 9 || code_byte == 10 || code_byte >= 128
            .set code_added, 1
            .set code_token, code_next
            .set code_next, code_next + 1
        .endif
        .if \reverse == 0
            .byte code_token
        .elseif code_added
            .byte code_byte
        .endif
        .set code_byte, code_byte + 1
    .endr
    .if code_next != MIND_RES_TOK
    .error "The ASCII token tables disagree with the model vocabulary"
    .endif
.endm
code_token_by_byte:
    code_alphabet 0
code_byte_by_token:
    .ascii " abcdefghijklmnopqrstuvwxyz0123456789 =:."
    code_alphabet 1
.if (. - code_byte_by_token) != MIND_RES_TOK
.error "The decoder table does not cover the entire text vocabulary"
.endif
.endif

.globl ouro_mind_act_names
ouro_mind_act_names:
    .ascii "ReLU    "
    .ascii "ClampTan"
    .ascii "QuadGate"
    .ascii "XorFold "
    .ascii "PopGate "
    .ascii "BasisB  "

.globl ouro_mind_rec_names
ouro_mind_rec_names:
    .ascii "Vanilla "
    .ascii "ResSkip "
    .ascii "GatedGRU"
    .ascii "BilinAtt"

.globl ouro_tool_names
ouro_tool_names:
    .ascii "jit_eval  "
    .ascii "math_add  "
    .ascii "math_mul  "
    .ascii "mem_store "
    .ascii "mem_load  "
    .ascii "introspect"

# Self-play curriculum tasks (prompts + expected tool + expected spoken reply)
# The model starts from random weights and learns BOTH tool calling AND speech!
mt_p0: .asciz "hi"
mt_p1: .asciz "hello"
mt_p2: .asciz "add 7 5"
mt_p3: .asciz "mul 6 9"
mt_p4: .asciz "eval 42"
mt_p5: .asciz "save 2 99"
mt_p6: .asciz "load 2"
mt_p7: .asciz "status"

mt_prompts:
    .quad mt_p0, mt_p1, mt_p2, mt_p3, mt_p4, mt_p5, mt_p6, mt_p7

# Numeric tokens in the private architecture proposal, in genome byte order.
mind_arch_prompt: .asciz "self architecture "
mind_arch_choices: .byte 6, 4, 3, 4, 4
.equ MIND_ARCH_FIELDS, . - mind_arch_choices
.equ MIND_DIGIT_BASE, 27

# Target token sequences for curriculum supervision/reward (0-terminated)
# Task 0 ("hi")       -> "hi" (8,9,0)
mt_t0: .byte 8, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
# Task 1 ("hello")    -> "hi ok" (8,9,37,15,11,0)
mt_t1: .byte 8, 9, 37, 15, 11, 0, 0, 0, 0, 0, 0, 0
# Task 2 ("add 7 5")  -> TOOL_MATH_ADD(43), "sum="(19,21,13,38), <RES>(41), 0
mt_t2: .byte MIND_TOOL_BASE+1, 19, 21, 13, 38, MIND_RES_TOK, 0, 0, 0, 0, 0, 0
# Task 3 ("mul 6 9")  -> TOOL_MATH_MUL(44), "mul="(13,21,12,38), <RES>(41), 0
mt_t3: .byte MIND_TOOL_BASE+2, 13, 21, 12, 38, MIND_RES_TOK, 0, 0, 0, 0, 0, 0
# Task 4 ("eval 42")  -> TOOL_JIT_EVAL(42), "jit="(10,9,20,38), <RES>(41), 0
mt_t4: .byte MIND_TOOL_BASE+0, 10, 9, 20, 38, MIND_RES_TOK, 0, 0, 0, 0, 0, 0
# Task 5 ("save 2 99")-> TOOL_MEM_STORE(45), "ok="(15,11,38), <RES>(41), 0
mt_t5: .byte MIND_TOOL_BASE+3, 15, 11, 38, MIND_RES_TOK, 0, 0, 0, 0, 0, 0, 0
# Task 6 ("load 2")   -> TOOL_MEM_LOAD(46), "mem="(13,5,13,38), <RES>(41), 0
mt_t6: .byte MIND_TOOL_BASE+4, 13, 5, 13, 38, MIND_RES_TOK, 0, 0, 0, 0, 0, 0
# Task 7 ("status")   -> TOOL_INTROSPECT(47), "gen="(7,5,14,38), <RES>(41), 0
mt_t7: .byte MIND_TOOL_BASE+5, 7, 5, 14, 38, MIND_RES_TOK, 0, 0, 0, 0, 0, 0

mt_targets:
    .quad mt_t0, mt_t1, mt_t2, mt_t3, mt_t4, mt_t5, mt_t6, mt_t7

.section .bss
.align 16

# Learnable neural parameters (all int32)
.globl ouro_mind_w_emb
ouro_mind_w_emb:       .space MIND_VOCAB * MIND_HID * 4
.globl ouro_mind_w_rec
ouro_mind_w_rec:       .space MIND_HID * MIND_HID * 4
.globl ouro_mind_w_fb
ouro_mind_w_fb:        .space MIND_FEEDBACK * MIND_HID * 4
.globl ouro_mind_w_lm
ouro_mind_w_lm:        .space MIND_HID * MIND_VOCAB * 4
.globl ouro_mind_b_lm
ouro_mind_b_lm:        .space MIND_VOCAB * 4
.if (. - ouro_mind_w_emb) != MIND_STATE_WEIGHTS_BYTES
    .error "Mind weight storage and checkpoint disagree"
.endif

.globl ouro_mind_dialogue_weights
ouro_mind_dialogue_weights: .space MIND_HEAD_BYTES
.globl ouro_mind_dialogue_enabled
ouro_mind_dialogue_enabled: .byte 0
.align 4

# Working activations (int32)
.globl ouro_mind_hidden
ouro_mind_hidden:
ou_mind_h:             .space MIND_HID * 4
.globl ouro_mind_previous_hidden
ouro_mind_previous_hidden:
ou_mind_h_prev:        .space MIND_HID * 4
ou_mind_history:       .space MIND_HID * 4
ou_mind_previous_user: .space MIND_HID * 4
ou_mind_reply_prompt:  .space MIND_HID * 4
.align 8
ou_mind_prompt_count:  .quad 0
ou_mind_prompt_sum:    .space MIND_HID * 8
ou_mind_inp_emb:       .space MIND_HID * 4
.globl ouro_mind_logits
ouro_mind_logits:      .space MIND_VOCAB * 4
ou_mind_recurrent_sum: .space MIND_HID * 4
ou_mind_avx2:          .byte 0
ou_mind_fb_vec:        .space 8 * 4

# Agent scratchpad memory (8 x uint64 slots, manipulated by TOOL_MEM_STORE/LOAD)
.globl ouro_mind_scratch
ouro_mind_scratch:     .space 8 * 8

# Extracted numeric args from user prompt
ou_mind_arg0:          .quad 0
ou_mind_arg1:          .quad 0
ou_mind_last_tool_res: .quad 0
ou_mind_has_tool_res:  .quad 0

# Last inference outputs (read by OpenResponses HTTP server & CLI demo)
.globl ouro_mind_last_tool_id
ouro_mind_last_tool_id:   .quad 0      # -1 if no tool called, else 0..5
.globl ouro_mind_last_tool_arg0
ouro_mind_last_tool_arg0: .quad 0
.globl ouro_mind_last_tool_arg1
ouro_mind_last_tool_arg1: .quad 0
.globl ouro_mind_last_tool_out
ouro_mind_last_tool_out:  .quad 0
.globl ouro_mind_reply_len
ouro_mind_reply_len:      .quad 0
.globl ouro_mind_reply_buf
ouro_mind_reply_buf:      .space 256

# Self-modifying Mind Architecture Genome & Hotplug state
.globl ouro_mind_arch_genome
ouro_mind_arch_genome:    .space 8
ou_mind_arch_cand:        .space 8
.globl ouro_mind_arch_rewrites
ouro_mind_arch_rewrites:  .quad 0
.globl ouro_mind_arch_score
ouro_mind_arch_score:     .quad 0
.globl ouro_mind_updates
ouro_mind_updates:        .quad 0
.globl ouro_mind_accuracy
ouro_mind_accuracy:       .quad 0      # 0..100 percent on curriculum
ou_mind_hook_slot:        .space 64
ou_mind_hook_active:      .quad 0
ou_mind_jit_active:       .quad 0
ou_mind_act_jit_active:   .quad 0
ou_mind_act_fn_ptr:       .quad 0
.globl ouro_mind_trial_activation
ouro_mind_trial_activation: .quad 0
ou_mind_num_tmp:          .space 32
.globl ouro_mind_read_weights
ouro_mind_read_weights:
ou_mind_read_weights:     .space MIND_READ_BYTES
.globl ouro_mind_tool_heads
ouro_mind_tool_heads:     .space MIND_TOOL_EXT_BYTES
.set ou_mind_tool_lex, ouro_mind_tool_heads + MIND_TOOL_REC_WORDS*4
.if OURO_MIND_UTF8
ou_mind_tool_unicode:     .space MIND_TOOL_UNICODE_BYTES
.endif
ou_mind_tool_features:    .space MIND_TOOL_FEATURES
.if OURO_MIND_UTF8
ou_mind_unicode_features: .space MIND_TOOL_UNICODE_FEATURES
.endif

.section .text

# =============================================================================
# LIVE .TEXT SELF-MODIFYING SLOT #3: ouro_active_mind_step
# Signature: ouro_active_mind_step(rdi=tok_id) -> updates ou_mind_h in place
# Rewritten in .text via `hotplug_hook` whenever `ouro_evolve_mind_arch`
# discovers a higher-scoring neural architecture genome!
# =============================================================================
.globl ouro_active_mind_step
.balign 16
ouro_active_mind_step:
    leaq  ouro_mind_arch_genome(%rip), %rsi
    movq  ou_mind_act_fn_ptr(%rip), %rdx
    jmp   ouro_mind_step_compiled
    nop
    nop
    nop
    nop
    nop
    nop
    nop
    nop
    ret

# Trial evaluation can run a different activation without changing the live hook.
.globl ouro_mind_trial_step
ouro_mind_trial_step:
    movq  ouro_mind_trial_activation(%rip), %rdx
    testq %rdx, %rdx
    jz    ouro_active_mind_step
    leaq  ouro_mind_arch_genome(%rip), %rsi
    jmp   ouro_mind_step_compiled

# Upper saturation point of ReLU in the active recurrent implementation.
.globl ouro_mind_relu_limit
ouro_mind_relu_limit:
    movl  $MIND_RELU_JIT_LIMIT, %eax
    cmpq  $0, ouro_mind_trial_activation(%rip)
    jne   .Lmrl_done
    cmpq  $0, ou_mind_act_fn_ptr(%rip)
    jne   .Lmrl_done
    movl  $MIND_HIDDEN_LIMIT, %eax
.Lmrl_done:
    ret

# =============================================================================
# Token <-> ASCII conversion helpers
# =============================================================================
# ouro_char_to_tok(rdi=ascii_byte) -> rax = tok (0..40)
.globl ouro_char_to_tok
ouro_char_to_tok:
.if OURO_MIND_CODE
    movzbl %dil, %edi
    cmpb  $(MIND_CODE_BYTE_LIMIT-1), %dil
    ja    .Lct_sp
    leaq  code_token_by_byte(%rip), %rax
    movzbl (%rax,%rdi,1), %eax
    ret
.Lct_sp:
    movl  $37, %eax
    ret
.else
    movq  %rdi, %rax
    cmpb  $'A', %al
    jb    .Lct_lo
    cmpb  $'Z', %al
    ja    .Lct_lo
    addb  $32, %al              # tolower
.Lct_lo:
    cmpb  $'a', %al
    jb    .Lct_dig
    cmpb  $'z', %al
    ja    .Lct_dig
    subb  $'a', %al
    incq  %rax                  # 1..26
    ret
.Lct_dig:
    cmpb  $'0', %al
    jb    .Lct_pun
    cmpb  $'9', %al
    ja    .Lct_pun
    subb  $'0', %al
    addq  $27, %rax             # 27..36
    ret
.Lct_pun:
    cmpb  $' ', %al
    je    .Lct_sp
    cmpb  $'=', %al
    je    .Lct_eq
    cmpb  $':', %al
    je    .Lct_col
    cmpb  $'.', %al
    je    .Lct_dot
    movq  $37, %rax             # unknown punctuation -> space
    ret
.Lct_sp:
    movq  $37, %rax
    ret
.Lct_eq:
    movq  $38, %rax
    ret
.Lct_col:
    movq  $39, %rax
    ret
.Lct_dot:
    movq  $40, %rax
    ret
.endif

# ouro_tok_to_char(rdi=tok 1..40) -> rax = ascii byte
.globl ouro_tok_to_char
ouro_tok_to_char:
.if OURO_MIND_CODE
    cmpq  $MIND_RES_TOK, %rdi
    jae   .Ltc_sp
    leaq  code_byte_by_token(%rip), %rax
    movzbl (%rax,%rdi,1), %eax
    ret
.Ltc_sp:
    movl  $32, %eax
    ret
.else
    cmpq  $1, %rdi
    jb    .Ltc_sp
    cmpq  $26, %rdi
    ja    .Ltc_dig
    leaq  ('a' - 1)(%rdi), %rax
    ret
.Ltc_dig:
    cmpq  $36, %rdi
    ja    .Ltc_pun
    leaq  ('0' - 27)(%rdi), %rax
    ret
.Ltc_pun:
    cmpq  $37, %rdi
    je    .Ltc_sp
    cmpq  $38, %rdi
    je    .Ltc_eq
    cmpq  $39, %rdi
    je    .Ltc_col
    cmpq  $40, %rdi
    je    .Ltc_dot
.Ltc_sp:
    movq  $' ', %rax
    ret
.Ltc_eq:
    movq  $'=', %rax
    ret
.Ltc_col:
    movq  $':', %rax
    ret
.Ltc_dot:
    movq  $'.', %rax
    ret
.endif

# =============================================================================
# ouro_mind_init() — Randomize all weights (zero hardcoded knowledge!) and
# initialize Mind Architecture Genome (ReLU + VanillaRNN + shift 6).
# =============================================================================
.globl ouro_mind_init
ouro_mind_init:
    pushq %rbx
    pushq %r12
    pushq %r13
.if !OURO_FORCE_SCALAR
    call mind_detect_avx2
.endif

    movq  $100, ouro_quine_loss_pct(%rip)

    # Randomize the token embeddings in [-63, +64].
    leaq  ouro_mind_w_emb(%rip), %r12
    xorq  %r13, %r13
.Lmi_emb:
    cmpq  $(MIND_VOCAB * MIND_HID), %r13
    jae   .Lmi_rec_init
    call  ouro_rng_next
    andq  $127, %rax
    subq  $63, %rax
    movl  %eax, (%r12,%r13,4)
    incq  %r13
    jmp   .Lmi_emb

.Lmi_rec_init:
    # Randomize the recurrent matrix in [-15, +16].
    leaq  ouro_mind_w_rec(%rip), %r12
    xorq  %r13, %r13
.Lmi_rec:
    cmpq  $(MIND_HID * MIND_HID), %r13
    jae   .Lmi_fb_init
    call  ouro_rng_next
    andq  $31, %rax
    subq  $15, %rax
    movl  %eax, (%r12,%r13,4)
    incq  %r13
    jmp   .Lmi_rec

.Lmi_fb_init:
    # Randomize the feedback weights in [-15, +16].
    leaq  ouro_mind_w_fb(%rip), %r12
    xorq  %r13, %r13
.Lmi_fb:
    cmpq  $(8 * MIND_HID), %r13
    jae   .Lmi_lm_init
    call  ouro_rng_next
    andq  $31, %rax
    subq  $15, %rax
    movl  %eax, (%r12,%r13,4)
    incq  %r13
    jmp   .Lmi_fb

.Lmi_lm_init:
    # Randomize the output matrix in [-15, +16].
    leaq  ouro_mind_w_lm(%rip), %r12
    xorq  %r13, %r13
.Lmi_lm:
    cmpq  $(MIND_HID * MIND_VOCAB), %r13
    jae   .Lmi_bias_init
    call  ouro_rng_next
    andq  $31, %rax
    subq  $15, %rax
    movl  %eax, (%r12,%r13,4)
    incq  %r13
    jmp   .Lmi_lm

.Lmi_bias_init:
    leaq  ouro_mind_b_lm(%rip), %r12
    xorq  %r13, %r13
.Lmi_b:
    cmpq  $MIND_VOCAB, %r13
    jae   .Lmi_arch
    movl  $0, (%r12,%r13,4)
    incq  %r13
    jmp   .Lmi_b

.Lmi_arch:
    # Default Mind Architecture Genome: act=0 (ReLU), rec=0 (Vanilla), shift=6, mix=1, basis=0
    leaq  ouro_mind_arch_genome(%rip), %rax
    movb  $0, 0(%rax)
    movb  $0, 1(%rax)
    movb  $6, 2(%rax)
    movb  $1, 3(%rax)
    movb  $0, 4(%rax)
    movb  $0, 5(%rax)
    movb  $0, 6(%rax)
    movb  $0, 7(%rax)
    movq  $0, ouro_mind_arch_rewrites(%rip)
    movq  $0, ouro_mind_arch_score(%rip)
    movq  $0, ouro_mind_updates(%rip)
    movq  $0, ouro_mind_accuracy(%rip)
    movq  $0, ou_mind_hook_active(%rip)
    movq  $0, ou_mind_jit_active(%rip)
    movq  $0, ou_mind_act_jit_active(%rip)
    movq  $0, ou_mind_act_fn_ptr(%rip)

    popq  %r13
    popq  %r12
    popq  %rbx
    ret

# =============================================================================
# ouro_mind_step_compiled(rdi=tok_id, rsi=genome_ptr, rdx=act_fn_ptr)
# Executes one recurrent step of the learnable Mind using the active
# architectural genome (activation + recurrence topology + scaling).
# =============================================================================
.globl ouro_mind_step_compiled
ouro_mind_step_compiled:
    pushq %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq  $64, %rsp
    # [0]=tok_id, [8]=act_kind, [16]=rec_kind, [24]=norm_shift, [32]=ctx_mix, [40]=act_fn_ptr
    movq  %rdi, 0(%rsp)
    movzbl 0(%rsi), %eax
    movq  %rax, 8(%rsp)
    movzbl 1(%rsi), %eax
    movq  %rax, 16(%rsp)
    movzbl 2(%rsi), %eax
    movq  %rax, 24(%rsp)
    movzbl 3(%rsi), %eax
    movq  %rax, 32(%rsp)
    movq  %rdx, 40(%rsp)
    movzbl MIND_REC_SPLIT_OFFSET(%rsi), %eax
    movl  $MIND_HID, %ecx
    testl %eax, %eax
    cmovz %ecx, %eax
    movq  %rax, 48(%rsp)
    movzbl MIND_REC_TAIL_OFFSET(%rsi), %eax
    movq  %rax, 56(%rsp)

    # Copy ou_mind_h -> ou_mind_h_prev
    leaq  ou_mind_h(%rip), %rsi
    leaq  ou_mind_h_prev(%rip), %rdi
    xorq  %rcx, %rcx
.Lmsc_cp:
    cmpq  $MIND_HID, %rcx
    jae   .Lmsc_emb
    movl  (%rsi,%rcx,4), %eax
    movl  %eax, (%rdi,%rcx,4)
    incq  %rcx
    jmp   .Lmsc_cp

.Lmsc_emb:
    cmpb  $0, ou_mind_avx2(%rip)
    je    .Lmsc_emb_pointer
    leaq  ou_mind_h_prev(%rip), %rdi
    leaq  ouro_mind_w_rec(%rip), %rsi
    movl  $MIND_HID, %edx
    movl  $MIND_HID, %ecx
    leaq  ou_mind_recurrent_sum(%rip), %r8
    subq  $8, %rsp
    call  mind_dot_avx2
    addq  $8, %rsp
.Lmsc_emb_pointer:
    # Pointer to W_emb[tok_id * MIND_HID]
    movq  0(%rsp), %rax
    imulq $MIND_HID, %rax
    shlq  $2, %rax
    leaq  ouro_mind_w_emb(%rip), %r15
    addq  %rax, %r15            # r15 = &W_emb[tok][0]

    # Compute new h[j] for j = 0..MIND_HID-1
    xorq  %r12, %r12            # j
.Lmsc_j:
    cmpq  $MIND_HID, %r12
    jae   .Lmsc_done

    # acc = W_emb[tok][j] << 4
    movslq (%r15,%r12,4), %rbx
    shlq  $4, %rbx

    # Add recurrent term: sum_i h_prev[i] * W_rec[i*MIND_HID + j]
    cmpb  $0, ou_mind_avx2(%rip)
    je    .Lmsc_recurrent_scalar
    cmpq  $(MIND_HID & -8), %r12
    jae   .Lmsc_recurrent_scalar
    leaq  ou_mind_recurrent_sum(%rip), %r8
    movslq (%r8,%r12,4), %r8
    jmp   .Lmsc_rfb
.Lmsc_recurrent_scalar:
    leaq  ou_mind_h_prev(%rip), %r14
    leaq  ouro_mind_w_rec(%rip), %r13
    xorq  %rcx, %rcx            # i
    xorq  %r8, %r8              # rec_acc
.Lmsc_ri:
    cmpq  $MIND_HID, %rcx
    jae   .Lmsc_rfb
    movslq (%r14,%rcx,4), %rax
    movq  %rcx, %rdx
    imulq $MIND_HID, %rdx
    addq  %r12, %rdx
    movslq (%r13,%rdx,4), %rdx
    imulq %rdx, %rax
    addq  %rax, %r8
    incq  %rcx
    jmp   .Lmsc_ri

.Lmsc_rfb:
    # Scale rec_acc by norm_shift
    movq  24(%rsp), %rcx
    sarq  %cl, %r8

    # Add tool feedback term if ou_mind_has_tool_res != 0
    cmpq  $0, ou_mind_has_tool_res(%rip)
    je    .Lmsc_topo
    leaq  ou_mind_fb_vec(%rip), %r14
    leaq  ouro_mind_w_fb(%rip), %r13
    xorq  %rcx, %rcx
    xorq  %r9, %r9
.Lmsc_fbi:
    cmpq  $8, %rcx
    jae   .Lmsc_fb_add
    movslq (%r14,%rcx,4), %rax
    movq  %rcx, %rdx
    imulq $MIND_HID, %rdx
    addq  %r12, %rdx
    movslq (%r13,%rdx,4), %rdx
    imulq %rdx, %rax
    addq  %rax, %r9
    incq  %rcx
    jmp   .Lmsc_fbi
.Lmsc_fb_add:
    sarq  $4, %r9
    addq  %r9, %rbx

.Lmsc_topo:
    # Apply evolved Recurrence Architecture Topology (rec_kind):
    # 0=VanillaRNN, 1=ResidualSkip, 2=GatedGRU, 3=BilinearAttn
    movq  16(%rsp), %rax
    cmpq  48(%rsp), %r12
    cmovaeq 56(%rsp), %rax
    cmpq  $1, %rax
    je    .Lmsc_res
    cmpq  $2, %rax
    je    .Lmsc_gru
    cmpq  $3, %rax
    je    .Lmsc_bilin

    # 0=VanillaRNN: pre = emb + rec
    addq  %r8, %rbx
    jmp   .Lmsc_act

.Lmsc_res:
    # 1=ResidualSkip: pre = emb + rec + (h_prev[j] >> 1)
    addq  %r8, %rbx
    leaq  ou_mind_h_prev(%rip), %rax
    movslq (%rax,%r12,4), %rax
    sarq  $1, %rax
    addq  %rax, %rbx
    jmp   .Lmsc_act

.Lmsc_gru:
    # 2=GatedGRU: gate = clamp(h_prev[j] + 64, 0, 128); pre = ((128-gate)*emb + gate*(rec+h_prev)) >> 7
    leaq  ou_mind_h_prev(%rip), %rax
    movslq (%rax,%r12,4), %r9   # h_prev[j]
    movq  %r9, %r10
    addq  $64, %r10
    testq %r10, %r10
    jge   .Lmsc_g1
    xorq  %r10, %r10
.Lmsc_g1:
    cmpq  $128, %r10
    jle   .Lmsc_g2
    movq  $128, %r10
.Lmsc_g2:
    movq  $128, %r11
    subq  %r10, %r11            # 128 - gate
    imulq %r11, %rbx            # (128-gate)*emb
    addq  %r9, %r8
    imulq %r10, %r8             # gate*(rec+h_prev)
    addq  %r8, %rbx
    sarq  $7, %rbx
    jmp   .Lmsc_act

.Lmsc_bilin:
    # 3=BilinearAttn: pre = emb + rec + ((emb * h_prev[j]) >> 9)
    leaq  ou_mind_h_prev(%rip), %rax
    movslq (%rax,%r12,4), %rax
    imulq %rbx, %rax
    sarq  $9, %rax
    addq  %r8, %rbx
    addq  %rax, %rbx

.Lmsc_act:
    # Scale down before activation
    sarq  $2, %rbx

    # If JIT-compiled native activation fn_ptr is present, invoke it directly!
    movq  40(%rsp), %rax
    testq %rax, %rax
    jz    .Lmsc_act_sw
    movq  %rbx, %rdi
    call  *%rax
    movq  %rax, %rbx
    jmp   .Lmsc_clamp

.Lmsc_act_sw:
    movq  8(%rsp), %rax
    testq %rax, %rax
    jne   .Lmsc_a1
    # 0=ReLU
    testq %rbx, %rbx
    jns   .Lmsc_clamp
    xorq  %rbx, %rbx
    jmp   .Lmsc_clamp
.Lmsc_a1:
    cmpq  $1, %rax
    jne   .Lmsc_a2
    # 1=ClampTanh [-128, 128]
    cmpq  $-128, %rbx
    jge   .Lmsc_a1b
    movq  $-128, %rbx
.Lmsc_a1b:
    cmpq  $128, %rbx
    jle   .Lmsc_clamp
    movq  $128, %rbx
    jmp   .Lmsc_clamp
.Lmsc_a2:
    cmpq  $2, %rax
    jne   .Lmsc_a3
    # 2=QuadGate: (x * |x|) >> 6
    movq  %rbx, %rax
    movq  %rbx, %rdx
    sarq  $63, %rdx
    xorq  %rdx, %rax
    subq  %rdx, %rax
    imulq %rax, %rbx
    sarq  $6, %rbx
    jmp   .Lmsc_clamp
.Lmsc_a3:
    cmpq  $3, %rax
    jne   .Lmsc_a4
    # 3=XorFold
    movq  %rbx, %rax
    sarq  $3, %rax
    xorq  %rax, %rbx
    jmp   .Lmsc_clamp
.Lmsc_a4:
    # 4=PopGate / fallback
    popcntq %rbx, %rax
    shlq  $3, %rax
    addq  %rax, %rbx
    sarq  $1, %rbx

.Lmsc_clamp:
    # Clamp h[j] to the fixed-point hidden-state range.
    cmpq  $-MIND_HIDDEN_LIMIT, %rbx
    jge   .Lmsc_ch
    movq  $-MIND_HIDDEN_LIMIT, %rbx
.Lmsc_ch:
    cmpq  $MIND_HIDDEN_LIMIT, %rbx
    jle   .Lmsc_st
    movq  $MIND_HIDDEN_LIMIT, %rbx
.Lmsc_st:
    leaq  ou_mind_h(%rip), %rax
    movl  %ebx, (%rax,%r12,4)
    incq  %r12
    jmp   .Lmsc_j

.Lmsc_done:
    addq  $64, %rsp
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
    popq  %rbp
    ret

# Keep the scalar path on CPUs or operating systems without usable YMM state.
mind_detect_avx2:
    pushq %rbx
    xorl  %eax, %eax
    cpuid
    cmpl  $7, %eax
    jb    .Lmda_done
    movl  $1, %eax
    cpuid
    andl  $0x18000000, %ecx     # AVX and OSXSAVE
    cmpl  $0x18000000, %ecx
    jne   .Lmda_done
    xorl  %ecx, %ecx
    xgetbv
    andl  $6, %eax             # The OS saves both XMM and YMM.
    cmpl  $6, %eax
    jne   .Lmda_done
    movl  $7, %eax
    xorl  %ecx, %ecx
    cpuid
    testl $32, %ebx
    setnz ou_mind_avx2(%rip)
.Lmda_done:
    popq  %rbx
    ret

# rdi=hidden vector, rsi=row-major weights, rdx=rows, rcx=columns, r8=result.
# Compute complete blocks of eight columns. The caller handles scalar tails.
# At most 256 rows, with |hidden| <= 382 and |weight| <= 1024, fit in i32.
mind_dot_avx2:
    leaq  (,%rcx,4), %r9
    movq  %rcx, %r11
    andq  $-8, %r11
    leaq  (%rdi,%rdx,4), %rdx
    xorl  %r10d, %r10d
.Lmda_block:
    cmpq  %r11, %r10
    jae   .Lmda_dot_done
    leaq  (%rsi,%r10,4), %rax
    movq  %rdi, %rcx
    vpxor %ymm0, %ymm0, %ymm0
.Lmda_row:
    vpbroadcastd (%rcx), %ymm1
    vpmulld (%rax), %ymm1, %ymm1
    vpaddd %ymm1, %ymm0, %ymm0
    addq  %r9, %rax
    addq  $4, %rcx
    cmpq  %rdx, %rcx
    jb    .Lmda_row
    vmovdqu %ymm0, (%r8,%r10,4)
    addq  $8, %r10
    jmp   .Lmda_block
.Lmda_dot_done:
    vzeroupper
    ret

# =============================================================================
# ouro_mind_compute_logits() — Computes the token logits from ou_mind_h
# Returns argmax token in rax.
# =============================================================================
.globl ouro_mind_compute_logits
ouro_mind_compute_logits:
    leaq  ouro_mind_w_lm(%rip), %rdi
    jmp   ouro_mind_logits_at

.globl ouro_mind_dialogue_head
ouro_mind_dialogue_head:
    leaq  ouro_mind_dialogue_weights(%rip), %rax
    leaq  ouro_mind_w_lm(%rip), %rcx
    cmpb  $0, ouro_mind_dialogue_enabled(%rip)
    cmoveq %rcx, %rax
    ret

ouro_mind_compute_dialogue_logits:
    subq  $8, %rsp
    call  ouro_mind_dialogue_head
    addq  $8, %rsp
    movq  %rax, %rdi
    jmp   ouro_mind_logits_at

# rdi=readout matrix followed by its bias
.globl ouro_mind_logits_at
ouro_mind_logits_at:
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15

    leaq  ou_mind_h(%rip), %r14
    movq  %rdi, %r15
    cmpb  $0, ou_mind_avx2(%rip)
    je    .Lmcl_init
    movq  %r14, %rdi
    movq  %r15, %rsi
    movl  $MIND_HID, %edx
    movl  $MIND_VOCAB, %ecx
    leaq  ouro_mind_logits(%rip), %r8
    call  mind_dot_avx2
.Lmcl_init:
    leaq  MIND_HEAD_WEIGHTS*4(%r15), %r9
    leaq  ouro_mind_logits(%rip), %r10

    xorq  %r12, %r12            # v = 0..47
    xorq  %r8, %r8              # best_tok
    movq  $-1000000000, %r11    # best_val
.Lmcl_v:
    cmpq  $MIND_VOCAB, %r12
    jae   .Lmcl_done
    movslq (%r9,%r12,4), %rbx   # bias[v]
    shlq  $4, %rbx
    cmpb  $0, ou_mind_avx2(%rip)
    je    .Lmcl_scalar
    movl  $(MIND_VOCAB & -8), %eax
    cmpq  %rax, %r12
    jae   .Lmcl_scalar
    movslq (%r10,%r12,4), %rax
    addq  %rax, %rbx
    jmp   .Lmcl_st
.Lmcl_scalar:
    xorq  %r13, %r13            # j = 0..23
.Lmcl_j:
    cmpq  $MIND_HID, %r13
    jae   .Lmcl_st
    movslq (%r14,%r13,4), %rax
    movq  %r13, %rcx
    imulq $MIND_VOCAB, %rcx
    addq  %r12, %rcx
    movslq (%r15,%rcx,4), %rdx
    imulq %rdx, %rax
    addq  %rax, %rbx
    incq  %r13
    jmp   .Lmcl_j
.Lmcl_st:
    sarq  $5, %rbx
    movl  %ebx, (%r10,%r12,4)
    cmpq  %r11, %rbx
    jle   .Lmcl_vn
    movq  %rbx, %r11
    movq  %r12, %r8
.Lmcl_vn:
    incq  %r12
    jmp   .Lmcl_v

.Lmcl_done:
    movq  %r8, %rax
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
    ret

# ouro_mind_state_store(rdi=checkpoint tail)
.globl ouro_mind_state_store
ouro_mind_state_store:
    leaq  ouro_mind_w_emb(%rip), %rsi
    movl  $MIND_STATE_WORDS, %ecx
    rep movsl
    movq  ouro_mind_arch_genome(%rip), %rax
    movq  %rax, 0(%rdi)
    movq  ouro_mind_arch_rewrites(%rip), %rax
    movq  %rax, 8(%rdi)
    movq  ouro_mind_arch_score(%rip), %rax
    movq  %rax, 16(%rdi)
    movq  ouro_mind_updates(%rip), %rax
    movq  %rax, 24(%rdi)
    movq  ouro_mind_accuracy(%rip), %rax
    movq  %rax, 32(%rdi)
    addq  $40, %rdi
    leaq  ou_mind_read_weights(%rip), %rsi
    movl  $MIND_READ_WORDS, %ecx
    rep movsl
    ret

# ouro_mind_state_load(rdi=checkpoint tail) -> rax = 0 on success, -1 on failure
.globl ouro_mind_state_load
ouro_mind_state_load:
    leaq  MIND_STATE_WEIGHTS_BYTES(%rdi), %rdx
    cmpb  $5, 0(%rdx)
    ja    .Lmsl_invalid
    cmpb  $3, 1(%rdx)
    ja    .Lmsl_invalid
    movzbl 2(%rdx), %eax
    subl  $5, %eax
    cmpl  $2, %eax
    ja    .Lmsl_invalid
    cmpb  $3, 3(%rdx)
    ja    .Lmsl_invalid
    cmpb  $3, 4(%rdx)           # Basis slot
    ja    .Lmsl_invalid
    cmpb  $MIND_PROMPT_MEAN, MIND_PROMPT_MODE_OFFSET(%rdx)
    ja    .Lmsl_invalid
    movzbl MIND_REC_SPLIT_OFFSET(%rdx), %eax
    cmpb  $3, MIND_REC_TAIL_OFFSET(%rdx)
    ja    .Lmsl_invalid
    testl %eax, %eax
    jnz   .Lmsl_split
    cmpb  $0, MIND_REC_TAIL_OFFSET(%rdx)
    jne   .Lmsl_invalid
    jmp   .Lmsl_accuracy
.Lmsl_split:
    cmpl  $MIND_HID, %eax
    jae   .Lmsl_invalid
    movzbl 1(%rdx), %eax
    cmpb  %al, MIND_REC_TAIL_OFFSET(%rdx)
    je    .Lmsl_invalid
.Lmsl_accuracy:
    cmpq  $100, 32(%rdx)
    ja    .Lmsl_invalid

    xorl  %ecx, %ecx
.Lmsl_check_weight:
    movl  (%rdi,%rcx,4), %eax
    addl  $1024, %eax
    cmpl  $2048, %eax
    ja    .Lmsl_invalid
    incq  %rcx
    cmpq  $MIND_STATE_WORDS, %rcx
    jb    .Lmsl_check_weight

    movq  %rdi, %rsi
    leaq  ouro_mind_w_emb(%rip), %rdi
    movl  $MIND_STATE_WORDS, %ecx
    rep movsl
    movq  0(%rsi), %rax
    movq  %rax, ouro_mind_arch_genome(%rip)
    movq  8(%rsi), %rax
    movq  %rax, ouro_mind_arch_rewrites(%rip)
    movq  16(%rsi), %rax
    movq  %rax, ouro_mind_arch_score(%rip)
    movq  24(%rsi), %rax
    movq  %rax, ouro_mind_updates(%rip)
    movq  32(%rsi), %rax
    movq  %rax, ouro_mind_accuracy(%rip)
    xorl  %eax, %eax
    ret
.Lmsl_invalid:
    movq  $-1, %rax
    ret

# ouro_mind_read_state_load(rdi=selector weights) -> rax = 0 or -1
.globl ouro_mind_read_state_load
ouro_mind_read_state_load:
    cmpl  $2, (MIND_HID+1)*4(%rdi)
    ja    .Lmrsl_bad
    xorl  %ecx, %ecx
.Lmrsl_check:
    movl  (%rdi,%rcx,4), %eax
    addl  $1024, %eax
    cmpl  $2048, %eax
    ja    .Lmrsl_bad
    incq  %rcx
    cmpq  $MIND_READ_WORDS, %rcx
    jb    .Lmrsl_check
    movq  %rdi, %rsi
    leaq  ou_mind_read_weights(%rip), %rdi
    movl  $MIND_READ_WORDS, %ecx
    rep movsl
    xorl  %eax, %eax
    ret
.Lmrsl_bad:
    movq  $-1, %rax
    ret

# rdi=selector data, rsi=whether the Unicode lexical weights are present.
.globl ouro_mind_load_tool_heads
ouro_mind_load_tool_heads:
    movl  $MIND_TOOL_EXT_WORDS, %edx
.if OURO_MIND_UTF8
    testq %rsi, %rsi
    jz    .Lmlth_start
    addl  $MIND_TOOL_UNICODE_WORDS, %edx
.Lmlth_start:
.endif
    xorl  %ecx, %ecx
.Lmlth_check:
    movl  (%rdi,%rcx,4), %eax
    addl  $1024, %eax
    cmpl  $2048, %eax
    ja    .Lmrsl_bad
    incq  %rcx
    cmpq  %rdx, %rcx
    jb    .Lmlth_check
    movq  %rdi, %rsi
    leaq  ouro_mind_tool_heads(%rip), %rdi
    movl  %edx, %ecx
    rep movsl
    xorl  %eax, %eax
.if OURO_MIND_UTF8
    cmpq  $MIND_TOOL_EXT_WORDS, %rdx
    jne   .Lmlth_done
    movl  $MIND_TOOL_UNICODE_WORDS, %ecx
    rep stosl
.Lmlth_done:
.endif
    ret

# Enable the head once, starting from the current language head.
.globl ouro_mind_enable_dialogue_head
ouro_mind_enable_dialogue_head:
    cmpb  $0, ouro_mind_dialogue_enabled(%rip)
    jne   .Lmed_done
    leaq  ouro_mind_w_lm(%rip), %rsi
    jmp   ouro_mind_install_dialogue_head
.Lmed_done:
    ret

# rdi=serialized dialogue head, returns 0 or -1.
.globl ouro_mind_load_dialogue_head
ouro_mind_load_dialogue_head:
    xorl  %ecx, %ecx
.Lmld_check:
    movl  (%rdi,%rcx,4), %eax
    addl  $1024, %eax
    cmpl  $2048, %eax
    ja    .Lmld_invalid
    incq  %rcx
    cmpq  $MIND_HEAD_WORDS, %rcx
    jb    .Lmld_check
    movq  %rdi, %rsi
    jmp   ouro_mind_install_dialogue_head
.Lmld_invalid:
    movq  $-1, %rax
    ret

ouro_mind_install_dialogue_head:
    leaq  ouro_mind_dialogue_weights(%rip), %rdi
    movl  $MIND_HEAD_WORDS, %ecx
    rep movsl
    movb  $1, ouro_mind_dialogue_enabled(%rip)
    xorl  %eax, %eax
    ret

# ouro_mind_load_language(rdi=path) -> rax = 0 on success, -1 on failure
.globl ouro_mind_load_language
ouro_mind_load_language:
    pushq %rbx
    pushq %r12
    subq  $(LANG_ARCH_BYTES + 8), %rsp

    xorl  %esi, %esi             # O_RDONLY
    movl  $LANG_SYS_OPEN, %eax
    syscall
    testq %rax, %rax
    js    .Llang_load_error
    movq  %rax, %rbx
    xorq  %r12, %r12

.Llang_load_read:
    movq  %rbx, %rdi
    leaq  (%rsp,%r12), %rsi
    movq  $(LANG_ARCH_BYTES + 1), %rdx
    subq  %r12, %rdx
    movl  $LANG_SYS_READ, %eax
    syscall
    cmpq  $-4, %rax              # EINTR
    je    .Llang_load_read
    testq %rax, %rax
    js    .Llang_load_close_error
    jz    .Llang_load_eof
    addq  %rax, %r12
    cmpq  $LANG_ARCH_BYTES, %r12
    jbe   .Llang_load_read
.Llang_load_close_error:
    movq  $-1, %r12
.Llang_load_eof:
    movq  %rbx, %rdi
    movl  $LANG_SYS_CLOSE, %eax
    syscall
    cmpq  $LANG_BYTES, %r12
    jl    .Llang_load_error
    cmpl  $LANG_MAGIC, 0(%rsp)
    jne   .Llang_load_error
    # Version 1 uses the original ReLU/Vanilla/shift-6 genome.
    movl  $0x01060000, %r8d
    cmpq  $LANG_BYTES, %r12
    jne   .Llang_load_arch
    cmpl  $LANG_VERSION, 4(%rsp)
    jne   .Llang_load_error
    jmp   .Llang_load_weights
.Llang_load_arch:
    cmpq  $LANG_ARCH_BYTES, %r12
    jne   .Llang_load_error
    cmpl  $LANG_ARCH_VERSION, 4(%rsp)
    jne   .Llang_load_error
    leaq  LANG_BYTES(%rsp), %rsi
    cmpb  $1, 0(%rsi)           # ReLU or ClampTanh
    ja    .Llang_load_error
    cmpb  $3, 1(%rsi)           # supported recurrent topologies
    ja    .Llang_load_error
    movzbl 2(%rsi), %eax
    subl  $5, %eax
    cmpl  $2, %eax              # norm shift 5 through 7
    ja    .Llang_load_error
    cmpb  $1, 3(%rsi)
    jne   .Llang_load_error
    cmpl  $0, 4(%rsi)
    jne   .Llang_load_error
    movq  (%rsi), %r8

.Llang_load_weights:
    # Validate the entire file before replacing any weights.
    leaq  8(%rsp), %rsi
    xorl  %ecx, %ecx
.Llang_load_check:
    movl  (%rsi,%rcx,4), %eax
    addl  $1024, %eax
    cmpl  $2048, %eax
    ja    .Llang_load_error
    incq  %rcx
    cmpq  $LANG_WORDS, %rcx
    jb    .Llang_load_check

    leaq  ouro_mind_w_emb(%rip), %rdi
    movl  $(MIND_VOCAB * MIND_HID), %ecx
    rep movsl
    leaq  ouro_mind_w_rec(%rip), %rdi
    movl  $(MIND_HID * MIND_HID), %ecx
    rep movsl
    leaq  ouro_mind_w_lm(%rip), %rdi
    movl  $(MIND_HID * MIND_VOCAB), %ecx
    rep movsl
    leaq  ouro_mind_b_lm(%rip), %rdi
    movl  $MIND_VOCAB, %ecx
    rep movsl
    movq  %r8, ouro_mind_arch_genome(%rip)
    xorl  %eax, %eax
    jmp   .Llang_load_done
.Llang_load_error:
    movq  $-1, %rax
.Llang_load_done:
    addq  $(LANG_ARCH_BYTES + 8), %rsp
    popq  %r12
    popq  %rbx
    ret

# ouro_mind_complete_language(rdi=prefix) -> rax = NUL-terminated suffix
.globl ouro_mind_complete_language
ouro_mind_complete_language:
    pushq %rbx
    pushq %r12
    pushq %r13
    movq  %rdi, %r12
    call  ouro_mind_reset_state
    xorl  %edi, %edi             # sentence boundary token
    call  ouro_active_mind_step
.Llang_prefix:
    movzbl (%r12), %edi
    testl %edi, %edi
    jz    .Llang_generate
    call  ouro_char_to_tok
    movq  %rax, %rdi
    call  ouro_active_mind_step
    incq  %r12
    jmp   .Llang_prefix

.Llang_generate:
    leaq  ouro_mind_reply_buf(%rip), %r12
    movl  $MIND_MAX_STEPS, %r13d
.Llang_next:
    call  ouro_mind_predict_text
    movl  %eax, %ebx
    testl %ebx, %ebx
    jz    .Llang_done
    movq  %rbx, %rdi
    call  ouro_tok_to_char
    movb  %al, (%r12)
    incq  %r12
    movq  %rbx, %rdi
    call  ouro_active_mind_step
    decq  %r13
    jnz   .Llang_next
.Llang_done:
    movb  $0, (%r12)
    leaq  ouro_mind_reply_buf(%rip), %rax
    popq  %r13
    popq  %r12
    popq  %rbx
    ret

# =============================================================================
# ouro_mind_extract_nums(rdi=cstr) — Extracts up to 2 unsigned integers from
# input text into ou_mind_arg0 / ou_mind_arg1 (used when model calls a tool).
# =============================================================================
ouro_mind_extract_nums:
    movq  $0, ou_mind_arg0(%rip)
    movq  $0, ou_mind_arg1(%rip)
    xorq  %r8, %r8              # count of numbers extracted (0..2)
.Lmen_scan:
    movzbl (%rdi), %eax
    testb %al, %al
    jz    .Lmen_done
    cmpb  $'0', %al
    jb    .Lmen_next
    cmpb  $'9', %al
    ja    .Lmen_next
    # Parse number
    xorq  %rcx, %rcx
.Lmen_dig:
    movzbl (%rdi), %eax
    cmpb  $'0', %al
    jb    .Lmen_endnum
    cmpb  $'9', %al
    ja    .Lmen_endnum
    subq  $'0', %rax
    imulq $10, %rcx
    addq  %rax, %rcx
    incq  %rdi
    jmp   .Lmen_dig
.Lmen_endnum:
    testq %r8, %r8
    jnz   .Lmen_n1
    movq  %rcx, ou_mind_arg0(%rip)
    incq  %r8
    jmp   .Lmen_scan
.Lmen_n1:
    movq  %rcx, ou_mind_arg1(%rip)
    jmp   .Lmen_done
.Lmen_next:
    incq  %rdi
    jmp   .Lmen_scan
.Lmen_done:
    ret

# =============================================================================
# ouro_mind_exec_tool(rdi=tool_tok 42..47) -> rax = result u64
# Also populates ou_mind_fb_vec[0..7] so the model perceives tool execution!
# =============================================================================
ouro_mind_exec_tool:
    pushq %rbx
    subq  $MIND_TOOL_BASE, %rdi # 0..5
    movq  %rdi, ouro_mind_last_tool_id(%rip)
    movq  ou_mind_arg0(%rip), %rax
    movq  %rax, ouro_mind_last_tool_arg0(%rip)
    movq  ou_mind_arg1(%rip), %rax
    movq  %rax, ouro_mind_last_tool_arg1(%rip)

    testq %rdi, %rdi
    je    .Lmet_jit
    cmpq  $1, %rdi
    je    .Lmet_add
    cmpq  $2, %rdi
    je    .Lmet_mul
    cmpq  $3, %rdi
    je    .Lmet_store
    cmpq  $4, %rdi
    je    .Lmet_load

    # 5: TOOL_INTROSPECT -> returns current generation count
    movq  ouro_total_gens(%rip), %rax
    jmp   .Lmet_record

.Lmet_jit:
    # 0: TOOL_JIT_EVAL -> invokes live .text-hotplugged ouro_active_solver(arg0)!
    movq  ou_mind_arg0(%rip), %rdi
    call  ouro_active_solver
    jmp   .Lmet_record

.Lmet_add:
    movq  ou_mind_arg0(%rip), %rax
    addq  ou_mind_arg1(%rip), %rax
    jmp   .Lmet_record

.Lmet_mul:
    movq  ou_mind_arg0(%rip), %rax
    imulq ou_mind_arg1(%rip), %rax
    jmp   .Lmet_record

.Lmet_store:
    movq  ou_mind_arg0(%rip), %rcx
    andq  $7, %rcx
    movq  ou_mind_arg1(%rip), %rax
    leaq  ouro_mind_scratch(%rip), %rdx
    movq  %rax, (%rdx,%rcx,8)
    jmp   .Lmet_record

.Lmet_load:
    movq  ou_mind_arg0(%rip), %rcx
    andq  $7, %rcx
    leaq  ouro_mind_scratch(%rip), %rdx
    movq  (%rdx,%rcx,8), %rax

.Lmet_record:
    movq  %rax, ou_mind_last_tool_res(%rip)
    movq  %rax, ouro_mind_last_tool_out(%rip)
    movq  $1, ou_mind_has_tool_res(%rip)

    # Encode tool execution feedback into ou_mind_fb_vec[0..7]
    leaq  ou_mind_fb_vec(%rip), %rcx
    movl  $64, 0(%rcx)          # tool_called flag
    movq  ouro_mind_last_tool_id(%rip), %rdx
    incq  %rdx
    shlq  $4, %rdx
    movl  %edx, 4(%rcx)         # tool id signature
    popcntq %rax, %rdx
    shlq  $1, %rdx
    movl  %edx, 8(%rcx)         # result popcount
    movq  %rax, %rdx
    andq  $63, %rdx
    movl  %edx, 12(%rcx)        # low 6 bits
    movq  %rax, %rdx
    shrq  $6, %rdx
    andq  $63, %rdx
    movl  %edx, 16(%rcx)
    movl  $32, 20(%rcx)
    movl  $-32, 24(%rcx)
    movl  $48, 28(%rcx)

    popq  %rbx
    ret

# =============================================================================
# ouro_mind_reset_state() — Clears hidden state h and tool feedback
# =============================================================================
.globl ouro_mind_reset_state
ouro_mind_reset_state:
    leaq  ou_mind_h(%rip), %rdi
    xorq  %rcx, %rcx
.Lmrs_l:
    cmpq  $MIND_HID, %rcx
    jae   .Lmrs_d
    movl  $0, (%rdi,%rcx,4)
    incq  %rcx
    jmp   .Lmrs_l
.Lmrs_d:
    cmpb  $MIND_PROMPT_MEAN, ouro_mind_arch_genome+MIND_PROMPT_MODE_OFFSET(%rip)
    jne   .Lmrs_tools
    movq  $0, ou_mind_prompt_count(%rip)
    leaq  ou_mind_prompt_sum(%rip), %rdi
    xorl  %eax, %eax
    movl  $MIND_HID, %ecx
    rep stosq
.Lmrs_tools:
    movq  $0, ou_mind_has_tool_res(%rip)
    movq  $0, ou_mind_last_tool_res(%rip)
    movq  $-1, ouro_mind_last_tool_id(%rip)
    movq  $0, ouro_mind_last_tool_out(%rip)
    ret

# =============================================================================
# ouro_mind_encode_prompt(rdi=cstr, rsi=0 candidate, 1 active, 2 record active)
# Feeds every character of the input prompt through the recurrent mind!
# =============================================================================
.globl ouro_mind_encode_prompt
ouro_mind_encode_prompt:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq  $8, %rsp
    movq  %rdi, %r12            # cstr
    movq  %rsi, %r13            # Encoder transition mode
    xorl  %r14d, %r14d
    xorl  %r15d, %r15d
    # Keep the recurrent state at the start of the last serialized user turn.
    movzbl (%r12), %eax
    cmpb  $'u', %al
    je    .Lmep_role
    cmpb  $'a', %al
    jne   .Lmep_reset
.Lmep_role:
    cmpb  $':', 1(%r12)
    jne   .Lmep_reset
    cmpb  $32, 2(%r12)
    jne   .Lmep_reset
    movl  %eax, %r8d             # role of the line being scanned
    xorl  %r9d, %r9d             # last completed user line
    movq  %r12, %rcx
.Lmep_find_current:
    movzbl (%rcx), %eax
    testb %al, %al
    jz    .Lmep_reset
    cmpb  $10, %al
    jne   .Lmep_find_next
    cmpb  $'u', %r8b
    cmoveq %rcx, %r9
    movzbl 1(%rcx), %eax
    cmpb  $'u', %al
    je    .Lmep_check_marker
    cmpb  $'a', %al
    jne   .Lmep_find_next
.Lmep_check_marker:
    cmpb  $':', 2(%rcx)
    jne   .Lmep_find_next
    cmpb  $32, 3(%rcx)
    jne   .Lmep_find_next
    movl  %eax, %r8d
    cmpb  $'u', %al
    jne   .Lmep_find_next
    movq  %rcx, %r14
    movq  %r9, %r15
.Lmep_find_next:
    incq  %rcx
    jmp   .Lmep_find_current
.Lmep_reset:
    call  ouro_mind_reset_state
    movq  %r12, %rdi
    call  ouro_mind_extract_nums

.Lmep_l:
    cmpq  %r15, %r12
    jne   .Lmep_snapshot
    leaq  ou_mind_h(%rip), %rsi
    leaq  ou_mind_previous_user(%rip), %rdi
    movl  $MIND_HID, %ecx
    rep movsl
.Lmep_snapshot:
    cmpq  %r14, %r12
    jne   .Lmep_token
    leaq  ou_mind_h(%rip), %rsi
    leaq  ou_mind_history(%rip), %rdi
    movl  $MIND_HID, %ecx
    rep movsl
.Lmep_token:
    movzbl (%r12), %edi
    testb %dil, %dil
    jz    .Lmep_d
    call  ouro_char_to_tok
    movq  %rax, %rdi
    testq %r13, %r13
    jz    .Lmep_cand
    cmpq  $2, %r13
    je    .Lmep_record
    call  ouro_mind_trial_step
    jmp   .Lmep_nx
.Lmep_record:
    movq  %r13, %rsi
    call  ouro_text_feed
    jmp   .Lmep_nx
.Lmep_cand:
    leaq  ou_mind_arch_cand(%rip), %rsi
    xorq  %rdx, %rdx
    call  ouro_mind_step_compiled
.Lmep_nx:
    call  ouro_mind_observe_prompt
    incq  %r12
    jmp   .Lmep_l
.Lmep_d:
    testq %r14, %r14
    jz    .Lmep_return
    leaq  ou_mind_history(%rip), %rsi
    leaq  ou_mind_h(%rip), %rdi
    xorl  %ecx, %ecx
.Lmep_residual:
    movl  (%rsi,%rcx,4), %eax
    sarl  $2, %eax
    addl  %eax, (%rdi,%rcx,4)
    incq  %rcx
    cmpq  $MIND_HID, %rcx
    jb    .Lmep_residual
    testq %r15, %r15
    jz    .Lmep_return
    cmpq  %r14, %r15
    je    .Lmep_return
    leaq  ou_mind_previous_user(%rip), %rsi
    xorl  %ecx, %ecx
.Lmep_user_residual:
    movl  (%rsi,%rcx,4), %eax
    sarl  $1, %eax
    addl  %eax, (%rdi,%rcx,4)
    incq  %rcx
    cmpq  $MIND_HID, %rcx
    jb    .Lmep_user_residual
.Lmep_return:
    addq  $8, %rsp
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    ret

# ouro_mind_predict_text() -> rax = highest scoring text token or EOS
.globl ouro_mind_predict_text
ouro_mind_predict_text:
    subq  $8, %rsp
    call  ouro_mind_compute_logits
    addq  $8, %rsp
    # Select only text or EOS. Tool tokens are outside this vocabulary.
    leaq  ouro_mind_logits(%rip), %rsi
    xorl  %r8d, %r8d
    movl  (%rsi), %edx
    movl  $1, %ecx
.Lmpt_argmax:
    movl  (%rsi,%rcx,4), %eax
    cmpl  %edx, %eax
    cmovgl %ecx, %r8d
    cmovgl %eax, %edx
    incq  %rcx
    cmpq  $MIND_RES_TOK, %rcx
    jb    .Lmpt_argmax
    movl  %r8d, %eax
    ret

# Append u64 decimal to rdi -> returns updated rdi in rax
ouro_mind_app_u64:
    pushq %rbx
    movq  %rdi, %r8
    movq  %rsi, %rax
    testq %rax, %rax
    jnz   .Lmau_c
    movb  $'0', (%r8)
    leaq  1(%r8), %rax
    popq  %rbx
    ret
.Lmau_c:
    leaq  ou_mind_num_tmp(%rip), %r9
    xorq  %rcx, %rcx
    movq  $10, %rbx
.Lmau_div:
    xorq  %rdx, %rdx
    divq  %rbx
    addb  $'0', %dl
    movb  %dl, (%r9,%rcx,1)
    incq  %rcx
    testq %rax, %rax
    jnz   .Lmau_div
    xorq  %r10, %r10
.Lmau_rev:
    testq %rcx, %rcx
    jz    .Lmau_d
    decq  %rcx
    movzbl (%r9,%rcx,1), %eax
    movb  %al, (%r8,%r10,1)
    incq  %r10
    jmp   .Lmau_rev
.Lmau_d:
    leaq  (%r8,%r10,1), %rax
    popq  %rbx
    ret

# =============================================================================
# ouro_mind_infer(rdi=prompt_cstr) -> rax = reply_len
# Runs the live, learnable, .text-hotplugged autoregressive language + tool
# model end-to-end! Writes NUL-terminated text to ouro_mind_reply_buf.
# =============================================================================
.globl ouro_mind_infer
ouro_mind_infer:
    movq  %rdi, %rsi
    xorl  %edx, %edx
    xorl  %ecx, %ecx
    xorl  %r8d, %r8d
    jmp   ouro_mind_infer_context

# rdi=serialized prompt. Return -1 if the reply requires a tool or never ends.
.globl ouro_mind_infer_scored
ouro_mind_infer_scored:
    xorl  %r11d, %r11d
    jmp   .Lmi_scored_setup

# rdi=prompt, rsi=decoder step, rdx=zero-based rank among text tokens.
.globl ouro_mind_infer_alternate
ouro_mind_infer_alternate:
    movq  %rsi, %r10
    movq  %rdx, %r11
.Lmi_scored_setup:
    movq  %rdi, %rsi
    xorl  %edx, %edx
    xorl  %ecx, %ecx
    movl  $(MIND_REPLY_MAX+1), %r8d
    movl  $1, %r9d
    jmp   .Lmi_decode_reply

# rdi=prompt, rsi=evidence, rdx=evidence length. Score without invoking tools.
.globl ouro_mind_infer_evidence_scored
ouro_mind_infer_evidence_scored:
    movq  %rdx, %rcx
    movq  %rsi, %rdx
    movq  %rdi, %rsi
    movl  $(MIND_REPLY_MAX+1), %r8d
    movl  $2, %r9d
    xorl  %r11d, %r11d
    jmp   .Lmi_decode_reply

# rdi=context, rsi=current text, rdx=evidence, rcx=evidence bytes, r8=step limit (0=default).
.globl ouro_mind_infer_context
ouro_mind_infer_context:
    xorl  %r9d, %r9d
    xorl  %r11d, %r11d
.Lmi_decode_reply:
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15

    subq  $48, %rsp
    movq  %r10, 32(%rsp)
    movq  %r11, 40(%rsp)
    movq  %rdx, 0(%rsp)
    movq  %rcx, 8(%rsp)
    cmpq  %rsi, %rdi
    setne 16(%rsp)
    movb  %r9b, 17(%rsp)
    movb  $0, 18(%rsp)
.if OURO_MIND_UTF8
    movl  $0, 19(%rsp)          # remaining bytes, allowed range, partial length
.endif
    movl  $MIND_CHAT_STEPS, %eax
    testq %r8, %r8
    cmovzq %rax, %r8
    movq  %r8, 24(%rsp)

    movq  %rsi, %rbx
    movq  $1, %rsi
    call  ouro_mind_encode_prompt
    movq  %rbx, %rdi
    call  ouro_mind_extract_nums
    call  ouro_mind_begin_reply

    leaq  ouro_mind_reply_buf(%rip), %r12   # dst ptr
    xorq  %r13, %r13                        # step counter
    xorq  %r14, %r14                        # tool calls used (cap 2)

.Lmi_gen:
    cmpq  24(%rsp), %r13
    jae   .Lmi_fin

    call  ouro_mind_compute_dialogue_logits
.if OURO_MIND_UTF8
    leaq  19(%rsp), %rdi
    call  mind_utf8_mask_logits
    cmpq  $0, 8(%rsp)
    jne   .Lmi_utf8_rank
    cmpq  $0, ou_mind_has_tool_res(%rip)
    jne   .Lmi_utf8_rank
    movl  $-2147483648, ouro_mind_logits+MIND_RES_TOK*4(%rip)
.Lmi_utf8_rank:
    xorl  %edi, %edi
    movl  $MIND_VOCAB, %r11d
    call  mind_rank_logits
.endif
    movq  %rax, %r15            # predicted token
    movq  40(%rsp), %rdi
    testq %rdi, %rdi
    jz    .Lmi_decision
    cmpq  32(%rsp), %r13
    jne   .Lmi_decision
    call  ouro_mind_text_rank
    movq  %rax, %r15
.Lmi_decision:

    # EOS -> stop speaking
    testq %r15, %r15
    jz    .Lmi_eos

    cmpb  $0, 17(%rsp)
    je    .Lmi_check_tool
    cmpq  $MIND_RES_TOK, %r15
    jb    .Lmi_speak
    jne   .Lmi_fin
    cmpb  $2, 17(%rsp)
    jne   .Lmi_fin
    cmpq  $0, 8(%rsp)
    je    .Lmi_fin
    jmp   .Lmi_speak
.Lmi_check_tool:

    # Tool-call token (42..47)?
    cmpq  $MIND_TOOL_BASE, %r15
    jb    .Lmi_speak

    # Execute the chosen tool (max 2 tool calls per turn to prevent infinite loops)
    cmpq  $2, %r14
    jae   .Lmi_fin
    incq  %r14
    movq  %r15, %rdi
    call  ouro_mind_exec_tool

    # Feed the tool token + feedback back into the recurrent mind!
    movq  %r15, %rdi
    call  ouro_active_mind_step
    call  ouro_mind_keep_prompt
    incq  %r13
    jmp   .Lmi_gen

.Lmi_speak:
    leaq  ouro_mind_reply_buf+255(%rip), %rax
    subq  %r12, %rax
    jbe   .Lmi_fin
    cmpq  $MIND_RES_TOK, %r15
    jne   .Lmi_char
    # Prefer a built-in tool run this turn; otherwise the token can copy supplied evidence.
    cmpq  $0, ou_mind_has_tool_res(%rip)
    jne   .Lmi_numeric
    movq  8(%rsp), %rcx
    testq %rcx, %rcx
    jnz   .Lmi_copy
    cmpb  $0, 16(%rsp)
    jne   .Lmi_fin
    jmp   .Lmi_numeric
.Lmi_copy:
    cmpq  %rcx, %rax
    jb    .Lmi_fin
.if OURO_MIND_UTF8
    movq  0(%rsp), %rdi
    movq  %rcx, %rsi
    call  ouro_utf8_text_prefix
    movq  %rax, %rcx
.endif
    movq  0(%rsp), %rsi
    movq  %r12, %rdi
    rep movsb
    movq  %rdi, %r12
    jmp   .Lmi_step_next
.Lmi_numeric:
    cmpq  $20, %rax             # maximum decimal length of a u64
    jb    .Lmi_fin
    movq  %r12, %rdi
    movq  ou_mind_last_tool_res(%rip), %rsi
    call  ouro_mind_app_u64
    movq  %rax, %r12
    jmp   .Lmi_step_next

.Lmi_char:
    movq  %r15, %rdi
    call  ouro_tok_to_char
    movb  %al, (%r12)
    incq  %r12
.if OURO_MIND_UTF8
    movzbl %al, %esi
    leaq  19(%rsp), %rdi
    call  mind_utf8_append
.endif

.Lmi_step_next:
    # Autoregressively feed emitted token back into the mind
    movq  %r15, %rdi
    call  ouro_mind_trial_step
    call  ouro_mind_keep_prompt
    incq  %r13
    jmp   .Lmi_gen

.Lmi_eos:
    movb  $1, 18(%rsp)
.Lmi_fin:
.if OURO_MIND_UTF8
    movzbl 22(%rsp), %eax
    subq  %rax, %r12             # Keep only complete code points at the output limit.
.endif
    movb  $0, (%r12)
    leaq  ouro_mind_reply_buf(%rip), %rax
    subq  %rax, %r12
    movq  %r12, ouro_mind_reply_len(%rip)
    movq  %r12, %rax
    cmpb  $0, 17(%rsp)
    je    .Lmi_return
    cmpb  $0, 18(%rsp)
    jne   .Lmi_return
    movq  $-1, %rax
.Lmi_return:

    addq  $48, %rsp
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
    ret

# Select a ranked token from the current text logits. Equal logits retain
# the ordinary decoder's lower-token-ID preference.
ouro_mind_text_rank:
    movl  $MIND_RES_TOK, %r11d
mind_rank_logits:
    leaq  ouro_mind_logits(%rip), %rsi
    movq  $0x80000000, %r8       # Strict upper bound for signed 32-bit logits
    movq  $-1, %r9
.Lmtr_rank:
    movq  $-2147483649, %rdx
    movq  %r11, %r10
    xorl  %ecx, %ecx
.Lmtr_scan:
    movslq (%rsi,%rcx,4), %rax
    cmpq  %r8, %rax
    jg    .Lmtr_rank_next
    jl    .Lmtr_rank_fit
    cmpq  %r9, %rcx
    jbe   .Lmtr_rank_next
.Lmtr_rank_fit:
    cmpq  %rdx, %rax
    jle   .Lmtr_rank_next
    movq  %rax, %rdx
    movq  %rcx, %r10
.Lmtr_rank_next:
    incq  %rcx
    cmpq  %r11, %rcx
    jb    .Lmtr_scan
    movq  %rdx, %r8
    movq  %r10, %r9
    decq  %rdi
    jns   .Lmtr_rank
    movq  %r10, %rax
    ret

.if OURO_MIND_UTF8
# rdi points to the UTF-8 decoder state. Mask tokens that cannot extend it.
mind_utf8_mask_logits:
    leaq  ouro_mind_logits(%rip), %rsi
    movl  $-2147483648, %eax
    cmpb  $0, (%rdi)
    jne   .Lmuml_continuation
    leaq  MIND_ASCII_TOKENS*4(%rsi), %rdi
    movl  $(0xc2 - MIND_UTF8_FIRST), %ecx
    rep stosl                    # Continuation bytes and overlong lead bytes.
    ret
.Lmuml_continuation:
    movzbl 1(%rdi), %ecx
    movzbl 2(%rdi), %edx
    addl  $MIND_UTF8_TOKEN_BIAS, %ecx
    addl  $(MIND_UTF8_TOKEN_BIAS+1), %edx
    movq  %rsi, %rdi
    rep stosl
    leaq  (%rsi,%rdx,4), %rdi
    movl  $MIND_VOCAB, %ecx
    subl  %edx, %ecx
    rep stosl
    ret
.endif

# rdi=decoder state, sil=one byte from the legal token set.
mind_utf8_append:
    cmpb  $0, (%rdi)
    jne   .Lmua_continuation
    cmpb  $0x80, %sil
    jb    .Lmua_done
    movb  $1, 3(%rdi)
    movb  $1, (%rdi)
    movw  $0xbf80, 1(%rdi)
    cmpb  $0xe0, %sil
    jb    .Lmua_done
    incb  (%rdi)
    cmpb  $0xe0, %sil
    je    .Lmua_three_low
    cmpb  $0xed, %sil
    je    .Lmua_three_high
    cmpb  $0xf0, %sil
    jb    .Lmua_done
    incb  (%rdi)
    cmpb  $0xf0, %sil
    je    .Lmua_four_low
    cmpb  $0xf4, %sil
    jne   .Lmua_done
    movb  $0x8f, 2(%rdi)
    ret
.Lmua_three_low:
    movb  $0xa0, 1(%rdi)
    ret
.Lmua_three_high:
    movb  $0x9f, 2(%rdi)
    ret
.Lmua_four_low:
    movb  $0x90, 1(%rdi)
    ret
.Lmua_continuation:
    movw  $0xbf80, 1(%rdi)
    incb  3(%rdi)
    decb  (%rdi)
    jne   .Lmua_done
    movb  $0, 3(%rdi)
.Lmua_done:
    ret

# Return the length of the valid text prefix in a bounded evidence buffer.
.globl ouro_utf8_text_prefix
ouro_utf8_text_prefix:
    subq  $8, %rsp
    movl  $0, (%rsp)
    movq  %rdi, %r8
    movq  %rsi, %r9
    xorl  %edx, %edx
.Lmup_byte:
    cmpq  %r9, %rdx
    jae   .Lmup_done
    movzbl (%r8,%rdx,1), %esi
    cmpb  $0, (%rsp)
    jne   .Lmup_continuation
    testb %sil, %sil
    jz    .Lmup_done
    cmpb  $0x80, %sil
    jb    .Lmup_accept
    cmpb  $0xc2, %sil
    jb    .Lmup_done
    cmpb  $MIND_UTF8_LAST, %sil
    ja    .Lmup_done
    jmp   .Lmup_accept
.Lmup_continuation:
    cmpb  1(%rsp), %sil
    jb    .Lmup_done
    cmpb  2(%rsp), %sil
    ja    .Lmup_done
.Lmup_accept:
    movq  %rsp, %rdi
    call  mind_utf8_append
    incq  %rdx
    jmp   .Lmup_byte
.Lmup_done:
    movzbl 3(%rsp), %eax
    subq  %rax, %rdx
    movq  %rdx, %rax
    addq  $8, %rsp
    ret

# Accumulate every encoder state when mean pooling is enabled.
.globl ouro_mind_observe_prompt
ouro_mind_observe_prompt:
    cmpb  $MIND_PROMPT_MEAN, ouro_mind_arch_genome+MIND_PROMPT_MODE_OFFSET(%rip)
    jne   .Lmo_done
    incq  ou_mind_prompt_count(%rip)
    leaq  ou_mind_h(%rip), %rsi
    leaq  ou_mind_prompt_sum(%rip), %rdi
    xorl  %ecx, %ecx
.Lmo_unit:
    movslq (%rsi,%rcx,4), %rax
    addq  %rax, (%rdi,%rcx,8)
    incq  %rcx
    cmpq  $MIND_HID, %rcx
    jb    .Lmo_unit
.Lmo_done:
    ret

# The prompt vector acts as a fixed input during truncated backprop.
.globl ouro_mind_begin_reply
ouro_mind_begin_reply:
    movzbl ouro_mind_arch_genome+MIND_PROMPT_MODE_OFFSET(%rip), %eax
    testl %eax, %eax
    je    .Lmbr_done
    cmpl  $MIND_PROMPT_MEAN, %eax
    je    .Lmbr_mean
    leaq  ou_mind_h(%rip), %rsi
    leaq  ou_mind_reply_prompt(%rip), %rdi
    movl  $MIND_HID, %ecx
    rep movsl
.Lmbr_done:
    ret
.Lmbr_mean:
    movq  ou_mind_prompt_count(%rip), %r8
    testq %r8, %r8
    jnz   .Lmbr_reduce
    leaq  ou_mind_reply_prompt(%rip), %rdi
    xorl  %eax, %eax
    movl  $MIND_HID, %ecx
    rep stosl
    ret
.Lmbr_reduce:
    leaq  ou_mind_prompt_sum(%rip), %rsi
    leaq  ou_mind_reply_prompt(%rip), %rdi
    xorl  %ecx, %ecx
.Lmbr_unit:
    movq  (%rsi,%rcx,8), %rax
    cqto
    idivq %r8
    movl  %eax, (%rdi,%rcx,4)
    incq  %rcx
    cmpq  $MIND_HID, %rcx
    jb    .Lmbr_unit
    jmp   ouro_mind_keep_prompt

.globl ouro_mind_keep_prompt
ouro_mind_keep_prompt:
    cmpb  $0, ouro_mind_arch_genome+MIND_PROMPT_MODE_OFFSET(%rip)
    je    .Lmkp_done
    leaq  ou_mind_reply_prompt(%rip), %rsi
    leaq  ou_mind_h(%rip), %rdi
    xorl  %ecx, %ecx
.Lmkp_unit:
    movl  (%rsi,%rcx,4), %eax
    sarl  $1, %eax
    addl  %eax, (%rdi,%rcx,4)
    incq  %rcx
    cmpq  $MIND_HID, %rcx
    jb    .Lmkp_unit
.Lmkp_done:
    ret

# rdi=control prompt -> rax: 0 abstain, 1 read, 2 line count, 3 list
.globl ouro_mind_should_read
ouro_mind_should_read:
    subq  $1576, %rsp           # Aligned frame with space for the widest snapshot
    movq  $0, MIND_READ_SPLIT(%rsp)
    cmpl  $0, ou_mind_read_weights+(MIND_HID+1)*4(%rip)
    je    .Lmsr_encode
    movq  %rdi, %rsi
    movq  %rsp, %rdi
    movl  $(MIND_READ_PREFIX_BYTES-1), %ecx
    xorl  %r8d, %r8d
.Lmsr_mask:
    lodsb
    testb %al, %al
    jz    .Lmsr_mask_end
    cmpb  $96, %al
    jne   .Lmsr_unquoted
    cmpq  $0, MIND_READ_SPLIT(%rsp)
    jne   .Lmsr_toggle
    movq  %rdi, MIND_READ_SPLIT(%rsp)
.Lmsr_toggle:
    xorl  $1, %r8d
    movb  $32, %al
    jmp   .Lmsr_mask_write
.Lmsr_unquoted:
    testl %r8d, %r8d
    jnz   .Lmsr_mask
.Lmsr_mask_write:
    stosb
    decl  %ecx
    jnz   .Lmsr_mask
.Lmsr_mask_end:
    movb  $0, (%rdi)
    movq  %rsp, %rdi
    cmpl  $2, ou_mind_read_weights+(MIND_HID+1)*4(%rip)
    jne   .Lmsr_pair
    call  ouro_mind_tool_features
    movq  %rsp, %rdi
.Lmsr_pair:
    movq  MIND_READ_SPLIT(%rsp), %rax
    testq %rax, %rax
    jz    .Lmsr_encode
    # Pair the request lead-in with the ending so the decision sees both cues.
    movb  $0, (%rax)
    movl  $1, %esi
    call  ouro_mind_encode_prompt
    movq  MIND_READ_SPLIT(%rsp), %rax
    movb  $32, (%rax)
    leaq  ou_mind_h(%rip), %rsi
    leaq  MIND_READ_SNAPSHOT(%rsp), %rdi
    movl  $MIND_HID, %ecx
    rep movsl
    movq  %rsp, %rdi
.Lmsr_encode:
    movl  $1, %esi
    call  ouro_mind_encode_prompt
    cmpq  $0, MIND_READ_SPLIT(%rsp)
    je    .Lmsr_score
    leaq  ou_mind_h(%rip), %rdi
    leaq  MIND_READ_SNAPSHOT(%rsp), %rsi
    xorl  %ecx, %ecx
.Lmsr_mix:
    movl  (%rsi,%rcx,4), %eax
    movl  %eax, (%rdi,%rcx,4)
    incq  %rcx
    cmpq  $(MIND_HID/2), %rcx
    jb    .Lmsr_mix
.Lmsr_score:
    addq  $1576, %rsp
    jmp   ouro_mind_score_tool_actions

# Hash words and within-word trigrams from the path-masked prompt.
ouro_mind_tool_features:
.if OURO_MIND_UTF8
    pushq %r12
    movq  %rdi, %r12
.endif
    movq  %rdi, %r8
    leaq  ou_mind_tool_features(%rip), %rdi
    movl  $((MIND_TOOL_FEATURES+OURO_MIND_UTF8*MIND_TOOL_UNICODE_FEATURES)/8), %ecx
    xorl  %eax, %eax
    rep stosq
    leaq  ou_mind_tool_features(%rip), %rsi
    xorl  %r9d, %r9d              # Current word hash
    xorl  %r10d, %r10d            # Previous two letters
.Lmtf_byte:
    movzbl (%r8), %eax
    incq  %r8
    movl  %eax, %r11d
    orl   $32, %eax
    subl  $'a', %eax
    cmpl  $25, %eax
    ja    .Lmtf_boundary
    incq  %rax
    imull $31, %r9d, %r9d
    addl  %eax, %r9d
    testl $0xff00, %r10d
    jz    .Lmtf_track
    movl  %r10d, %edx
    shll  $8, %edx
    orl   %eax, %edx
    imull $0x9e3779b1, %edx, %edx
    shrl  $25, %edx
    movb  $1, (MIND_TOOL_FEATURES/2)(%rsi,%rdx,1)
.Lmtf_track:
    shll  $8, %r10d
    orl   %eax, %r10d
    andl  $0xffff, %r10d
    jmp   .Lmtf_byte
.Lmtf_boundary:
    testl %r10d, %r10d
    jz    .Lmtf_next
    imull $0x9e3779b1, %r9d, %r9d
    shrl  $25, %r9d
    movb  $1, (%rsi,%r9,1)
    xorl  %r9d, %r9d
    xorl  %r10d, %r10d
.Lmtf_next:
    testl %r11d, %r11d
    jnz   .Lmtf_byte
.if OURO_MIND_UTF8
    movq  %r12, %rdi
    popq  %r12
    jmp   mind_unicode_tool_features
.else
    ret
.endif

.if OURO_MIND_UTF8
# Add Unicode character and adjacent-character features to the masked prompt.
mind_unicode_tool_features:
    pushq %r12
    leaq  ou_mind_unicode_features(%rip), %r12
    xorl  %r9d, %r9d
.Lmutf_character:
    call  mind_utf8_scalar
    testl %eax, %eax
    jz    .Lmutf_done
    cmpl  $0x80, %eax
    jb    .Lmutf_boundary
    leal  -0x3000(%rax), %ecx    # CJK punctuation and ideographic space
    cmpl  $0x3f, %ecx
    jbe   .Lmutf_boundary
    leal  -0xff01(%rax), %ecx    # Common fullwidth punctuation
    cmpl  $0xe, %ecx
    jbe   .Lmutf_boundary
    imull $0x9e3779b1, %eax, %ecx
    shrl  $23, %ecx
    movb  $1, (%r12,%rcx,1)
    testl %r9d, %r9d
    jz    .Lmutf_track
    imull $0x9e3779b1, %r9d, %ecx
    xorl  %eax, %ecx
    imull $0x85ebca6b, %ecx, %ecx
    shrl  $22, %ecx
    movb  $1, MIND_TOOL_UNIGRAMS(%r12,%rcx,1)
.Lmutf_track:
    movl  %eax, %r9d
    jmp   .Lmutf_character
.Lmutf_boundary:
    xorl  %r9d, %r9d
    jmp   .Lmutf_character
.Lmutf_done:
    popq  %r12
    ret

# Read one scalar from a NUL-terminated prompt and advance rdi. Malformed input
# advances one byte and acts as a word boundary.
mind_utf8_scalar:
    movzbl (%rdi), %eax
    incq  %rdi
    cmpl  $0x80, %eax
    jb    .Lmusc_done
    cmpl  $0xc2, %eax
    jb    .Lmusc_invalid
    cmpl  $MIND_UTF8_LAST, %eax
    ja    .Lmusc_invalid
    movl  %eax, %edx
    movl  $1, %ecx
    andl  $0x1f, %eax
    cmpl  $0xe0, %edx
    jb    .Lmusc_decode
    incl  %ecx
    andl  $0xf, %eax
    cmpl  $0xf0, %edx
    jb    .Lmusc_decode
    incl  %ecx
    andl  $7, %eax
.Lmusc_decode:
    movq  %rdi, %r8
    movl  %ecx, %edx
.Lmusc_tail:
    movzbl (%r8), %esi
    subl  $0x80, %esi
    cmpl  $0x3f, %esi
    ja    .Lmusc_invalid
    shll  $6, %eax
    orl   %esi, %eax
    incq  %r8
    decl  %ecx
    jnz   .Lmusc_tail
    leaq  mind_utf8_min_scalar(%rip), %rcx
    cmpl  (%rcx,%rdx,4), %eax
    jb    .Lmusc_invalid
    cmpl  $0x10ffff, %eax
    ja    .Lmusc_invalid
    leal  -0xd800(%rax), %ecx
    cmpl  $0x7ff, %ecx
    jbe   .Lmusc_invalid
    movq  %r8, %rdi
.Lmusc_done:
    ret
.Lmusc_invalid:
    movl  $32, %eax
    ret
.endif

ouro_mind_score_tool_actions:
    pushq %rbx
    pushq %r12
    leaq  ou_mind_h(%rip), %r8
    leaq  ou_mind_read_weights(%rip), %r9
    leaq  ou_mind_tool_lex(%rip), %rbx
    leaq  ou_mind_tool_features(%rip), %r12
    movl  $1, %r10d
    xorl  %r11d, %r11d           # Best score, with zero as the abstention margin.
    xorl  %edi, %edi             # Best action
.Lmsr_action:
    movslq MIND_HID*4(%r9), %rdx
    shlq  $6, %rdx
    xorl  %ecx, %ecx
.Lmsr_dot:
    movslq (%r8,%rcx,4), %rax
    movslq (%r9,%rcx,4), %rsi
    imulq %rsi, %rax
    addq  %rax, %rdx
    incq  %rcx
    cmpq  $MIND_HID, %rcx
    jb    .Lmsr_dot
    cmpl  $2, ou_mind_read_weights+(MIND_HID+1)*4(%rip)
    jne   .Lmsr_rank
    xorl  %ecx, %ecx
.Lmsr_lex:
    cmpb  $0, (%r12,%rcx,1)
    je    .Lmsr_lex_next
    movslq (%rbx,%rcx,4), %rax
    shlq  $7, %rax
    addq  %rax, %rdx
.Lmsr_lex_next:
    incq  %rcx
    cmpq  $MIND_TOOL_FEATURES, %rcx
    jb    .Lmsr_lex
    addq  $(MIND_TOOL_FEATURES*4), %rbx
.if OURO_MIND_UTF8
    imulq $(MIND_TOOL_UNICODE_FEATURES*4), %r10, %rax
    leaq  ou_mind_tool_unicode-MIND_TOOL_UNICODE_FEATURES*4(%rip), %rsi
    addq  %rax, %rsi
    xorl  %ecx, %ecx
.Lmsr_unicode:
    cmpb  $0, MIND_TOOL_FEATURES(%r12,%rcx,1)
    je    .Lmsr_unicode_next
    movslq (%rsi,%rcx,4), %rax
    shlq  $8, %rax
    addq  %rax, %rdx
.Lmsr_unicode_next:
    incq  %rcx
    cmpq  $MIND_TOOL_UNICODE_FEATURES, %rcx
    jb    .Lmsr_unicode
.endif
.Lmsr_rank:
    cmpq  %r11, %rdx
    cmovgq %rdx, %r11
    cmovgq %r10, %rdi
    cmpl  $2, ou_mind_read_weights+(MIND_HID+1)*4(%rip)
    jne   .Lmsr_result
    addq  $MIND_READ_BYTES, %r9
    incq  %r10
    cmpq  $MIND_TOOL_CLASSES, %r10
    jbe   .Lmsr_action
.Lmsr_result:
    movq  %rdi, %rax
    popq  %r12
    popq  %rbx
    ret

# ouro_mind_teach_read(rdi=control prompt, rsi=target action)
# Update only the tool selector, using the current language model as a feature encoder.
.globl ouro_mind_teach_read
ouro_mind_teach_read:
    pushq %r12
    pushq %r13
    subq  $8, %rsp
    movq  %rsi, %r12
    cmpl  $0, ou_mind_read_weights+(MIND_HID+1)*4(%rip)
    jne   .Lmtr_predict
    movq  %rdi, %rdx
    leaq  ou_mind_read_weights(%rip), %rdi
    xorl  %eax, %eax
    movl  $(MIND_HID+1), %ecx
    rep stosl
    movl  $1, (%rdi)
    movq  %rdx, %rdi
.Lmtr_predict:
.if !OURO_MIND_UTF8
    cmpq  $1, %r12
    jbe   .Lmtr_score
.endif
    movl  $2, ou_mind_read_weights+(MIND_HID+1)*4(%rip)
.Lmtr_score:
    call  ouro_mind_should_read
    cmpq  %r12, %rax
    je    .Lmtr_done
    movq  %rax, %r13
    testq %r13, %r13
    jz    .Lmtr_positive
    movq  %r13, %rdi
    movl  $-1, %esi
    call  ouro_mind_update_tool_head
.Lmtr_positive:
    testq %r12, %r12
    jz    .Lmtr_done
    movq  %r12, %rdi
    movl  $1, %esi
    call  ouro_mind_update_tool_head
.Lmtr_done:
    addq  $8, %rsp
    popq  %r13
    popq  %r12
    ret

ouro_mind_update_tool_head:
    movl  %esi, %r10d
    leaq  ou_mind_h(%rip), %r8
    leaq  ou_mind_read_weights(%rip), %r9
    decq  %rdi
    movq  %rdi, %r11
    imulq $MIND_READ_BYTES, %rdi
    addq  %rdi, %r9
    movl  $512, %edi
    movl  $-512, %esi
    xorl  %ecx, %ecx
.Lmtr_weight:
    movl  (%r8,%rcx,4), %eax
    imull %r10d, %eax
    sarl  $3, %eax
    addl  (%r9,%rcx,4), %eax
    cmpl  %edi, %eax
    cmovgl %edi, %eax
    cmpl  %esi, %eax
    cmovll %esi, %eax
    movl  %eax, (%r9,%rcx,4)
    incq  %rcx
    cmpq  $MIND_HID, %rcx
    jb    .Lmtr_weight
    leal  (,%r10,4), %eax
    addl  MIND_HID*4(%r9), %eax
    cmpl  %edi, %eax
    cmovgl %edi, %eax
    cmpl  %esi, %eax
    cmovll %esi, %eax
    movl  %eax, MIND_HID*4(%r9)
    cmpl  $2, ou_mind_read_weights+(MIND_HID+1)*4(%rip)
    jne   .Lmtr_head_done
    imulq $(MIND_TOOL_FEATURES*4), %r11
    leaq  ou_mind_tool_lex(%rip), %r9
    addq  %r11, %r9
    leaq  ou_mind_tool_features(%rip), %r8
    shll  $2, %r10d
    xorl  %ecx, %ecx
.Lmtr_lex:
    cmpb  $0, (%r8,%rcx,1)
    je    .Lmtr_lex_next
    movl  (%r9,%rcx,4), %eax
    addl  %r10d, %eax
    cmpl  %edi, %eax
    cmovgl %edi, %eax
    cmpl  %esi, %eax
    cmovll %esi, %eax
    movl  %eax, (%r9,%rcx,4)
.Lmtr_lex_next:
    incq  %rcx
    cmpq  $MIND_TOOL_FEATURES, %rcx
    jb    .Lmtr_lex
.if OURO_MIND_UTF8
    imulq $(MIND_TOOL_UNICODE_FEATURES/MIND_TOOL_FEATURES), %r11
    leaq  ou_mind_tool_unicode(%rip), %r9
    addq  %r11, %r9
    leaq  ou_mind_unicode_features(%rip), %r8
    xorl  %ecx, %ecx
.Lmtr_unicode:
    cmpb  $0, (%r8,%rcx,1)
    je    .Lmtr_unicode_next
    movl  (%r9,%rcx,4), %eax
    addl  %r10d, %eax
    cmpl  %edi, %eax
    cmovgl %edi, %eax
    cmpl  %esi, %eax
    cmovll %esi, %eax
    movl  %eax, (%r9,%rcx,4)
.Lmtr_unicode_next:
    incq  %rcx
    cmpq  $MIND_TOOL_UNICODE_FEATURES, %rcx
    jb    .Lmtr_unicode
.endif
.Lmtr_head_done:
    ret

# =============================================================================
# ouro_mind_learn_pair(rdi=prompt_cstr, rsi=target_toks_ptr) -> rax = hits
# Online teacher-forced perceptron updates to the text readout and its bias.
# =============================================================================
ouro_mind_learn_pair:
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq  $32, %rsp
    movq  %rdi, 0(%rsp)         # prompt
    movq  %rsi, 8(%rsp)         # target_toks
    movq  $0, 16(%rsp)          # exact matches count

    movq  $1, %rsi
    call  ouro_mind_encode_prompt
    call  ouro_mind_begin_reply

    movq  8(%rsp), %r12         # target ptr
    xorq  %r13, %r13            # step
.Lmlp_step:
    cmpq  $12, %r13
    jae   .Lmlp_done
    movzbl (%r12,%r13,1), %r14d # target token y

    call  ouro_mind_compute_dialogue_logits
    movq  %rax, %r15            # predicted token y_hat

    cmpq  %r14, %r15
    jne   .Lmlp_upd
    incq  16(%rsp)
    jmp   .Lmlp_advance

.Lmlp_upd:
    call  ouro_mind_dialogue_head
    movq  %rax, %rdx
    movq  %r14, %rdi
    movq  %r15, %rsi
    call  ouro_mind_update_readout_at

.Lmlp_advance:
    # Stop after training EOS token
    testq %r14, %r14
    jz    .Lmlp_done

    # If target is a tool call, execute tool so feedback enters next state!
    cmpq  $MIND_TOOL_BASE, %r14
    jb    .Lmlp_feed
    movq  %r14, %rdi
    call  ouro_mind_exec_tool

.Lmlp_feed:
    movq  %r14, %rdi
    call  ouro_active_mind_step
    call  ouro_mind_keep_prompt
    incq  %r13
    jmp   .Lmlp_step

.Lmlp_done:
    movq  16(%rsp), %rax
    addq  $32, %rsp
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
    ret

# rdi=target token, rsi=predicted token, rdx=readout matrix followed by bias
.globl ouro_mind_update_readout_at
ouro_mind_update_readout_at:
    pushq %r14
    pushq %r15
    movq  %rdi, %r14
    movq  %rsi, %r15
    # Exact Perceptron / Online SGD update on W_lm & b_lm:
    #   W_lm[j, y]     += h[j] >> 4   (clamped [-512, 512])
    #   W_lm[j, y_hat] -= h[j] >> 4
    leaq  ou_mind_h(%rip), %rsi
    movq  %rdx, %rdi
    xorq  %rcx, %rcx
.Lmlp_uj:
    cmpq  $MIND_HID, %rcx
    jae   .Lmlp_ub
    movslq (%rsi,%rcx,4), %rdx
    sarq  $4, %rdx
    testq %rdx, %rdx
    jz    .Lmlp_ujn
    movq  %rcx, %r8
    imulq $MIND_VOCAB, %r8
    leaq  (%r8,%r14,1), %r9     # idx(j, y)
    movslq (%rdi,%r9,4), %rax
    addq  %rdx, %rax
    cmpq  $512, %rax
    jle   .Lmlp_u1
    movq  $512, %rax
.Lmlp_u1:
    cmpq  $-512, %rax
    jge   .Lmlp_u2
    movq  $-512, %rax
.Lmlp_u2:
    movl  %eax, (%rdi,%r9,4)

    leaq  (%r8,%r15,1), %r9     # idx(j, y_hat)
    movslq (%rdi,%r9,4), %rax
    subq  %rdx, %rax
    cmpq  $512, %rax
    jle   .Lmlp_u3
    movq  $512, %rax
.Lmlp_u3:
    cmpq  $-512, %rax
    jge   .Lmlp_u4
    movq  $-512, %rax
.Lmlp_u4:
    movl  %eax, (%rdi,%r9,4)
.Lmlp_ujn:
    incq  %rcx
    jmp   .Lmlp_uj

.Lmlp_ub:
    addq  $(MIND_HEAD_WEIGHTS*4), %rdi
    movl  (%rdi,%r14,4), %eax
    addl  $4, %eax
    cmpl  $128, %eax
    jle   .Lmlp_ub1
    movl  $128, %eax
.Lmlp_ub1:
    movl  %eax, (%rdi,%r14,4)

    movl  (%rdi,%r15,4), %eax
    subl  $4, %eax
    cmpl  $-128, %eax
    jge   .Lmlp_ub2
    movl  $-128, %eax
.Lmlp_ub2:
    movl  %eax, (%rdi,%r15,4)

    incq  ouro_mind_updates(%rip)
    popq  %r15
    popq  %r14
    ret

# =============================================================================
# ouro_mind_train_epoch() — Runs one full online learning pass over all 8
# speech + tool-use tasks and updates ouro_mind_accuracy (0..100).
# =============================================================================
.globl ouro_mind_train_epoch
ouro_mind_train_epoch:
    pushq %r12
    pushq %r13
    pushq %r14
    xorq  %r12, %r12            # task idx
    xorq  %r13, %r13            # total hits
    xorq  %r14, %r14            # total tokens
.Lmte_l:
    cmpq  $MIND_NUM_TASKS, %r12
    jae   .Lmte_acc
    leaq  mt_prompts(%rip), %rax
    movq  (%rax,%r12,8), %rdi
    leaq  mt_targets(%rip), %rax
    movq  (%rax,%r12,8), %rsi
    # Count target length (incl EOS)
    xorq  %rcx, %rcx
.Lmte_len:
    cmpb  $0, (%rsi,%rcx,1)
    je    .Lmte_l1
    incq  %rcx
    jmp   .Lmte_len
.Lmte_l1:
    incq  %rcx                  # include EOS
    addq  %rcx, %r14
    call  ouro_mind_learn_pair
    addq  %rax, %r13
    incq  %r12
    jmp   .Lmte_l

.Lmte_acc:
    movq  %r13, %rax
    imulq $100, %rax
    xorq  %rdx, %rdx
    divq  %r14
    movq  %rax, ouro_mind_accuracy(%rip)
    popq  %r14
    popq  %r13
    popq  %r12
    ret

# =============================================================================
# ouro_mind_teach_str(rdi=prompt_cstr, rsi=reply_cstr)
# Interactive live teaching via OpenResponses (`teach:<prompt>=><reply>`)!
# Converts reply_cstr into token sequence and runs 16 online gradient steps.
# =============================================================================
.globl ouro_mind_teach_str
ouro_mind_teach_str:
    pushq %r12
    pushq %r13
    subq  $32, %rsp             # [0..15]=tok_seq
    movq  %rdi, %r12            # prompt
    xorq  %rcx, %rcx
.Lmts_cv:
    cmpq  $11, %rcx
    jae   .Lmts_end
    movzbl (%rsi), %edi
    testb %dil, %dil
    jz    .Lmts_end
    cmpb  $'<', %dil
    jne   .Lmts_char
    cmpb  $'r', 1(%rsi)
    jne   .Lmts_char
    cmpb  $'e', 2(%rsi)
    jne   .Lmts_char
    cmpb  $'s', 3(%rsi)
    jne   .Lmts_char
    cmpb  $'>', 4(%rsi)
    jne   .Lmts_char
    movb  $MIND_RES_TOK, (%rsp,%rcx)
    addq  $5, %rsi
    incq  %rcx
    jmp   .Lmts_cv
.Lmts_char:
    pushq %rcx
    pushq %rsi
    call  ouro_char_to_tok
    popq  %rsi
    popq  %rcx
    movb  %al, (%rsp,%rcx,1)
    incq  %rsi
    incq  %rcx
    jmp   .Lmts_cv
.Lmts_end:
    movb  $0, (%rsp,%rcx,1)

    xorq  %r13, %r13
.Lmts_tr:
    cmpq  $16, %r13
    jae   .Lmts_done
    movq  %r12, %rdi
    movq  %rsp, %rsi
    call  ouro_mind_learn_pair
    incq  %r13
    jmp   .Lmts_tr

.Lmts_done:
    addq  $32, %rsp
    popq  %r13
    popq  %r12
    ret

# =============================================================================
# ouro_mind_eval_arch(rdi=genome_ptr) -> rax = score
# Evaluates a candidate Mind Architecture Genome across all 8 speech+tool tasks.
# =============================================================================
ouro_mind_eval_arch:
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    # Copy genome to ou_mind_arch_cand
    movq  (%rdi), %rax
    movq  %rax, ou_mind_arch_cand(%rip)

    xorq  %r12, %r12            # task idx
    xorq  %r13, %r13            # score
.Lmea_t:
    cmpq  $MIND_NUM_TASKS, %r12
    jae   .Lmea_done
    leaq  mt_prompts(%rip), %rax
    movq  (%rax,%r12,8), %rdi
    xorq  %rsi, %rsi            # use cand genome
    call  ouro_mind_encode_prompt
    call  ouro_mind_begin_reply

    leaq  mt_targets(%rip), %rax
    movq  (%rax,%r12,8), %r14
    xorq  %r15, %r15            # step
.Lmea_s:
    cmpq  $12, %r15
    jae   .Lmea_tn
    movzbl (%r14,%r15,1), %ebx
    call  ouro_mind_compute_dialogue_logits
    # Reward: strictly non-negative exact-match accuracy score (+100 per exact token hit)
    cmpq  %rbx, %rax
    jne   .Lmea_m
    addq  $100, %r13
.Lmea_m:
    testq %rbx, %rbx
    jz    .Lmea_tn
    cmpq  $MIND_TOOL_BASE, %rbx
    jb    .Lmea_f
    movq  %rbx, %rdi
    call  ouro_mind_exec_tool
.Lmea_f:
    movq  %rbx, %rdi
    leaq  ou_mind_arch_cand(%rip), %rsi
    xorq  %rdx, %rdx
    call  ouro_mind_step_compiled
    call  ouro_mind_keep_prompt
    incq  %r15
    jmp   .Lmea_s
.Lmea_tn:
    incq  %r12
    jmp   .Lmea_t

.Lmea_done:
    # Apply MDL structural description-length penalty so architecture hotplug
    # only triggers when capability gain strictly exceeds description cost!
    leaq  ou_mind_arch_cand(%rip), %rcx
    movzbl 1(%rcx), %esi        # rec_kind: 0=Vanilla(0), 1=ResSkip(8), 2=GatedGRU(16), 3=BilinAtt(16)
    shlq  $3, %rsi
    movzbl 0(%rcx), %eax        # act_kind: 5=BasisB adds +8 complexity cost
    cmpq  $5, %rax
    jne   .Lmea_mdl
    addq  $8, %rsi
.Lmea_mdl:
    cmpb  $0, MIND_REC_SPLIT_OFFSET(%rcx)
    je    .Lmea_score
    movzbl MIND_REC_TAIL_OFFSET(%rcx), %eax
    leaq  8(%rsi,%rax,8), %rsi
.Lmea_score:
    movq  %r13, %rdi
    call  ouro_mdl_score
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
    ret

# =============================================================================
# ouro_mdl_score(rdi=capability_score, rsi=desc_bytes) -> rax = J_MDL >= 0
# Composite Rate-Distortion / Minimum Description Length (MDL) objective:
#   J_MDL = max(0, capability_score - lambda * L_quine - beta * desc_bytes)
# with lambda = 2, beta = 1. Prevents both trivial identity collapse (when
# capability is omitted) and opaque black-box bloat (when Quine + MDL omitted).
# =============================================================================
.globl ouro_mdl_score
ouro_mdl_score:
    movq  %rdi, %rax
    movq  ouro_quine_loss_pct(%rip), %rcx
    shlq  $1, %rcx              # lambda * L_quine (lambda = 2)
    addq  %rsi, %rcx            # + beta * desc_bytes (beta = 1)
    cmpq  %rcx, %rax
    jbe   .Loms_z
    subq  %rcx, %rax
    ret
.Loms_z:
    xorq  %rax, %rax
    ret

# =============================================================================
# ouro_mind_install_arch() — JIT-compiles the winning Mind Architecture Genome
# (native activation + trampoline) and hotplugs `ouro_active_mind_step` in .text!
# =============================================================================
.globl ouro_mind_install_arch
ouro_mind_install_arch:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq  $8, %rsp

    # 1. JIT-compile native activation function via existing ouro_act_jit_compile
    leaq  ouro_mind_arch_genome(%rip), %rax
    movzbl 0(%rax), %edi        # act_kind
    movzbl 4(%rax), %esi        # basis_slot
    call  ouro_act_jit_compile
    testq %rax, %rax
    jz    .Lmia_fail
    movq  %rax, %r12            # new act jit_buf
    movq  %rdx, %r13            # new act fn_ptr

    # 2. JIT-compile Mind step wrapper:
    #    movabs $ouro_mind_arch_genome, %rsi
    #    movabs $act_fn_ptr, %rdx
    #    movabs $ouro_mind_step_compiled, %r11
    #    jmp *%r11
    movq  $4096, %rdi
    call  jit_create
    testq %rax, %rax
    jz    .Lmia_fail_act
    movq  %rax, %r14            # new wrapper jit_buf

    # movabs $ouro_mind_arch_genome, %rsi (48 BE imm64)
    movq  %r14, %rdi
    movq  $0x48, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0xBE, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    leaq  ouro_mind_arch_genome(%rip), %rsi
    call  jit_emit_u64

    # movabs $act_fn_ptr, %rdx (48 BA imm64)
    movq  %r14, %rdi
    movq  $0x48, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0xBA, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  %r13, %rsi
    call  jit_emit_u64

    # movabs $ouro_mind_step_compiled, %r11 (49 BB imm64)
    movq  %r14, %rdi
    movq  $0x49, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0xBB, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    leaq  ouro_mind_step_compiled(%rip), %rsi
    call  jit_emit_u64

    # jmp *%r11 (41 FF E3)
    movq  %r14, %rdi
    movq  $0x41, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0xFF, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0xE3, %rsi
    call  jit_emit_u8

    movq  %r14, %rdi
    call  jit_finalize
    testq %rax, %rax
    jz    .Lmia_fail_both
    movq  %rax, %r15            # wrapper fn_ptr

    # hotplug_hook can replace an active jump while retaining the original
    # entry bytes. Keep the running implementation installed until the
    # replacement code has been finalized and published.
    leaq  ou_mind_hook_slot(%rip), %rdi
    leaq  ouro_active_mind_step(%rip), %rsi
    movq  %r15, %rdx
    call  hotplug_hook
    testq %rax, %rax
    jns   .Lmia_hooked
    # A failed RX mprotect can follow the write. A published jump must never
    # outlive its JIT mapping or remain writable in a serving process.
    cmpw  $0x25ff, ouro_active_mind_step(%rip)
    jne   .Lmia_fail_both
    cmpq  %r15, ouro_active_mind_step+6(%rip)
    jne   .Lmia_fail_both
    movl  $MIND_SYS_EXIT_GROUP, %eax
    movl  $1, %edi
    syscall
    ud2
.Lmia_hooked:
    movq  $1, ou_mind_hook_active(%rip)

    # Free old JIT pages (strict bounded memory!)
    movq  ou_mind_jit_active(%rip), %rdi
    testq %rdi, %rdi
    jz    .Lmia_f1
    call  jit_destroy
.Lmia_f1:
    movq  ou_mind_act_jit_active(%rip), %rdi
    testq %rdi, %rdi
    jz    .Lmia_f2
    call  jit_destroy
.Lmia_f2:
    movq  %r14, ou_mind_jit_active(%rip)
    movq  %r12, ou_mind_act_jit_active(%rip)
    movq  %r13, ou_mind_act_fn_ptr(%rip)
    incq  ouro_mind_arch_rewrites(%rip)
    movq  $1, %rax
    jmp   .Lmia_ret

.Lmia_fail_both:
    movq  %r14, %rdi
    call  jit_destroy
.Lmia_fail_act:
    movq  %r12, %rdi
    call  jit_destroy
.Lmia_fail:
    xorq  %rax, %rax
.Lmia_ret:
    addq  $8, %rsp
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    ret

# =============================================================================
# ouro_mind_propose_arch(rdi=branch digit) -> rax = packed architecture genome
# The active model decodes each field from a restricted numeric vocabulary.
# These tokens are interpreted only by the internal evolution loop.
# =============================================================================
.globl ouro_mind_propose_arch
ouro_mind_propose_arch:
    pushq %r12
    pushq %r13
    pushq %r14
    subq  $16, %rsp
    movq  %rdi, %r12
    movq  $0, (%rsp)
    leaq  mind_arch_prompt(%rip), %rdi
    movl  $1, %esi
    call  ouro_mind_encode_prompt
    leaq  MIND_DIGIT_BASE(%r12), %rdi
    call  ouro_active_mind_step
    leaq  mind_arch_choices(%rip), %r14
    xorl  %r13d, %r13d
.Lmpa_field:
    call  ouro_mind_compute_logits
    leaq  ouro_mind_logits+MIND_DIGIT_BASE*4(%rip), %rsi
    movzbl (%r14,%r13), %r8d
    xorl  %r12d, %r12d
    movl  (%rsi), %edx
    movl  $1, %ecx
.Lmpa_digit:
    movl  (%rsi,%rcx,4), %eax
    cmpl  %edx, %eax
    cmovgl %eax, %edx
    cmovgl %ecx, %r12d
    incq  %rcx
    cmpq  %r8, %rcx
    jb    .Lmpa_digit
    movl  %r12d, %eax
    cmpq  $2, %r13              # Normalization is encoded by digits 0..2 as shifts 5..7.
    jne   .Lmpa_store
    addl  $5, %eax
.Lmpa_store:
    movb  %al, (%rsp,%r13)
    leaq  MIND_DIGIT_BASE(%r12), %rdi
    call  ouro_active_mind_step
    incq  %r13
    cmpq  $MIND_ARCH_FIELDS, %r13
    jb    .Lmpa_field
    movb  ouro_mind_arch_genome+MIND_PROMPT_MODE_OFFSET(%rip), %dl
    movb  %dl, MIND_PROMPT_MODE_OFFSET(%rsp)
    movq  (%rsp), %rax
    addq  $16, %rsp
    popq  %r14
    popq  %r13
    popq  %r12
    ret

# ouro_evolve_mind_arch() -> rax = 1 if a proposed architecture was installed
.globl ouro_evolve_mind_arch
ouro_evolve_mind_arch:
    pushq %r12
    pushq %r13
    subq  $24, %rsp             # [0]=best candidate, [8]=baseline score, [16]=active genome
    leaq  ouro_mind_arch_genome(%rip), %rdi
    call  ouro_mind_eval_arch
    movq  %rax, 8(%rsp)
    movq  %rax, %r12
    movq  ouro_mind_arch_genome(%rip), %rax
    movq  %rax, 0(%rsp)
    movq  %rax, 16(%rsp)

    xorq  %r13, %r13
.Lema_tr:
    cmpq  $6, %r13
    jae   .Lema_chk
    movq  %r13, %rdi
    call  ouro_mind_propose_arch
    cmpq  16(%rsp), %rax
    je    .Lema_nx
    movq  %rax, ou_mind_arch_cand(%rip)
    leaq  ou_mind_arch_cand(%rip), %rdi
    call  ouro_mind_eval_arch
    cmpq  %r12, %rax
    jle   .Lema_nx
    movq  %rax, %r12
    movq  ou_mind_arch_cand(%rip), %rax
    movq  %rax, 0(%rsp)
.Lema_nx:
    incq  %r13
    jmp   .Lema_tr

.Lema_chk:
    cmpq  8(%rsp), %r12
    jle   .Lema_no
    movq  0(%rsp), %rax
    movq  %rax, ouro_mind_arch_genome(%rip)
    call  ouro_mind_install_arch
    testq %rax, %rax
    jz    .Lema_restore
    movq  %r12, ouro_mind_arch_score(%rip)
    jmp   .Lema_ret
.Lema_restore:
    movq  16(%rsp), %rax
    movq  %rax, ouro_mind_arch_genome(%rip)
.Lema_no:
    xorq  %rax, %rax
.Lema_ret:
    addq  $24, %rsp
    popq  %r13
    popq  %r12
    ret

# =============================================================================
# ouro_mind_cleanup() — Unhooks .text slot #3 and frees JIT pages cleanly
# =============================================================================
.globl ouro_mind_cleanup
ouro_mind_cleanup:
    cmpq  $0, ou_mind_hook_active(%rip)
    je    .Lmc_f1
    leaq  ou_mind_hook_slot(%rip), %rdi
    call  hotplug_restore
    movq  $0, ou_mind_hook_active(%rip)
.Lmc_f1:
    movq  ou_mind_jit_active(%rip), %rdi
    testq %rdi, %rdi
    jz    .Lmc_f2
    call  jit_destroy
    movq  $0, ou_mind_jit_active(%rip)
.Lmc_f2:
    movq  ou_mind_act_jit_active(%rip), %rdi
    testq %rdi, %rdi
    jz    .Lmc_d
    call  jit_destroy
    movq  $0, ou_mind_act_jit_active(%rip)
.Lmc_d:
    ret

# =============================================================================
# ouro_mind_print_demo(rdi=label_cstr) — Prints live inference of the learnable
# speech + tool-use mind across sample prompts (shows emergence before vs after!)
# =============================================================================
.section .rodata
md_p1:  .asciz "  [mind:"
md_p2:  .asciz "] acc="
md_p3:  .asciz "% arch="
md_p4:  .asciz "/"
md_p5:  .asciz " hotplugs="
md_p6:  .asciz " | "
md_arr: .asciz " -> "
md_tl1: .asciz "[tool:"
md_tl2: .asciz "] "
md_q1:  .asciz "\""
md_q2:  .asciz "\"  "
md_nl:  .asciz "\n"

.section .text
.globl ouro_mind_print_demo
ouro_mind_print_demo:
    pushq %r12
    pushq %r13
    movq  %rdi, %r12            # label

    leaq  md_p1(%rip), %rdi
    call  ouro_print
    movq  %r12, %rdi
    call  ouro_print
    leaq  md_p2(%rip), %rdi
    call  ouro_print
    movq  ouro_mind_accuracy(%rip), %rdi
    call  ouro_print_u64
    leaq  md_p3(%rip), %rdi
    call  ouro_print

    # Print act name (8 chars)
    leaq  ouro_mind_arch_genome(%rip), %rax
    movzbl 0(%rax), %eax
    shlq  $3, %rax
    leaq  ouro_mind_act_names(%rip), %rsi
    addq  %rax, %rsi
    movq  $1, %rdi
    movq  $8, %rdx
    call  ouro_write

    leaq  md_p4(%rip), %rdi
    call  ouro_print

    # Print rec name (8 chars)
    leaq  ouro_mind_arch_genome(%rip), %rax
    movzbl 1(%rax), %eax
    shlq  $3, %rax
    leaq  ouro_mind_rec_names(%rip), %rsi
    addq  %rax, %rsi
    movq  $1, %rdi
    movq  $8, %rdx
    call  ouro_write

    leaq  md_p5(%rip), %rdi
    call  ouro_print
    movq  ouro_mind_arch_rewrites(%rip), %rdi
    call  ouro_print_u64
    leaq  md_p6(%rip), %rdi
    call  ouro_print

    # Run 4 representative live probes: "hi", "add 7 5", "eval 42", "status"
    xorq  %r13, %r13
.Lmpd_l:
    cmpq  $4, %r13
    jae   .Lmpd_done
    movq  %r13, %rax
    # Map 0->0("hi"), 1->2("add 7 5"), 2->4("eval 42"), 3->7("status")
    testq %r13, %r13
    je    .Lmpd_i0
    cmpq  $1, %r13
    je    .Lmpd_i1
    cmpq  $2, %r13
    je    .Lmpd_i2
    movq  $7, %rax
    jmp   .Lmpd_go
.Lmpd_i0:
    movq  $0, %rax
    jmp   .Lmpd_go
.Lmpd_i1:
    movq  $2, %rax
    jmp   .Lmpd_go
.Lmpd_i2:
    movq  $4, %rax
.Lmpd_go:
    leaq  mt_prompts(%rip), %rcx
    movq  (%rcx,%rax,8), %r12   # prompt
    movq  %r12, %rdi
    call  ouro_mind_infer

    movq  %r12, %rdi
    call  ouro_print
    leaq  md_arr(%rip), %rdi
    call  ouro_print

    movq  ouro_mind_last_tool_id(%rip), %rax
    testq %rax, %rax
    jl    .Lmpd_sp
    leaq  md_tl1(%rip), %rdi
    call  ouro_print
    movq  ouro_mind_last_tool_id(%rip), %rax
    imulq $10, %rax
    leaq  ouro_tool_names(%rip), %rsi
    addq  %rax, %rsi
    movq  $1, %rdi
    movq  $10, %rdx
    call  ouro_write
    leaq  md_tl2(%rip), %rdi
    call  ouro_print

.Lmpd_sp:
    leaq  md_q1(%rip), %rdi
    call  ouro_print
    leaq  ouro_mind_reply_buf(%rip), %rdi
    call  ouro_print
    leaq  md_q2(%rip), %rdi
    call  ouro_print
    incq  %r13
    jmp   .Lmpd_l

.Lmpd_done:
    leaq  md_nl(%rip), %rdi
    call  ouro_print
    popq  %r13
    popq  %r12
    ret

# =============================================================================
# SELF-DECOMPILING QUINE FIXED-POINT ALIGNMENT (`ouro_quine_align_step`)
# Goal: Given the program's OWN live hotplugged x86_64 machine-code bytes,
# a learnable neural decompiler predicts the assembly source instructions,
# recompiles them via `ouro_jit_compile`, and checks byte-for-byte whether
# `recompile(decompile(self_bin)) == self_bin`!
# =============================================================================
.section .bss
.align 16
# Learnable decompiler weights: 64-bucket machine-code byte-window features -> 16 opcodes
ouro_quine_w:         .space 64 * 16 * 4    # 4096 B
ou_quine_pred_gen:    .space 32             # reconstructed genome (ASM IR)
.globl ouro_quine_match_pct
ouro_quine_match_pct: .quad 0               # latest byte-match % (0..100)
.globl ouro_quine_loss_pct
ouro_quine_loss_pct:  .quad 0               # L_quine = 100 - match_pct (init to 100 in ouro_mind_init)
.globl ouro_mdl_self_bytes
ouro_mdl_self_bytes:  .quad 0               # |self_bin| in bytes (description length)
.globl ouro_mdl_composite
ouro_mdl_composite:   .quad 0               # J_MDL = capability - lambda*L_quine - beta*|self_bin|
.globl ouro_quine_exact_cnt
ouro_quine_exact_cnt: .quad 0               # count of 100% byte-exact fixed points!
.globl ouro_quine_attempts
ouro_quine_attempts:  .quad 0

.section .rodata
oq_msg1: .asciz "  [quine] FIXED-POINT 100% (recompile(decompile(self_bin)) == self_bin, "
oq_msg2: .asciz "B exact, total_fixed_points="
oq_msg3: .asciz ")\n"

.section .text
.globl ouro_quine_align_step
ouro_quine_align_step:
    pushq %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq  $40, %rsp
    # [0]=self_data, [8]=self_len, [16]=re_jit, [24]=re_data, [32]=re_len

    movq  ouro_cur_jit(%rip), %rdi
    testq %rdi, %rdi
    jz    .Loqa_done
    movq  ouro_cur_fn(%rip), %rax
    testq %rax, %rax
    jz    .Loqa_done
    movq  %rax, 0(%rsp)         # self_data ptr (live hotplugged x86_64 code!)
    call  jit_pos
    movq  %rax, 8(%rsp)         # self_len
    cmpq  $12, %rax
    jb    .Loqa_done

    incq  ouro_quine_attempts(%rip)

    # For each of the 8 instruction slots k = 0..7:
    # Extract a 6-bit feature bucket from the REAL x86_64 machine-code bytes around offset 8 + k*3
    # (no peeking at source for prediction — pure binary-to-ASM neural prediction!)
    leaq  ou_quine_pred_gen(%rip), %r12
    leaq  ouro_solv_best(%rip), %r13
    xorq  %r14, %r14            # slot k = 0..7
.Loqa_slot:
    cmpq  $8, %r14
    jae   .Loqa_recompile

    # Compute machine-code window feature hash b in 0..63 from self_data[min(8+k*3, len-1)]
    movq  0(%rsp), %rsi         # self_data
    movq  8(%rsp), %rcx         # self_len
    movq  %r14, %rax
    imulq $3, %rax
    addq  $8, %rax
    cmpq  %rcx, %rax
    jb    .Loqa_inb
    leaq  -1(%rcx), %rax
.Loqa_inb:
    movzbl (%rsi,%rax,1), %ebx  # byte 0
    movq  %rax, %rdx
    incq  %rdx
    cmpq  %rcx, %rdx
    jb    .Loqa_inb2
    xorq  %r8, %r8
    jmp   .Loqa_feat
.Loqa_inb2:
    movzbl (%rsi,%rdx,1), %r8d  # byte 1
.Loqa_feat:
    # Feature bucket = ((b0 ^ (b1 << 2) ^ (k * 7)) & 63)
    shlq  $2, %r8
    xorq  %r8, %rbx
    movq  %r14, %rax
    imulq $7, %rax
    xorq  %rax, %rbx
    andq  $63, %rbx             # bucket in 0..63

    # Argmax over 16 opcodes using learnable ouro_quine_w[bucket * 16 + op]
    leaq  ouro_quine_w(%rip), %rdi
    movq  %rbx, %rax
    shlq  $4, %rax              # bucket * 16
    leaq  (%rdi,%rax,4), %r9    # row ptr
    xorq  %rcx, %rcx
    xorq  %r10, %r10            # pred_op
    movq  $-1000000, %r11       # best_w
.Loqa_am:
    cmpq  $16, %rcx
    jae   .Loqa_am_done
    movslq (%r9,%rcx,4), %rax
    cmpq  %r11, %rax
    jle   .Loqa_amn
    movq  %rax, %r11
    movq  %rcx, %r10
.Loqa_amn:
    incq  %rcx
    jmp   .Loqa_am

.Loqa_am_done:
    # Reconstruct predicted instruction word: keep operand metadata, replace opcode with neural prediction!
    movl  (%r13,%r14,4), %eax   # ground-truth word for operand layout + training target
    movl  %eax, %r15d
    andl  $15, %r15d            # true_op (0..15)
    andl  $0xFFFFFFF0, %eax
    orl   %r10d, %eax
    movl  %eax, (%r12,%r14,4)   # store predicted ASM instruction!

    # Online perceptron update on ouro_quine_w[bucket, true_op / pred_op]
    cmpq  %r15, %r10
    je    .Loqa_snx
    addl  $4, (%r9,%r15,4)
    subl  $4, (%r9,%r10,4)
.Loqa_snx:
    incq  %r14
    jmp   .Loqa_slot

.Loqa_recompile:
    # Recompile the model's decompiled ASM source back into x86_64 machine code!
    leaq  ou_quine_pred_gen(%rip), %rdi
    call  ouro_jit_compile
    testq %rax, %rax
    jz    .Loqa_done
    movq  %rax, 16(%rsp)        # re_jit
    movq  %rdx, 24(%rsp)        # re_data (compiled x86_64 machine code ptr!)
    movq  %rax, %rdi
    call  jit_pos
    movq  %rax, 32(%rsp)        # re_len

    # Byte-for-byte comparison: recompile(decompile(self_bin)) vs self_bin!
    movq  8(%rsp), %r12         # self_len
    movq  32(%rsp), %r13        # re_len
    movq  %r12, %r14            # min_len
    cmpq  %r13, %r14
    jbe   .Loqa_ml
    movq  %r13, %r14
.Loqa_ml:
    movq  0(%rsp), %rsi         # self_data
    movq  24(%rsp), %rdi        # re_data
    xorq  %rcx, %rcx
    xorq  %rbx, %rbx            # matching bytes
.Loqa_cmp:
    cmpq  %r14, %rcx
    jae   .Loqa_pct
    movzbl (%rsi,%rcx,1), %eax
    cmpb  (%rdi,%rcx,1), %al
    jne   .Loqa_cn
    incq  %rbx
.Loqa_cn:
    incq  %rcx
    jmp   .Loqa_cmp

.Loqa_pct:
    # match_pct = (matching_bytes * 100) / max(self_len, re_len)
    movq  %r12, %r15            # max_len
    cmpq  %r13, %r15
    jae   .Loqa_div
    movq  %r13, %r15
.Loqa_div:
    movq  %rbx, %rax
    imulq $100, %rax
    xorq  %rdx, %rdx
    divq  %r15
    movq  %rax, ouro_quine_match_pct(%rip)
    movq  $100, %rcx
    subq  %rax, %rcx
    movq  %rcx, ouro_quine_loss_pct(%rip)
    movq  8(%rsp), %rcx
    movq  %rcx, ouro_mdl_self_bytes(%rip)

    # Update live composite MDL objective:
    #   J_MDL = max(0, mind_accuracy*10 - 2*L_quine - |self_bin|)
    movq  ouro_mind_accuracy(%rip), %rdi
    imulq $10, %rdi
    movq  8(%rsp), %rsi
    call  ouro_mdl_score
    movq  %rax, ouro_mdl_composite(%rip)

    # Free temporary recompiled JIT buffer immediately (zero memory growth!)
    movq  16(%rsp), %rdi
    call  jit_destroy

    # If 100% byte-exact fixed point achieved, record & log milestone!
    cmpq  $100, ouro_quine_match_pct(%rip)
    jne   .Loqa_done
    incq  ouro_quine_exact_cnt(%rip)
    movq  ouro_quine_exact_cnt(%rip), %rax
    # Log first 3 exact fixed points and every 10th thereafter
    cmpq  $3, %rax
    jbe   .Loqa_log
    xorq  %rdx, %rdx
    movq  $10, %rcx
    divq  %rcx
    testq %rdx, %rdx
    jnz   .Loqa_done
.Loqa_log:
    leaq  oq_msg1(%rip), %rdi
    call  ouro_print
    movq  8(%rsp), %rdi
    call  ouro_print_u64
    leaq  oq_msg2(%rip), %rdi
    call  ouro_print
    movq  ouro_quine_exact_cnt(%rip), %rdi
    call  ouro_print_u64
    leaq  oq_msg3(%rip), %rdi
    call  ouro_print

.Loqa_done:
    addq  $40, %rsp
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
    popq  %rbp
    ret
