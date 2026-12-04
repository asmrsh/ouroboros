; Optional llm.asm backend. Linked with the native Open Responses server.
bits 64
default rel
%include "constants.inc"

extern g_ctx, g_tok_pretok, model_init, model_free, tp_init, tp_shutdown
extern transformer_prefill, transformer_forward, argmax_f32
extern tok_encode_bpe
extern ouro_json_skip_space
extern ouro_stop_requested, ouro_transformer_prompt, ouro_transformer_context_size
extern ouro_transformer_has_vnni
extern ouro_transformer_threads
extern ouro_transformer_live, ouro_transformer_live_apply, ouro_transformer_live_record, ouro_transformer_live_commit
extern ouro_transformer_live_guard_begin, ouro_transformer_live_guard_end
extern ouro_transformer_live_restore
extern ouro_transformer_live_self_needed, ouro_transformer_live_self_choose
extern ouro_transformer_live_compose, ouro_transformer_live_anchor_limit
extern ouro_transformer_live_search_digit
extern ouro_transformer_live_choose_operator
global ouro_transformer_init, ouro_transformer_close, ouro_transformer_reply

%define PRIVATE_REVIEW_CAP 160
%define QWEN_ZERO_TOKEN 15
%define QWEN_TOOL_CALL_TOKEN 151657
%define NATIVE_CONTEXT_TOKENS 16384

%ifdef OURO_PAIRED_ATTENTION
extern ga_pair, __real_tp_gqa_attn
global __wrap_tp_gqa_attn
%endif

section .bss
alignb 16
native_prompt: resd NATIVE_CONTEXT_TOKENS
cached_prompt: resd NATIVE_CONTEXT_TOKENS
cached_prompt_len: resq 1
shadow_reply: resb 128
private_review: resd PRIVATE_REVIEW_CAP + 14

section .rodata
state_unavailable: db "Cannot open Transformer live state: invalid checkpoint, unavailable storage, or active writer.", 10
state_unavailable_len equ $ - state_unavailable
self_review: db "Review the previous answer against the exact tool output. Choose how to change your readout "
             db "at the first wrong token. 0: keep the weights. 1: raise the expected token and lower the chosen token. "
             db "2: raise only the expected token. 3: lower only the chosen token. Reply with the decision digit."
self_review_len equ $ - self_review
arch_review: db "Review your last answer against the exact tool output. Propose a readout change for the first error. "
             db "Choose a reusable connection keyed by the preceding token if the same fix should work after that token "
             db "at other output positions. Otherwise choose a connection at this position only. "
             db "0 abstain; 1 local raise and lower; 2 local raise expected; 3 local lower mistaken; "
             db "4 reusable raise and lower; 5 reusable raise expected; 6 reusable lower mistaken. Answer one digit."
arch_review_len equ $ - arch_review
graph_review: db "Build a readout patch for the first token error in your previous answer. Output two adjacent digits. "
              db "The first digit chooses where to raise the expected token; the second chooses where to lower the mistaken token. "
              db "For either digit: 0 means this output position; 1 means reuse after the immediately preceding token; "
              db "2 through 8 mean reuse when that many tokens back matches; 9 omits that edge. "
              db "Use preceding-token anchors when they can transfer to another position. Output the two digits only."
graph_review_len equ $ - graph_review
operator_review: db "Choose the type of connection for a patch to the first error in your previous answer. "
                 db "0 applies a linear correction at that position. 1 activates only when the model's internal "
                 db "state resembles the training examples, to avoid changing unrelated correct answers. "
                 db "Choose which connection to test. Output one digit, 0 or 1."
operator_review_len equ $ - operator_review

section .text

; (model_path) -> 0, or negative on unsupported CPU, model or vocabulary.
ouro_transformer_init:
    push rbx
    mov r8, rdi
    xor eax, eax
    cpuid
    cmp eax, 7
    jb .unsupported
    mov eax, 1
    cpuid
    ; AVX, OSXSAVE, F16C, FMA and an OS that saves XMM and YMM state.
    and ecx, 0x38001000
    cmp ecx, 0x38001000
    jne .unsupported
    xor ecx, ecx
    xgetbv
    and eax, 6
    cmp eax, 6
    jne .unsupported
    mov eax, 7
    xor ecx, ecx
    cpuid
    test ebx, 1 << 5            ; AVX2
    jz .unsupported
    mov byte [ouro_transformer_has_vnni], 0
    cmp eax, 1                 ; CPUID leaf 7's highest supported subleaf
    jb .init_model
    mov eax, 7
    mov ecx, 1
    cpuid
    bt eax, 4                  ; AVX-VNNI with VEX encoding, no AVX-512 state
    setc byte [ouro_transformer_has_vnni]

.init_model:
    mov rdi, r8
    mov esi, NATIVE_CONTEXT_TOKENS
    call model_init
    test rax, rax
    js .done
    lea rbx, [g_ctx]
    cmp qword [rbx + CTX_EOS_1], TOK_IM_END
    jne .bad_template
    cmp qword [rbx + CTX_EOS_2], TOK_ENDOFTEXT
    jne .bad_template
    cmp qword [rbx + CTX_MAX_SEQ], 32
    jb .bad_template
    call ouro_transformer_live_restore
    test rax, rax
    js .bad_state
    mov rax, [rbx + CTX_MAX_SEQ]
    mov [ouro_transformer_context_size], rax
    ; The linked decoder's default prompt scratch space is sized for its
    ; standalone CLI. The server keeps its larger token buffer separately.
    lea rax, [native_prompt]
    mov [rbx + CTX_BUF_PROMPT], rax
    mov qword [cached_prompt_len], 0
    mov qword [g_tok_pretok], 1
    mov rdi, [ouro_transformer_threads]
    mov eax, 6
    test rdi, rdi
    cmovz rdi, rax
    call tp_init
    xor eax, eax
.done:
    pop rbx
    ret
.bad_state:
    mov eax, SYS_write
    mov edi, 2
    lea rsi, [state_unavailable]
    mov edx, state_unavailable_len
    syscall
.bad_template:
    call model_free
.unsupported:
    mov rax, -1
    jmp .done

ouro_transformer_close:
    sub rsp, 8
    call tp_shutdown
    add rsp, 8
    jmp model_free

%ifdef OURO_PAIRED_ATTENTION
; llm.asm already uses two queries per KV head in its single-token forward
; pass. Reuse that kernel during batched prefill when each KV head serves an
; even number of queries. The call waits for all worker threads before reset.
__wrap_tp_gqa_attn:
    cmp qword [ga_pair], 0
    jne __real_tp_gqa_attn
    bt rdx, 32                  ; bit 0 of the packed GQA ratio
    jc __real_tp_gqa_attn
    mov qword [ga_pair], 1
    shr rcx, 1
    sub rsp, 8
    call __real_tp_gqa_attn
    add rsp, 8
    mov qword [ga_pair], 0
    ret
%endif

; (body, body_length, output, output_capacity, max_tokens, can_call)
; -> rax: bytes written or error, rdx: prompt tokens, rcx: output tokens,
;    r8: 1 if generation stopped before EOS.
ouro_transformer_reply:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 56
    lea rbx, [g_ctx]
    mov r12, rdx
    mov [rsp + 16], rdx
    mov qword [rsp + 24], 0            ; shadow decode in progress
    xor eax, eax
    test r9, r9
    setz al
    neg rax
    mov [rsp + 48], rax                ; 0: check first token, 1: expect '{', -1: no check
    mov r13, rcx
    mov r14, r8
    xor ebp, ebp
    mov rdx, r9
    call ouro_transformer_prompt
    test rax, rax
    js .return
    mov [rsp], rax
    mov r15, rax
    mov rcx, [rbx + CTX_MAX_SEQ]
    sub rcx, rax
    cmp r14, rcx
    cmova r14, rcx

    ; Reuse only byte-identical token positions. Recompute at least the last
    ; prompt token because generation used the live logit buffer.
    mov r8, [rbx + CTX_BUF_PROMPT]
    lea rcx, [r15 - 1]
    cmp rcx, [cached_prompt_len]
    cmova rcx, [cached_prompt_len]
    xor edx, edx
    test rcx, rcx
    jz .save_prompt
    mov rdi, r8
    lea rsi, [cached_prompt]
    repe cmpsd
    je .prefix_length
    sub rdi, 4
.prefix_length:
    mov rdx, rdi
    sub rdx, r8
    shr rdx, 2
.save_prompt:
    mov rsi, r8
    lea rdi, [cached_prompt]
    mov rcx, r15
    rep movsd
    mov [cached_prompt_len], r15
    lea rdi, [r8 + rdx * 4]
    mov rsi, r15
    sub rsi, rdx
    call transformer_prefill

.generate:
    cmp rbp, r14
    jae .reply_done
    cmp qword [ouro_stop_requested], 0
    jne .reply_done
    cmp qword [ouro_transformer_live], 0
    je .select_token
    mov rdi, rbp
    call ouro_transformer_live_apply
.select_token:
    mov rdi, [rbx + CTX_BUF_LOGITS]
    mov rsi, [rbx + CTX_VOCAB_SIZE]
    call argmax_f32
    mov [rsp + 8], rax
    cmp qword [ouro_transformer_live], 0
    je .check_eos
    mov rdi, rbp
    mov rsi, rax
    call ouro_transformer_live_record
    mov rax, [rsp + 8]
.check_eos:
    cmp rax, [rbx + CTX_EOS_1]
    je .reply_eos
    cmp rax, [rbx + CTX_EOS_2]
    je .reply_eos

    mov rcx, [rbx + CTX_TOK_OFFS_PTR]
    mov esi, [rcx + rax * 4]
    mov ecx, [rcx + rax * 4 + 4]
    sub rcx, rsi
    cmp rcx, r13
    ja .reply_done              ; never write beyond the caller's buffer
    sub r13, rcx
    add rsi, [rbx + CTX_TOK_BYTES_PTR]
    mov rdi, r12
    mov rdx, r12
    rep movsb
    mov r12, rdi
    inc rbp
    cmp qword [rsp + 48], 0
    jl .next_token
    jg .check_tool_body
    mov qword [rsp + 48], -1
    cmp qword [rsp + 8], QWEN_TOOL_CALL_TOKEN
    jne .next_token
    mov qword [rsp + 48], 1
    jmp .next_token
.check_tool_body:
    mov rdi, rdx
    mov rsi, r12
    call ouro_json_skip_space
    cmp rdi, r12
    jae .next_token
    mov qword [rsp + 48], -1
    cmp byte [rdi], '{'
    jne .reply_complete          ; stop malformed frames before generating a loop
.next_token:
    cmp rbp, r14
    jae .reply_done
    cmp r15, [rbx + CTX_MAX_SEQ]
    jae .reply_done
    mov rdi, [rsp + 8]
    mov rsi, r15
    mov edx, 1
    call transformer_forward
    inc r15
    jmp .generate

.reply_eos:
    cmp qword [ouro_transformer_live], 0
    je .reply_complete
    cmp qword [rsp + 24], 0
    jne .shadow_complete
    mov rdi, [rsp + 16]
    mov rsi, r12
    sub rsi, rdi
    mov rdx, rbp
    call ouro_transformer_live_guard_begin
    test eax, eax
    jnz .shadow_begin
    mov rdi, [rsp + 16]
    mov rsi, r12
    sub rsi, rdi
    call ouro_transformer_live_self_needed
    test eax, eax
    jz .commit
    mov rdi, r15
    mov esi, eax
    call choose_readout_edit
.commit:
    mov rdi, [rsp + 16]
    mov rsi, r12
    sub rsi, rdi
    mov rdx, rbp
    call ouro_transformer_live_commit
.reply_complete:
    xor r8d, r8d
    jmp .reply_result
.reply_done:
    cmp qword [rsp + 24], 0
    jne .shadow_truncated
    mov r8d, 1
.reply_result:
    mov rdx, [rsp]
    mov rcx, rbp
    mov rax, r12
    sub rax, [rsp + 16]
    jmp .return
.shadow_begin:
    mov qword [rsp + 24], 1
    mov qword [rsp + 48], -1           ; the guard scores only the private reply
    mov [rsp + 32], r12                ; keep the incumbent response for the client
    mov [rsp + 40], rbp
    lea r12, [shadow_reply]
    mov r13d, 128
    xor ebp, ebp
    mov r15, [rsp]
    lea rdi, [cached_prompt]
    lea rdi, [rdi + r15 * 4 - 4]
    mov esi, 1
    lea rdx, [r15 - 1]
    call transformer_prefill
    jmp .generate
.shadow_complete:
    lea rdi, [shadow_reply]
    mov rsi, r12
    sub rsi, rdi
    jmp .shadow_finish
.shadow_truncated:
    lea rdi, [shadow_reply]
    mov rsi, -1
.shadow_finish:
    call ouro_transformer_live_guard_end
    mov r12, [rsp + 32]
    mov rbp, [rsp + 40]
    jmp .reply_complete
.return:
    add rsp, 56
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Continue the model's own answer privately in its existing KV context.
; rdi is the next token position, where the answer EOS has not been written.
; esi indicates whether the architecture menu is available.
choose_readout_edit:
    push rbx
    push r12
    push r13
    push r14
    sub rsp, 8
    mov rbx, rdi
    mov [rsp], esi
    mov r12d, 4
    cmp esi, 2
    je .architecture
    cmp esi, 3
    je .graph
    cmp esi, 4
    je .graph
    cmp esi, 5
    je .operator_review
    lea rdi, [self_review]
    mov esi, self_review_len
    jmp .tokenize
.architecture:
    mov r12d, 7
    lea rdi, [arch_review]
    mov esi, arch_review_len
    jmp .tokenize
.operator_review:
    mov r12d, 2
    lea rdi, [operator_review]
    mov esi, operator_review_len
    jmp .tokenize
.graph:
    mov r12d, 10
    lea rdi, [graph_review]
    mov esi, graph_review_len
.tokenize:
    lea rdx, [private_review + 5 * 4]
    mov ecx, PRIVATE_REVIEW_CAP
    call tok_encode_bpe
    test rax, rax
    jle .return
    cmp rax, PRIVATE_REVIEW_CAP
    jae .return
    lea rsi, [rax + 14]
    lea rcx, [rbx + rsi]
    cmp rcx, [g_ctx + CTX_MAX_SEQ]
    ja .return
    mov r13, rcx
    cmp r12d, 10
    jne .space
    cmp r13, [g_ctx + CTX_MAX_SEQ]
    jae .return                       ; the second field needs the first in context
.space:
    cmp qword [ouro_stop_requested], 0
    jne .return
    lea rdi, [private_review]
    mov dword [rdi], TOK_IM_END
    mov dword [rdi + 4], TOK_NL
    mov dword [rdi + 8], TOK_IM_START
    mov dword [rdi + 12], TOK_USER
    mov dword [rdi + 16], TOK_NL
    lea rcx, [rdi + rax * 4 + 20]
    mov dword [rcx], TOK_IM_END
    mov dword [rcx + 4], TOK_NL
    mov dword [rcx + 8], TOK_IM_START
    mov dword [rcx + 12], TOK_ASSISTANT
    mov dword [rcx + 16], TOK_NL
    mov dword [rcx + 20], TOK_THINK_START
    mov dword [rcx + 24], TOK_NL2
    mov dword [rcx + 28], TOK_THINK_END
    mov dword [rcx + 32], TOK_NL2
    mov rdx, rbx
    call transformer_prefill
    mov esi, r12d
    call review_logits
    test rax, rax
    jz .return
    mov rdi, rax
    cmp dword [rsp], 5
    je .choose_operator
    cmp r12d, 10
    je .compose
    mov esi, r12d
    call ouro_transformer_live_self_choose
    jmp .return
.choose_operator:
    call ouro_transformer_live_choose_operator
    test eax, eax
    js .return
    ; Use the same answer prefix for the edge review. The operator's
    ; decision lives in the trial context; private review tokens stay private.
    mov rdi, rbx
    mov esi, 4
    call choose_readout_edit
    jmp .return
.compose:
    cmp dword [rsp], 4
    jne .plain_first
    mov esi, -1
    call ouro_transformer_live_search_digit
    mov [rsp + 4], edx
    jmp .first_selected
.plain_first:
    call choose_anchor_digit
.first_selected:
    test eax, eax
    js .return
    mov r14d, eax
    lea edi, [rax + QWEN_ZERO_TOKEN]
    mov rsi, r13
    mov edx, 1
    call transformer_forward
    mov esi, r12d
    call review_logits
    test rax, rax
    jz .return
    mov rdi, rax
    cmp dword [rsp], 4
    jne .plain_second
    mov esi, r14d
    call ouro_transformer_live_search_digit
    imul ecx, [rsp + 4], 10
    add edx, ecx
    jmp .second_selected
.plain_second:
    call choose_anchor_digit
.second_selected:
    test eax, eax
    js .return
    mov edi, r14d
    mov esi, eax
    call ouro_transformer_live_compose
.return:
    add rsp, 8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; esi: action vocabulary size. Return the address of the digit logits or 0.
review_logits:
    ; Check their bytes before treating the model's scores as decisions.
    mov rdx, [g_ctx + CTX_TOK_OFFS_PTR]
    mov r8, [g_ctx + CTX_TOK_BYTES_PTR]
    mov rdi, [g_ctx + CTX_BUF_LOGITS]
    add rdi, QWEN_ZERO_TOKEN * 4
    xor ecx, ecx
.digit:
    mov eax, [rdx + (QWEN_ZERO_TOKEN * 4) + rcx * 4]
    lea r9d, [rax + 1]
    cmp r9d, [rdx + (QWEN_ZERO_TOKEN + 1) * 4 + rcx * 4]
    jne .invalid
    movzx eax, byte [r8 + rax]
    sub eax, '0'
    cmp eax, ecx
    jne .invalid
    mov eax, [rdi + rcx * 4]
    and eax, 0x7f800000
    cmp eax, 0x7f800000
    je .invalid
    inc ecx
    cmp ecx, esi
    jb .digit
    mov rax, rdi
    ret
.invalid:
    xor eax, eax
    ret

; rdi points to the ten validated scores. Only available earlier tokens
; are legal anchors. Omission remains available as digit 9.
choose_anchor_digit:
    push rbx
    mov rbx, rdi
    call ouro_transformer_live_anchor_limit
    lea esi, [eax + 1]
    mov rdi, rbx
    call argmax_f32
    movss xmm0, [rbx + 9 * 4]
    ucomiss xmm0, [rbx + rax * 4]
    mov edx, 9
    cmova eax, edx
    pop rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

section .llm_asm_license noexec nowrite progbits alloc
incbin "LICENSE"
