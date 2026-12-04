; Private, sparse transformer readout trained from attested terminal results.
bits 64
default rel
%include "constants.inc"
%include "ouroboros/transformer-live.inc"

%define LIVE_COMMAND_CAP 1024
%define LIVE_RECEIPT_CAP 128
%define LIVE_GUARD_LIMIT 8
%define LIVE_GATE_EXAMPLE_LIMIT 3
%define LIVE_GATE_EXAMPLE_MODE 12

extern g_ctx, dot_f32_avx2, saxpy_f32_avx2, openresponses_find_field, hotplug_hook
extern openresponses_value_end, ouro_json_string_is, tok_encode_bpe, argmax_f32, ouro_stop_requested
extern ouro_transformer_live_state, ouro_transformer_live_state_load, ouro_transformer_live_state_save
global ouro_transformer_live_note, ouro_transformer_live_claim
global ouro_transformer_live_prepare, ouro_transformer_live_exact_updates
global ouro_transformer_live_apply, ouro_transformer_live_record, ouro_transformer_live_commit
global ouro_transformer_live_target_len, ouro_transformer_live_updates
global ouro_transformer_live_delta, ouro_transformer_live_later_delta
global ouro_transformer_live_project, ouro_transformer_live_rows, ouro_transformer_live_tokens
global ouro_transformer_live_guard_begin, ouro_transformer_live_guard_end
global ouro_transformer_live_trials, ouro_transformer_live_promotions, ouro_transformer_live_rejections
global ouro_transformer_live_guard_count, ouro_transformer_live_guard_fixes, ouro_transformer_live_guard_regressions
global ouro_transformer_live_restore
global ouro_transformer_live_self_needed, ouro_transformer_live_self_choose
global ouro_transformer_live_self_choices, ouro_transformer_live_self_choice
global ouro_transformer_live_self_raw_choice, ouro_transformer_live_feedback_updates
global ouro_transformer_live_guard_transfers
global ouro_transformer_live_screened, ouro_transformer_live_confirmations
global ouro_transformer_live_compose, ouro_transformer_live_anchor_limit
global ouro_transformer_live_search_digit
global ouro_transformer_live_choose_operator
global ouro_transformer_live_feedback_table, ouro_transformer_live_feedback_cursor
global ouro_transformer_live_protected_trials

section .rodata
literal_cat_prefix: db "exec -- 'cat' '--' '"
literal_cat_prefix_len equ $ - literal_cat_prefix
literal_wc_prefix: db "exec -- 'wc' '-l' '--' '"
literal_wc_prefix_len equ $ - literal_wc_prefix
key_call_id: db "call_id", 0
key_metadata: db "metadata", 0
key_live_target: db "ouroboros_live_target", 0
key_live_objective: db "ouroboros_live_objective", 0
objective_double_count: db "double_line_count", 0
target_exact_receipt: db "exact_receipt", 0
target_exact_trial: db "exact_trial", 0
target_exact_guard: db "exact_guard", 0
target_exact_self_trial: db "exact_self_trial", 0
target_exact_arch_trial: db "exact_arch_trial", 0
target_exact_graph_trial: db "exact_graph_trial", 0
target_exact_search_trial: db "exact_search_trial", 0
target_exact_confirm_trial: db "exact_confirm_trial", 0
target_exact_confirm: db "exact_confirm", 0
target_exact_gate_example: db "exact_gate_example", 0
key_live_commitment: db "ouroboros_live_commitment", 0
key_live_nonce: db "ouroboros_live_nonce", 0
key_guard_suite: db "ouroboros_live_guard_suite", 0
key_guard_next: db "ouroboros_live_guard_next", 0
key_live_gate: db "ouroboros_live_gate", 0
value_activation_gate: db "activation", 0
value_linear_gate: db "linear", 0
learn_step: dd 0.25
score_cap: dd 0.5
score_floor: dd -0.5
correction_min_step: dd 2.0
correction_max_step: dd 16.0
half: dd 0.5
correction_padding: dd 0.75
exact_score_cap: dd 24.0
exact_score_floor: dd -24.0
min_norm: dd 0.0001
min_protected_fraction: dd 0.005
protected_discount: dd 0.50
full_projection: dd 1.0
gate_scale: dd 4096.0
gate_quantum: dd 0.5
feedback_success: dd 0.75
graph_prefix_credit: dd 0.125
operator_credit: dd 0.25
feedback_min_penalty: dd 2.0
feedback_max_penalty: dd 12.0
feedback_ceiling: dd FEEDBACK_CEILING
feedback_floor: dd FEEDBACK_FLOOR
negative_infinity: dd 0xff800000

section .bss
alignb 32
ouro_transformer_live_target_len: resq 1
ouro_transformer_live_updates: resq 1
ouro_transformer_live_exact_updates: resq 1
ouro_transformer_live_tokens: resq 1
ouro_transformer_live_delta: resd 1
ouro_transformer_live_later_delta: resd 1
alignb 8
pending_seq: resq 1
pending_len: resq 1
pending_domain: resd 1
receipt_domain: resd 1
request_domain: resd 1
shadow_domain: resd 1
receipt_len: resq 1
target_text: resq 1
ouro_transformer_live_rows: resq 1
row_keys: resq LIVE_ROWS               ; answer position in high 32 bits, token ID in low 32
project_patch: resq 4
project_installed: resq 1
pending_command: resb LIVE_COMMAND_CAP
receipt_text: resb LIVE_RECEIPT_CAP
guard_payload: resb LIVE_RECEIPT_CAP + 8
count_text: resb 20                   ; maximum decimal width of uint64
count_text_end:
alignb 8
exact_count: resq 1
live_mode: resd 1                   ; odd modes propose, 2 validates
chosen_edit: resd 1
chosen_scope: resd 2                 ; expected and mistaken edge distances
first_error_position: resd 1
guard_error_position: resd 1
shadow_active: resd 1
first_error_step: resd 1
alignb 8
ouro_transformer_live_trials: resq 1
ouro_transformer_live_promotions: resq 1
ouro_transformer_live_rejections: resq 1
ouro_transformer_live_guard_count: resq 1
ouro_transformer_live_guard_fixes: resq 1
ouro_transformer_live_guard_regressions: resq 1
ouro_transformer_live_guard_transfers: resq 1
ouro_transformer_live_screened: resq 1
ouro_transformer_live_confirmations: resq 1
ouro_transformer_live_self_choices: resq 1
ouro_transformer_live_self_choice: resq 1
ouro_transformer_live_self_raw_choice: resq 1
ouro_transformer_live_feedback_updates: resq 1
decision_expected: resq 1
decision_rejected: resq 1
decision_penalty: resd 1
shadow_action: resd 1
shadow_shared: resd 1
shadow_position: resd 1
alignb 8
shadow_expected: resq 1
shadow_rejected: resq 1
shadow_penalty: resd 1
ouro_transformer_live_feedback_cursor: resd 1
previous_feedback_cursor: resd 1
previous_feedback_slot: resq 1
alignb 16
ouro_transformer_live_feedback_table: resb FEEDBACK_TABLE_BYTES
previous_feedback_row: resb FEEDBACK_ENTRY_BYTES
graph_scores: resd 10
graph_rejected: resd 10
shadow_base: resq 1
shadow_rows: resq 1
shadow_edits: resq 1
proposal_len: resq 1
guard_lengths: resq LIVE_GUARD_LIMIT
request_commitment: resq 1
shadow_commitment: resq 1
request_suite_head: resq 1
request_next_guard: resq 1
shadow_guard_chain: resq 1
reveal_key: resq 1
shadow_confirm: resd 1
shadow_guard_cursor: resd 1
shadow_screen_complete: resd 1
request_guard_valid: resd 1
shadow_protected: resd 1
reveal_valid: resd 1
screen_gain: resd 1
guard_gain: resd 1
guard_baseline: resd 1
protected_stage: resd 1
protected_guard: resd 1
protected_count: resd 1
edit_context: resd 1
request_gate: resd 1
operator_decisions: resd 1
operator_choice: resd 1
operator_raw_choice: resd 1
gate_threshold: resd 1
gate_inverse_norm: resd 1
gate_example_count: resd 1
staged_gate_examples: resd 1
shadow_gate_examples: resd 1
alignb 8
ouro_transformer_live_protected_trials: resq 1
protected_expected: resq 1
protected_rejected: resq 1
protected_base: resq 1
protected_lengths: resq LIVE_PROTECTION_LIMIT
gate_example_expected: resq 1
gate_example_rejected: resq 1
gate_example_generation: resq 1
gate_example_lengths: resq LIVE_GATE_EXAMPLE_LIMIT
proposal_text: resb LIVE_RECEIPT_CAP
guard_receipts: resb LIVE_GUARD_LIMIT * LIVE_RECEIPT_CAP
protected_texts: resb LIVE_PROTECTION_LIMIT * LIVE_RECEIPT_CAP
gate_example_texts: resb LIVE_GATE_EXAMPLE_LIMIT * LIVE_RECEIPT_CAP
protected_norms: resd LIVE_PROTECTION_LIMIT
alignb 8
shadow_keys: resq LIVE_ROWS
staged_keys: resq LIVE_STEPS
exact_tokens: resd LIVE_STEPS
generated_tokens: resd LIVE_STEPS
staged_rows: resd LIVE_STEPS
staged_scales: resd LIVE_STEPS
alignb 32
guard_feature: resb LIVE_ROW_BYTES
protected_basis: resb LIVE_PROTECTION_LIMIT * LIVE_ROW_BYTES
protected_controls: resb LIVE_PROTECTION_LIMIT * LIVE_ROW_BYTES
protected_direction: resb LIVE_ROW_BYTES
gate_example_features: resb LIVE_GATE_EXAMPLE_LIMIT * LIVE_ROW_BYTES
generated_features: resb LIVE_STEPS * LIVE_ROW_BYTES
live_weights: resb LIVE_ROWS * LIVE_ROW_BYTES
shadow_weights: resb LIVE_ROWS * LIVE_ROW_BYTES

section .text

; Note only literal single-file cat or wc calls this process actually emitted.
; rdi: response sequence, rsi/rdx: canonical command, rcx: argv count.
ouro_transformer_live_note:
    cmp rdx, LIVE_COMMAND_CAP
    ja .done
    mov r8, rdi
    mov r9, rsi
    xor r10d, r10d
    cmp ecx, 3
    jne .count
    lea rdi, [literal_cat_prefix]
    mov ecx, literal_cat_prefix_len
    jmp .match
.count:
    cmp ecx, 4
    jne .done
    lea rdi, [literal_wc_prefix]
    mov ecx, literal_wc_prefix_len
    mov r10d, LIVE_DOUBLE_COUNT_TAG
.match:
    lea rax, [rcx + 2]
    cmp rdx, rax
    jb .done
    repe cmpsb
    jne .done
    mov [pending_seq], r8
    mov [pending_len], rdx
    mov [pending_domain], r10d
    mov rsi, r9
    lea rdi, [pending_command]
    mov rcx, rdx
    rep movsb
.done:
    ret

; Claim exactly one receipt for a command that this process emitted:
; rdi/rsi: call object span; rdx/rcx: canonical command; r8/r9: stdout.
; A matching failed call also consumes the claim, with zero stdout length.
ouro_transformer_live_claim:
    cmp qword [pending_seq], 0
    je .return
    cmp rcx, [pending_len]
    jne .return
    push rbx
    push r12
    push r13
    mov r12, r8
    mov r13, r9
    mov rbx, rsi
    mov r8, rdi
    mov rsi, rdx
    lea rdi, [pending_command]
    repe cmpsb
    jne .done
    mov rdi, r8
    mov rsi, rbx
    lea rdx, [key_call_id]
    call openresponses_find_field
    test rax, rax
    jz .done
    lea rsi, [rax + 6]                 ; skip opening quote and call_
    cmp rsi, rbx
    jae .done
    cmp dword [rax], 0x6c616322
    jne .done
    cmp word [rax + 4], 0x5f6c
    jne .done
    cmp byte [rsi], '1'
    jb .done
    xor eax, eax
    mov r8, 1844674407370955161        ; UINT64_MAX / 10
.digit:
    cmp rsi, rbx
    jae .done
    movzx edx, byte [rsi]
    inc rsi
    cmp dl, '"'
    je .sequence
    sub edx, '0'
    cmp edx, 9
    ja .done
    cmp rax, r8
    ja .done
    jb .append_digit
    cmp edx, 5
    ja .done
.append_digit:
    imul rax, rax, 10
    add rax, rdx
    jmp .digit
.sequence:
    cmp rax, [pending_seq]
    jne .done
    mov qword [pending_seq], 0
    test r13, r13
    jz .done
    cmp r13, LIVE_RECEIPT_CAP
    ja .done
    xor eax, eax
.check_line:
    cmp byte [r12 + rax], 32           ; single line, no embedded ASCII controls
    jb .done
    inc rax
    cmp rax, r13
    jb .check_line
    mov [ouro_transformer_live_target_len], r13
    mov [receipt_len], r13
    mov eax, [pending_domain]
    mov [receipt_domain], eax
    mov rsi, r12
    lea rdi, [receipt_text]
    mov rcx, r13
    rep movsb
.done:
    pop r13
    pop r12
    pop rbx
.return:
    ret

; rdi/rsi: request object span. Prepare a lossless teacher token sequence
; only for a claimed receipt that the client explicitly marked as exact.
ouro_transformer_live_prepare:
    mov qword [exact_count], 0
    mov dword [first_error_step], 0
    mov dword [live_mode], 0
    mov dword [chosen_edit], 0
    mov qword [chosen_scope], 0
    mov dword [guard_error_position], -1
    mov dword [reveal_valid], 0
    mov dword [request_domain], 0
    mov dword [edit_context], 0
    mov dword [request_gate], 0
    mov dword [request_guard_valid], 0
    mov qword [request_suite_head], 0
    cmp qword [ouro_transformer_live_target_len], 0
    je .return
    push rbx
    push r12
    push r13
    lea rax, [receipt_text]
    mov [target_text], rax
    ; A wc receipt has no teacher unless its objective and phase are explicit.
    cmp dword [receipt_domain], 0
    je .metadata
    mov qword [ouro_transformer_live_target_len], 0
.metadata:
    mov r12, rsi
    lea rdx, [key_metadata]
    call openresponses_find_field
    test rax, rax
    jz .done
    cmp byte [rax], '{'
    jne .done
    mov rbx, rax
    mov r13, rax                     ; metadata object start
    mov rdi, rax
    mov rsi, r12
    call openresponses_value_end
    test rax, rax
    jz .done
    mov r12, rax
    mov rdi, r13
    mov rsi, r12
    lea rdx, [key_live_objective]
    call openresponses_find_field
    cmp dword [receipt_domain], 0
    je .ordinary
    mov rdi, rax
    lea rsi, [objective_double_count]
    mov rdx, r12
    call ouro_json_string_is
    test eax, eax
    jz .done
    mov dword [request_domain], LIVE_DOUBLE_COUNT_TAG
    jmp .phase
.ordinary:
    test rax, rax
    jnz .disable
.phase:
    mov rdi, rbx
    mov rsi, r12
    lea rdx, [key_live_target]
    call openresponses_find_field
    mov rbx, rax
    mov rdi, rbx
    lea rsi, [target_exact_receipt]
    mov rdx, r12
    call ouro_json_string_is
    test eax, eax
    jnz .encode
    mov rdi, rbx
    lea rsi, [target_exact_gate_example]
    mov rdx, r12
    call ouro_json_string_is
    test eax, eax
    jz .trial
    cmp dword [request_domain], LIVE_DOUBLE_COUNT_TAG
    jne .disable
    mov dword [live_mode], LIVE_GATE_EXAMPLE_MODE
    jmp .encode
.trial:
    mov rdi, rbx
    lea rsi, [target_exact_trial]
    mov rdx, r12
    call ouro_json_string_is
    test eax, eax
    jz .guard
    mov dword [live_mode], 1
    jmp .encode
.guard:
    mov rdi, rbx
    lea rsi, [target_exact_guard]
    mov rdx, r12
    call ouro_json_string_is
    test eax, eax
    jz .self
    mov dword [live_mode], 2
    cmp qword [shadow_guard_chain], 0
    je .encode
    call check_guard_commitment
    jmp .encode
.self:
    mov rdi, rbx
    lea rsi, [target_exact_self_trial]
    mov rdx, r12
    call ouro_json_string_is
    test eax, eax
    jz .arch
    mov dword [live_mode], 3
    jmp .encode
.arch:
    mov rdi, rbx
    lea rsi, [target_exact_arch_trial]
    mov rdx, r12
    call ouro_json_string_is
    test eax, eax
    jz .graph
    mov dword [live_mode], 5
    jmp .encode
.graph:
    mov rdi, rbx
    lea rsi, [target_exact_graph_trial]
    mov rdx, r12
    call ouro_json_string_is
    test eax, eax
    jz .search
    mov dword [live_mode], 7
    jmp .encode
.search:
    mov rdi, rbx
    lea rsi, [target_exact_search_trial]
    mov rdx, r12
    call ouro_json_string_is
    test eax, eax
    jz .confirm_trial
    mov dword [live_mode], 9
    jmp .encode
.confirm_trial:
    mov rdi, rbx
    lea rsi, [target_exact_confirm_trial]
    mov rdx, r12
    call ouro_json_string_is
    test eax, eax
    jz .confirm
    mov dword [live_mode], 4          ; an invalid commitment has no training authority
    mov rdi, r13
    mov rsi, r12
    lea rdx, [key_live_commitment]
    call openresponses_find_field
    call read_hex_string_start
    jc .done
    cmp rdx, r12
    jae .done
    cmp byte [rdx], '"'
    jne .done
    mov [request_commitment], rax
    mov rdi, r13
    mov rsi, r12
    lea rdx, [key_guard_suite]
    call openresponses_find_field
    test rax, rax
    jz .start_trial
    call read_hex_string_start
    jc .done
    cmp rdx, r12
    jae .done
    cmp byte [rdx], '"'
    jne .done
    test rax, rax
    jz .done
    mov [request_suite_head], rax
.start_trial:
    mov rdi, r13
    mov rsi, r12
    lea rdx, [key_live_gate]
    call openresponses_find_field
    test rax, rax
    jz .trial_ready
    mov rbx, rax
    mov rdi, rax
    mov rdx, r12
    lea rsi, [value_activation_gate]
    call ouro_json_string_is
    test eax, eax
    jz .linear_gate
    cmp dword [request_domain], LIVE_DOUBLE_COUNT_TAG
    jne .done
    mov dword [request_gate], 1
    jmp .trial_ready
.linear_gate:
    mov rdi, rbx
    lea rsi, [value_linear_gate]
    mov rdx, r12
    call ouro_json_string_is
    test eax, eax
    jz .done
    cmp dword [request_domain], LIVE_DOUBLE_COUNT_TAG
    jne .done
    mov dword [request_gate], 2
.trial_ready:
    mov dword [live_mode], 11
    jmp .encode
.confirm:
    mov rdi, rbx
    lea rsi, [target_exact_confirm]
    mov rdx, r12
    call ouro_json_string_is
    test eax, eax
    jz .done
    mov dword [live_mode], 4
    cmp qword [proposal_len], 0
    je .encode
    cmp dword [shadow_confirm], 0
    je .encode
    cmp dword [shadow_screen_complete], 1
    jne .encode
    mov rdi, r13
    mov rsi, r12
    lea rdx, [key_live_nonce]
    call openresponses_find_field
    call read_hex_string_start
    jc .encode
    mov [reveal_key], rax
    mov rdi, rdx
    call read_hex_word
    jc .encode
    cmp rdx, r12
    jae .encode
    cmp byte [rdx], '"'
    jne .encode
    lea rdi, [receipt_text]
    mov rsi, [receipt_len]
    mov rdx, [reveal_key]
    mov rcx, rax
    call receipt_commitment
    cmp rax, [shadow_commitment]
    sete byte [reveal_valid]
.encode:
    cmp dword [request_domain], 0
    je .tokenize
    mov eax, [live_mode]
    cmp eax, 0
    je .derive
    cmp eax, 2
    je .derive
    cmp eax, 4
    je .derive
    cmp eax, LIVE_GATE_EXAMPLE_MODE
    je .derive
    cmp eax, 11
    jne .disable
.derive:
    call double_line_count
    test rax, rax
    jz .disable
    mov [target_text], rax
    mov [ouro_transformer_live_target_len], rdx
.tokenize:
    mov rdi, [target_text]
    mov rsi, [ouro_transformer_live_target_len]
    lea rdx, [exact_tokens]
    mov ecx, LIVE_STEPS
    call tok_encode_bpe
    test rax, rax
    jz .done
    cmp rax, LIVE_STEPS
    ja .done
    mov r13, rax
    mov rdi, [target_text]
    mov rbx, [ouro_transformer_live_target_len]
    mov rdx, [g_ctx + CTX_TOK_OFFS_PTR]
    mov r8, [g_ctx + CTX_TOK_BYTES_PTR]
    lea r9, [exact_tokens]
    xor r10d, r10d
.token:
    mov eax, [r9 + r10 * 4]
    cmp eax, TOK_ENDOFTEXT
    jae .done
    mov esi, [rdx + rax * 4]
    mov ecx, [rdx + rax * 4 + 4]
    sub rcx, rsi
    jz .done
    cmp rcx, rbx
    ja .done
    sub rbx, rcx
    add rsi, r8
    repe cmpsb
    jne .done
    inc r10
    cmp r10, r13
    jb .token
    test rbx, rbx
    jnz .done
    mov [exact_count], r13
    jmp .done
.disable:
    mov qword [ouro_transformer_live_target_len], 0
.done:
    pop r13
    pop r12
    pop rbx
.return:
    ret

; A single successful wc line has a decimal count followed by space and a
; filename. Return the derived bytes and length, or zero for malformed input.
double_line_count:
    lea rsi, [receipt_text]
    mov rdi, rsi
    add rdi, [receipt_len]
.padding:
    cmp rsi, rdi
    jae .invalid
    cmp byte [rsi], ' '
    jne .first_digit
    inc rsi
    jmp .padding
.first_digit:
    cmp byte [rsi], '0'
    jb .invalid
    cmp byte [rsi], '9'
    ja .invalid
    xor eax, eax
    mov r8, 922337203685477580        ; floor((UINT64_MAX / 2) / 10)
.digit:
    cmp rsi, rdi
    jae .invalid
    movzx edx, byte [rsi]
    inc rsi
    cmp dl, ' '
    je .filename
    sub edx, '0'
    cmp edx, 9
    ja .invalid
    cmp rax, r8
    ja .invalid
    jb .append
    cmp edx, 7
    ja .invalid
.append:
    imul rax, rax, 10
    add rax, rdx
    jmp .digit
.filename:
    cmp rsi, rdi
    jae .invalid
    add rax, rax
    lea rsi, [count_text_end]
    mov rdi, rsi
    mov ecx, 10
.decimal:
    xor edx, edx
    div rcx
    add dl, '0'
    dec rsi
    mov [rsi], dl
    test rax, rax
    jnz .decimal
    sub rdi, rsi
    mov rdx, rdi
    mov rax, rsi
    ret
.invalid:
    xor eax, eax
    ret

read_hex_string_start:
    test rax, rax
    jz .bad_hex
    cmp rax, r12
    jae .bad_hex
    cmp byte [rax], '"'
    jne .bad_hex
    lea rdi, [rax + 1]
    mov rsi, r12
    jmp read_hex_word
.bad_hex:
    stc
    ret

; rdi/rsi: bounded hex span. Read exactly 16 lowercase digits into a word.
; Return the next byte in rdx and set CF on invalid input.
read_hex_word:
    lea rdx, [rdi + 16]
    cmp rdx, rsi
    ja .bad
    xor eax, eax
.digit:
    movzx ecx, byte [rdi]
    sub ecx, '0'
    cmp ecx, 9
    jbe .append
    sub ecx, 'a' - '0'
    cmp ecx, 5
    ja .bad
    add ecx, 10
.append:
    shl rax, 4
    or rax, rcx
    inc rdi
    cmp rdi, rdx
    jb .digit
    clc
    ret
.bad:
    stc
    ret

%include "ouroboros/transformer-live-hash.inc"

; r13/r12: metadata span. Authenticate the next guard without consuming it.
; Its payload is the raw receipt followed by the next commitment as a LE word.
check_guard_commitment:
    sub rsp, 8
    mov rdi, r13
    mov rsi, r12
    lea rdx, [key_guard_next]
    call openresponses_find_field
    call read_hex_string_start
    jc .done
    cmp rdx, r12
    jae .done
    cmp byte [rdx], '"'
    jne .done
    mov ecx, [shadow_guard_cursor]
    test rax, rax
    jz .last
    cmp ecx, LIVE_GUARD_LIMIT - 1
    jae .done
    jmp .nonce
.last:
    cmp ecx, 1
    jb .done
.nonce:
    mov [request_next_guard], rax
    mov rdi, r13
    mov rsi, r12
    lea rdx, [key_live_nonce]
    call openresponses_find_field
    call read_hex_string_start
    jc .done
    mov [reveal_key], rax
    mov rdi, rdx
    call read_hex_word
    jc .done
    cmp rdx, r12
    jae .done
    cmp byte [rdx], '"'
    jne .done
    mov rcx, [receipt_len]
    lea rsi, [receipt_text]
    lea rdi, [guard_payload]
    rep movsb
    mov rdx, [request_next_guard]
    mov [rdi], rdx
    mov rcx, rax
    lea rdi, [guard_payload]
    mov rsi, [receipt_len]
    add rsi, 8
    mov rdx, [reveal_key]
    call receipt_commitment
    cmp rax, [shadow_guard_chain]
    sete byte [request_guard_valid]
.done:
    add rsp, 8
    ret

; rdi: zero-based answer position. Snapshot its normalized representation
; and score learned rows for this position. Ordinary prompts bypass this head.
ouro_transformer_live_apply:
    test rdi, rdi
    jnz .position
    mov dword [ouro_transformer_live_delta], 0
    mov dword [ouro_transformer_live_later_delta], 0
.position:
    cmp qword [ouro_transformer_live_target_len], 0
    je .return
    cmp rdi, LIVE_STEPS
    jae .return
    mov r8, rdi
    imul rax, rdi, LIVE_ROW_BYTES
    mov rsi, [g_ctx + CTX_BUF_X]
    lea rdi, [generated_features]
    add rdi, rax
    mov r9, rdi
    mov rcx, [g_ctx + CTX_DIM]
    rep movsd
    mov rdi, r8
    mov rsi, r9
    cmp dword [shadow_active], 0
    jne project_weights
    jmp ouro_transformer_live_project
.return:
    ret

; rdi: answer position; esi: selected token, including EOS. At the first
; mismatch, compute how far to move both scores to reverse this decision.
ouro_transformer_live_record:
    cmp qword [ouro_transformer_live_target_len], 0
    je .done
    cmp rdi, LIVE_STEPS
    jae .done
    lea rax, [generated_tokens]
    mov [rax + rdi * 4], esi
    cmp dword [shadow_active], 0
    jne .done
    mov rcx, [exact_count]
    test rcx, rcx
    jz .done
    cmp dword [first_error_step], 0
    jne .done
    mov edx, [g_ctx + CTX_EOS_1]
    cmp rdi, rcx
    ja .done
    je .expected
    lea rax, [exact_tokens]
    mov edx, [rax + rdi * 4]
.expected:
    cmp esi, edx
    je .done
    cmp dword [live_mode], 2
    je .guard_position
    cmp dword [live_mode], 4
    je .guard_position
    mov rax, [g_ctx + CTX_BUF_LOGITS]
    vmovss xmm0, [rax + rsi * 4]
    subss xmm0, [rax + rdx * 4]
    ucomiss xmm0, xmm0
    jp .invalid_margin
    mulss xmm0, [half]
    addss xmm0, [correction_padding]
    maxss xmm0, [correction_min_step]
    minss xmm0, [correction_max_step]
    movss [first_error_step], xmm0
    mov [first_error_position], edi
    or edi, LIVE_EXACT_TAG
    or edi, [request_domain]
    shl rdi, 32
    or rdx, rdi
    or rsi, rdi
    mov [staged_keys], rdx
    mov [staged_keys + 8], rsi
    ret
.invalid_margin:
    mov dword [first_error_step], -1
.done:
    ret
.guard_position:
    cmp dword [guard_error_position], -1
    jne .done
    mov [guard_error_position], edi
    ret

align 16
ouro_transformer_live_project:
    ret
    times 15 nop

project_weights:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 16
    mov r14, rdi
    mov r15, rsi
    mov rbx, [g_ctx + CTX_DIM]
    xor r12d, r12d
    lea r13, [live_weights]
    lea rax, [row_keys]
    mov rcx, [ouro_transformer_live_rows]
    cmp dword [shadow_active], 0
    je .bank
    lea r13, [shadow_weights]
    lea rax, [shadow_keys]
    mov rcx, [shadow_rows]
.bank:
    mov [rsp], rax
    mov [rsp + 8], rcx
.row:
    cmp r12, [rsp + 8]
    jae .done
    mov rax, [rsp]
    mov ecx, [rax + r12 * 8 + 4]
    mov edx, ecx
    and edx, LIVE_DOUBLE_COUNT_TAG
    cmp edx, [request_domain]
    jne .next
    and ecx, ~LIVE_DOUBLE_COUNT_TAG
    mov edx, r14d
    test ecx, LIVE_EXACT_TAG
    jz .position
    cmp qword [exact_count], 0
    je .next
    or edx, LIVE_EXACT_TAG
    test ecx, LIVE_GATE_TAG
    jnz .gated
    test ecx, LIVE_PREVIOUS_TAG
    jz .position
    mov edx, ecx
    and edx, ~(LIVE_EXACT_TAG | LIVE_PREVIOUS_TAG)
    shr edx, LIVE_ANCHOR_SHIFT
    inc edx
    cmp r14d, edx
    jb .next
    mov r8d, r14d
    sub r8d, edx
    lea rax, [generated_tokens]
    mov edx, [rax + r8 * 4]
    and ecx, LIVE_ANCHOR_TOKEN_MASK
.position:
    cmp ecx, edx
    jne .next
    mov rdi, r13
    mov rsi, r15
    mov rdx, rbx
    call dot_f32_avx2
    ucomiss xmm0, xmm0
    jp .next
    mov rax, [rsp]
    test dword [rax + r12 * 8 + 4], LIVE_EXACT_TAG
    jz .regular_cap
    minss xmm0, [exact_score_cap]
    maxss xmm0, [exact_score_floor]
    jmp .track_delta
.gated:
    test r14d, r14d
    jnz .next
    mov rdi, r13
    mov rsi, r15
    mov rdx, rbx
    call dot_f32_avx2
    mov rax, [rsp]
    mov ecx, [rax + r12 * 8 + 4]
    mov eax, ecx
    and eax, LIVE_GATE_THRESHOLD_MASK
    shr eax, LIVE_GATE_THRESHOLD_SHIFT
    vcvtsi2ss xmm1, xmm1, eax
    mulss xmm0, [gate_scale]
    ucomiss xmm0, xmm1
    jbe .next
    mov eax, ecx
    and eax, LIVE_GATE_GAIN_MASK
    shr eax, LIVE_GATE_GAIN_SHIFT
    vcvtsi2ss xmm0, xmm0, eax
    mulss xmm0, [gate_quantum]
    test ecx, LIVE_GATE_NEGATIVE
    jz .track_delta
    xorps xmm1, xmm1
    subss xmm1, xmm0
    movaps xmm0, xmm1
    jmp .track_delta
.regular_cap:
    minss xmm0, [score_cap]
    maxss xmm0, [score_floor]
.track_delta:
    movaps xmm1, xmm0
    lea rax, [ouro_transformer_live_delta]
    lea rdx, [ouro_transformer_live_later_delta]
    test r14, r14
    cmovnz rax, rdx
    maxss xmm1, [rax]
    vmovss [rax], xmm1
    mov rax, [g_ctx + CTX_BUF_LOGITS]
    mov rdx, [rsp]
    mov ecx, [rdx + r12 * 8]
    addss xmm0, [rax + rcx * 4]
    movss [rax + rcx * 4], xmm0
.next:
    add r13, LIVE_ROW_BYTES
    inc r12
    jmp .row
.done:
    add rsp, 16
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; rdi/rsi: the completed answer. Only a failed, attested exercise can
; request a private decision from the transformer.
ouro_transformer_live_self_needed:
    xor eax, eax
    test dword [live_mode], 1
    jz .done
    cmp dword [live_mode], 3
    jb .done
    cmp qword [exact_count], 0
    je .done
    cmp dword [first_error_step], 0
    jle .done
    cmp qword [proposal_len], 0
    jne .done
    cmp qword [ouro_transformer_live_trials], LIVE_UPDATE_LIMIT
    jae .done
    mov rcx, [ouro_transformer_live_target_len]
    cmp rsi, rcx
    jne .needed
    mov rsi, [target_text]
    repe cmpsb
    je .done
.needed:
    mov eax, 1
    cmp dword [live_mode], 9
    jae .search
    cmp dword [live_mode], 7
    je .compose
    cmp dword [live_mode], 5
    jne .done
    cmp dword [first_error_position], 0
    je .done
    mov eax, 2
.done:
    ret
.compose:
    mov eax, 3
    ret
.search:
    cmp dword [first_error_position], 0
    jne .search_ready
    cmp dword [protected_count], 2
    jb .search_ready
    mov rcx, [ouro_transformer_live_updates]
    cmp rcx, [protected_base]
    jne .search_ready
    mov rcx, [staged_keys]
    bts rcx, 61
    cmp rcx, [protected_expected]
    jne .search_ready
    mov rcx, [staged_keys + 8]
    bts rcx, 61
    cmp rcx, [protected_rejected]
    jne .search_ready
    mov ecx, [protected_count]
    shl ecx, GRAPH_CONTEXT_SHIFT
    cmp dword [request_gate], 0
    je .choose_operator
    cmp dword [request_gate], 1
    jne .store_context
    or ecx, GRAPH_GATE_KEY
.store_context:
    mov [edit_context], ecx
.search_ready:
    mov eax, 4
    ret
.choose_operator:
    mov [edit_context], ecx
    mov eax, 5
    ret

; Compare the model's two operator logits, conditioned on outcomes for
; this error and the current protection count. At position zero the only
; non-abstaining recipes are 00, 09 and 90, so three losses exhaust an operator.
ouro_transformer_live_choose_operator:
    sub rsp, 16
    movss xmm0, [rdi]
    movss xmm1, [rdi + 4]
    xor eax, eax
    ucomiss xmm1, xmm0
    seta al
    mov [operator_raw_choice], eax
    inc dword [operator_decisions]
    vmovss [rsp], xmm0
    vmovss [rsp + 4], xmm1
    mov qword [rsp + 8], 0
    mov r8, [staged_keys]
    mov r9, [staged_keys + 8]
    bts r8, 61
    bts r9, 61
    mov eax, [edit_context]
    shl rax, 32
    or r8, rax
    lea r10, [ouro_transformer_live_feedback_table]
    lea r11, [r10 + FEEDBACK_TABLE_BYTES]
    mov rdx, ((GRAPH_RECIPE_MASK | GRAPH_GATE_KEY) << 32)
    not rdx
.feedback:
    cmp [r10 + 8], r9
    jne .advance
    mov rax, [r10]
    and rax, rdx
    cmp rax, r8
    jne .advance
    xor ecx, ecx
    test dword [r10 + 4], GRAPH_GATE_KEY
    setnz cl
    movss xmm0, [r10 + 20]
    xorps xmm1, xmm1
    ucomiss xmm1, xmm0
    jbe .weight
    inc dword [rsp + 8 + rcx * 4]
.weight:
    mulss xmm0, [operator_credit]
    addss xmm0, [rsp + rcx * 4]
    movss [rsp + rcx * 4], xmm0
.advance:
    add r10, FEEDBACK_ENTRY_BYTES
    cmp r10, r11
    jb .feedback
    xor eax, eax
    cmp dword [rsp + 12], 3
    jae .linear
    mov eax, 1
    cmp dword [rsp + 8], 3
    jae .selected
    movss xmm0, [rsp + 4]
    xor eax, eax
    ucomiss xmm0, [rsp]
    seta al
    jmp .selected
.linear:
    cmp dword [rsp + 8], 3
    jb .selected
    mov eax, -1
.selected:
    mov [operator_choice], eax
    cmp eax, 1
    jne .return
    or dword [edit_context], GRAPH_GATE_KEY
.return:
    add rsp, 16
    ret

; rdi/rsi: the model's decision logits and count. The seven-action menu
; additionally allows predecessor-keyed sharing, with no policy adjustment.
ouro_transformer_live_self_choose:
    sub rsp, 24
    cmp esi, 7
    je .architecture
    mov [rsp + 16], rdi
    mov esi, 4
    call argmax_f32
    mov [ouro_transformer_live_self_raw_choice], rax
    mov rdi, [staged_keys]
    mov rsi, [staged_keys + 8]
    mov [decision_expected], rdi
    mov [decision_rejected], rsi
    call find_feedback
    mov rdi, [rsp + 16]
    movups xmm0, [rdi]
    test rax, rax
    jz .adjusted
    addps xmm0, [rax + 16]
.adjusted:
    movups [rsp], xmm0
    mov rdi, rsp
    mov esi, 4
    call argmax_f32
    mov [chosen_edit], eax
    mov [ouro_transformer_live_self_choice], rax
    inc qword [ouro_transformer_live_self_choices]
    test eax, eax
    jz .done
    movss xmm0, [rsp + rax * 4]
    movss xmm1, [negative_infinity]
    xor ecx, ecx
.alternative:
    cmp ecx, eax
    je .next
    maxss xmm1, [rsp + rcx * 4]
.next:
    inc ecx
    cmp ecx, 4
    jb .alternative
    subss xmm0, xmm1
    addss xmm0, [feedback_success]
    maxss xmm0, [feedback_min_penalty]
    minss xmm0, [feedback_max_penalty]
    movss [decision_penalty], xmm0
.done:
    add rsp, 24
    ret
.architecture:
    call argmax_f32
    mov [ouro_transformer_live_self_raw_choice], rax
    mov [ouro_transformer_live_self_choice], rax
    inc qword [ouro_transformer_live_self_choices]
    cmp eax, 4
    jb .local
    mov dword [chosen_scope], 1
    mov dword [chosen_scope + 4], 1
    sub eax, 3
.local:
    mov [chosen_edit], eax
    jmp .done

ouro_transformer_live_anchor_limit:
    mov eax, [first_error_position]
    mov edx, LIVE_ANCHOR_MAX
    cmp eax, edx
    cmova eax, edx
    ret

; Two independently generated fields. 9 omits that edge, 0 anchors it to
; the error position, and 1..8 reuses it after the selected earlier token.
ouro_transformer_live_compose:
    mov r8d, edx                     ; raw-logit selection when search supplied it
    mov edx, edi
    imul edx, 10
    add edx, esi
    mov [ouro_transformer_live_self_choice], rdx
    mov [ouro_transformer_live_self_raw_choice], rdx
    inc qword [ouro_transformer_live_self_choices]
    cmp dword [live_mode], 9
    jb .scopes
    mov [ouro_transformer_live_self_raw_choice], r8
    mov eax, edx
    shl eax, GRAPH_RECIPE_SHIFT
    or eax, [edit_context]
    shl rax, 32
    mov rcx, [staged_keys]
    bts rcx, 61                      ; GRAPH_FEEDBACK_TAG in the upper dword
    or rcx, rax
    mov [decision_expected], rcx
    mov rcx, [staged_keys + 8]
    bts rcx, 61
    mov [decision_rejected], rcx
    mov eax, [feedback_min_penalty]
    mov [decision_penalty], eax
.scopes:
    xor eax, eax
    cmp edi, 9
    je .negative
    mov [chosen_scope], edi
    mov eax, 2
.negative:
    cmp esi, 9
    je .store
    mov [chosen_scope + 4], esi
    xor eax, 3
.store:
    mov [chosen_edit], eax
    ret

; rdi: ten logits, esi: chosen first digit or -1 for the first field.
; Prefer groups with useful guard outcomes, and mask exact rejected
; recipes for the same error in the second field. Return choice / raw choice
; in eax / edx, with -1 when no eligible recipe remains. 99 is abstention.
ouro_transformer_live_search_digit:
    push rbx
    push r12
    push r13
    sub rsp, 16
    mov r12d, esi
    mov rsi, rdi
    lea rbx, [graph_scores]
    mov rdi, rbx
    mov ecx, 10
    rep movsd
    lea rdi, [graph_rejected]
    xor eax, eax
    mov ecx, 10
    rep stosd
    call ouro_transformer_live_anchor_limit
    mov r13d, eax
    lea ecx, [r13 + 1]
.unavailable:
    cmp ecx, 9
    jae .history
    mov dword [rbx + rcx * 4], 0xff800000
    inc ecx
    jmp .unavailable
.history:
    mov rdi, rbx
    mov esi, 10
    call argmax_f32
    mov [rsp], eax
    mov r8, [staged_keys]
    mov r9, [staged_keys + 8]
    bts r8, 61
    bts r9, 61
    mov eax, [edit_context]
    shl rax, 32
    or r8, rax
    lea r10, [ouro_transformer_live_feedback_table]
    lea r11, [r10 + FEEDBACK_TABLE_BYTES]
.slot:
    cmp [r10 + 8], r9
    jne .next
    mov rax, [r10]
    mov rdx, rax
    shr rdx, 32
    and edx, GRAPH_RECIPE_MASK
    shr edx, GRAPH_RECIPE_SHIFT
    mov rcx, GRAPH_RECIPE_MASK
    shl rcx, 32
    not rcx
    and rax, rcx
    cmp rax, r8
    jne .next
    mov eax, edx
    xor edx, edx
    mov ecx, 10
    div ecx                          ; eax first, edx second
    test r12d, r12d
    js .first
    cmp eax, r12d
    jne .next
    xorps xmm0, xmm0
    ucomiss xmm0, [r10 + 20]
    ja .mask
    mov eax, edx
    jmp .score
.mask:
    mov dword [rbx + rdx * 4], 0xff800000
    jmp .next
.first:
    ; A different first digit can still lead back to a useful second
    ; field. Use a soft preference here, never a hard exclusion.
    movss xmm1, [r10 + 20]
    xorps xmm0, xmm0
    ucomiss xmm0, xmm1
    jbe .prefix_credit
    lea rcx, [graph_rejected]
    inc dword [rcx + rax * 4]
.prefix_credit:
    mulss xmm1, [graph_prefix_credit]
    jmp .apply
.score:
    movss xmm1, [r10 + 20]
.apply:
    movss xmm0, [rbx + rax * 4]
    addss xmm0, xmm1
    movss [rbx + rax * 4], xmm0
.next:
    add r10, FEEDBACK_ENTRY_BYTES
    cmp r10, r11
    jb .slot
    test r12d, r12d
    jns .select
    lea rdx, [graph_rejected]
    lea eax, [r13 + 2]               ; position zero, available anchors, omit
    xor ecx, ecx
.exhaustion:
    cmp [rdx + rcx * 4], eax
    jb .next_prefix
    mov dword [rbx + rcx * 4], 0xff800000
.next_prefix:
    inc ecx
    cmp ecx, 9                        ; 99 remains available as abstention
    jb .exhaustion
.select:
    mov rdi, rbx
    mov esi, 10
    call argmax_f32
    cmp dword [rbx + rax * 4], 0xff800000
    jne .return
    mov eax, -1
.return:
    mov edx, [rsp]
    add rsp, 16
    pop r13
    pop r12
    pop rbx
    ret
; rdi/rsi: the expected and rejected token keys. Return the matching
; preference row or zero. The key includes the output position.
find_feedback:
    lea rax, [ouro_transformer_live_feedback_table]
    mov ecx, FEEDBACK_SLOTS
.slot:
    cmp [rax], rdi
    jne .next
    cmp [rax + 8], rsi
    je .found
.next:
    add rax, FEEDBACK_ENTRY_BYTES
    dec ecx
    jnz .slot
    xor eax, eax
.found:
    ret

; edi sign: reward or penalize the decision that produced the staged
; readout. Infrastructure failures and fixed heuristics provide no signal.
record_guard_feedback:
    mov qword [previous_feedback_slot], 0
    cmp dword [shadow_action], 0
    je .done
    cmp qword [ouro_stop_requested], 0
    jne .done
    sub rsp, 8
    mov [rsp], edi
    mov rdi, [shadow_expected]
    mov rsi, [shadow_rejected]
    call find_feedback
    mov r8d, [rsp]
    add rsp, 8
    mov r9d, [ouro_transformer_live_feedback_cursor]
    xor edx, edx
    test rax, rax
    jnz .previous
    mov ecx, r9d
    imul rcx, FEEDBACK_ENTRY_BYTES
    lea rax, [ouro_transformer_live_feedback_table]
    add rax, rcx
    mov edx, 1
.previous:
    mov [previous_feedback_slot], rax
    mov [previous_feedback_cursor], r9d
    movaps xmm0, [rax]
    movaps xmm1, [rax + 16]
    movaps [previous_feedback_row], xmm0
    movaps [previous_feedback_row + 16], xmm1
    test edx, edx
    jz .reward
    inc r9d
    and r9d, FEEDBACK_SLOTS - 1
    mov [ouro_transformer_live_feedback_cursor], r9d
    mov [rax], rdi
    mov [rax + 8], rsi
    xorps xmm0, xmm0
    movaps [rax + 16], xmm0
.reward:
    mov ecx, [shadow_action]
    lea rax, [rax + rcx * 4 + 16]
    movss xmm0, [rax]
    test r8d, r8d
    js .penalty
    addss xmm0, [feedback_success]
    minss xmm0, [feedback_ceiling]
    jmp .store
.penalty:
    subss xmm0, [shadow_penalty]
    maxss xmm0, [feedback_floor]
.store:
    movss [rax], xmm0
    inc qword [ouro_transformer_live_feedback_updates]
    mov eax, 1
    ret
.done:
    xor eax, eax
    ret

rollback_guard_feedback:
    mov rax, [previous_feedback_slot]
    test rax, rax
    jz .done
    movaps xmm0, [previous_feedback_row]
    movaps xmm1, [previous_feedback_row + 16]
    movaps [rax], xmm0
    movaps [rax + 16], xmm1
    mov edx, [previous_feedback_cursor]
    mov [ouro_transformer_live_feedback_cursor], edx
    dec qword [ouro_transformer_live_feedback_updates]
.done:
    ret

; rdi/rsi: answer bytes; rdx: generated token count.
; At EOS verify the whole receipt, stage every row and check capacity before
; publishing any update. Switch on the native projection on the first commit.
ouro_transformer_live_commit:
    cmp dword [live_mode], LIVE_GATE_EXAMPLE_MODE
    je save_gate_example
    cmp dword [request_domain], 0
    je .legacy_mode
    cmp dword [live_mode], 11
    jne .return
.legacy_mode:
    cmp dword [live_mode], 2
    je .return
    cmp dword [live_mode], 4
    je .return
    cmp qword [ouro_transformer_live_state], 0
    je .train
    test dword [live_mode], 1          ; a state file carries only validated updates
    jz .return
.train:
    mov r8, [ouro_transformer_live_target_len]
    test r8, r8
    jz .return
    cmp rdx, LIVE_STEPS
    ja .return
    mov eax, LIVE_UPDATE_LIMIT
    cmp qword [ouro_transformer_live_state], 0
    je .limit
    mov eax, LIVE_STATE_UPDATE_LIMIT
.limit:
    cmp [ouro_transformer_live_updates], rax
    jae .return
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12, rdx
    xor r13d, r13d
    cmp rsi, r8
    jne .correction
    mov rcx, r8
    mov rsi, [target_text]
    repe cmpsb
    jne .correction
    test dword [live_mode], 1
    jnz .done
    lea rdi, [generated_tokens]
    lea rsi, [staged_keys]
    xor ecx, ecx
.answer_key:
    mov eax, [rdi + rcx * 4]
    cmp eax, TOK_ENDOFTEXT
    jae .done
    mov edx, ecx
    cmp qword [exact_count], 0
    je .answer_position
    or edx, LIVE_EXACT_TAG
.answer_position:
    shl rdx, 32
    or rax, rdx
    mov [rsi + rcx * 8], rax
    inc rcx
    cmp rcx, r12
    jb .answer_key
    jmp .begin_stage
.correction:
    cmp dword [first_error_step], 0
    jle .done
    test dword [live_mode], 1
    jz .correction_rows
    cmp qword [exact_count], 0
    je .done
    cmp qword [proposal_len], 0
    jne .done
    cmp qword [ouro_transformer_live_trials], LIVE_UPDATE_LIMIT
    jae .done
.correction_rows:
    mov r12d, 2
    mov r13d, 1
    cmp dword [live_mode], 3
    jb .begin_stage
    mov r13d, [chosen_edit]
    test r13d, r13d
    jz .done
    cmp r13d, 1
    je .scope
    mov r12d, 1
    cmp r13d, 2
    je .scope
    mov rax, [staged_keys + 8]
    mov [staged_keys], rax
.scope:
    xor r10d, r10d
    lea r11, [staged_keys]
.edge:
    mov eax, r10d
    cmp r13d, 3
    jne .distance
    mov eax, 1
.distance:
    lea rdx, [chosen_scope]
    mov eax, [rdx + rax * 4]
    test eax, eax
    jz .next_edge
    mov ecx, [first_error_position]
    cmp ecx, eax
    jb .done
    sub ecx, eax
    lea rdx, [generated_tokens]
    mov edx, [rdx + rcx * 4]
    cmp edx, TOK_ENDOFTEXT
    jae .done
    dec eax
    shl eax, LIVE_ANCHOR_SHIFT
    or edx, eax
    or edx, LIVE_EXACT_TAG | LIVE_PREVIOUS_TAG
    or edx, [request_domain]
    mov [r11 + r10 * 8 + 4], edx
.next_edge:
    inc r10
    cmp r10, r12
    jb .edge
.begin_stage:
    mov rbx, [g_ctx + CTX_DIM]
    mov r14, [ouro_transformer_live_rows]
    mov dword [protected_stage], 0
    mov dword [staged_gate_examples], 0
    cmp dword [request_domain], LIVE_DOUBLE_COUNT_TAG
    jne .staging
    cmp qword [chosen_scope], 0
    jne .staging
    call prepare_protected_direction
    mov [protected_stage], eax
    test dword [edit_context], GRAPH_GATE_KEY
    jz .staging
    cmp eax, 2
    jb .done
    call calibrate_activation_gate
    test eax, eax
    jz .done
.staging:
    xor r15d, r15d
.stage:
    cmp r15, r12
    jae .publish
    lea rax, [staged_keys]
    mov eax, [rax + r15 * 8 + 4]
    and eax, ~LIVE_EXACT_TAG
    test r13d, r13d
    cmovnz eax, [first_error_position]
    imul rax, LIVE_ROW_BYTES
    lea rdi, [generated_features]
    add rdi, rax
    mov rsi, rdi
    cmp dword [protected_stage], 0
    je .norm
    lea rdi, [protected_direction]
.norm:
    mov rdx, rbx
    call dot_f32_avx2
    ucomiss xmm0, [min_norm]
    jb .done
    vmovd eax, xmm0
    and eax, 0x7f800000
    cmp eax, 0x7f800000
    je .done
    vmovss xmm1, [learn_step]
    test r13d, r13d
    jz .scale
    vmovss xmm1, [first_error_step]
    cmp r13d, 1
    je .paired_sign
    addss xmm1, xmm1
    minss xmm1, [exact_score_cap]
    cmp r13d, 2
    je .scale
    jmp .negate
.paired_sign:
    test r15, r15
    jz .scale
.negate:
    vmovd eax, xmm1
    xor eax, 0x80000000
    vmovd xmm1, eax
.scale:
    test dword [edit_context], GRAPH_GATE_KEY
    jz .linear_scale
    ; Encode the threshold and signed fixed logit gain in the row key.
    lea rax, [staged_keys]
    mov edx, [gate_threshold]
    shl edx, LIVE_GATE_THRESHOLD_SHIFT
    or edx, LIVE_GATE_TAG
    vmovd ecx, xmm1
    test ecx, ecx
    jns .gate_gain
    or edx, LIVE_GATE_NEGATIVE
    and ecx, 0x7fffffff
    vmovd xmm1, ecx
.gate_gain:
    addss xmm1, xmm1
    roundss xmm1, xmm1, 2
    cvttss2si ecx, xmm1
    shl ecx, LIVE_GATE_GAIN_SHIFT
    or edx, ecx
    or [rax + r15 * 8 + 4], edx
    vmovss xmm1, [gate_inverse_norm]
    jmp .save_scale
.linear_scale:
    divss xmm1, xmm0
.save_scale:
    lea rax, [staged_scales]
    movss [rax + r15 * 4], xmm1
    lea rax, [staged_keys]
    mov r8, [rax + r15 * 8]
    lea rdi, [row_keys]
    xor ecx, ecx
.find:
    cmp rcx, [ouro_transformer_live_rows]
    jae .new
    cmp r8, [rdi + rcx * 8]
    jne .next_row
    bt r8, 59
    jc .done                         ; a gated vector is calibrated once
    jmp .stage_row
.next_row:
    inc rcx
    jmp .find
.new:
    cmp r14, LIVE_ROWS
    jae .done
    mov rcx, r14
    inc r14
.stage_row:
    lea rax, [staged_rows]
    mov [rax + r15 * 4], ecx
    inc r15
    jmp .stage
.publish:
    test dword [live_mode], 1
    jnz .seed_shadow
    call install_projection
    test eax, eax
    jz .done
    jmp .ready
.seed_shadow:
    mov rcx, [ouro_transformer_live_rows]
    lea rsi, [row_keys]
    lea rdi, [shadow_keys]
    rep movsq
    imul rcx, [ouro_transformer_live_rows], LIVE_ROW_BYTES / 8
    lea rsi, [live_weights]
    lea rdi, [shadow_weights]
    rep movsq
    ; After a rejected larger proposal, slots beyond the active row count
    ; may still contain candidate data. Zero only the newly reserved rows.
    mov rcx, r14
    sub rcx, [ouro_transformer_live_rows]
    imul rcx, LIVE_ROW_BYTES / 8
    xor eax, eax
    rep stosq
.ready:
    xor r15d, r15d
.update:
    cmp r15, r12
    jae .published
    lea rax, [staged_rows]
    mov ecx, [rax + r15 * 4]
    lea rax, [staged_keys]
    mov rax, [rax + r15 * 8]
    lea rdi, [row_keys]
    lea rdx, [live_weights]
    test dword [live_mode], 1
    jz .write_row
    lea rdi, [shadow_keys]
    lea rdx, [shadow_weights]
.write_row:
    mov [rdi + rcx * 8], rax
    mov rdi, rdx
    imul rcx, LIVE_ROW_BYTES
    add rdi, rcx
    shr rax, 32
    and eax, ~LIVE_EXACT_TAG
    test r13d, r13d
    cmovnz eax, [first_error_position]
    imul rax, LIVE_ROW_BYTES
    lea rsi, [generated_features]
    add rsi, rax
    cmp dword [protected_stage], 0
    je .write_direction
    lea rsi, [protected_direction]
.write_direction:
    mov rdx, rbx
    lea rax, [staged_scales]
    movss xmm0, [rax + r15 * 4]
    call saxpy_f32_avx2
    inc r15
    jmp .update
.published:
    test dword [live_mode], 1
    jnz .pending
    mov [ouro_transformer_live_rows], r14
    add [ouro_transformer_live_tokens], r12
    add [ouro_transformer_live_exact_updates], r13
    inc qword [ouro_transformer_live_updates]
    cmp qword [proposal_len], 0
    je .done
    call reject_trial                 ; the production base has changed
    jmp .done
.pending:
    mov [shadow_rows], r14
    mov [shadow_edits], r12
    mov rax, [chosen_scope]
    test rax, rax
    setnz al
    movzx eax, al
    mov [shadow_shared], eax
    mov eax, [protected_stage]
    mov [shadow_protected], eax
    mov ecx, [staged_gate_examples]
    mov [shadow_gate_examples], ecx
    test eax, eax
    setnz al
    movzx eax, al
    add [ouro_transformer_live_protected_trials], rax
    mov eax, [first_error_position]
    mov [shadow_position], eax
    mov eax, [request_domain]
    mov [shadow_domain], eax
    mov eax, [chosen_edit]
    cmp dword [live_mode], 9
    jae .graph_action
    cmp dword [live_mode], 5
    jb .save_action
    xor eax, eax                     ; the earlier four-action scores do not apply
    jmp .save_action
.graph_action:
    mov eax, 1                       ; a compositional recipe uses one reward slot
.save_action:
    mov [shadow_action], eax
    test eax, eax
    jz .save_trial
    mov rax, [decision_expected]
    mov [shadow_expected], rax
    mov rax, [decision_rejected]
    mov [shadow_rejected], rax
    mov eax, [decision_penalty]
    mov [shadow_penalty], eax
.save_trial:
    mov rax, [ouro_transformer_live_updates]
    mov [shadow_base], rax
    mov rcx, [receipt_len]
    mov [proposal_len], rcx
    lea rdi, [proposal_text]
    lea rsi, [receipt_text]
    rep movsb
    mov dword [shadow_guard_cursor], 0
    mov dword [shadow_screen_complete], 0
    mov dword [screen_gain], 0
    mov dword [guard_gain], 0
    xor eax, eax
    cmp dword [live_mode], 11
    sete al
    mov [shadow_confirm], eax
    mov rax, [request_commitment]
    mov [shadow_commitment], rax
    mov rax, [request_suite_head]
    mov [shadow_guard_chain], rax
    inc qword [ouro_transformer_live_trials]
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
.return:
    ret

; Reduce interference along the basis built from previously correct answers.
prepare_protected_direction:
    xor eax, eax
    cmp dword [protected_count], 0
    je .return
    mov rdx, [ouro_transformer_live_updates]
    cmp rdx, [protected_base]
    jne .return
    mov rdx, [decision_expected]
    mov rcx, ((GRAPH_RECIPE_MASK | GRAPH_CONTEXT_MASK | GRAPH_GATE_KEY) << 32)
    not rcx
    and rdx, rcx
    cmp rdx, [protected_expected]
    jne .return
    mov rdx, [decision_rejected]
    cmp rdx, [protected_rejected]
    jne .return
    push r12
    sub rsp, 16
    imul eax, [first_error_position], LIVE_ROW_BYTES
    lea r12, [generated_features]
    add r12, rax
    lea rdi, [protected_direction]
    mov rsi, r12
    mov rcx, rbx
    rep movsd
    test dword [edit_context], GRAPH_GATE_KEY
    jz .project
    call combine_gate_examples
.project:
    lea rdi, [protected_direction]
    mov esi, [protected_count]
    vmovss xmm0, [protected_discount]
    call subtract_protected_projections
    mov rdi, r12
    mov rsi, r12
    mov rdx, rbx
    call dot_f32_avx2
    mulss xmm0, [min_protected_fraction]
    vmovss [rsp], xmm0
    lea rdi, [protected_direction]
    mov rsi, r12
    mov rdx, rbx
    call dot_f32_avx2
    xor eax, eax
    ucomiss xmm0, [rsp]
    cmovae eax, [protected_count]
    add rsp, 16
    pop r12
.return:
    ret

; Calibrate a step gate on the raw controls. Normalize the vector so the
; training activation scores 1 and require its strongest control to score less.
calibrate_activation_gate:
    push r12
    push r13
    push r14
    sub rsp, 16
    lea r12, [protected_direction]
    lea r13, [protected_controls]
    xor r14d, r14d
    mov rdi, r12
    lea rsi, [generated_features]    ; first answer position by construction
    mov rdx, rbx
    call dot_f32_avx2
    ucomiss xmm0, [min_norm]
    jb .fail
    vmovss xmm1, [full_projection]
    divss xmm1, xmm0
    vmovss [gate_inverse_norm], xmm1
    mov dword [gate_threshold], 0
.control:
    mov rdi, r12
    mov rsi, r13
    mov rdx, rbx
    call dot_f32_avx2
    mulss xmm0, [gate_inverse_norm]
    mulss xmm0, [gate_scale]
    xorps xmm1, xmm1
    maxss xmm0, xmm1
    ucomiss xmm0, [gate_scale]
    jae .fail
    cvttss2si eax, xmm0
    inc eax
    cmp eax, [gate_threshold]
    cmovb eax, [gate_threshold]
    mov [gate_threshold], eax
    add r13, LIVE_ROW_BYTES
    inc r14d
    cmp r14d, [protected_count]
    jb .control
    cmp dword [staged_gate_examples], 0
    je .check
    ; Split the margin between the nearest positive and negative examples.
    mov dword [rsp], 4096
    lea r13, [gate_example_features]
    xor r14d, r14d
.example:
    mov rdi, r12
    mov rsi, r13
    mov rdx, rbx
    call dot_f32_avx2
    mulss xmm0, [gate_inverse_norm]
    mulss xmm0, [gate_scale]
    vcvtsi2ss xmm1, xmm1, dword [gate_threshold]
    ucomiss xmm0, xmm1
    jbe .fail
    minss xmm0, [gate_scale]
    cvttss2si eax, xmm0
    cmp eax, [rsp]
    cmova eax, [rsp]
    mov [rsp], eax
    add r13, LIVE_ROW_BYTES
    inc r14d
    cmp r14d, [staged_gate_examples]
    jb .example
    add eax, [gate_threshold]
    shr eax, 1
    mov [gate_threshold], eax
.check:
    xor eax, eax
    cmp dword [gate_threshold], 4096
    setb al
    jmp .done
.fail:
    xor eax, eax
.done:
    add rsp, 16
    pop r14
    pop r13
    pop r12
    ret

; Capture a witnessed mistake, without making a proposal or changing weights.
save_gate_example:
    cmp qword [proposal_len], 0
    jne .return
    cmp qword [exact_count], 0
    je .return
    cmp dword [first_error_step], 0
    jle .return
    cmp dword [first_error_position], 0
    jne .return
    mov rcx, [ouro_transformer_live_target_len]
    cmp rsi, rcx
    jne .error_key
    mov rsi, [target_text]
    repe cmpsb
    je .return
.error_key:
    mov rax, [staged_keys]
    mov r8, [staged_keys + 8]
    mov r9, [ouro_transformer_live_updates]
    cmp rax, [gate_example_expected]
    jne .reset
    cmp r8, [gate_example_rejected]
    jne .reset
    cmp r9, [gate_example_generation]
    je .count
.reset:
    mov [gate_example_expected], rax
    mov [gate_example_rejected], r8
    mov [gate_example_generation], r9
    mov dword [gate_example_count], 0
.count:
    mov eax, [gate_example_count]
    cmp eax, LIVE_GATE_EXAMPLE_LIMIT
    jae .return
    sub rsp, 8
    call match_gate_example
    lea rsp, [rsp + 8]
    jc .return
    imul edi, eax, LIVE_ROW_BYTES
    lea rdx, [gate_example_features]
    add rdi, rdx
    lea rsi, [generated_features]
    mov rcx, [g_ctx + CTX_DIM]
    rep movsd
    imul edi, eax, LIVE_RECEIPT_CAP
    lea rdx, [gate_example_texts]
    add rdi, rdx
    mov rcx, [receipt_len]
    lea rdx, [gate_example_lengths]
    mov [rdx + rax * 8], rcx
    lea rsi, [receipt_text]
    rep movsb
    inc dword [gate_example_count]
.return:
    ret

; eax: number of positive examples to search. Carry marks receipt reuse.
match_gate_example:
    lea r9, [gate_example_lengths]
    lea r10, [gate_example_texts]
    jmp match_saved_receipt

; Blend the source activation with the centroid of the saved examples.
combine_gate_examples:
    mov eax, [gate_example_count]
    test eax, eax
    jz .return
    mov rcx, [ouro_transformer_live_updates]
    cmp rcx, [gate_example_generation]
    jne .return
    mov rdx, [decision_expected]
    mov rcx, ((GRAPH_RECIPE_MASK | GRAPH_CONTEXT_MASK | GRAPH_GATE_KEY | GRAPH_FEEDBACK_TAG) << 32)
    not rcx
    and rdx, rcx
    cmp rdx, [gate_example_expected]
    jne .return
    mov rdx, [decision_rejected]
    btr rdx, 61
    cmp rdx, [gate_example_rejected]
    jne .return
    ; Give the source and the centroid equal weight before normalization.
    sub rsp, 24
    mov [staged_gate_examples], eax
    vcvtsi2ss xmm1, xmm1, eax
    vmovss xmm0, [full_projection]
    divss xmm0, xmm1
    vmovss [rsp], xmm0
    lea rax, [gate_example_features]
    mov [rsp + 8], rax
    imul ecx, [staged_gate_examples], LIVE_ROW_BYTES
    add rcx, rax
    mov [rsp + 16], rcx
.example:
    lea rdi, [protected_direction]
    mov rsi, [rsp + 8]
    mov rdx, rbx
    vmovss xmm0, [rsp]
    call saxpy_f32_avx2
    add qword [rsp + 8], LIVE_ROW_BYTES
    mov rax, [rsp + 8]
    cmp rax, [rsp + 16]
    jb .example
    add rsp, 24
.return:
    ret

; rdi: direction to update, esi: number of existing basis vectors.
; xmm0: fraction of each orthogonal projection to subtract.
subtract_protected_projections:
    push r12
    push r13
    push r14
    push r15
    push rbx
    sub rsp, 16
    mov r12, rdi
    mov r13d, esi
    xor r14d, r14d
    lea r15, [protected_basis]
    mov rbx, [g_ctx + CTX_DIM]
    vmovss [rsp], xmm0
.basis:
    cmp r14d, r13d
    jae .done
    mov rdi, r12
    mov rsi, r15
    mov rdx, rbx
    call dot_f32_avx2
    lea rax, [protected_norms]
    divss xmm0, [rax + r14 * 4]
    mulss xmm0, [rsp]
    xorps xmm1, xmm1
    subss xmm1, xmm0
    vmovaps xmm0, xmm1
    mov rdi, r12
    mov rsi, r15
    mov rdx, rbx
    call saxpy_f32_avx2
    add r15, LIVE_ROW_BYTES
    inc r14d
    jmp .basis
.done:
    add rsp, 16
    pop rbx
    pop r15
    pop r14
    pop r13
    pop r12
    ret

; eax: number of saved protection receipts to search. Carry means a match.
match_protected_receipt:
    lea r9, [protected_lengths]
    lea r10, [protected_texts]

; eax: entry count, r9: lengths, r10: fixed-width receipt lines.
match_saved_receipt:
    xor r11d, r11d
    mov r8, [receipt_len]
.slot:
    cmp r11d, eax
    jae .missing
    cmp r8, [r9 + r11 * 8]
    jne .next
    imul esi, r11d, LIVE_RECEIPT_CAP
    add rsi, r10
    lea rdi, [receipt_text]
    mov rcx, r8
    repe cmpsb
    je .found
.next:
    inc r11d
    jmp .slot
.found:
    stc
    ret
.missing:
    clc
    ret

; Add a distinct regressed control to this error's bounded orthogonal basis.
save_protected_control:
    mov rax, [shadow_expected]
    mov rcx, ((GRAPH_RECIPE_MASK | GRAPH_CONTEXT_MASK | GRAPH_GATE_KEY) << 32)
    not rcx
    and rax, rcx
    mov r8, [shadow_rejected]
    mov r9, [shadow_base]
    cmp rax, [protected_expected]
    jne .reset
    cmp r8, [protected_rejected]
    jne .reset
    cmp r9, [protected_base]
    je .count
.reset:
    mov [protected_expected], rax
    mov [protected_rejected], r8
    mov [protected_base], r9
    mov dword [protected_count], 0
.count:
    mov eax, [protected_count]
    cmp eax, LIVE_PROTECTION_LIMIT
    jae .return
    sub rsp, 24
    call match_protected_receipt
    jc .done
    imul edi, eax, LIVE_ROW_BYTES
    lea rdx, [protected_controls]
    add rdi, rdx
    mov rcx, [g_ctx + CTX_DIM]
    lea rsi, [guard_feature]
    rep movsd
    mov edi, eax
    imul edi, LIVE_ROW_BYTES
    lea rdx, [protected_basis]
    add rdi, rdx
    mov [rsp], rdi
    mov rcx, [g_ctx + CTX_DIM]
    lea rsi, [guard_feature]
    rep movsd
    mov rdi, [rsp]
    mov esi, eax
    vmovss xmm0, [full_projection]
    call subtract_protected_projections
    mov rdi, [rsp]
    mov rsi, rdi
    mov rdx, [g_ctx + CTX_DIM]
    call dot_f32_avx2
    ucomiss xmm0, [min_norm]
    jb .done
    mov eax, [protected_count]
    lea rdx, [protected_norms]
    vmovss [rdx + rax * 4], xmm0
    lea rdx, [protected_lengths]
    mov rcx, [receipt_len]
    mov [rdx + rax * 8], rcx
    imul edi, eax, LIVE_RECEIPT_CAP
    lea rdx, [protected_texts]
    add rdi, rdx
    lea rsi, [receipt_text]
    rep movsb
    inc dword [protected_count]
.done:
    add rsp, 24
.return:
    ret

install_projection:
    cmp qword [project_installed], 0
    jne .ready
    ; Attach the residual projection only after a verified training example
    ; exists. The original entry is a no-op.
    sub rsp, 8
    lea rdi, [project_patch]
    lea rsi, [ouro_transformer_live_project]
    lea rdx, [project_weights]
    call hotplug_hook
    add rsp, 8
    test rax, rax
    jns .ready
    ; If restoring RX failed after publishing the jump, exit before serving
    ; again with a writable executable entry.
    lea rdx, [project_weights]
    cmp word [ouro_transformer_live_project], 0x25ff
    jne .failed
    cmp qword [ouro_transformer_live_project + 6], rdx
    jne .failed
    mov eax, SYS_exit_group
    mov edi, 1
    syscall
    ud2
.ready:
    mov qword [project_installed], 1
    mov eax, 1
    ret
.failed:
    xor eax, eax
    ret

; rdi/rsi: completed incumbent response, rdx: tokens before EOS.
; Authorize one shadow decode only
; for a claimed example distinct from the training and previous guard text.
ouro_transformer_live_guard_begin:
    xor eax, eax
    cmp dword [live_mode], 2
    jne .confirmation
    cmp dword [shadow_screen_complete], 0
    jne .done
    cmp qword [shadow_guard_chain], 0
    je .candidate
    cmp dword [request_guard_valid], 1
    je .candidate
    ret
.confirmation:
    cmp dword [live_mode], 4
    jne .done
    cmp dword [reveal_valid], 1
    jne .done
    mov eax, [shadow_protected]
    test eax, eax
    je .candidate
    push rdi
    push rsi
    sub rsp, 8
    call match_protected_receipt
    lea rsp, [rsp + 8]
    pop rsi
    pop rdi
    mov eax, 0
    jc .done
.candidate:
    cmp qword [exact_count], 0
    je .done
    cmp qword [proposal_len], 0
    je .done
    mov ecx, [request_domain]
    cmp ecx, [shadow_domain]
    jne .done
    mov rcx, [ouro_transformer_live_updates]
    cmp rcx, [shadow_base]
    jne .done
    mov eax, [shadow_gate_examples]
    test eax, eax
    jz .distinct
    push rdi
    push rsi
    sub rsp, 8
    call match_gate_example
    lea rsp, [rsp + 8]
    pop rsi
    pop rdi
    mov eax, 0
    jc .done
.distinct:
    mov r8, [receipt_len]
    mov r9, rdi
    mov r10, rsi
    cmp r8, [proposal_len]
    jne .previous
    lea rdi, [receipt_text]
    lea rsi, [proposal_text]
    mov rcx, r8
    repe cmpsb
    je .done
.previous:
    xor r11d, r11d
.guard_history:
    cmp r11d, [shadow_guard_cursor]
    jae .baseline
    lea rcx, [guard_lengths]
    cmp r8, [rcx + r11 * 8]
    jne .next_guard
    imul esi, r11d, LIVE_RECEIPT_CAP
    lea rcx, [guard_receipts]
    add rsi, rcx
    lea rdi, [receipt_text]
    mov rcx, r8
    repe cmpsb
    je .done
.next_guard:
    inc r11d
    jmp .guard_history
.baseline:
    mov dword [guard_baseline], 0
    mov r8, [ouro_transformer_live_target_len]
    cmp r10, r8
    jne .activate
    mov rdi, r9
    mov rsi, [target_text]
    mov rcx, r8
    repe cmpsb
    sete byte [guard_baseline]
.activate:
    mov dword [protected_guard], 0
    cmp dword [guard_baseline], 1
    jne .enable_shadow
    cmp dword [shadow_shared], 0
    jne .enable_shadow
    cmp dword [shadow_domain], LIVE_DOUBLE_COUNT_TAG
    jne .enable_shadow
    ; A correct answer always includes a recorded EOS position.
    mov eax, [shadow_position]
    cmp rax, rdx
    ja .enable_shadow
    imul eax, LIVE_ROW_BYTES
    lea rsi, [generated_features]
    add rsi, rax
    lea rdi, [guard_feature]
    mov rcx, [g_ctx + CTX_DIM]
    rep movsd
    mov dword [protected_guard], 1
.enable_shadow:
    mov dword [shadow_active], 1
    mov eax, 1
.done:
    ret

; rdi/rsi: shadow response, or length -1 if cut short. The candidate must
; fix at least one independent receipt and preserve all correct answers.
ouro_transformer_live_guard_end:
    mov dword [shadow_active], 0
    inc qword [ouro_transformer_live_guard_count]
    cmp dword [live_mode], 4
    jne .compare
    inc qword [ouro_transformer_live_confirmations]
.compare:
    mov rcx, [ouro_transformer_live_target_len]
    cmp rsi, rcx
    jne .miss
    mov rsi, [target_text]
    repe cmpsb
    jne .miss
    cmp dword [guard_baseline], 0
    jne .no_gain
    inc qword [ouro_transformer_live_guard_fixes]
    mov dword [screen_gain], 1
    cmp dword [shadow_shared], 0
    je .gain
    mov eax, [guard_error_position]
    cmp eax, -1
    je .next
    cmp eax, [shadow_position]
    je .next
    inc qword [ouro_transformer_live_guard_transfers]
.gain:
    mov dword [guard_gain], 1
    jmp .next
.miss:
    cmp dword [guard_baseline], 0
    je .no_gain
    inc qword [ouro_transformer_live_guard_regressions]
    cmp dword [protected_guard], 0
    je reject_guard
    sub rsp, 8
    call save_protected_control
    add rsp, 8
    jmp reject_guard
.no_gain:
    cmp dword [live_mode], 4
    je reject_guard
.next:
    cmp dword [live_mode], 4
    je .decide
    mov eax, [shadow_guard_cursor]
    lea rdx, [guard_lengths]
    mov rcx, [receipt_len]
    mov [rdx + rax * 8], rcx
    imul edi, eax, LIVE_RECEIPT_CAP
    lea rdx, [guard_receipts]
    add rdi, rdx
    lea rsi, [receipt_text]
    rep movsb
    inc eax
    mov [shadow_guard_cursor], eax
    cmp qword [shadow_guard_chain], 0
    je .legacy_screen
    mov rcx, [request_next_guard]
    mov [shadow_guard_chain], rcx
    test rcx, rcx
    jz .screen
    ret
.legacy_screen:
    cmp eax, 2
    jb .wait_guard
.screen:
    cmp dword [shadow_confirm], 0
    je .decide
    cmp dword [screen_gain], 0
    je reject_guard
    mov dword [shadow_screen_complete], 1
    inc qword [ouro_transformer_live_screened]
.wait_guard:
    ret
.decide:
    cmp dword [guard_gain], 0
    je reject_guard
    sub rsp, 8
    call install_projection
    add rsp, 8
    test eax, eax
    jz reject_trial
    sub rsp, 8
    mov edi, 1
    call record_guard_feedback
    add rsp, 8
    cmp qword [ouro_transformer_live_state], 0
    je promote_trial
    lea rdi, [shadow_keys]
    lea rsi, [shadow_weights]
    mov rdx, [shadow_rows]
    mov rcx, [ouro_transformer_live_updates]
    inc rcx
    mov r8, [ouro_transformer_live_tokens]
    add r8, [shadow_edits]
    sub rsp, 8
    call ouro_transformer_live_state_save
    add rsp, 8
    test eax, eax
    jnz reject_unsaved
promote_trial:
    sub rsp, 8
    call publish_shadow
    add rsp, 8
    mov rax, [shadow_edits]
    add [ouro_transformer_live_tokens], rax
    inc qword [ouro_transformer_live_exact_updates]
    inc qword [ouro_transformer_live_updates]
    inc qword [ouro_transformer_live_promotions]
    mov qword [proposal_len], 0
    ret

; Install only persisted rows, replaying the verified projection on startup.
ouro_transformer_live_restore:
    cmp qword [ouro_transformer_live_state], 0
    je .empty
    push rbx
    push r12
    sub rsp, 8
    lea rdi, [shadow_keys]
    lea rsi, [shadow_weights]
    call ouro_transformer_live_state_load
    test rax, rax
    jle .done
    mov [shadow_rows], rdx
    mov rbx, rax
    mov r12, rcx
    call install_projection
    test eax, eax
    jz .failed
    call publish_shadow
    mov [ouro_transformer_live_updates], rbx
    mov [ouro_transformer_live_exact_updates], rbx
    mov [ouro_transformer_live_promotions], rbx
    mov [ouro_transformer_live_tokens], r12
    xor eax, eax
    jmp .done
.failed:
    mov rax, -1
.done:
    add rsp, 8
    pop r12
    pop rbx
    ret
.empty:
    xor eax, eax
    ret

publish_shadow:
    mov rcx, [shadow_rows]
    lea rdi, [row_keys]
    lea rsi, [shadow_keys]
    rep movsq
    imul rcx, [shadow_rows], LIVE_ROW_BYTES / 8
    lea rdi, [live_weights]
    lea rsi, [shadow_weights]
    rep movsq
    mov rax, [shadow_rows]
    mov [ouro_transformer_live_rows], rax
    ret

reject_trial:
    mov qword [proposal_len], 0
    inc qword [ouro_transformer_live_rejections]
    ret

reject_guard:
    sub rsp, 8
    mov edi, -1
    call record_guard_feedback
    add rsp, 8
    test eax, eax
    jz reject_trial
    cmp qword [ouro_transformer_live_state], 0
    je reject_trial
    lea rdi, [row_keys]
    lea rsi, [live_weights]
    mov rdx, [ouro_transformer_live_rows]
    mov rcx, [ouro_transformer_live_updates]
    mov r8, [ouro_transformer_live_tokens]
    sub rsp, 8
    call ouro_transformer_live_state_save
    add rsp, 8
    test eax, eax
    jz reject_trial
reject_unsaved:
    sub rsp, 8
    call rollback_guard_feedback
    add rsp, 8
    jmp reject_trial

section .note.GNU-stack noalloc noexec nowrite progbits
