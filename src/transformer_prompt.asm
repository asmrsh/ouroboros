; Convert typed Open Responses text messages into stock Qwen3 prompt tokens.
bits 64
default rel
%include "constants.inc"

%define TEXT_CAPACITY 65536
%define TOK_SYSTEM 8948
%define TOK_TOOL_CALL 151657
%define TOK_TOOL_CALL_END 151658
%define TOK_TOOL_RESPONSE 151665
%define TOK_TOOL_RESPONSE_END 151666

extern g_ctx, tok_encode_bpe
extern openresponses_find_field, openresponses_decode_text
extern ouro_json_next_object, ouro_json_skip_space, ouro_json_string_is
extern ouro_transformer_call_text, ouro_external_read_pair
extern ouro_transformer_patch_text, ouro_external_patch_pair
extern ouro_transformer_reset_failures, ouro_transformer_note_failure
extern ouro_transformer_live, ouro_transformer_live_claim, ouro_transformer_live_target_len
extern ouro_transformer_live_prepare
global ouro_transformer_prompt

section .rodata
key_instructions: db "instructions", 0
key_input: db "input", 0
key_type: db "type", 0
key_role: db "role", 0
key_content: db "content", 0
key_text: db "text", 0
type_message: db "message", 0
type_call: db "function_call", 0
type_receipt: db "function_call_output", 0
type_custom_call: db "custom_tool_call", 0
type_custom_receipt: db "custom_tool_call_output", 0
type_input: db "input_text", 0
type_output: db "output_text", 0
role_user: db "user", 0
role_assistant: db "assistant", 0
role_system: db "system", 0
role_developer: db "developer", 0
tool_schema: incbin "ouroboros/exec-command-schema.txt"
tool_schema_len equ $ - tool_schema - 1   ; exclude source file's final newline
patch_schema: incbin "ouroboros/apply-patch-schema.txt"
patch_schema_len equ $ - patch_schema - 1
failed_prefix: db "[command did not succeed]", 10
failed_prefix_len equ $ - failed_prefix

section .bss
alignb 16
message_text: resb TEXT_CAPACITY
message_tokens: resd TEXT_CAPACITY

section .text

; (body, length, available tool mask) -> prompt token count or -EINVAL/-E2BIG.
ouro_transformer_prompt:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 72
    mov qword [ouro_transformer_live_target_len], 0
    mov qword [rsp + 24], 0              ; pending supported call start
    mov r12, rdi                         ; body start
    lea r13, [rdi + rsi]                 ; body end
    mov r14, [g_ctx + CTX_BUF_PROMPT]     ; token cursor
    mov r15, [g_ctx + CTX_MAX_SEQ]
    sub r15, 8                           ; assistant prefix and one output slot
    xor ebp, ebp                         ; user message seen
    mov [rsp + 64], rdx
    call ouro_transformer_reset_failures

    test byte [rsp + 64], 1
    jz .patch_tool
    lea rdi, [message_text]
    lea rsi, [tool_schema]
    mov ecx, tool_schema_len
    rep movsb
    mov eax, tool_schema_len
    mov edi, TOK_SYSTEM
    call append_message
    test rax, rax
    js .return
.patch_tool:
    test byte [rsp + 64], 2
    jz .instructions
    lea rdi, [message_text]
    lea rsi, [patch_schema]
    mov ecx, patch_schema_len
    rep movsb
    mov eax, patch_schema_len
    mov edi, TOK_SYSTEM
    call append_message
    test rax, rax
    js .return

.instructions:
    mov rdi, r12
    mov rsi, r13
    lea rdx, [key_instructions]
    call openresponses_find_field
    test rax, rax
    jz .input
    cmp byte [rax], '"'
    jne .input
    mov rdi, rax
    mov rsi, r13
    call decode_string
    test rax, rax
    js .decode_error
    jz .input
    mov edi, TOK_SYSTEM
    call append_message
    test rax, rax
    js .return

.input:
    mov rdi, r12
    mov rsi, r13
    lea rdx, [key_input]
    call openresponses_find_field
    test rax, rax
    jz .invalid
    cmp byte [rax], '['
    je .array
    mov rdi, rax
    mov rsi, r13
    call decode_string
    test rax, rax
    js .decode_error
    mov edi, TOK_USER
    call append_message
    test rax, rax
    jns .finish
    jmp .return

.array:
    lea rdi, [rax + 1]
.next:
    mov rsi, r13
    call ouro_json_next_object
    test rax, rax
    jz .invalid
    mov [rsp], rax                       ; item start
    mov [rsp + 8], rdx                   ; item end
    mov [rsp + 16], rcx                  ; next cursor, zero at end
    mov rdi, rax
    mov rsi, rdx
    lea rdx, [key_type]
    call openresponses_find_field
    test rax, rax
    jz .role                             ; untyped legacy message
    mov rbx, rax
    mov rdi, rax
    lea rsi, [type_message]
    mov rdx, [rsp + 8]
    call ouro_json_string_is
    test eax, eax
    jnz .role
    mov rdi, rbx
    lea rsi, [type_call]
    mov rdx, [rsp + 8]
    call ouro_json_string_is
    test eax, eax
    jnz .call_item
    mov rdi, rbx
    lea rsi, [type_receipt]
    mov rdx, [rsp + 8]
    call ouro_json_string_is
    test eax, eax
    jnz .result_item
    mov rdi, rbx
    lea rsi, [type_custom_call]
    mov rdx, [rsp + 8]
    call ouro_json_string_is
    test eax, eax
    jnz .patch_call_item
    mov rdi, rbx
    lea rsi, [type_custom_receipt]
    mov rdx, [rsp + 8]
    call ouro_json_string_is
    test eax, eax
    jnz .patch_result_item
    jmp .advance
.call_item:
    mov qword [rsp + 24], 0
    mov qword [rsp + 64], 0             ; pending call kind
    mov rdi, [rsp]
    mov rsi, [rsp + 8]
    lea rdx, [message_text]
    mov ecx, TEXT_CAPACITY
    call ouro_transformer_call_text
    test rax, rax
    jz .advance
    mov [rsp + 40], rdx
    mov [rsp + 48], rcx
.remember_call:
    mov rdi, [rsp]
    mov [rsp + 24], rdi
    mov rdi, [rsp + 8]
    mov [rsp + 32], rdi
    mov edi, TOK_ASSISTANT
    mov esi, 1
    jmp .append_typed
.patch_call_item:
    mov qword [rsp + 24], 0
    mov qword [rsp + 64], 1
    mov rdi, [rsp]
    mov rsi, [rsp + 8]
    lea rdx, [message_text]
    mov ecx, TEXT_CAPACITY
    call ouro_transformer_patch_text
    test rax, rax
    jnz .remember_call
    jmp .advance
.patch_result_item:
    mov rdi, [rsp + 24]
    test rdi, rdi
    jz .advance
    cmp qword [rsp + 64], 1
    jne .advance
    mov rsi, [rsp + 32]
    mov rdx, [rsp]
    mov rcx, [rsp + 8]
    lea r8, [message_text]
    mov r9d, TEXT_CAPACITY
    mov qword [rsp + 24], 0
    call ouro_external_patch_pair
    test rax, rax
    js .invalid
    mov [rsp + 56], rax
    call ouro_transformer_reset_failures
    mov rax, [rsp + 56]
    jmp .result_append
.result_item:
    mov rdi, [rsp + 24]
    test rdi, rdi
    jz .advance
    cmp qword [rsp + 64], 0
    jne .invalid
    mov rsi, [rsp + 32]
    mov rdx, [rsp]
    mov rcx, [rsp + 8]
    lea r8, [message_text + failed_prefix_len]
    mov r9d, TEXT_CAPACITY - failed_prefix_len
    mov qword [rsp + 24], 0
    call ouro_external_read_pair
    test rax, rax
    js .invalid
    cmp qword [ouro_transformer_live], 0
    je .decoded_result
    cmp qword [rsp + 16], 0             ; only the final item can supervise this answer
    jne .decoded_result
    mov [rsp + 56], rax
    mov [rsp + 64], r8
    mov rdi, rdx                       ; the matched call, not the output item
    mov rsi, rcx
    mov rdx, [rsp + 40]
    mov rcx, [rsp + 48]
    mov r9, rax
    xor eax, eax
    test r8, r8
    cmovz r9, rax                      ; a matched failure consumes the call too
    lea r8, [message_text + failed_prefix_len]
    call ouro_transformer_live_claim
    mov rax, [rsp + 56]
    mov r8, [rsp + 64]
.decoded_result:
    test r8, r8
    jnz .result_success
    mov [rsp + 56], rax
    mov rdi, [rsp + 40]
    mov rsi, [rsp + 48]
    call ouro_transformer_note_failure
    mov rax, [rsp + 56]
    lea rdi, [message_text]
    lea rsi, [failed_prefix]
    mov ecx, failed_prefix_len
    rep movsb
    add rax, failed_prefix_len
    jmp .result_append
.result_success:
    mov [rsp + 56], rax
    call ouro_transformer_reset_failures
    mov rax, [rsp + 56]
    lea rdi, [message_text]
    lea rsi, [message_text + failed_prefix_len]
    mov rcx, rax
    rep movsb
.result_append:
    mov edi, TOK_USER
    mov esi, 2
.append_typed:
    call append_typed_message
    test rax, rax
    js .return
    jmp .advance
.role:
    mov qword [rsp + 24], 0
    mov rdi, [rsp]
    mov rsi, [rsp + 8]
    lea rdx, [key_role]
    call openresponses_find_field
    test rax, rax
    jz .advance
    mov rbx, rax
    mov rdi, rax
    lea rsi, [role_user]
    mov rdx, [rsp + 8]
    call ouro_json_string_is
    test eax, eax
    jnz .user
    mov rdi, rbx
    lea rsi, [role_assistant]
    mov rdx, [rsp + 8]
    call ouro_json_string_is
    test eax, eax
    jnz .assistant
    mov rdi, rbx
    lea rsi, [role_system]
    mov rdx, [rsp + 8]
    call ouro_json_string_is
    test eax, eax
    jnz .system
    mov rdi, rbx
    lea rsi, [role_developer]
    mov rdx, [rsp + 8]
    call ouro_json_string_is
    test eax, eax
    jz .advance
.system:
    mov ebx, TOK_SYSTEM
    jmp .content
.user:
    call ouro_transformer_reset_failures
    mov ebx, TOK_USER
    jmp .content
.assistant:
    mov ebx, TOK_ASSISTANT
.content:
    mov rdi, [rsp]
    mov rsi, [rsp + 8]
    lea rdx, [key_content]
    call openresponses_find_field
    test rax, rax
    jz .invalid
    mov rdi, rax
    mov rsi, [rsp + 8]
    cmp byte [rax], '['
    jne .plain
    inc rdi
    lea rdx, [type_input]
    lea rcx, [type_output]
    cmp ebx, TOK_ASSISTANT
    cmove rdx, rcx
    call decode_parts
    jmp .decoded
.plain:
    call decode_string
.decoded:
    test rax, rax
    js .decode_error
    jz .advance
    cmp ebx, TOK_USER
    jne .append
    mov ebp, 1
.append:
    mov edi, ebx
    call append_message
    test rax, rax
    js .return
.advance:
    mov rdi, [rsp + 16]
    test rdi, rdi
    jnz .next
    test ebp, ebp
    jz .invalid
.finish:
    cmp qword [ouro_transformer_live], 0
    je .finish_tokens
    mov rdi, r12
    mov rsi, r13
    call ouro_transformer_live_prepare
.finish_tokens:
    mov dword [r14], TOK_IM_START
    mov dword [r14 + 4], TOK_ASSISTANT
    mov dword [r14 + 8], TOK_NL
    mov dword [r14 + 12], TOK_THINK_START
    mov dword [r14 + 16], TOK_NL2
    mov dword [r14 + 20], TOK_THINK_END
    mov dword [r14 + 24], TOK_NL2
    lea rax, [r14 + 28]
    sub rax, [g_ctx + CTX_BUF_PROMPT]
    shr rax, 2
    jmp .return
.decode_error:
    cmp rax, -28                        ; decoded text exceeded scratch space
    jne .invalid
    mov rax, -90                        ; distinguish message size from encoding failures
    jmp .return
.invalid:
    mov rax, -22
.return:
    add rsp, 72
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

decode_string:
    lea rdx, [message_text]
    mov ecx, TEXT_CAPACITY
    jmp openresponses_decode_text

; Decode all text parts of the matching type, appending a newline between parts.
decode_parts:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    mov r12, rsi
    mov r13, rdx
    xor ebx, ebx
    call ouro_json_skip_space
    cmp rdi, r12
    jae .bad
    cmp byte [rdi], ']'
    je .done
.next:
    mov rsi, r12
    call ouro_json_next_object
    test rax, rax
    jz .bad
    mov r14, rax
    mov r15, rdx
    mov [rsp], rcx
    mov rdi, rax
    mov rsi, rdx
    lea rdx, [key_type]
    call openresponses_find_field
    mov rdi, rax
    mov rsi, r13
    mov rdx, r15
    call ouro_json_string_is
    test eax, eax
    jz .advance
    mov rdi, r14
    mov rsi, r15
    lea rdx, [key_text]
    call openresponses_find_field
    mov rdi, rax
    test rdi, rdi
    jz .bad
    mov rsi, r15
    lea rdx, [message_text]
    add rdx, rbx
    mov ecx, TEXT_CAPACITY
    sub rcx, rbx
    test rbx, rbx
    jz .decode
    test rcx, rcx
    jz .full
    mov byte [rdx], 10
    inc rdx
    dec rcx
.decode:
    call openresponses_decode_text
    test rax, rax
    js .return
    jz .advance
    test rbx, rbx
    setnz cl
    movzx ecx, cl
    lea rbx, [rbx + rax]
    add rbx, rcx
.advance:
    mov rdi, [rsp]
    test rdi, rdi
    jnz .next
.done:
    mov rax, rbx
    jmp .return
.bad:
    mov rax, -22
    jmp .return
.full:
    mov rax, -28
.return:
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Private caller shares r14 (cursor) and r15 (remaining context).
; edi = role ID, rax = decoded byte length.
append_message:
    xor esi, esi
append_typed_message:
    sub rsp, 24
    mov [rsp], rdi
    mov [rsp + 8], rsi
    mov rsi, rax
    lea rdi, [message_text]
    lea rdx, [message_tokens]
    mov ecx, TEXT_CAPACITY
    call tok_encode_bpe
    lea rcx, [rax + 5]
    cmp qword [rsp + 8], 0
    je .room
    add rcx, 4
    cmp qword [rsp + 8], 1
    jne .room
    add rcx, 4
.room:
    cmp rcx, r15
    ja .too_long
    sub r15, rcx
    mov rdi, [rsp]
    mov dword [r14], TOK_IM_START
    mov dword [r14 + 4], edi
    mov dword [r14 + 8], TOK_NL
    lea rdi, [r14 + 12]
    cmp qword [rsp + 8], 0
    je .copy
    cmp qword [rsp + 8], 2
    je .result_start
    mov dword [rdi], TOK_THINK_START
    mov dword [rdi + 4], TOK_NL2
    mov dword [rdi + 8], TOK_THINK_END
    mov dword [rdi + 12], TOK_NL2
    add rdi, 16
    mov dword [rdi], TOK_TOOL_CALL
    jmp .tag_start
.result_start:
    mov dword [rdi], TOK_TOOL_RESPONSE
.tag_start:
    mov dword [rdi + 4], TOK_NL
    add rdi, 8
.copy:
    lea rsi, [message_tokens]
    mov rcx, rax
    rep movsd
    cmp qword [rsp + 8], 0
    je .close
    mov dword [rdi], TOK_NL
    mov edx, TOK_TOOL_CALL_END
    mov ecx, TOK_TOOL_RESPONSE_END
    cmp qword [rsp + 8], 2
    cmove edx, ecx
    mov [rdi + 4], edx
    add rdi, 8
.close:
    mov dword [rdi], TOK_IM_END
    mov dword [rdi + 4], TOK_NL
    lea r14, [rdi + 8]
    xor eax, eax
    add rsp, 24
    ret
.too_long:
    mov rax, -7
    add rsp, 24
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
