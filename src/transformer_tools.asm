; Translate the model's exec_command argv to and from the Codex cmd wire format.
bits 64
default rel

%define COMMAND_CAP 16384
%define MEMBER_CAP 8192

extern openresponses_decode_text, openresponses_find_field, openresponses_value_end, openresponses_quote_text
extern ouro_json_skip_space, ouro_json_string_is
extern ouro_external_exec_available, ouro_external_patch_available
extern ouro_transformer_live, ouro_transformer_live_note
global ouro_transformer_can_call, ouro_transformer_tool_args, ouro_transformer_call_text
global ouro_transformer_reset_failures, ouro_transformer_note_failure, ouro_transformer_patch_text

section .rodata
open_tool: db "<tool_call>"
open_tool_len equ $ - open_tool
close_tool: db "</tool_call>"
close_tool_len equ $ - close_tool
key_name: db "name", 0
key_type: db "type", 0
key_choice: db "tool_choice", 0
key_arguments: db "arguments", 0
key_argv: db "argv", 0
key_cmd: db "cmd", 0
key_patch: db "patch", 0
key_input: db "input", 0
name_patch: db "apply_patch", 0
type_custom: db "custom", 0
patch_prefix: db '{"name": "apply_patch", "arguments": {"patch": '
patch_prefix_len equ $ - patch_prefix
patch_control_escapes: db 0, 0, 0, 0, 0, 0, 0, 0, 'b', 't', 'n', 0, 'f', 'r'
name_exec: db "exec_command", 0
type_function: db "function", 0
choice_auto: db "auto", 0
choice_required: db "required", 0
exec_prefix: db "exec --"
exec_prefix_len equ $ - exec_prefix
call_prefix: db '{"name": "exec_command", "arguments": {"argv": ['
call_prefix_len equ $ - call_prefix

section .bss
command_text: resb COMMAND_CAP
call_arguments: resb COMMAND_CAP
argv_member: resb MEMBER_CAP
failed_command: resb COMMAND_CAP
failed_command_len: resq 1
failed_command_count: resq 1

section .text

; (request, length) -> advertised and selected tools: bit 0 exec, bit 1 patch.
ouro_transformer_can_call:
    push rbx
    push r12
    push r13
    push r14
    sub rsp, 8
    mov r12, rdi
    lea r13, [rdi + rsi]
    call ouro_external_exec_available
    mov r14d, eax
    mov rdi, r12
    mov rsi, r13
    sub rsi, r12
    call ouro_external_patch_available
    lea r14d, [r14d + 2 * eax]
    mov rdi, r12
    mov rsi, r13
    lea rdx, [key_choice]
    call openresponses_find_field
    test rax, rax
    jz .available
    mov rbx, rax
    cmp byte [rax], '{'
    je .named
    mov rdi, rax
    lea rsi, [choice_auto]
    mov rdx, r13
    call ouro_json_string_is
    test eax, eax
    jnz .available
    mov rdi, rbx
    lea rsi, [choice_required]
    mov rdx, r13
    call ouro_json_string_is
    test eax, eax
    jnz .available
    jmp .none
.named:
    mov rdi, rax
    mov rsi, r13
    call openresponses_value_end
    test rax, rax
    jz .none
    mov r13, rax
    mov rdi, rbx
    mov rsi, r13
    lea rdx, [key_type]
    call openresponses_find_field
    mov r12, rax
    mov rdi, rax
    lea rsi, [type_function]
    mov rdx, r13
    call ouro_json_string_is
    test eax, eax
    jz .custom
    and r14d, 1
    lea r12, [name_exec]
    jmp .named_tool
.custom:
    mov rdi, r12
    lea rsi, [type_custom]
    mov rdx, r13
    call ouro_json_string_is
    test eax, eax
    jz .none
    and r14d, 2
    lea r12, [name_patch]
.named_tool:
    mov rdi, rbx
    mov rsi, r13
    lea rdx, [key_name]
    call openresponses_find_field
    mov rdi, rax
    mov rsi, r12
    mov rdx, r13
    call ouro_json_string_is
    test eax, eax
    jz .none
.available:
    mov eax, r14d
    jmp .done
.none:
    xor eax, eax
.done:
    add rsp, 8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Discard failure history at each request, user turn, or successful receipt.
ouro_transformer_reset_failures:
    mov qword [failed_command_count], 0
    ret

; (canonical command, length), from a matched failed receipt.
ouro_transformer_note_failure:
    cmp qword [failed_command_count], 0
    je .remember
    cmp rsi, [failed_command_len]
    jne .remember
    mov r8, rdi
    mov r9, rsi
    mov rcx, rsi
    lea rsi, [failed_command]
    repe cmpsb
    je .repeat
    mov rdi, r8
    mov rsi, r9
.remember:
    mov [failed_command_len], rsi
    mov qword [failed_command_count], 1
    mov rcx, rsi
    mov rsi, rdi
    lea rdi, [failed_command]
    rep movsb
    ret
.repeat:
    mov qword [failed_command_count], 2
    ret

; (generated text, byte length, output buffer, capacity, sequence, tools)
; On success rdx is 1 for exec or 3 for a custom tool.
; -> args length, 0 for ordinary text, -1 for a repeated failed command,
;    or -2 for text that starts with a tool tag but does not form a valid call.
ouro_transformer_tool_args:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 40
    mov r12, rdx
    mov r13, rcx
    mov [rsp + 16], r8
    mov [rsp + 24], r9
    mov dword [rsp + 32], 1
    lea rsi, [rdi + rsi]
    mov r14, rsi
    call ouro_json_skip_space
    lea rax, [rdi + open_tool_len]
    cmp rax, r14
    ja .text
    lea rsi, [open_tool]
    mov ecx, open_tool_len
    repe cmpsb
    jne .text
    mov rsi, r14
    call ouro_json_skip_space
    cmp rdi, r14
    jae .absent
    cmp byte [rdi], '{'
    jne .absent
    mov r15, rdi
    call openresponses_value_end
    test rax, rax
    jz .absent
    cmp byte [rax - 1], '}'
    jne .absent
    mov rbp, rax
    mov rdi, rax
    mov rsi, r14
    call ouro_json_skip_space
    ; The model can stop immediately after the complete JSON object.
    ; Accept that frame only when there is no other trailing content.
    cmp rdi, r14
    je .validate_object
    lea rax, [rdi + close_tool_len]
    cmp rax, r14
    ja .absent
    lea rsi, [close_tool]
    mov ecx, close_tool_len
    repe cmpsb
    jne .absent
    mov rsi, r14
    call ouro_json_skip_space
    cmp rdi, r14
    jne .absent
.validate_object:
    mov rdi, r15
    mov rsi, rbp
    lea rdx, [key_name]
    call openresponses_find_field
    test rax, rax
    jz .implicit_exec
    mov rbx, rax
    mov rdi, rax
    lea rsi, [name_exec]
    mov rdx, rbp
    call ouro_json_string_is
    test eax, eax
    jnz .named_exec
    mov rdi, rbx
    lea rsi, [name_patch]
    mov rdx, rbp
    call ouro_json_string_is
    test eax, eax
    jz .absent
    test byte [rsp + 24], 2
    jz .absent
    mov dword [rsp + 32], 3
    jmp .arguments
.named_exec:
    test byte [rsp + 24], 1
    jz .absent
.arguments:
    mov rdi, r15
    mov rsi, rbp
    lea rdx, [key_arguments]
    call openresponses_find_field
    test rax, rax
    jz .absent
    cmp byte [rax], '{'
    jne .absent
    mov [rsp + 8], rax
    mov rdi, rax
    mov rsi, rbp
    call openresponses_value_end
    test rax, rax
    jz .absent
    mov r14, rax
    cmp dword [rsp + 32], 3
    je .parse_patch
    jmp .parse_argv
.implicit_exec:
    test byte [rsp + 24], 1
    jz .absent
    ; The caller already authorized the only supported tool. A sole root
    ; argv field is unambiguous even when the model omits the tool wrapper.
    mov [rsp + 8], r15
    mov r14, rbp
.parse_argv:
    mov rdi, [rsp + 8]
    inc rdi
    mov rsi, r14
    call ouro_json_skip_space
    lea rsi, [key_argv]
    mov rdx, r14
    call ouro_json_string_is
    test eax, eax
    jz .absent
    mov rdi, [rsp + 8]
    mov rsi, r14
    lea rdx, [key_argv]
    call openresponses_find_field
    test rax, rax
    jz .absent
    cmp byte [rax], '['
    jne .absent
    lea rbp, [rax + 1]
    lea rdi, [command_text]
    lea rsi, [exec_prefix]
    mov ecx, exec_prefix_len
    rep movsb
    mov r15, rdi
    xor ebx, ebx
.argument:
    mov rdi, rbp
    mov rsi, r14
    call ouro_json_skip_space
    cmp rdi, r14
    jae .absent
    cmp byte [rdi], '"'
    jne .absent
    mov rbp, rdi
    call openresponses_value_end
    test rax, rax
    jz .absent
    mov [rsp], rax
    mov rdi, rbp
    mov rsi, rax
    lea rdx, [argv_member]
    mov ecx, MEMBER_CAP
    call openresponses_decode_text
    test rax, rax
    js .absent
    jnz .shell_capacity
    test ebx, ebx                         ; an empty program is invalid
    jz .absent
.shell_capacity:
    lea rcx, [r15 + rax * 4 + 3]          ; worst-case single-quote escaping
    lea rdx, [command_text + COMMAND_CAP]
    cmp rcx, rdx
    ja .absent
    mov word [r15], 0x2720                ; space and opening quote
    add r15, 2
    mov rcx, rax
    lea rsi, [argv_member]
.shell_byte:
    test rcx, rcx
    jz .shell_close
    lodsb
    test al, al                          ; Bash argv cannot contain NUL
    jz .absent
    cmp al, 39
    jne .shell_copy
    mov dword [r15], 0x27275c27           ; close, escaped quote, reopen
    add r15, 4
    jmp .shell_next
.shell_copy:
    mov [r15], al
    inc r15
.shell_next:
    dec rcx
    jmp .shell_byte
.shell_close:
    mov byte [r15], 39
    inc r15
    inc ebx
    mov rdi, [rsp]
    mov rsi, r14
    call ouro_json_skip_space
    cmp rdi, r14
    jae .absent
    lea rbp, [rdi + 1]
    cmp byte [rdi], ','
    je .argument
    cmp byte [rdi], ']'
    jne .absent
    ; argv must be the entire arguments object, with no extra fields.
    mov rdi, rbp
    call ouro_json_skip_space
    cmp rdi, r14
    jae .absent
    cmp byte [rdi], '}'
    jne .absent
    lea rax, [rdi + 1]
    cmp rax, r14
    jne .absent
    cmp qword [failed_command_count], 2
    jb .encode
    lea rdi, [command_text]
    mov rcx, r15
    sub rcx, rdi
    cmp rcx, [failed_command_len]
    jne .encode
    lea rsi, [failed_command]
    repe cmpsb
    je .failed_retry
.encode:
    cmp r13, 10
    jb .absent
    mov dword [r12], 0x6d63227b           ; {"cm
    mov word [r12 + 4], 0x2264            ; d"
    mov byte [r12 + 6], ':'
    lea rdi, [r12 + 7]
    lea rsi, [r13 - 8]                   ; leave space for final brace
    lea rdx, [command_text]
    mov rcx, r15
    sub rcx, rdx
    call openresponses_quote_text
    test rax, rax
    js .absent
    mov byte [r12 + rax + 7], '}'
    add rax, 8
    cmp qword [ouro_transformer_live], 0
    je .return
    mov [rsp], rax
    mov rdi, [rsp + 16]
    lea rsi, [command_text]
    mov rdx, r15
    sub rdx, rsi
    mov ecx, ebx
    call ouro_transformer_live_note
    mov rax, [rsp]
    jmp .return
.parse_patch:
    mov rdi, [rsp + 8]
    inc rdi
    mov rsi, r14
    call ouro_json_skip_space
    lea rsi, [key_patch]
    mov rdx, r14
    call ouro_json_string_is
    test eax, eax
    jz .absent
    mov rdi, [rsp + 8]
    mov rsi, r14
    lea rdx, [key_patch]
    call openresponses_find_field
    test rax, rax
    jz .absent
    cmp byte [rax], '"'
    jne .absent
    mov rbp, rax
    mov rdi, rax
    mov rsi, r14
    call openresponses_value_end
    test rax, rax
    jz .absent
    mov rbx, rax
    mov rdi, rax
    mov rsi, r14
    call ouro_json_skip_space
    lea rax, [rdi + 1]
    cmp rax, r14
    jne .absent
    cmp byte [rdi], '}'
    jne .absent
    mov rdi, rbp
    mov rsi, rbx
    mov rdx, r12
    mov rcx, r13
    call openresponses_decode_text
    test rax, rax
    jle .absent
    lea rsi, [r12 + rax]
    mov rdi, r12
    call ouro_json_skip_space
    cmp rdi, rsi
    jae .absent
    mov rdi, r12
    mov rcx, rax
    xor eax, eax
    repne scasb
    je .absent
    mov rax, rsi
    sub rax, r12
    jmp .return
.failed_retry:
    mov rax, -1
    jmp .return
.absent:
    mov rax, -2
    jmp .return
.text:
    xor eax, eax
.return:
    mov edx, [rsp + 32]
    add rsp, 40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; (function_call start, end, output, capacity) -> model JSON length or zero,
; plus rdx/rcx = canonical command address/length on success.
ouro_transformer_call_text:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 24
    mov r12, rdx
    lea r13, [rdx + rcx]
    mov r14, rdi
    mov r15, rsi
    lea rdx, [key_name]
    call openresponses_find_field
    mov rdi, rax
    lea rsi, [name_exec]
    mov rdx, r15
    call ouro_json_string_is
    test eax, eax
    jz .absent
    mov rdi, r14
    mov rsi, r15
    lea rdx, [key_arguments]
    call openresponses_find_field
    test rax, rax
    jz .absent
    mov rdi, rax
    mov rsi, r15
    lea rdx, [call_arguments]
    mov ecx, COMMAND_CAP
    call openresponses_decode_text
    test rax, rax
    jle .absent
    lea rdi, [call_arguments]
    lea r15, [rdi + rax]
    mov rsi, r15
    lea rdx, [key_cmd]
    call openresponses_find_field
    test rax, rax
    jz .absent
    mov rdi, rax
    mov rsi, r15
    lea rdx, [command_text]
    mov ecx, COMMAND_CAP
    call openresponses_decode_text
    cmp rax, exec_prefix_len
    jle .absent
    lea rdi, [command_text]
    lea r15, [rdi + rax]
    lea rsi, [exec_prefix]
    mov ecx, exec_prefix_len
    repe cmpsb
    jne .absent
    mov rbp, rdi                         ; current command cursor
    lea rax, [r12 + call_prefix_len + 3]
    cmp rax, r13
    ja .absent
    mov rdi, r12
    lea rsi, [call_prefix]
    mov ecx, call_prefix_len
    rep movsb
    mov r14, rdi                         ; current JSON destination
    xor ebx, ebx
.argument:
    lea rax, [rbp + 2]
    cmp rax, r15
    ja .absent
    cmp word [rbp], 0x2720
    jne .absent
    add rbp, 2
    lea rdi, [argv_member]
    lea rdx, [argv_member + MEMBER_CAP]
.byte:
    cmp rbp, r15
    jae .absent
    mov al, [rbp]
    inc rbp
    test al, al
    jz .absent
    cmp al, 39
    jne .copy
    lea rcx, [rbp + 3]
    cmp rcx, r15
    ja .quote_done
    cmp word [rbp], 0x275c
    jne .quote_done
    cmp byte [rbp + 2], 39
    jne .quote_done
    add rbp, 3
.copy:
    cmp rdi, rdx
    jae .absent
    stosb
    jmp .byte
.quote_done:
    mov rcx, rdi
    lea rdx, [argv_member]
    sub rcx, rdx
    jnz .quote_json
    test ebx, ebx
    jz .absent
.quote_json:
    mov rdi, r14
    mov rsi, r13
    sub rsi, r14
    call openresponses_quote_text
    test rax, rax
    js .absent
    add r14, rax
    lea rax, [r14 + 3]
    cmp rax, r13
    ja .absent
    cmp rbp, r15
    je .finish
    mov word [r14], 0x202c               ; comma and space
    add r14, 2
    inc ebx
    jmp .argument
.finish:
    mov word [r14], 0x7d5d
    mov byte [r14 + 2], '}'
    lea rax, [r14 + 3]
    sub rax, r12
    lea rdx, [command_text]
    mov rcx, r15
    sub rcx, rdx
    jmp .return
.absent:
    xor eax, eax
.return:
    add rsp, 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; (custom call start, end, output, capacity) -> model JSON length or zero.
ouro_transformer_patch_text:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12, rdi
    mov r13, rsi
    mov r14, rdx
    mov r15, rcx
    lea rdx, [key_name]
    call openresponses_find_field
    mov rdi, rax
    lea rsi, [name_patch]
    mov rdx, r13
    call ouro_json_string_is
    test eax, eax
    jz .missing
    mov rdi, r12
    mov rsi, r13
    lea rdx, [key_input]
    call openresponses_find_field
    test rax, rax
    jz .missing
    mov rdi, rax
    mov rsi, r13
    lea rdx, [call_arguments]
    mov ecx, COMMAND_CAP
    call openresponses_decode_text
    test rax, rax
    jle .missing
    cmp r15, patch_prefix_len + 2
    jbe .missing
    mov rbx, rax
    lea rsi, [patch_prefix]
    mov rdi, r14
    mov ecx, patch_prefix_len
    rep movsb
    lea rsi, [r15 - patch_prefix_len - 2]
    lea rdx, [call_arguments]
    mov rcx, rbx
    call openresponses_quote_text
    test rax, rax
    js .missing
    ; Match the model's JSON training representation for common controls.
    ; The wire codec uses \u000a, while patch examples use \n.
    lea rsi, [r14 + patch_prefix_len]
    lea rdx, [rsi + rax]
    mov rdi, rsi
.compact:
    cmp rsi, rdx
    jae .patch_close
    lodsb
    stosb
    cmp al, 92
    jne .compact
    lodsb                             ; consume both bytes of escaped quotes/backslashes
    cmp al, 'u'
    jne .escaped
    cmp word [rsi], 0x3030
    jne .escaped
    cmp byte [rsi + 2], '0'
    jne .escaped
    movzx ecx, byte [rsi + 3]
    sub ecx, '0'
    cmp ecx, 9
    jbe .control
    sub ecx, 'a' - '0' - 10
    cmp ecx, 13
    ja .escaped
.control:
    lea r8, [patch_control_escapes]
    mov cl, [r8 + rcx]
    test cl, cl
    jz .escaped
    mov al, cl
    add rsi, 4
.escaped:
    stosb
    jmp .compact
.patch_close:
    mov word [rdi], 0x7d7d
    lea rax, [rdi + 2]
    sub rax, r14
    jmp .done
.missing:
    xor eax, eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
