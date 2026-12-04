# Native read-only external tool path. Codex owns command execution.
.include "include/ouroboros/mind-state.inc"

.section .rodata
et_tools:      .asciz "tools"
et_choice:     .asciz "tool_choice"
et_none:       .asciz "none"
et_type:       .asciz "type"
et_name:       .asciz "name"
et_input:      .asciz "input"
et_output:     .asciz "output"
et_arguments:  .asciz "arguments"
et_success:    .asciz "Process exited with code 0\n"
et_then_literal: .asciz " then "
.if OURO_MIND_UTF8
et_then_zh:      .asciz "然后"
et_next_zh:      .asciz "接着"
.endif
et_call_id:    .asciz "call_id"
et_function:   .asciz "function"
et_exec:       .asciz "exec_command"
et_verify:     .asciz "verify_infill"
et_apply:      .asciz "verify_apply_infill"
et_call:       .asciz "function_call"
et_result:     .asciz "function_call_output"
et_prompt:     .ascii "external "
.equ ET_PROMPT_LEN, . - et_prompt
et_args_read:  .ascii "{\"cmd\":\"exec -- cat -- '"
.equ ET_ARGS_READ_LEN, . - et_args_read
et_args_count: .ascii "{\"cmd\":\"exec -- wc -l < '"
.equ ET_ARGS_COUNT_LEN, . - et_args_count
et_args_list:  .ascii "{\"cmd\":\"exec -- ls -1 -- '"
.equ ET_ARGS_LIST_LEN, . - et_args_list
.balign 8
et_args_actions:
    .quad et_args_read, ET_ARGS_READ_LEN
    .quad et_args_count, ET_ARGS_COUNT_LEN
    .quad et_args_list, ET_ARGS_LIST_LEN
et_args_end:   .ascii "'\"}"
.equ ET_ARGS_END_LEN, . - et_args_end
et_first_line:  .ascii "1. "
et_second_line: .ascii "\n2. "
et_failed_line: .ascii "\n2 (failed). "
.equ ET_FAILED_LINE_LEN, . - et_failed_line
et_output_start: .asciz "\nOutput:\n"
et_final_output: .asciz "\nFinal output:\n"
et_role: .asciz "role"
et_user: .asciz "user"
et_assistant: .asciz "assistant"
et_content: .asciz "content"
et_text: .asciz "text"
et_input_text: .asciz "input_text"
et_output_text: .asciz "output_text"
et_environment: .ascii "<environment_context>"
.equ ET_ENVIRONMENT_LEN, . - et_environment
.equ ET_HISTORY_BYTES, 508      # leave room for the 511-byte current input and role

.section .text

# rdi=cursor, rsi=end. Consume JSON whitespace, preserving rax and rdx.
.globl ouro_json_skip_space
ouro_json_skip_space:
et_skip_space:
    cmpq %rsi, %rdi
    jae .Lets_done
    cmpb $32, (%rdi)
    je .Lets_byte
    cmpb $9, (%rdi)
    je .Lets_byte
    cmpb $10, (%rdi)
    je .Lets_byte
    cmpb $13, (%rdi)
    jne .Lets_done
.Lets_byte:
    incq %rdi
    jmp et_skip_space
.Lets_done:
    ret

# rdi=first byte after '[' or ',', rsi=end; rax=item, rdx=item end, rcx=next.
.globl ouro_json_next_object
ouro_json_next_object:
et_next_item:
    subq $24, %rsp
    movq %rsi, 8(%rsp)
    call et_skip_space
    cmpq %rsi, %rdi
    jae .Letn_none
    cmpb $'{', (%rdi)
    jne .Letn_none
    movq %rdi, (%rsp)
    call openresponses_value_end
    testq %rax, %rax
    jz .Letn_none
    movq %rax, %rdi
    movq %rax, %rdx
    movq 8(%rsp), %rsi
    call et_skip_space
    xorl %ecx, %ecx
    cmpq %rsi, %rdi
    jae .Letn_none
    cmpb $']', (%rdi)
    je .Letn_found
    cmpb $',', (%rdi)
    jne .Letn_none
    leaq 1(%rdi), %rcx
.Letn_found:
    movq (%rsp), %rax
    jmp .Letn_return
.Letn_none:
    xorl %eax, %eax
.Letn_return:
    addq $24, %rsp
    ret

# rdi=JSON value, rsi=literal, rdx=object end; rax=1 for an exact string.
.globl ouro_json_string_is
ouro_json_string_is:
et_string_is:
    xorl %eax, %eax
    cmpq %rdx, %rdi
    jae .Letsi_done
    testq %rdi, %rdi
    jz .Letsi_done
    cmpb $'"', (%rdi)
    jne .Letsi_done
.Letsi_byte:
    incq %rdi
    cmpq %rdx, %rdi
    jae .Letsi_done
    movzbl (%rsi), %ecx
    testl %ecx, %ecx
    jz .Letsi_quote
    cmpb %cl, (%rdi)
    jne .Letsi_done
    incq %rsi
    jmp .Letsi_byte
.Letsi_quote:
    cmpb $'"', (%rdi)
    sete %al
.Letsi_done:
    ret

# rdi=body, rsi=end. The client must advertise a flat exec_command function.
et_has_exec:
    leaq et_exec(%rip), %rdx

# rdi=body, rsi=end, rdx=tool name.
.Leth_tool:
    leaq et_function(%rip), %rcx
.Leth_typed_tool:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq $24, %rsp
    movq %rsi, %r12
    movq %rdi, %r13
    movq %rdx, (%rsp)
    movq %rcx, 8(%rsp)
    leaq et_choice(%rip), %rdx
    call openresponses_find_field
    movq %rax, %rdi
    leaq et_none(%rip), %rsi
    movq %r12, %rdx
    call et_string_is
    testq %rax, %rax
    jnz .Leth_no
    movq %r13, %rdi
    movq %r12, %rsi
    leaq et_tools(%rip), %rdx
    call openresponses_find_field
    testq %rax, %rax
    jz .Leth_no
    cmpb $'[', (%rax)
    jne .Leth_no
    leaq 1(%rax), %r15
.Leth_next:
    movq %r15, %rdi
    movq %r12, %rsi
    call et_next_item
    testq %rax, %rax
    jz .Leth_no
    movq %rax, %r13
    movq %rdx, %r14
    movq %rcx, %r15
    movq %rax, %rdi
    movq %r14, %rsi
    leaq et_type(%rip), %rdx
    call openresponses_find_field
    movq %rax, %rdi
    movq %r14, %rdx
    movq 8(%rsp), %rsi
    call et_string_is
    testq %rax, %rax
    jz .Leth_advance
    movq %r13, %rdi
    movq %r14, %rsi
    leaq et_name(%rip), %rdx
    call openresponses_find_field
    movq %rax, %rdi
    movq %r14, %rdx
    movq (%rsp), %rsi
    call et_string_is
    testq %rax, %rax
    jnz .Leth_return
.Leth_advance:
    testq %r15, %r15
    jnz .Leth_next
.Leth_no:
    xorl %eax, %eax
.Leth_return:
    addq $24, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    ret

# rdi=body, rsi=length. Recheck that the client offers exec on a follow-up.
.globl ouro_external_exec_available
ouro_external_exec_available:
    addq %rdi, %rsi
    jmp et_has_exec

.pushsection .rodata
et_custom: .asciz "custom"
et_codex_patch: .asciz "apply_patch"
et_custom_call: .asciz "custom_tool_call"
et_custom_result: .asciz "custom_tool_call_output"
.popsection

.globl ouro_external_patch_available
ouro_external_patch_available:
    addq %rdi, %rsi
    leaq et_codex_patch(%rip), %rdx
    leaq et_custom(%rip), %rcx
    jmp .Leth_typed_tool

.globl ouro_infill_verifier_available
ouro_infill_verifier_available:
    addq %rdi, %rsi
    leaq et_verify(%rip), %rdx
    jmp .Leth_tool

.globl ouro_infill_apply_available
ouro_infill_apply_available:
    addq %rdi, %rsi
    leaq et_apply(%rip), %rdx
    jmp .Leth_tool

# ouro_external_read_args(rdi=body, rsi=len, rdx=user text, rcx=256-byte dst)
# Return the argument JSON length for a selected read-only action, otherwise zero.
.globl ouro_external_read_args
ouro_external_read_args:
    pushq %r12
    pushq %r13
    pushq %r14
    subq $544, %rsp
    movq %rdx, %r12
    movq %rcx, %r13
    addq %rdi, %rsi
    call et_has_exec
    testq %rax, %rax
    jz .Leta_no
    movq %r12, %rdi
    call et_find_path
    testq %rax, %rax
    jz .Leta_no
    movq %rax, %r14
    movq %rdx, 528(%rsp)
    movq %rcx, %rdi
    call et_then
    movq %rax, 536(%rsp)
    movq %rsp, %rdi
    leaq et_prompt(%rip), %rsi
    movl $ET_PROMPT_LEN, %ecx
    rep movsb
    movq %r12, %rsi
.Leta_prompt:
    cmpq 536(%rsp), %rsi
    je .Leta_cut
    lodsb
    stosb
    testb %al, %al
    jnz .Leta_prompt
    jmp .Leta_predict
.Leta_cut:
    movb $0, (%rdi)
.Leta_predict:
    movq %rsp, %rdi
    call ouro_mind_should_read
    testq %rax, %rax
    jz .Leta_no
    movq %r13, %rdi
    movq %r14, %rsi
    movq 528(%rsp), %rdx
    movq %rax, %rcx
    call et_format_args
    jmp .Leta_return
.Leta_no:
    xorl %eax, %eax
.Leta_return:
    addq $544, %rsp
    popq %r14
    popq %r13
    popq %r12
    ret

# rdi=prompt -> rax=quoted path, rdx=length, rcx=after closing quote.
.globl ouro_external_quoted_path
ouro_external_quoted_path:
et_find_path:
    subq $8, %rsp
    call et_first_path
    addq $8, %rsp
    testq %rax, %rax
    jz .Letp_path_return
    movq %rcx, %rsi
.Letp_extra_quote:
    movzbl (%rsi), %r8d
    incq %rsi
    testl %r8d, %r8d
    jz .Letp_path_return
    cmpb $96, %r8b
    jne .Letp_extra_quote
    jmp .Letp_no

et_first_path:
    movq %rdi, %rsi
.Leta_quote:
    lodsb
    testb %al, %al
    jz .Letp_no
    cmpb $96, %al
    jne .Leta_quote
    movq %rsi, %r8
    cmpb $'/', (%rsi)
    je .Letp_no
    xorl %ecx, %ecx
.Leta_path:
    lodsb
    cmpb $96, %al
    je .Leta_path_end
    cmpq $192, %rcx
    jae .Letp_no
    cmpb $127, %al
    ja .Leta_path_byte            # UTF-8 copied unchanged
    cmpb $'a', %al
    jb .Leta_upper
    cmpb $'z', %al
    jbe .Leta_path_byte
.Leta_upper:
    cmpb $'A', %al
    jb .Leta_digit
    cmpb $'Z', %al
    jbe .Leta_path_byte
.Leta_digit:
    cmpb $'0', %al
    jb .Leta_punctuation
    cmpb $'9', %al
    jbe .Leta_path_byte
.Leta_punctuation:
    cmpb $' ', %al
    je .Leta_path_byte
    cmpb $'/', %al
    je .Leta_path_byte
    cmpb $'-', %al
    je .Leta_path_byte
    cmpb $'_', %al
    je .Leta_path_byte
    cmpb $'.', %al
    jne .Letp_no
    cmpb $'.', (%rsi)
    je .Letp_no
.Leta_path_byte:
    incq %rcx
    jmp .Leta_path
.Leta_path_end:
    testq %rcx, %rcx
    jz .Letp_no
    movq %rcx, %rdx
    movq %rsi, %rcx
.if OURO_MIND_UTF8
    subq $24, %rsp
    movq %r8, (%rsp)
    movq %rdx, 8(%rsp)
    movq %rcx, 16(%rsp)
    movq %r8, %rdi
    movq %rdx, %rsi
    call ouro_utf8_text_prefix
    movq (%rsp), %r8
    movq 8(%rsp), %rdx
    movq 16(%rsp), %rcx
    addq $24, %rsp
    cmpq %rdx, %rax
    jne .Letp_no
.endif
    movq %r8, %rax
.Letp_path_return:
    ret
.Letp_no:
    xorl %eax, %eax
    ret

# rdi=after quoted path. Return separator start in rax and its end in rdx.
et_then:
    xorl %eax, %eax
.Lett_next:
    movzbl (%rdi), %r10d
    testl %r10d, %r10d
    je .Lett_done
    cmpb $96, %r10b            # A later quoted path must follow the separator.
    je .Lett_done
    leaq et_then_literal(%rip), %r9
    cmpb $32, %r10b
    je .Lett_start
.if OURO_MIND_UTF8
    leaq et_then_zh(%rip), %r9
    cmpb $0xe7, %r10b
    je .Lett_start
    leaq et_next_zh(%rip), %r9
    cmpb $0xe6, %r10b
    je .Lett_start
.endif
    jmp .Lett_advance
.Lett_start:
    movq %rdi, %r8
.Lett_match:
    movzbl (%r9), %ecx
    testb %cl, %cl
    jz .Lett_found
    movzbl (%r8), %edx
    testb %dl, %dl
    jz .Lett_done
    cmpb $'A', %dl
    jb .Lett_compare
    cmpb $'Z', %dl
    ja .Lett_compare
    orb $32, %dl
.Lett_compare:
    cmpb %cl, %dl
    jne .Lett_advance
    incq %r8
    incq %r9
    jmp .Lett_match
.Lett_advance:
    incq %rdi
    jmp .Lett_next
.Lett_found:
    movq %rdi, %rax
    movq %r8, %rdx
.Lett_done:
    ret

# rdi=dst, rsi=validated path, rdx=path bytes, rcx=action index.
et_format_args:
    movq %rdi, %r8
    movq %rsi, %r9
    movq %rdx, %r10
    decq %rcx
    shlq $4, %rcx
    leaq et_args_actions(%rip), %rax
    movq (%rax,%rcx), %rsi
    movq 8(%rax,%rcx), %rcx
    rep movsb
    movq %r9, %rsi
    movq %r10, %rcx
    rep movsb
    leaq et_args_end(%rip), %rsi
    movl $ET_ARGS_END_LEN, %ecx
    rep movsb
    movq %rdi, %rax
    subq %r8, %rax
    ret

# rdi=one clause, rsi=args buffer. Compile one model-selected action.
et_compile_clause:
    pushq %r12
    pushq %r13
    pushq %r14
    subq $544, %rsp
    movq %rdi, %r12
    movq %rsi, %r13
    call et_find_path
    testq %rax, %rax
    jz .Letcc_return
    movq %rax, %r14
    movq %rdx, 528(%rsp)
    movq %rcx, %rdi
    call et_then
    testq %rax, %rax
    jnz .Letcc_none
    movq %rsp, %rdi
    leaq et_prompt(%rip), %rsi
    movl $ET_PROMPT_LEN, %ecx
    rep movsb
    movq %r12, %rsi
.Letcc_copy:
    lodsb
    stosb
    testb %al, %al
    jnz .Letcc_copy
    movq %rsp, %rdi
    call ouro_mind_should_read
    testq %rax, %rax
    jz .Letcc_return
    movq %rax, %rcx
    movq %r13, %rdi
    movq %r14, %rsi
    movq 528(%rsp), %rdx
    call et_format_args
    jmp .Letcc_return
.Letcc_none:
    xorl %eax, %eax
.Letcc_return:
    addq $544, %rsp
    popq %r14
    popq %r13
    popq %r12
    ret

# rdi=user text, rsi=first args, rdx=second args. Return both lengths or zero.
et_compile_plan:
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq $512, %rsp
    movq %rdi, %r12
    movq %rsi, %r13
    movq %rdx, %r14
    call et_first_path
    testq %rax, %rax
    jz .Letcp_none
    movq %rcx, %rdi
    call et_then
    testq %rax, %rax
    jz .Letcp_none
    movq %rdx, %r15
    subq %r12, %rax
    cmpq $511, %rax
    ja .Letcp_none
    movq %rax, %rcx
    movq %rsp, %rdi
    movq %r12, %rsi
    rep movsb
    movb $0, (%rdi)
    movq %rsp, %rdi
    movq %r13, %rsi
    call et_compile_clause
    testq %rax, %rax
    jz .Letcp_none
    movq %rax, %rbx
    movq %r15, %rdi
    movq %r14, %rsi
    call et_compile_clause
    testq %rax, %rax
    jz .Letcp_none
    movq %rax, %rdx
    movq %rbx, %rax
    jmp .Letcp_return
.Letcp_none:
    xorl %eax, %eax
    xorl %edx, %edx
.Letcp_return:
    addq $512, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    ret

# rdi=expected args, rsi=length, rdx=call object, rcx=end. Compare decoded JSON.
et_match_call_args:
    pushq %r12
    pushq %r13
    pushq %r14
    subq $256, %rsp
    movq %rdi, %r12
    movq %rsi, %r13
    movq %rcx, %r14
    movq %rdx, %rdi
    movq %rcx, %rsi
    leaq et_arguments(%rip), %rdx
    call openresponses_find_field
    testq %rax, %rax
    jz .Letma_no
    cmpb $'"', (%rax)
    jne .Letma_no
    movq %rax, %rdi
    movq %r14, %rsi
    movq %rsp, %rdx
    movl $256, %ecx
    call openresponses_decode_text
    cmpq %r13, %rax
    jne .Letma_no
    movq %rax, %rcx
    movq %rsp, %rsi
    movq %r12, %rdi
    xorl %eax, %eax
    repe cmpsb
    sete %al
    jmp .Letma_return
.Letma_no:
    xorl %eax, %eax
.Letma_return:
    addq $256, %rsp
    popq %r14
    popq %r13
    popq %r12
    ret

# rdi=user prompt, rsi=stdout, rdx=matched call object, rcx=its end,
# r8=256-byte args buffer. Only continue from the exact listing we requested.
.globl ouro_external_followup_args
ouro_external_followup_args:
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq $1056, %rsp
    movq %rsi, %r12
    movq %rdx, %r13
    movq %rcx, %r14
    movq %r8, %r15
    call et_find_path
    testq %rax, %rax
    jz .Letf_no
    movq %rax, 1040(%rsp)
    movq %rdx, 1048(%rsp)
    movq %rcx, %rdi
    call et_then
    testq %rax, %rax
    jz .Letf_no
    movq %rdx, %rbx
    cmpb $0, (%rbx)
    je .Letf_no

    movq %rsp, %rdi
    movq 1040(%rsp), %rsi
    movq 1048(%rsp), %rdx
    movl $3, %ecx
    call et_format_args
    movq %rsp, %rdi
    movq %rax, %rsi
    movq %r13, %rdx
    movq %r14, %rcx
    call et_match_call_args
    testq %rax, %rax
    jz .Letf_no

    # Synthesize a quoted relative path and run it through the same validator.
    # A listing must contain exactly one basename. Newlines and slashes fail.
    movq %rsp, %rdi
    movb $96, (%rdi)
    incq %rdi
    movq 1040(%rsp), %rsi
    movq 1048(%rsp), %rcx
    rep movsb
    cmpb $'/', -1(%rdi)
    je .Letf_child
    movb $'/', (%rdi)
    incq %rdi
.Letf_child:
    movq %rdi, %r13
    movq %r12, %rsi
.Letf_byte:
    leaq 193(%rsp), %rcx
    cmpq %rcx, %rdi
    ja .Letf_no
    lodsb
    testb %al, %al
    jz .Letf_name_end
    cmpb $'/', %al
    je .Letf_no
    cmpb $96, %al
    je .Letf_no
    stosb
    jmp .Letf_byte
.Letf_name_end:
    cmpq %r13, %rdi
    je .Letf_no
    cmpb $'.', (%r13)
    je .Letf_no
    movw $96, (%rdi)
    movq %rsp, %rdi
    call et_find_path
    testq %rax, %rax
    jz .Letf_no
    movq %rax, %r13
    movq %rdx, %r14

    leaq 512(%rsp), %rdi
    leaq et_prompt(%rip), %rsi
    movl $ET_PROMPT_LEN, %ecx
    rep movsb
    movq %rbx, %rsi
.Letf_prompt:
    lodsb
    stosb
    testb %al, %al
    jnz .Letf_prompt
    leaq 512(%rsp), %rdi
    call ouro_mind_should_read
    testq %rax, %rax
    jz .Letf_no
    cmpq $2, %rax
    ja .Letf_no
    movq %r15, %rdi
    movq %r13, %rsi
    movq %r14, %rdx
    movq %rax, %rcx
    call et_format_args
    jmp .Letf_done
.Letf_no:
    xorl %eax, %eax
.Letf_done:
    addq $1056, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    ret

# rdi=body, rsi=length, rdx=prompt, rcx=512-byte response, r8=256-byte args.
# rax=-1 for an unrelated request or -22 for an unusable plan receipt.
# Otherwise rax is the byte count and rdx is 1 for args or 0 for a reply.
.globl ouro_external_plan_exchange
ouro_external_plan_exchange:
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq $1632, %rsp
    # Args at 0/256, decoded stdout at 512/1024, four item spans at 1536.
    movq %rdi, %r12
    leaq (%rdi,%rsi), %r13
    movq %rcx, %r14
    movq %r8, %r15
    movq %rdx, %rdi
    movq %rsp, %rsi
    leaq 256(%rsp), %rdx
    call et_compile_plan
    testq %rax, %rax
    jz .Letpe_unrelated
    movq %rax, 1600(%rsp)
    movq %rdx, 1608(%rsp)
    movq %r12, %rdi
    movq %r13, %rsi
    leaq 1536(%rsp), %rdx
    call et_plan_turn_items
    movq %rax, %rbx
    testq %rax, %rax
    jz .Letpe_first
    cmpq $2, %rax
    je .Letpe_primary_pair
    cmpq $4, %rax
    jne .Letpe_invalid
.Letpe_primary_pair:
    movq %rsp, %rdi
    movq 1600(%rsp), %rsi
    movq 1536(%rsp), %rdx
    movq 1544(%rsp), %rcx
    call et_match_call_args
    testq %rax, %rax
    jz .Letpe_invalid
    movq 1536(%rsp), %rdi
    movq 1544(%rsp), %rsi
    movq 1552(%rsp), %rdx
    movq 1560(%rsp), %rcx
    leaq 512(%rsp), %r8
    movl $512, %r9d
    call et_read_pair
    testq %rax, %rax
    js .Letpe_invalid
    movq %rax, 1616(%rsp)
    testq %r8, %r8
    jz .Letpe_primary_fault
    cmpq $2, %rbx
    je .Letpe_second
    leaq 256(%rsp), %rdi
    movq 1608(%rsp), %rsi
    movq 1568(%rsp), %rdx
    movq 1576(%rsp), %rcx
    call et_match_call_args
    testq %rax, %rax
    jz .Letpe_invalid
    movq 1568(%rsp), %rdi
    movq 1576(%rsp), %rsi
    movq 1584(%rsp), %rdx
    movq 1592(%rsp), %rcx
    leaq 1024(%rsp), %r8
    movl $512, %r9d
    call et_read_pair
    testq %rax, %rax
    js .Letpe_invalid
    movq %rax, 1624(%rsp)
    leaq et_second_line(%rip), %r12
    movl $4, %r13d
    testq %r8, %r8
    jnz .Letpe_check_ids
    leaq et_failed_line(%rip), %r12
    movl $ET_FAILED_LINE_LEN, %r13d
.Letpe_check_ids:
    leaq 1536(%rsp), %rdi
    call et_plan_distinct_ids
    testq %rax, %rax
    jz .Letpe_invalid
.Letpe_join:
    movq 1624(%rsp), %rax
    leaq 3(%rax,%r13), %rax
    addq 1616(%rsp), %rax
    cmpq $511, %rax
    ja .Letpe_invalid
    movq %r14, %rdi
    leaq et_first_line(%rip), %rsi
    movl $3, %ecx
    rep movsb
    leaq 512(%rsp), %rsi
    movq 1616(%rsp), %rcx
    rep movsb
    movq %r12, %rsi
    movq %r13, %rcx
    rep movsb
    leaq 1024(%rsp), %rsi
    movq 1624(%rsp), %rcx
    rep movsb
    jmp .Letpe_message
.Letpe_first:
    movq %r12, %rdi
    movq %r13, %rsi
    call et_has_exec
    testq %rax, %rax
    jz .Letpe_unrelated
    movq %rsp, %rsi
    movq 1600(%rsp), %rax
    jmp .Letpe_tool
.Letpe_second:
    movq %r12, %rdi
    movq %r13, %rsi
    call et_has_exec
    testq %rax, %rax
    jz .Letpe_single_result
    leaq 256(%rsp), %rsi
    movq 1608(%rsp), %rax
.Letpe_tool:
    movq %r15, %rdi
    movq %rax, %rcx
    rep movsb
    movl $1, %edx
    jmp .Letpe_done
.Letpe_primary_fault:
    cmpq $2, %rbx
    jne .Letpe_invalid
.Letpe_single_result:
    leaq 512(%rsp), %rsi
    movq %r14, %rdi
    movq 1616(%rsp), %rax
    movq %rax, %rcx
    rep movsb
.Letpe_message:
    movb $0, (%rdi)
    xorl %edx, %edx
    jmp .Letpe_done
.Letpe_unrelated:
    movq $-1, %rax
    jmp .Letpe_done
.Letpe_invalid:
    movq $-22, %rax
.Letpe_done:
    addq $1632, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    ret

# rdi=body, rsi=end, rdx=four item spans. Count items after the latest user.
et_plan_turn_items:
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq $16, %rsp
    movq %rsi, %r12
    movq %rdx, %r13
    leaq et_input(%rip), %rdx
    call openresponses_find_field
    testq %rax, %rax
    jz .Letpti_invalid
    cmpb $'"', (%rax)
    je .Letpti_direct
    cmpb $'[', (%rax)
    jne .Letpti_invalid
    movq $-1, %rbx
    leaq 1(%rax), %rdi
.Letpti_item:
    movq %r12, %rsi
    call et_next_item
    testq %rax, %rax
    jz .Letpti_invalid
    movq %rax, %r14
    movq %rdx, %r15
    movq %rcx, (%rsp)
    movq %rax, %rdi
    movq %rdx, %rsi
    leaq et_role(%rip), %rdx
    call openresponses_find_field
    movq %rax, %rdi
    movq %r15, %rdx
    leaq et_user(%rip), %rsi
    call et_string_is
    testq %rax, %rax
    jz .Letpti_record
    xorl %ebx, %ebx
    jmp .Letpti_next
.Letpti_record:
    cmpq $4, %rbx
    ja .Letpti_next             # no current user, or already too many items
    je .Letpti_count
    movq %rbx, %rcx
    shlq $4, %rcx
    movq %r14, (%r13,%rcx)
    movq %r15, 8(%r13,%rcx)
.Letpti_count:
    incq %rbx
.Letpti_next:
    movq (%rsp), %rdi
    testq %rdi, %rdi
    jnz .Letpti_item
    movq %rbx, %rax
    jmp .Letpti_return
.Letpti_direct:
    xorl %eax, %eax
    jmp .Letpti_return
.Letpti_invalid:
    movq $-1, %rax
.Letpti_return:
    addq $16, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    ret

# rdi=four item spans, of which index 0 and 2 are the two verified calls.
et_plan_distinct_ids:
    pushq %r12
    pushq %r13
    subq $264, %rsp
    movq %rdi, %r12
    movq (%r12), %rdi
    movq 8(%r12), %rsi
    movq %rsp, %rdx
    call et_decode_call_id
    testq %rax, %rax
    jle .Letpid_bad
    movq %rax, %r13
    movq 32(%r12), %rdi
    movq 40(%r12), %rsi
    leaq 128(%rsp), %rdx
    call et_decode_call_id
    testq %rax, %rax
    jle .Letpid_bad
    cmpq %r13, %rax
    jne .Letpid_different
    movq %r13, %rcx
    movq %rsp, %rsi
    leaq 128(%rsp), %rdi
    xorl %eax, %eax
    repe cmpsb
    setne %al
    jmp .Letpid_done
.Letpid_different:
    movl $1, %eax
    jmp .Letpid_done
.Letpid_bad:
    xorl %eax, %eax
.Letpid_done:
    addq $264, %rsp
    popq %r13
    popq %r12
    ret

# rdi=call, rsi=end, rdx=128-byte buffer. Return decoded ID bytes or -1.
et_decode_call_id:
    pushq %r12
    pushq %r13
    subq $8, %rsp
    movq %rsi, %r12
    movq %rdx, %r13
    leaq et_call_id(%rip), %rdx
    call openresponses_find_field
    testq %rax, %rax
    jz .Letdci_missing
    movq %rax, %rdi
    movq %r12, %rsi
    movq %r13, %rdx
    movl $128, %ecx
    call openresponses_decode_text
    jmp .Letdci_return
.Letdci_missing:
    movq $-1, %rax
.Letdci_return:
    addq $8, %rsp
    popq %r13
    popq %r12
    ret

# Feed one already bounded pair to the common receipt decoder.
# rdi/rsi=call span, rdx/rcx=receipt span, r8=stdout, r9=capacity.
.globl ouro_external_read_pair
ouro_external_read_pair:
et_read_pair:
    xorl %r10d, %r10d
    jmp .Letr_pair_setup

# Same ABI as ouro_external_read_pair, with an unmodified apply_patch receipt.
.globl ouro_external_patch_pair
ouro_external_patch_pair:
    movl $4, %r10d
.Letr_pair_setup:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq $104, %rsp
    movq %rdi, 0(%rsp)
    movq %rsi, 8(%rsp)
    movq %rdx, 16(%rsp)
    movq %rcx, 24(%rsp)
    movq $0, 40(%rsp)
    movq %r10, 48(%rsp)
    movq %r8, %r13
    movq %r9, %r14
    jmp .Letr_check_pair

# ouro_external_result(rdi=body,rsi=len,rdx=destination,rcx=capacity)
# Recognize the last call and output pair by its ID.
# Return byte length, -1 for no output item, or another negative value if unusable.
# On success rdx/rcx delimit the matched call and r8 records a zero exit status.
.globl ouro_external_result
ouro_external_result:
    xorl %r8d, %r8d
    jmp et_select_result

# Same ABI as ouro_external_result. Return the verifier's unmodified text.
.globl ouro_infill_verifier_result
ouro_infill_verifier_result:
    movl $2, %r8d
    jmp et_select_result

.globl ouro_infill_apply_result
ouro_infill_apply_result:
    movl $3, %r8d
    jmp et_select_result

# Same ABI. Find the matching receipt from the preceding user turn.
.globl ouro_external_prior_result
ouro_external_prior_result:
    movl $1, %r8d
et_select_result:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq $104, %rsp
    movq $0, 40(%rsp)
    movq %r8, 48(%rsp)
    movq $0, 80(%rsp)
    movq %rdx, %r13
    movq %rcx, %r14
    addq %rdi, %rsi
    movq %rsi, %r12
    leaq et_input(%rip), %rdx
    call openresponses_find_field
    testq %rax, %rax
    jz .Letr_none
    cmpb $'[', (%rax)
    jne .Letr_none
    movq $0, 16(%rsp)           # most recent item, with prior item at 0/8
    movq $0, 24(%rsp)
    leaq 1(%rax), %rdi
.Letr_next:
    movq %r12, %rsi
    call et_next_item
    testq %rax, %rax
    jz .Letr_none
    movq 16(%rsp), %r8
    movq 24(%rsp), %r9
    movq %r8, 0(%rsp)
    movq %r9, 8(%rsp)
    movq %rax, 16(%rsp)
    movq %rdx, 24(%rsp)
    movq %rcx, %rdi
    cmpq $1, 48(%rsp)
    je .Letr_scan_prior
    testq %rdi, %rdi
    jnz .Letr_next
.Letr_check_pair:
    cmpq $0, 0(%rsp)
    je .Letr_none

    movq 16(%rsp), %rdi
    movq 24(%rsp), %rsi
    leaq et_type(%rip), %rdx
    call openresponses_find_field
    movq %rax, %rdi
    movq 24(%rsp), %rdx
    leaq et_result(%rip), %rsi
    cmpq $4, 48(%rsp)
    jne .Letr_match_result
    leaq et_custom_result(%rip), %rsi
.Letr_match_result:
    call et_string_is
    testq %rax, %rax
    jz .Letr_none
    movq $1, 40(%rsp)

    movq 0(%rsp), %rdi
    movq 8(%rsp), %rsi
    leaq et_type(%rip), %rdx
    call openresponses_find_field
    movq %rax, %rdi
    movq 8(%rsp), %rdx
    leaq et_call(%rip), %rsi
    cmpq $4, 48(%rsp)
    jne .Letr_match_call
    leaq et_custom_call(%rip), %rsi
.Letr_match_call:
    call et_string_is
    testq %rax, %rax
    jz .Letr_none
    movq 0(%rsp), %rdi
    movq 8(%rsp), %rsi
    leaq et_name(%rip), %rdx
    call openresponses_find_field
    movq %rax, %rdi
    movq 8(%rsp), %rdx
    leaq et_exec(%rip), %rsi
    cmpq $2, 48(%rsp)
    jb .Letr_match_name
    leaq et_verify(%rip), %rsi
    je .Letr_match_name
    cmpq $4, 48(%rsp)
    leaq et_codex_patch(%rip), %rsi
    je .Letr_match_name
    leaq et_apply(%rip), %rsi
.Letr_match_name:
    call et_string_is
    testq %rax, %rax
    jz .Letr_none

    movq 0(%rsp), %rdi
    movq 8(%rsp), %rsi
    leaq et_call_id(%rip), %rdx
    call openresponses_find_field
    testq %rax, %rax
    jz .Letr_none
    cmpb $'"', (%rax)
    jne .Letr_none
    movq %rax, %r15
    movq %rax, %rdi
    movq 8(%rsp), %rsi
    call openresponses_value_end
    testq %rax, %rax
    jz .Letr_none
    subq %r15, %rax
    movq %rax, 32(%rsp)
    movq 16(%rsp), %rdi
    movq 24(%rsp), %rsi
    leaq et_call_id(%rip), %rdx
    call openresponses_find_field
    testq %rax, %rax
    jz .Letr_none
    movq %rax, %rsi
    movq 32(%rsp), %rcx
    addq %rax, %rcx
    cmpq 24(%rsp), %rcx
    ja .Letr_none
    movq %r15, %rdi
    movq 32(%rsp), %rcx
    repe cmpsb
    jne .Letr_none
    movq 16(%rsp), %rdi
    movq 24(%rsp), %rsi
    leaq et_output(%rip), %rdx
    call openresponses_find_field
    testq %rax, %rax
    jz .Letr_none
    movq %rax, %rdi
    movq 24(%rsp), %rsi
    movq %r13, %rdx
    movq %r14, %rcx
    call openresponses_decode_text
    testq %rax, %rax
    js .Letr_return
    cmpq $2, 48(%rsp)
    jae .Letr_raw_result
    movq %rax, 32(%rsp)
    movq %rax, %rsi
    movq %r13, %rdi
    call et_output_succeeded
    movq %rax, 96(%rsp)
    movq 32(%rsp), %rsi
    movq %r13, %rdi
    call et_command_output
.if OURO_MIND_UTF8
    movq %rax, 32(%rsp)
    movq %rax, %rsi
    movq %r13, %rdi
    call ouro_utf8_text_prefix
    cmpq 32(%rsp), %rax
    jne .Letr_none
.endif
    movq 96(%rsp), %r8
.Letr_result:
    movq 0(%rsp), %rdx
    movq 8(%rsp), %rcx
    jmp .Letr_return
.Letr_raw_result:
    xorl %r8d, %r8d
    jmp .Letr_result

.Letr_scan_prior:
    movq %rdi, 56(%rsp)
    movq 16(%rsp), %rdi
    movq 24(%rsp), %rsi
    leaq et_role(%rip), %rdx
    call openresponses_find_field
    movq %rax, %rdi
    movq 24(%rsp), %rdx
    leaq et_user(%rip), %rsi
    call et_string_is
    testq %rax, %rax
    jz .Letr_maybe_result
    cmpq $0, 56(%rsp)
    je .Letr_prior_last
    movq $0, 80(%rsp)          # receipts from turns before this user item are older
    jmp .Letr_prior_advance
.Letr_maybe_result:
    cmpq $0, 56(%rsp)
    je .Letr_none
    movq 16(%rsp), %rdi
    movq 24(%rsp), %rsi
    leaq et_type(%rip), %rdx
    call openresponses_find_field
    movq %rax, %rdi
    movq 24(%rsp), %rdx
    leaq et_result(%rip), %rsi
    call et_string_is
    testq %rax, %rax
    jz .Letr_prior_advance
    movq 0(%rsp), %rax
    movq %rax, 64(%rsp)
    movq 8(%rsp), %rax
    movq %rax, 72(%rsp)
    movq 16(%rsp), %rax
    movq %rax, 80(%rsp)
    movq 24(%rsp), %rax
    movq %rax, 88(%rsp)
.Letr_prior_advance:
    movq 56(%rsp), %rdi
    jmp .Letr_next
.Letr_prior_last:
    movq 80(%rsp), %rax
    testq %rax, %rax
    jz .Letr_none
    movq %rax, 16(%rsp)
    movq 88(%rsp), %rax
    movq %rax, 24(%rsp)
    movq 64(%rsp), %rax
    movq %rax, 0(%rsp)
    movq 72(%rsp), %rax
    movq %rax, 8(%rsp)
    jmp .Letr_check_pair
.Letr_none:
    movq $-1, %rax
    cmpq $0, 40(%rsp)
    je .Letr_return
    movq $-22, %rax
.Letr_return:
    addq $104, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    ret

# Scan only the execution header. Stdout cannot manufacture a success marker.
et_output_succeeded:
    subq $8, %rsp
    leaq (%rdi,%rsi), %r9
    movq %rdi, %r10
.Letos_line:
    cmpq %r9, %r10
    jae .Letos_no
    leaq et_output_start+1(%rip), %r11
    call et_header_matches
    testq %rax, %rax
    jnz .Letos_no
    leaq et_final_output+1(%rip), %r11
    call et_header_matches
    testq %rax, %rax
    jnz .Letos_no
    leaq et_success(%rip), %r11
    call et_header_matches
    testq %rax, %rax
    jnz .Letos_yes
.Letos_advance:
    cmpq %r9, %r10
    jae .Letos_no
    incq %r10
    cmpb $10, -1(%r10)
    jne .Letos_advance
    jmp .Letos_line
.Letos_yes:
    movl $1, %eax
    jmp .Letos_done
.Letos_no:
    xorl %eax, %eax
.Letos_done:
    addq $8, %rsp
    ret

# Move stdout over the Codex command header and remove final line terminators.
et_command_output:
    subq $8, %rsp
    movq %rdi, %r8
    leaq (%rdi,%rsi), %r9
    movq %rdi, %r10
.Letco_line:
    cmpq %r9, %r10
    jae .Letco_trim
    leaq et_output_start(%rip), %r11
    call et_header_matches
    testq %rax, %rax
    jnz .Letco_stdout
    leaq et_final_output(%rip), %r11
    call et_header_matches
    testq %rax, %rax
    jnz .Letco_stdout
    incq %r10
    jmp .Letco_line
.Letco_stdout:
    movq %rax, %r8
.Letco_trim:
    cmpq %r8, %r9
    jbe .Letco_copy
    cmpb $10, -1(%r9)
    je .Letco_trim_byte
    cmpb $13, -1(%r9)
    jne .Letco_copy
.Letco_trim_byte:
    decq %r9
    jmp .Letco_trim
.Letco_copy:
    movq %r9, %rax
    subq %r8, %rax
    movq %rax, %rcx
    movq %r8, %rsi
    rep movsb
    movb $0, (%rdi)
    addq $8, %rsp
    ret

et_header_matches:
    movq %r10, %rax
.Lethm_byte:
    movzbl (%r11), %ecx
    testl %ecx, %ecx
    jz .Lethm_done
    cmpq %r9, %rax
    jae .Lethm_no
    cmpb (%rax), %cl
    jne .Lethm_no
    incq %r11
    incq %rax
    jmp .Lethm_byte
.Lethm_no:
    xorl %eax, %eax
.Lethm_done:
    ret

# ouro_dialogue_prompt(rdi=body,rsi=len,rdx=current user text,rcx=1024-byte dest)
# Format a bounded transcript. Returns zero when the current text should be used alone.
.globl ouro_dialogue_prompt
ouro_dialogue_prompt:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq $552, %rsp
    leaq (%rdi,%rsi), %r12
    movq %rdx, %r13
    movq %rcx, %r14
    xorl %r15d, %r15d
    movq %r12, %rsi
    leaq et_input(%rip), %rdx
    call openresponses_find_field
    testq %rax, %rax
    jz .Letd_none
    cmpb $'[', (%rax)
    jne .Letd_none
    leaq 1(%rax), %rdi
.Letd_next:
    movq %r12, %rsi
    call et_next_item
    testq %rax, %rax
    jz .Letd_none
    movq %rax, 0(%rsp)
    movq %rdx, 8(%rsp)
    movq %rcx, 16(%rsp)
    movq %rax, %rdi
    movq %rdx, %rsi
    leaq et_role(%rip), %rdx
    call openresponses_find_field
    movq %rax, 24(%rsp)
    movq %rax, %rdi
    movq 8(%rsp), %rdx
    leaq et_user(%rip), %rsi
    call et_string_is
    testq %rax, %rax
    jz .Letd_assistant
    cmpq $0, 16(%rsp)
    je .Letd_finish
    movl $'u', 32(%rsp)
    leaq et_input_text(%rip), %rax
    jmp .Letd_text
.Letd_assistant:
    movq 24(%rsp), %rdi
    movq 8(%rsp), %rdx
    leaq et_assistant(%rip), %rsi
    call et_string_is
    testq %rax, %rax
    jz .Letd_advance
    movl $'a', 32(%rsp)
    leaq et_output_text(%rip), %rax
.Letd_text:
    movq %rax, 24(%rsp)
    movq 0(%rsp), %rdi
    movq 8(%rsp), %rsi
    leaq et_content(%rip), %rdx
    call openresponses_find_field
    testq %rax, %rax
    jz .Letd_advance
    cmpb $'"', (%rax)
    je .Letd_decode
    cmpb $'[', (%rax)
    jne .Letd_advance
    leaq 1(%rax), %rdi
    movq 8(%rsp), %rsi
    movq 24(%rsp), %rdx
    call et_dialogue_part
    testq %rax, %rax
    jz .Letd_advance
.Letd_decode:
    movq %rax, %rdi
    movq 8(%rsp), %rsi
    leaq 40(%rsp), %rdx
    movl $512, %ecx
    call openresponses_decode_text
    testq %rax, %rax
    jle .Letd_advance
    cmpq $(ET_HISTORY_BYTES-4), %rax
    ja .Letd_advance
    movq %rax, 24(%rsp)
    cmpq $ET_ENVIRONMENT_LEN, %rax
    jb .Letd_append
    leaq 40(%rsp), %rdi
    leaq et_environment(%rip), %rsi
    movl $ET_ENVIRONMENT_LEN, %ecx
    repe cmpsb
    je .Letd_advance
.Letd_append:
    movq 24(%rsp), %rcx
    leaq 4(%r15,%rcx), %rax
    cmpq $ET_HISTORY_BYTES, %rax
    jbe .Letd_room
    # Evict complete oldest messages until the new one fits.
    subq $ET_HISTORY_BYTES, %rax
    leaq -1(%r14,%rax), %rsi
.Letd_evict:
    lodsb
    cmpb $10, %al
    jne .Letd_evict
    leaq (%r14,%r15), %r15
    subq %rsi, %r15
    movq %r14, %rdi
    movq %r15, %rcx
    rep movsb
.Letd_room:
    leaq (%r14,%r15), %rdi
    movl 32(%rsp), %eax
    movb %al, (%rdi)
    movw $0x203a, 1(%rdi)      # ": "
    addq $3, %rdi
    leaq 40(%rsp), %rsi
    movq 24(%rsp), %rcx
.Letd_copy:
    lodsb
    cmpb $13, %al
    je .Letd_copy_space
    cmpb $10, %al
    jne .Letd_copy_byte
.Letd_copy_space:
    movb $32, %al
.Letd_copy_byte:
    stosb
    decq %rcx
    jnz .Letd_copy
    movb $10, (%rdi)
    leaq 1(%rdi), %r15
    subq %r14, %r15
.Letd_advance:
    movq 16(%rsp), %rdi
    testq %rdi, %rdi
    jnz .Letd_next
.Letd_none:
    xorl %eax, %eax
    jmp .Letd_return
.Letd_finish:
    testq %r15, %r15
    jz .Letd_none
    leaq (%r14,%r15), %rdi
    movw $0x3a75, (%rdi)      # "u:"
    movb $32, 2(%rdi)
    addq $3, %rdi
    movq %r13, %rsi
.Letd_current:
    lodsb
    testb %al, %al
    jz .Letd_current_done
    cmpb $13, %al
    je .Letd_current_space
    cmpb $10, %al
    jne .Letd_current_byte
.Letd_current_space:
    movb $32, %al
.Letd_current_byte:
    stosb
    jmp .Letd_current
.Letd_current_done:
    stosb
    leaq -1(%rdi), %rax
    subq %r14, %rax
.Letd_return:
    addq $552, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    ret

# Find one quoted span in the most recent eligible historical user message.
# rdi=serialized transcript, rax=span or zero, rdx=span length.
.globl ouro_dialogue_span
ouro_dialogue_span:
    xorl %r8d, %r8d
    xorl %r9d, %r9d
.Letspan_line:
    movq %rdi, %r10
.Letspan_end:
    cmpb $0, (%r10)
    je .Letspan_done                  # the last line is the current user request
    cmpb $10, (%r10)
    je .Letspan_scan
    incq %r10
    jmp .Letspan_end
.Letspan_scan:
    cmpb $'u', (%rdi)
    jne .Letspan_next
    leaq 3(%rdi), %rsi
    xorl %r11d, %r11d
    xorl %ecx, %ecx
.Letspan_byte:
    cmpq %r10, %rsi
    jae .Letspan_pair
    incq %rsi
    cmpb $96, -1(%rsi)
    jne .Letspan_byte
    testq %r11, %r11
    jnz .Letspan_close
    movq %rsi, %r11
    jmp .Letspan_byte
.Letspan_close:
    testq %rcx, %rcx
    jnz .Letspan_next                 # ambiguous: another quoted span on this line
    leaq -1(%rsi), %rcx
    jmp .Letspan_byte
.Letspan_pair:
    subq %r11, %rcx
    jbe .Letspan_next
    cmpq $128, %rcx
    ja .Letspan_next
    movq %r11, %r8
    movq %rcx, %r9
.Letspan_next:
    leaq 1(%r10), %rdi
    jmp .Letspan_line
.Letspan_done:
    movq %r8, %rax
    movq %r9, %rdx
    ret

# Find a text part of the expected message type. rdi=cursor, rsi=end, rdx=type.
et_dialogue_part:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq $8, %rsp
    movq %rsi, %r12
    movq %rdx, %r13
.Letp_next:
    movq %r12, %rsi
    call et_next_item
    testq %rax, %rax
    jz .Letp_return
    movq %rcx, (%rsp)
    movq %rax, %r14
    movq %rdx, %r15
    movq %rax, %rdi
    movq %rdx, %rsi
    leaq et_type(%rip), %rdx
    call openresponses_find_field
    movq %rax, %rdi
    movq %r13, %rsi
    movq %r15, %rdx
    call et_string_is
    testq %rax, %rax
    jz .Letp_advance
    movq %r14, %rdi
    movq %r15, %rsi
    leaq et_text(%rip), %rdx
    call openresponses_find_field
    testq %rax, %rax
    jz .Letp_advance
    cmpb $'"', (%rax)
    je .Letp_return
.Letp_advance:
    movq (%rsp), %rdi
    testq %rdi, %rdi
    jnz .Letp_next
    xorl %eax, %eax
.Letp_return:
    addq $8, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    ret

.section .note.GNU-stack,"",@progbits
