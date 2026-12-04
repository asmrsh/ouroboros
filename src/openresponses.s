# src/openresponses.s — Native Pure x86_64 GAS OpenResponses (`POST /v1/responses`)
# The Open Responses JSON codec is provided by the standalone assembly library.

.include "include/openresponses/include/openresponses/openresponses.inc"
.include "include/ouroboros/mind-state.inc"
.weak ouro_transformer_reply, ouro_transformer_can_call, ouro_transformer_tool_args

.equ SYS_READ,       0
.equ SYS_CLOSE,      3
.equ SYS_POLL,       7
.equ SYS_SOCKET,     41
.equ SYS_BIND,       49
.equ SYS_LISTEN,     50
.equ SYS_SETSOCKOPT, 54
.equ SYS_SENDTO,     44
.equ SYS_ACCEPT4,    288

.equ AF_INET,        2
.equ SOCK_STREAM_NB, 0x801      # SOCK_STREAM(1) | SOCK_NONBLOCK(0x800)
.equ SOL_SOCKET,     1
.equ SO_REUSEADDR,   2
.equ SO_RCVTIMEO,    20
.equ MSG_NOSIGNAL,   0x4000
.equ HTTP_HEADER_MAX, 16384
.equ HTTP_REQUEST_MAX, 262144
.equ HTTP_TRANSFORMER_OUTPUT_MAX, 16384
.equ HTTP_TRANSFORMER_REPLY_MAX, 2048
.equ HTTP_TRANSFORMER_DEFAULT_REPLY, 512
.equ HTTP_TOOL_ARGS_MAX, 16384
# JSON string encoding can expand a byte into a six-byte escape.
.equ HTTP_RESPONSE_MAX, 6 * HTTP_TRANSFORMER_OUTPUT_MAX + 2048

.section .rodata
or_listen_1: .asciz "[http] Native OpenResponses on http://127.0.0.1:"
or_listen_2: .asciz " (POST /v1/responses)\n"
or_read_timeout: .quad 2, 0
or_content_length: .asciz "content-length:"
or_stream_key: .asciz "stream"
or_limit_key: .asciz "max_output_tokens"
or_external_name: .ascii "exec_command"
.equ or_external_name_len, . - or_external_name
or_patch_name: .ascii "apply_patch"
.equ or_patch_name_len, . - or_patch_name
or_failed_retry: .ascii "The same terminal command failed twice. Check the command or try a different approach."
.equ or_failed_retry_len, . - or_failed_retry
or_malformed_tool: .ascii "The model generated an invalid terminal tool call. No command was executed for this call."
.equ or_malformed_tool_len, . - or_malformed_tool
or_verify_name: .ascii "verify_infill"
.equ or_verify_name_len, . - or_verify_name
or_apply_name: .ascii "verify_apply_infill"
.equ or_apply_name_len, . - or_apply_name
or_external_teach: .asciz "external "

or_hdr_json:
    .ascii "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
    .ascii "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
.equ or_hdr_json_len, . - or_hdr_json

or_hdr_opt:
    .ascii "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\n"
    .ascii "Access-Control-Allow-Methods: POST, OPTIONS\r\n"
    .ascii "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
    .ascii "Connection: close\r\n\r\n"
.equ or_hdr_opt_len, . - or_hdr_opt

or_hdr_sse:
    .ascii "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
.equ or_hdr_sse_len, . - or_hdr_sse
or_sse_item:
    .ascii "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"sequence_number\":0,\"output_index\":0,\"item\":"
.equ or_sse_item_len, . - or_sse_item
or_sse_text_item:
    .ascii "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"sequence_number\":3,\"output_index\":0,\"item\":"
.equ or_sse_text_item_len, . - or_sse_text_item
or_sse_completed:
    .ascii "event: response.completed\ndata: {\"type\":\"response.completed\",\"sequence_number\":1,\"response\":"
.equ or_sse_completed_len, . - or_sse_completed
or_sse_text_completed:
    .ascii "event: response.completed\ndata: {\"type\":\"response.completed\",\"sequence_number\":4,\"response\":"
.equ or_sse_text_completed_len, . - or_sse_text_completed
or_sse_text_incomplete:
    .ascii "event: response.incomplete\ndata: {\"type\":\"response.incomplete\",\"sequence_number\":4,\"response\":"
.equ or_sse_text_incomplete_len, . - or_sse_text_incomplete
or_sse_end: .ascii "}\n\n"
.equ or_sse_end_len, . - or_sse_end

or_resp_404:
    .ascii "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\n"
    .ascii "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
    .ascii "{\"error\":\"not_found\"}\n"
.equ or_resp_404_len, . - or_resp_404

or_resp_bad_request:
    .ascii "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\n"
    .ascii "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
    .ascii "{\"error\":\"expected text input and a positive integer max_output_tokens when supplied\"}\n"
.equ or_resp_bad_request_len, . - or_resp_bad_request
or_resp_context_request:
    .ascii "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n"
    .ascii "{\"error\":\"prompt tokens exceed the model context limit\"}\n"
.equ or_resp_context_request_len, . - or_resp_context_request
or_resp_message_request:
    .ascii "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n"
    .ascii "{\"error\":\"decoded text exceeds the per-message byte limit\"}\n"
.equ or_resp_message_request_len, . - or_resp_message_request

or_models:
    .ascii "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n"
    .ascii "{\"models\":[{\"slug\":\"ouroboros-0.4.0\",\"display_name\":\"Ouroboros\",\"description\":\"Native local model\","
    .ascii "\"supported_reasoning_levels\":[],\"shell_type\":\"unified_exec\",\"visibility\":\"list\",\"supported_in_api\":true,"
    .ascii "\"priority\":99,\"base_instructions\":\"Reply briefly.\",\"supports_reasoning_summaries\":false,"
    .ascii "\"support_verbosity\":false,\"supports_parallel_tool_calls\":false,"
    .asciz "\"truncation_policy\":{\"mode\":\"tokens\",\"limit\":"
or_models_context: .asciz "},\"context_window\":"
or_models_max_context: .asciz ",\"max_context_window\":"
or_models_patch_type: .asciz ",\"apply_patch_tool_type\":\"freeform\""
or_models_end: .asciz ",\"experimental_supported_tools\":[],\"input_modalities\":[\"text\"]}]}"

or_model:       .ascii "ouroboros-0.4.0"
.equ or_model_len, . - or_model
or_txt_taught:  .asciz "Learned online via gradient update."
or_txt_stop:    .asciz "Graceful shutdown scheduled: atomic checkpoint will flush before exit."

.section .bss
.align 16
ou_http_fd:      .skip 8
ou_http_seq:     .skip 8
ou_http_json:    .skip 8
ou_http_json_len: .skip 8
ou_http_stream:  .skip 8
ou_http_reply_limit: .skip 8
ou_http_body_len: .skip 8
ou_http_external_len: .skip 8
ou_http_verify_tool: .skip 8
ou_http_transformer_tools: .skip 8
ou_http_custom_tool: .skip 8
ou_http_incomplete: .skip 8
ou_http_req:     .skip HTTP_REQUEST_MAX + 1
ou_http_body:    .skip HTTP_RESPONSE_MAX
ou_http_item:    .skip HTTP_RESPONSE_MAX
ou_http_text_events: .skip HTTP_RESPONSE_MAX
ou_http_input:   .skip 512
ou_http_context: .skip MIND_CONTEXT_BYTES
ou_http_evidence: .skip 512
ou_http_txt:     .skip HTTP_TRANSFORMER_OUTPUT_MAX
ou_http_external_args: .skip HTTP_TOOL_ARGS_MAX
ou_http_num:     .skip 32
ou_http_reply:   .skip OPENRESPONSES_RESPONSE_SIZE
.globl ouro_transformer_context_size
ouro_transformer_context_size: .skip 8

.section .text

# Internal buffer append helpers (rdi = cursor ptr -> returns updated cursor in rax)
or_app_cstr:
    xorq  %rcx, %rcx
.Loac_l:
    movzbl (%rsi,%rcx,1), %eax
    testb %al, %al
    jz    .Loac_d
    movb  %al, (%rdi,%rcx,1)
    incq  %rcx
    jmp   .Loac_l
.Loac_d:
    leaq  (%rdi,%rcx,1), %rax
    ret

# or_app_u64(rdi=dst, rsi=val) -> rax = updated dst
or_app_u64:
    pushq %rbx
    movq  %rdi, %r8
    movq  %rsi, %rax
    testq %rax, %rax
    jnz   .Loau_c
    movb  $'0', (%r8)
    leaq  1(%r8), %rax
    popq  %rbx
    ret
.Loau_c:
    leaq  ou_http_num(%rip), %r9
    xorq  %rcx, %rcx
    movq  $10, %rbx
.Loau_div:
    xorq  %rdx, %rdx
    divq  %rbx
    addb  $'0', %dl
    movb  %dl, (%r9,%rcx,1)
    incq  %rcx
    testq %rax, %rax
    jnz   .Loau_div
    xorq  %r10, %r10
.Loau_rev:
    testq %rcx, %rcx
    jz    .Loau_d
    decq  %rcx
    movzbl (%r9,%rcx,1), %eax
    movb  %al, (%r8,%r10,1)
    incq  %r10
    jmp   .Loau_rev
.Loau_d:
    leaq  (%r8,%r10,1), %rax
    popq  %rbx
    ret

# or_send_all(rdi=socket, rsi=buf, rdx=len)
or_send_all:
    pushq %r12
    pushq %r13
    pushq %r14
    movq  %rdi, %r12
    movq  %rsi, %r13
    movq  %rdx, %r14
.Lowa_l:
    testq %r14, %r14
    jle   .Lowa_d
    movl  $SYS_SENDTO, %eax
    movq  %r12, %rdi
    movq  %r13, %rsi
    movq  %r14, %rdx
    movl  $MSG_NOSIGNAL, %r10d
    xorl  %r8d, %r8d
    xorl  %r9d, %r9d
    syscall
    cmpq  $-4, %rax
    je    .Lowa_l
    testq %rax, %rax
    jle   .Lowa_d
    addq  %rax, %r13
    subq  %rax, %r14
    jmp   .Lowa_l
.Lowa_d:
    popq  %r14
    popq  %r13
    popq  %r12
    ret

# or_startswith(rdi=str, rsi=prefix) -> rax=1/0
or_startswith:
    xorq  %rcx, %rcx
.Losw_l:
    movzbl (%rsi,%rcx,1), %edx
    testb %dl, %dl
    jz    .Losw_y
    cmpb  (%rdi,%rcx,1), %dl
    jne   .Losw_n
    incq  %rcx
    jmp   .Losw_l
.Losw_y:
    movq  $1, %rax
    ret
.Losw_n:
    xorq  %rax, %rax
    ret

# =============================================================================
# ouro_http_init(rdi=port) — creates non-blocking TCP listener on 127.0.0.1:port
# =============================================================================
.globl ouro_http_init
ouro_http_init:
    pushq %rbx
    pushq %r12
    subq  $24, %rsp             # [0..15]=sockaddr_in, [16..19]=optval
    movq  %rdi, %r12            # port
    movq  $-1, ou_http_fd(%rip)

    # socket(AF_INET, SOCK_STREAM|SOCK_NONBLOCK, 0)
    movq  $SYS_SOCKET, %rax
    movq  $AF_INET, %rdi
    movq  $SOCK_STREAM_NB, %rsi
    xorq  %rdx, %rdx
    syscall
    testq %rax, %rax
    js    .Lohi_fail
    movq  %rax, %rbx            # listen fd

    # setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &1, 4)
    movl  $1, 16(%rsp)
    movq  $SYS_SETSOCKOPT, %rax
    movq  %rbx, %rdi
    movq  $SOL_SOCKET, %rsi
    movq  $SO_REUSEADDR, %rdx
    leaq  16(%rsp), %r10
    movq  $4, %r8
    syscall

    # sockaddr_in: family=AF_INET(2), port=htons(r12), addr=127.0.0.1 (0x0100007F)
    movq  $0, 0(%rsp)
    movq  $0, 8(%rsp)
    movw  $AF_INET, 0(%rsp)
    movl  %r12d, %eax
    xchgb %al, %ah
    movw  %ax, 2(%rsp)
    movl  $0x0100007F, 4(%rsp)

    movq  $SYS_BIND, %rax
    movq  %rbx, %rdi
    movq  %rsp, %rsi
    movq  $16, %rdx
    syscall
    testq %rax, %rax
    js    .Lohi_close

    movq  $SYS_LISTEN, %rax
    movq  %rbx, %rdi
    movq  $16, %rsi
    syscall
    testq %rax, %rax
    js    .Lohi_close

    movq  %rbx, ou_http_fd(%rip)

    # Print listen banner
    leaq  ou_http_body(%rip), %rdi
    leaq  or_listen_1(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  %r12, %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_listen_2(%rip), %rsi
    call  or_app_cstr
    leaq  ou_http_body(%rip), %rsi
    movq  %rax, %rdx
    subq  %rsi, %rdx
    movq  $1, %rdi
    call  ouro_write
    xorl  %eax, %eax
    jmp   .Lohi_done

.Lohi_close:
    movq  $SYS_CLOSE, %rax
    movq  %rbx, %rdi
    syscall
.Lohi_fail:
    movq  $-1, ou_http_fd(%rip)
    movq  $-1, %rax
.Lohi_done:
    addq  $24, %rsp
    popq  %r12
    popq  %rbx
    ret

.globl ouro_http_close
ouro_http_close:
    movq  ou_http_fd(%rip), %rdi
    testq %rdi, %rdi
    js    .Lohc_d
    movq  $SYS_CLOSE, %rax
    syscall
    movq  $-1, ou_http_fd(%rip)
.Lohc_d:
    ret

# or_http_length(rdi = first header byte, rsi = byte after header block)
# Returns Content-Length, zero for absent, or -1 for malformed/duplicate/oversized.
or_http_length:
    movq $-1, %r8
    leaq or_content_length(%rip), %r9
.Lohl_line:
    leaq 15(%rdi), %rax
    cmpq %rsi, %rax
    ja .Lohl_done
    xorl %ecx, %ecx
.Lohl_name:
    movzbl (%rdi,%rcx), %eax
    orb $32, %al
    cmpb (%r9,%rcx), %al
    jne .Lohl_next
    incq %rcx
    cmpq $15, %rcx
    jb .Lohl_name
    testq %r8, %r8
    jns .Lohl_bad
    addq $15, %rdi
.Lohl_space:
    cmpq %rsi, %rdi
    jae .Lohl_bad
    movzbl (%rdi), %eax
    cmpb $32, %al
    je .Lohl_space_next
    cmpb $9, %al
    jne .Lohl_start
.Lohl_space_next:
    incq %rdi
    jmp .Lohl_space
.Lohl_start:
    subl $'0', %eax
    cmpl $9, %eax
    ja .Lohl_bad
    xorl %r8d, %r8d
.Lohl_digits:
    imulq $10, %r8, %r8
    addq %rax, %r8
    cmpq $HTTP_REQUEST_MAX, %r8
    ja .Lohl_bad
    incq %rdi
    cmpq %rsi, %rdi
    jae .Lohl_bad
    movzbl (%rdi), %eax
    subl $'0', %eax
    cmpl $9, %eax
    jbe .Lohl_digits
.Lohl_trailing:
    cmpq %rsi, %rdi
    jae .Lohl_bad
    cmpb $13, (%rdi)
    je .Lohl_next
    cmpb $32, (%rdi)
    je .Lohl_trailing_byte
    cmpb $9, (%rdi)
    jne .Lohl_bad
.Lohl_trailing_byte:
    incq %rdi
    jmp .Lohl_trailing
.Lohl_next:
    cmpq %rsi, %rdi
    jae .Lohl_done
    incq %rdi
    cmpb $10, -1(%rdi)
    jne .Lohl_next
    jmp .Lohl_line
.Lohl_done:
    xorl %eax, %eax
    testq %r8, %r8
    cmovnsq %r8, %rax
    ret
.Lohl_bad:
    movq $-1, %rax
    ret

# Read the entire bounded request, including bodies split across TCP packets.
or_read_request:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq $8, %rsp
    movq %rdi, %r12
    leaq ou_http_req(%rip), %r13
    xorl %r14d, %r14d
    xorl %r15d, %r15d
    movq $0, ou_http_json(%rip)
    movl $SYS_SETSOCKOPT, %eax
    movl $SOL_SOCKET, %esi
    movl $SO_RCVTIMEO, %edx
    leaq or_read_timeout(%rip), %r10
    movl $16, %r8d
    syscall
.Lorr_header_read:
    movl $HTTP_HEADER_MAX, %edx
    subq %r14, %rdx
    jz .Lorr_bad
    call .Lorr_read
    testq %rax, %rax
    jle .Lorr_bad
    addq %rax, %r14
.Lorr_header_scan:
    leaq 4(%r15), %rax
    cmpq %r14, %rax
    ja .Lorr_header_read
    cmpl $0x0a0d0a0d, (%r13,%r15)
    je .Lorr_header_found
    incq %r15
    jmp .Lorr_header_scan
.Lorr_header_found:
    movq %rax, %r15
    movq %r13, %rdi
    leaq (%r13,%r15), %rsi
    call or_http_length
    testq %rax, %rax
    js .Lorr_bad
    movq %rax, ou_http_json_len(%rip)
    leaq (%r13,%r15), %rcx
    movq %rcx, ou_http_json(%rip)
    addq %rax, %r15
    cmpq $HTTP_REQUEST_MAX, %r15
    ja .Lorr_bad
.Lorr_body_read:
    movq %r15, %rdx
    subq %r14, %rdx
    jbe .Lorr_done
    call .Lorr_read
    testq %rax, %rax
    jle .Lorr_bad
    addq %rax, %r14
    jmp .Lorr_body_read
.Lorr_bad:
    movq $-1, %rax
    jmp .Lorr_return
.Lorr_done:
    movb $0, (%r13,%r15)
    xorl %eax, %eax
.Lorr_return:
    addq $8, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    ret
.Lorr_read:
    movl $SYS_READ, %eax
    movq %r12, %rdi
    leaq (%r13,%r14), %rsi
    syscall
    cmpq $-4, %rax
    je .Lorr_read
    ret

or_select_stream:
    pushq %r12
    movq $0, ou_http_stream(%rip)
    movq ou_http_json(%rip), %rdi
    movq ou_http_json_len(%rip), %rsi
    addq %rdi, %rsi
    movq %rsi, %r12
    leaq or_stream_key(%rip), %rdx
    call openresponses_find_field
    testq %rax, %rax
    jz .Lossel_done
    leaq 4(%rax), %rcx
    cmpq %r12, %rcx
    jae .Lossel_done
    cmpl $0x65757274, (%rax)    # true
    jne .Lossel_done
    movzbl (%rcx), %edx
    cmpb $',', %dl
    je .Lossel_on
    cmpb $'}', %dl
    je .Lossel_on
    cmpb $32, %dl
    ja .Lossel_done
.Lossel_on:
    movq $1, ou_http_stream(%rip)
.Lossel_done:
    popq %r12
    ret

# Return zero for the default, a bounded positive step limit, or -1.
or_reply_limit:
    pushq %r12
    movq ou_http_json(%rip), %rdi
    movq ou_http_json_len(%rip), %rsi
    addq %rdi, %rsi
    movq %rsi, %r12
    leaq or_limit_key(%rip), %rdx
    call openresponses_find_field
    testq %rax, %rax
    jz .Lorl_done
    movq %rax, %rdi
    xorl %eax, %eax
    movl $MIND_REPLY_MAX, %r8d
    cmpq $0, ouro_transformer_weights(%rip)
    je .Lorl_digit
    movl $HTTP_TRANSFORMER_REPLY_MAX, %r8d
.Lorl_digit:
    cmpq %r12, %rdi
    jae .Lorl_invalid
    movzbl (%rdi), %ecx
    leal -48(%rcx), %edx
    cmpl $9, %edx
    ja .Lorl_end
    imull $10, %eax, %eax
    addl %edx, %eax
    cmpl %r8d, %eax
    cmova %r8d, %eax
    incq %rdi
    jmp .Lorl_digit
.Lorl_end:
    testl %eax, %eax
    jz .Lorl_invalid
    cmpb $',', %cl
    je .Lorl_done
    cmpb $'}', %cl
    je .Lorl_done
    cmpb $32, %cl
    jbe .Lorl_done
.Lorl_invalid:
    movq $-1, %rax
.Lorl_done:
    popq %r12
    ret

# Map Ouroboros commands and model output to a generic response descriptor.
or_build_openresponses_json:
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    subq $24, %rsp
    movq $0, ou_http_external_len(%rip)
    movq $0, ou_http_verify_tool(%rip)
    movq $0, ou_http_custom_tool(%rip)
    movq $0, ou_http_incomplete(%rip)
    cmpq $0, ouro_transformer_weights(%rip)
    jne .Lobor_check_limit
    movq ou_http_json(%rip), %rdi
    movq ou_http_json_len(%rip), %rsi
    leaq ou_http_input(%rip), %rdx
    movl $512, %ecx
    call openresponses_input
    testq %rax, %rax
    js .Lobor_return
    movq %rax, %r12
.Lobor_check_limit:
    call or_reply_limit
    testq %rax, %rax
    js .Lobor_return
    movq %rax, ou_http_reply_limit(%rip)
    incq ou_http_seq(%rip)

    leaq  ou_http_txt(%rip), %r13
    movq  $-1, ouro_mind_last_tool_id(%rip)
    cmpq  $0, ouro_transformer_weights(%rip)
    jne   .Lobor_transformer
.if OURO_MIND_CODE
    movq ou_http_json(%rip), %rdi
    movq ou_http_json_len(%rip), %rsi
    leaq ou_http_input(%rip), %rdx
    leaq ou_http_external_args(%rip), %rcx
    movq %r13, %r8
    movq ou_http_stream(%rip), %r9
    call ouro_infill_request
    cmpq $-2, %rax
    je .Lobor_ordinary
    testq %rax, %rax
    js .Lobor_return
    movq %rax, %r14
    testq %rdx, %rdx
    jz .Lobor_wrap
    movq %rax, ou_http_external_len(%rip)
    movq %rdx, ou_http_verify_tool(%rip)
    xorl %r14d, %r14d
    jmp .Lobor_wrap
.Lobor_ordinary:
.endif
    leaq  ou_http_input(%rip), %rdi
    cmpq  $0, ou_http_stream(%rip)
    jne   .Lobor_external

    # 1. Operational safety command: "stop"
    cmpb  $'s', 0(%rdi)
    jne   .Lobor_chk_teach
    cmpb  $'t', 1(%rdi)
    jne   .Lobor_chk_teach
    cmpb  $'o', 2(%rdi)
    jne   .Lobor_chk_teach
    cmpb  $'p', 3(%rdi)
    jne   .Lobor_chk_teach
    cmpb  $0, 4(%rdi)
    jne   .Lobor_chk_teach
    movq  $1, ouro_stop_requested(%rip)
    movq  %r13, %rdi
    leaq  or_txt_stop(%rip), %rsi
    call  or_app_cstr
    movb  $0, (%rax)
    subq  %r13, %rax
    movq  %rax, %r14
    jmp   .Lobor_wrap

.Lobor_chk_teach:
    # 2. Interactive online teaching: "teach:<prompt>=><reply>"
    cmpb  $'t', 0(%rdi)
    jne   .Lobor_dialogue
    cmpb  $'e', 1(%rdi)
    jne   .Lobor_dialogue
    cmpb  $'a', 2(%rdi)
    jne   .Lobor_dialogue
    cmpb  $'c', 3(%rdi)
    jne   .Lobor_dialogue
    cmpb  $'h', 4(%rdi)
    jne   .Lobor_dialogue
    cmpb  $':', 5(%rdi)
    jne   .Lobor_dialogue
    # Split at "=>"
    leaq  6(%rdi), %rbx         # prompt start
    movq  %rbx, %rsi
.Lobor_tfind:
    cmpb  $0, (%rsi)
    je    .Lobor_dialogue
    cmpb  $'=', 0(%rsi)
    jne   .Lobor_tnx
    cmpb  $'>', 1(%rsi)
    je    .Lobor_tsplit
.Lobor_tnx:
    incq  %rsi
    jmp   .Lobor_tfind
.Lobor_tsplit:
    movb  $0, (%rsi)
    leaq  2(%rsi), %r14         # reply start
    movq  %rbx, %rdi
    leaq  or_external_teach(%rip), %rsi
    call  or_startswith
    testq %rax, %rax
    jz    .Lobor_teach_text
    cmpb  $0, 1(%r14)
    jne   .Lobor_teach_text
    xorl  %esi, %esi
    cmpb  $'n', (%r14)
    je    .Lobor_teach_read
    movl  $1, %esi
    cmpb  $'r', (%r14)
    je    .Lobor_teach_read
    movl  $2, %esi
    cmpb  $'c', (%r14)
    je    .Lobor_teach_read
    movl  $3, %esi
    cmpb  $'l', (%r14)
    jne   .Lobor_teach_text
.Lobor_teach_read:
    movq  %rbx, %rdi
    call  ouro_mind_teach_read
    jmp   .Lobor_taught
.Lobor_teach_text:
    movq  %rbx, %rdi
    movq  %r14, %rsi
    call  ouro_mind_teach_str
.Lobor_taught:
    movq  %r13, %rdi
    leaq  or_txt_taught(%rip), %rsi
    call  or_app_cstr
    movb  $0, (%rax)
    subq  %r13, %rax
    movq  %rax, %r14
    jmp   .Lobor_wrap

.Lobor_external:
    movq ou_http_json(%rip), %rdi
    movq ou_http_json_len(%rip), %rsi
    leaq ou_http_input(%rip), %rdx
    movq %r13, %rcx
    leaq ou_http_external_args(%rip), %r8
    call ouro_external_plan_exchange
    cmpq $-1, %rax
    je .Lobor_external_single
    testq %rax, %rax
    js .Lobor_return
    movq %rax, %r14
    testq %rdx, %rdx
    jz .Lobor_wrap
    movq %rax, ou_http_external_len(%rip)
    xorl %r14d, %r14d
    jmp .Lobor_wrap
.Lobor_external_single:
    movq ou_http_json(%rip), %rdi
    movq ou_http_json_len(%rip), %rsi
    movq %r13, %rdx
    movl $512, %ecx
    call ouro_external_result
    testq %rax, %rax
    jns .Lobor_external_result
    cmpq $-1, %rax
    jne .Lobor_return
    movq ou_http_json(%rip), %rdi
    movq ou_http_json_len(%rip), %rsi
    leaq ou_http_input(%rip), %rdx
    leaq ou_http_external_args(%rip), %rcx
    call ouro_external_read_args
    testq %rax, %rax
    jz .Lobor_dialogue
    movq %rax, ou_http_external_len(%rip)
    xorl %r14d, %r14d
    jmp .Lobor_wrap
.Lobor_dialogue:
    movq ou_http_json(%rip), %rdi
    movq ou_http_json_len(%rip), %rsi
    leaq ou_http_input(%rip), %rdx
    leaq ou_http_context(%rip), %rcx
    call ouro_dialogue_prompt
    leaq ou_http_input(%rip), %rdi
    testq %rax, %rax
    jz .Lobor_mind
    movq %rax, %r12
    movq ou_http_json(%rip), %rdi
    movq ou_http_json_len(%rip), %rsi
    leaq ou_http_evidence(%rip), %rdx
    movl $512, %ecx
    call ouro_external_prior_result
    cmpq $-1, %rax
    je .Lobor_quoted_source
    testq %rax, %rax
    jle .Lobor_no_evidence
    cmpq $MIND_EVIDENCE_MAX, %rax
    ja .Lobor_no_evidence
    movq %rax, %rcx
    leaq ou_http_evidence(%rip), %rdx
    jmp .Lobor_infer_context
.Lobor_quoted_source:
    leaq ou_http_context(%rip), %rdi
    call ouro_dialogue_span
    movq %rdx, %rcx
    movq %rax, %rdx
    jmp .Lobor_infer_context
.Lobor_no_evidence:
    xorl %ecx, %ecx
    xorl %edx, %edx
.Lobor_infer_context:
    leaq ou_http_input(%rip), %rsi
    leaq ou_http_context(%rip), %rdi
    movq ou_http_reply_limit(%rip), %r8
    call ouro_mind_infer_context
    jmp .Lobor_model_result
.Lobor_external_result:
    movq %rax, %r14
    testq %r8, %r8
    jz .Lobor_wrap
    movq %rdx, (%rsp)
    movq %rcx, 8(%rsp)
    movq ou_http_json(%rip), %rdi
    movq ou_http_json_len(%rip), %rsi
    call ouro_external_exec_available
    testq %rax, %rax
    jz .Lobor_wrap
    leaq ou_http_input(%rip), %rdi
    movq %r13, %rsi
    movq (%rsp), %rdx
    movq 8(%rsp), %rcx
    leaq ou_http_external_args(%rip), %r8
    call ouro_external_followup_args
    testq %rax, %rax
    jz .Lobor_wrap
    movq %rax, ou_http_external_len(%rip)
    xorl %r14d, %r14d
    jmp .Lobor_wrap

.Lobor_mind:
    # 3. Run the LIVE learnable autoregressive speech + tool-use model!
    movq  %rdi, %rsi
    xorl  %edx, %edx
    xorl  %ecx, %ecx
    movq  ou_http_reply_limit(%rip), %r8
    call  ouro_mind_infer_context
.Lobor_model_result:
    movq  %rax, %r14            # output_text_len
    leaq  ouro_mind_reply_buf(%rip), %r13
    jmp .Lobor_wrap

.Lobor_transformer:
    movq ou_http_json(%rip), %rdi
    movq ou_http_json_len(%rip), %rsi
    call ouro_transformer_can_call
    movq %rax, ou_http_transformer_tools(%rip)
    movq %rax, %r9
    movq ou_http_json(%rip), %rdi
    movq ou_http_json_len(%rip), %rsi
    movq %r13, %rdx
    movl $HTTP_TRANSFORMER_OUTPUT_MAX, %ecx
    movq ou_http_reply_limit(%rip), %r8
    testq %r8, %r8
    movl $HTTP_TRANSFORMER_DEFAULT_REPLY, %eax
    cmovzq %rax, %r8
    call ouro_transformer_reply
    testq %rax, %rax
    js .Lobor_return
    movq %r8, ou_http_incomplete(%rip)
    movq %rdx, %r12
    movq %rcx, (%rsp)
    movq %r13, %rdi
    movq %rax, %rsi
    call ouro_utf8_text_prefix
    movq %rax, %r14
    cmpq $0, ou_http_transformer_tools(%rip)
    je .Lobor_wrap
    movq %r13, %rdi
    movq %r14, %rsi
    leaq ou_http_external_args(%rip), %rdx
    movl $HTTP_TOOL_ARGS_MAX, %ecx
    movq ou_http_seq(%rip), %r8
    movq ou_http_transformer_tools(%rip), %r9
    call ouro_transformer_tool_args
    cmpq $-2, %rax
    je .Lobor_malformed_tool
    testq %rax, %rax
    js .Lobor_failed_retry
    jz .Lobor_wrap
    cmpq $3, %rdx
    sete ou_http_custom_tool(%rip)
    movq $0, ou_http_incomplete(%rip)
    movq %rax, ou_http_external_len(%rip)
    xorl %r14d, %r14d
    jmp .Lobor_wrap
.Lobor_failed_retry:
    movq $0, ou_http_incomplete(%rip)
    leaq or_failed_retry(%rip), %r13
    movl $or_failed_retry_len, %r14d
    jmp .Lobor_wrap
.Lobor_malformed_tool:
    leaq or_malformed_tool(%rip), %r13
    movl $or_malformed_tool_len, %r14d

.Lobor_wrap:
    leaq ou_http_reply(%rip), %rbx
    movq ou_http_seq(%rip), %rax
    movq %rax, OPENRESPONSES_SEQ(%rbx)
    leaq or_model(%rip), %rax
    movq %rax, OPENRESPONSES_MODEL(%rbx)
    movq $or_model_len, OPENRESPONSES_MODEL_LEN(%rbx)
    movq %r13, OPENRESPONSES_TEXT(%rbx)
    movq %r14, OPENRESPONSES_TEXT_LEN(%rbx)
    movq %r12, OPENRESPONSES_INPUT_TOKENS(%rbx)
    movq %r14, OPENRESPONSES_TEXT_TOKENS(%rbx)
    movq $0, OPENRESPONSES_TOOL(%rbx)
    cmpq $0, ouro_transformer_weights(%rip)
    je .Lobor_check_tools
    movq (%rsp), %rax
    movq %rax, OPENRESPONSES_TEXT_TOKENS(%rbx)
.Lobor_check_tools:
    movq ou_http_external_len(%rip), %rax
    testq %rax, %rax
    jnz .Lobor_external_encode
    # Built-in operations have already run inside the native model. Their
    # resulting answer is a message in both JSON and streaming responses.
    leaq ou_http_body(%rip), %rdi
    movl $HTTP_RESPONSE_MAX, %esi
    movq %rbx, %rdx
    cmpq $0, ou_http_incomplete(%rip)
    jne .Lobor_incomplete
    call openresponses_encode
    jmp .Lobor_return
.Lobor_incomplete:
    call openresponses_encode_incomplete
    jmp .Lobor_return
.Lobor_external_encode:
    cmpq $0, ou_http_custom_tool(%rip)
    jne .Lobor_patch_encode
    leaq or_external_name(%rip), %rcx
    movl $or_external_name_len, %edx
    cmpq $0, ou_http_verify_tool(%rip)
    je .Lobor_encode_external_name
    leaq or_verify_name(%rip), %rcx
    movl $or_verify_name_len, %edx
    cmpq $2, ou_http_verify_tool(%rip)
    jne .Lobor_encode_external_name
    leaq or_apply_name(%rip), %rcx
    movl $or_apply_name_len, %edx
.Lobor_encode_external_name:
    movq %rcx, OPENRESPONSES_TOOL(%rbx)
    movq %rdx, OPENRESPONSES_TOOL_LEN(%rbx)
    leaq ou_http_external_args(%rip), %rcx
    movq %rcx, OPENRESPONSES_ARGS(%rbx)
    movq %rax, OPENRESPONSES_ARGS_LEN(%rbx)
    leaq ou_http_body(%rip), %rdi
    movl $HTTP_RESPONSE_MAX, %esi
    movq %rbx, %rdx
    call openresponses_encode_tool_response
    jmp .Lobor_return
.Lobor_patch_encode:
    leaq or_patch_name(%rip), %rcx
    movq %rcx, OPENRESPONSES_TOOL(%rbx)
    movq $or_patch_name_len, OPENRESPONSES_TOOL_LEN(%rbx)
    leaq ou_http_external_args(%rip), %rcx
    movq %rcx, OPENRESPONSES_ARGS(%rbx)
    movq %rax, OPENRESPONSES_ARGS_LEN(%rbx)
    leaq ou_http_body(%rip), %rdi
    movl $HTTP_RESPONSE_MAX, %esi
    movq %rbx, %rdx
    call openresponses_encode_custom_tool_response
.Lobor_return:
    addq $24, %rsp
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    ret

# Stream the completed message and the final response as bounded SSE frames.
or_send_sse:
    pushq %r12
    pushq %r13
    subq $8, %rsp
    movq %rdi, %r12
    leaq ou_http_item(%rip), %rdi
    movl $HTTP_RESPONSE_MAX, %esi
    leaq ou_http_reply(%rip), %rdx
    xorl %ecx, %ecx
    cmpq $0, ou_http_external_len(%rip)
    setne %cl
    cmpq $0, ou_http_custom_tool(%rip)
    je .Losse_check_incomplete
    movl $3, %ecx
.Losse_check_incomplete:
    cmpq $0, ou_http_incomplete(%rip)
    je .Losse_encode_item
    movl $2, %ecx
.Losse_encode_item:
    call openresponses_encode_item
    testq %rax, %rax
    js .Losse_done
    movq %rax, %r13
    movq $0, (%rsp)
    cmpq $0, ouro_transformer_weights(%rip)
    je .Losse_headers
    cmpq $0, ou_http_external_len(%rip)
    jne .Losse_headers
    leaq ou_http_text_events(%rip), %rdi
    movl $HTTP_RESPONSE_MAX, %esi
    leaq ou_http_reply(%rip), %rdx
    call openresponses_encode_text_events
    testq %rax, %rax
    js .Losse_done
    movq %rax, (%rsp)
.Losse_headers:
    movq %r12, %rdi
    leaq or_hdr_sse(%rip), %rsi
    movl $or_hdr_sse_len, %edx
    call or_send_all
    movq (%rsp), %rdx
    testq %rdx, %rdx
    jz .Losse_item
    movq %r12, %rdi
    leaq ou_http_text_events(%rip), %rsi
    call or_send_all
.Losse_item:
    movq %r12, %rdi
    leaq or_sse_item(%rip), %rsi
    movl $or_sse_item_len, %edx
    cmpq $0, (%rsp)
    je .Losse_send_item
    leaq or_sse_text_item(%rip), %rsi
    movl $or_sse_text_item_len, %edx
.Losse_send_item:
    call or_send_all
    movq %r12, %rdi
    leaq ou_http_item(%rip), %rsi
    movq %r13, %rdx
    call or_send_all
    movq %r12, %rdi
    leaq or_sse_end(%rip), %rsi
    movl $or_sse_end_len, %edx
    call or_send_all
    movq %r12, %rdi
    leaq or_sse_completed(%rip), %rsi
    movl $or_sse_completed_len, %edx
    cmpq $0, (%rsp)
    je .Losse_send_completed
    leaq or_sse_text_completed(%rip), %rsi
    movl $or_sse_text_completed_len, %edx
    cmpq $0, ou_http_incomplete(%rip)
    je .Losse_send_completed
    leaq or_sse_text_incomplete(%rip), %rsi
    movl $or_sse_text_incomplete_len, %edx
.Losse_send_completed:
    call or_send_all
    movq %r12, %rdi
    leaq ou_http_body(%rip), %rsi
    movq ou_http_body_len(%rip), %rdx
    decq %rdx                  # The JSON encoder ends with a newline.
    call or_send_all
    movq %r12, %rdi
    leaq or_sse_end(%rip), %rsi
    movl $or_sse_end_len, %edx
    call or_send_all
.Losse_done:
    addq $8, %rsp
    popq %r13
    popq %r12
    ret

# Use the live model context when advertising the optional decoder to Codex.
or_send_models:
    pushq %r12
    pushq %r13
    subq $8, %rsp
    movq %rdi, %r12
    movq ouro_transformer_context_size(%rip), %r13
    testq %r13, %r13
    movl $512, %eax
    cmovzq %rax, %r13
    leaq ou_http_body(%rip), %rdi
    leaq or_models(%rip), %rsi
    call or_app_cstr
    movq %rax, %rdi
    movq %r13, %rsi
    call or_app_u64
    movq %rax, %rdi
    leaq or_models_context(%rip), %rsi
    call or_app_cstr
    movq %rax, %rdi
    movq %r13, %rsi
    call or_app_u64
    movq %rax, %rdi
    leaq or_models_max_context(%rip), %rsi
    call or_app_cstr
    movq %rax, %rdi
    movq %r13, %rsi
    call or_app_u64
    cmpq $0, ouro_transformer_context_size(%rip)
    je .Lorm_models_end
    movq %rax, %rdi
    leaq or_models_patch_type(%rip), %rsi
    call or_app_cstr
.Lorm_models_end:
    movq %rax, %rdi
    leaq or_models_end(%rip), %rsi
    call or_app_cstr
    leaq ou_http_body(%rip), %rsi
    movq %rax, %rdx
    subq %rsi, %rdx
    movq %r12, %rdi
    call or_send_all
    addq $8, %rsp
    popq %r13
    popq %r12
    ret

# =============================================================================
# ouro_http_poll() — Non-blocking accept & serve up to 8 pending HTTP requests
# Wait briefly for traffic in serving mode. The timeout also lets the caller
# check shutdown and checkpoint timers when there are no clients.
.globl ouro_http_wait
ouro_http_wait:
    subq  $8, %rsp
    movl  ou_http_fd(%rip), %eax
    movl  %eax, 0(%rsp)
    movl  $1, 4(%rsp)          # POLLIN, revents = 0
    movq  %rsp, %rdi
    movl  $1, %esi
    movl  $100, %edx
    movl  $SYS_POLL, %eax
    syscall
    addq  $8, %rsp
    testq %rax, %rax
    jg    ouro_http_poll
    ret

# =============================================================================
.globl ouro_http_poll
ouro_http_poll:
    pushq %rbx
    pushq %r12
    pushq %r13
    movq  ou_http_fd(%rip), %r12
    testq %r12, %r12
    js    .Lohp_done

    xorq  %r13, %r13            # handled count
.Lohp_loop:
    cmpq  $8, %r13
    jae   .Lohp_done

    movq  $SYS_ACCEPT4, %rax
    movq  %r12, %rdi
    xorq  %rsi, %rsi
    xorq  %rdx, %rdx
    xorq  %r10, %r10
    syscall
    testq %rax, %rax
    js    .Lohp_done            # EAGAIN -> no pending client
    movq  %rax, %rbx            # client_fd

    movq  %rbx, %rdi
    call  or_read_request
    testq %rax, %rax
    js    .Lohp_close

    leaq  ou_http_req(%rip), %rdi
    leaq  or_rt_models(%rip), %rsi
    call  or_startswith
    testq %rax, %rax
    jnz   .Lohp_models
    leaq  ou_http_req(%rip), %rdi
    leaq  or_rt_models_query(%rip), %rsi
    call  or_startswith
    testq %rax, %rax
    jnz   .Lohp_models

    # Route: OPTIONS /v1/responses
    leaq  ou_http_req(%rip), %rdi
    leaq  or_rt_opt(%rip), %rsi
    call  or_startswith
    testq %rax, %rax
    jnz   .Lohp_opt

    # Route: POST /v1/responses
    leaq  ou_http_req(%rip), %rdi
    leaq  or_rt_or(%rip), %rsi
    call  or_startswith
    testq %rax, %rax
    jnz   .Lohp_or

    # 404
    movq  %rbx, %rdi
    leaq  or_resp_404(%rip), %rsi
    movq  $or_resp_404_len, %rdx
    call  or_send_all
    jmp   .Lohp_close

.Lohp_models:
    movq  %rbx, %rdi
    call  or_send_models
    jmp   .Lohp_close

.Lohp_opt:
    movq  %rbx, %rdi
    leaq  or_hdr_opt(%rip), %rsi
    movq  $or_hdr_opt_len, %rdx
    call  or_send_all
    jmp   .Lohp_close

.Lohp_or:
    call  or_select_stream
    call  or_build_openresponses_json
    cmpq  $-7, %rax
    je    .Lohp_context_request
    cmpq  $-90, %rax
    je    .Lohp_message_request
    testq %rax, %rax
    js    .Lohp_bad_request
    movq  %rax, ou_http_body_len(%rip)
    cmpq  $0, ou_http_stream(%rip)
    jne   .Lohp_stream
    movq  %rbx, %rdi
    leaq  or_hdr_json(%rip), %rsi
    movq  $or_hdr_json_len, %rdx
    call  or_send_all
    movq  ou_http_body_len(%rip), %rdx
    movq  %rbx, %rdi
    leaq  ou_http_body(%rip), %rsi
    call  or_send_all
    jmp   .Lohp_close

.Lohp_stream:
    movq  %rbx, %rdi
    call  or_send_sse
    jmp   .Lohp_close

.Lohp_bad_request:
    movq  %rbx, %rdi
    leaq  or_resp_bad_request(%rip), %rsi
    movq  $or_resp_bad_request_len, %rdx
    call  or_send_all
    jmp   .Lohp_close
.Lohp_context_request:
    movq  %rbx, %rdi
    leaq  or_resp_context_request(%rip), %rsi
    movq  $or_resp_context_request_len, %rdx
    call  or_send_all
    jmp   .Lohp_close
.Lohp_message_request:
    movq  %rbx, %rdi
    leaq  or_resp_message_request(%rip), %rsi
    movq  $or_resp_message_request_len, %rdx
    call  or_send_all

.Lohp_close:
    movq  $SYS_CLOSE, %rax
    movq  %rbx, %rdi
    syscall
    incq  %r13
    jmp   .Lohp_loop

.Lohp_done:
    popq  %r13
    popq  %r12
    popq  %rbx
    ret

.section .rodata
or_rt_opt: .asciz "OPTIONS /v1/responses "
or_rt_or:  .asciz "POST /v1/responses "
or_rt_models: .asciz "GET /v1/models "
or_rt_models_query: .asciz "GET /v1/models?"
