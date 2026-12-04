# Open Responses JSON codec for x86-64 SysV GNU assembly.
.ifndef OPENRESPONSES_INC
.equ OPENRESPONSES_INC, 1

# Response descriptor. Each field occupies one quadword.
.equ OPENRESPONSES_SEQ,           0
.equ OPENRESPONSES_MODEL,         8
.equ OPENRESPONSES_MODEL_LEN,    16
.equ OPENRESPONSES_TEXT,         24
.equ OPENRESPONSES_TEXT_LEN,     32
.equ OPENRESPONSES_TOOL,         40
.equ OPENRESPONSES_TOOL_LEN,     48
.equ OPENRESPONSES_ARGS,         56
.equ OPENRESPONSES_ARGS_LEN,     64
.equ OPENRESPONSES_INPUT_TOKENS, 72
.equ OPENRESPONSES_TEXT_TOKENS,  80
.equ OPENRESPONSES_RESPONSE_SIZE, 88

.ifndef OPENRESPONSES_DECLARATIONS_ONLY

# rdi = JSON body, rsi = body length, rdx = destination, rcx = capacity.
# rax = decoded string length (excluding NUL), -EINVAL or -ENOSPC.
.section .text.openresponses_input,"axG",@progbits,openresponses_input,comdat
.globl openresponses_input
.type openresponses_input,@function
openresponses_input:
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    testq %rcx, %rcx
    jz .Linput_no_space
    movq %rdi, %r12
    leaq (%rdi,%rsi), %r13
    movq %rdx, %r14
    movq %rdx, %r9
    leaq -1(%rdx,%rcx), %r15
    movb $0, (%r14)
    call .Linput_whitespace
    cmpq %r13, %r12
    jae .Linput_invalid
    cmpb $'{', (%r12)
    jne .Linput_invalid
    incq %r12           # advance into the top-level object
    # rbx tracks object/array depth. r11d is set before a top-level key.
    movl $1, %ebx
    movl $1, %r11d
.Linput_field:
    call .Linput_whitespace
    cmpq %r13, %r12
    jae .Linput_invalid
    movzbl (%r12), %eax
    incq %r12
    cmpb $'"', %al
    je .Linput_string
    cmpb $'{', %al
    je .Linput_nest
    cmpb $'[', %al
    je .Linput_nest
    cmpb $'}', %al
    je .Linput_unnest
    cmpb $']', %al
    je .Linput_unnest
    xorl %r11d, %r11d
    cmpb $',', %al
    jne .Linput_field
    cmpl $1, %ebx
    sete %r11b
    jmp .Linput_field
.Linput_nest:
    incl %ebx  # asff: allow — depth stays in the rbx saved by openresponses_input.
    xorl %r11d, %r11d
    jmp .Linput_field
.Linput_unnest:
    decl %ebx
    jz .Linput_invalid
    xorl %r11d, %r11d
    jmp .Linput_field
.Linput_string:
    testl %r11d, %r11d
    jz .Linput_skip_string
    leaq 6(%r12), %rax
    cmpq %r13, %rax
    ja .Linput_invalid
    cmpl $0x75706e69, (%r12)  # "inpu"
    jne .Linput_skip_string
    cmpw $0x2274, 4(%r12)     # t"
    jne .Linput_skip_string
    movq %rax, %r12  # asff: allow — the parser saves r12 in its prologue.
    call .Linput_whitespace
    cmpq %r13, %r12
    jae .Linput_invalid
    cmpb $':', (%r12)
    jne .Linput_invalid
    incq %r12
    call .Linput_whitespace
    cmpq %r13, %r12
    jae .Linput_invalid
    cmpb $'"', (%r12)
    je .Linput_value
    cmpb $'[', (%r12)
    jne .Linput_invalid
    movq %r12, %rdi
    movq %r13, %rsi
    call .Ljson_latest_user_text
    movq %r14, %r9
    testq %rax, %rax
    jz .Linput_invalid
    movq %rax, %r12
.Linput_value:
    incq %r12
    jmp .Linput_decode
.Linput_skip_string:
    xorl %r11d, %r11d
.Linput_skip_char:
    cmpq %r13, %r12
    jae .Linput_invalid
    movzbl (%r12), %eax
    incq %r12
    cmpb $'"', %al
    je .Linput_field
    cmpb $92, %al
    jne .Linput_skip_char
    cmpq %r13, %r12
    jae .Linput_invalid
    incq %r12
    jmp .Linput_skip_char

.Linput_decode:
    cmpq %r13, %r12
    jae .Linput_invalid
    movzbl (%r12), %eax
    incq %r12
    cmpb $'"', %al
    je .Linput_success
    cmpb $32, %al
    jb .Linput_invalid
    cmpb $92, %al
    jne .Linput_byte
    cmpq %r13, %r12
    jae .Linput_invalid
    movzbl (%r12), %eax
    incq %r12
    cmpb $'u', %al
    je .Linput_unicode
    cmpb $'"', %al
    je .Linput_byte
    cmpb $92, %al
    je .Linput_byte
    cmpb $'/', %al
    je .Linput_byte
    movl $8, %edx
    cmpb $'b', %al
    je .Linput_escaped
    movl $12, %edx
    cmpb $'f', %al
    je .Linput_escaped
    movl $10, %edx
    cmpb $'n', %al
    je .Linput_escaped
    movl $13, %edx
    cmpb $'r', %al
    je .Linput_escaped
    movl $9, %edx
    cmpb $'t', %al
    jne .Linput_invalid
.Linput_escaped:
    movl %edx, %eax
.Linput_byte:
    cmpq %r15, %r14
    jae .Linput_overflow
    movb %al, (%r14)
    incq %r14  # asff: allow — r14 is restored in .Linput_return.
    jmp .Linput_decode

.Linput_unicode:
    call .Linput_hex4
    testl %eax, %eax
    jle .Linput_invalid
    cmpl $0xD800, %eax
    jb .Linput_utf8
    cmpl $0xDFFF, %eax
    ja .Linput_utf8
    cmpl $0xDBFF, %eax
    ja .Linput_invalid
    leaq 2(%r12), %rdx
    cmpq %r13, %rdx
    ja .Linput_invalid
    cmpw $0x755c, (%r12)     # backslash followed by u
    jne .Linput_invalid
    movq %rdx, %r12
    leal -0xD800(%eax), %r10d
    shll $10, %r10d
    call .Linput_hex4
    cmpl $0xDC00, %eax
    jb .Linput_invalid
    cmpl $0xDFFF, %eax
    ja .Linput_invalid
    leal 0x2400(%eax,%r10d), %eax
.Linput_utf8:
    cmpl $0x80, %eax
    jb .Linput_byte
    # Write continuation bytes from the right, then the leading byte.
    movl $2, %ecx
    movl $0xC0, %edx
    cmpl $0x800, %eax
    jb .Linput_utf8_space
    movl $3, %ecx
    movl $0xE0, %edx
    cmpl $0x10000, %eax
    jb .Linput_utf8_space
    movl $4, %ecx
    movl $0xF0, %edx
.Linput_utf8_space:
    leaq (%r14,%rcx), %r8
    cmpq %r15, %r8
    ja .Linput_overflow
.Linput_utf8_tail:
    decl %ecx
    jz .Linput_utf8_head
    movl %eax, %esi
    andl $0x3F, %esi
    orb $0x80, %sil
    movb %sil, (%r14,%rcx)
    shrl $6, %eax
    jmp .Linput_utf8_tail
.Linput_utf8_head:
    orb %dl, %al
    movb %al, (%r14)
    movq %r8, %r14
    jmp .Linput_decode

.Linput_success:
    movb $0, (%r14)
    movq %r14, %rax
    subq %r9, %rax
    jmp .Linput_return
.Linput_invalid:
    movb $0, (%r9)
    movq $-22, %rax
    jmp .Linput_return
.Linput_overflow:
    movb $0, (%r9)
.Linput_no_space:
    movq $-28, %rax
.Linput_return:
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    ret

# Advance r12 past JSON whitespace, without reading past r13.
.Linput_whitespace:
    cmpq %r13, %r12
    jae .Linput_space_end
    movzbl (%r12), %eax
    cmpb $32, %al
    je .Linput_space_next
    cmpb $9, %al
    je .Linput_space_next
    cmpb $10, %al
    je .Linput_space_next
    cmpb $13, %al
    jne .Linput_space_end
.Linput_space_next:
    incq %r12  # asff: allow — the parser saves r12 before using it as the shared cursor.
    jmp .Linput_whitespace
.Linput_space_end:
    ret  # asff: allow — private leaf helper returns to the parser without touching rsp.

# Decode exactly four hexadecimal digits at r12, preserving r9/r10.
.Linput_hex4:
    leaq 4(%r12), %rsi
    cmpq %r13, %rsi
    ja .Linput_hex_invalid
    xorl %eax, %eax
.Linput_hex_digit:
    movzbl (%r12), %edx
    incq %r12
    subl $'0', %edx
    cmpl $9, %edx
    jbe .Linput_hex_accum
    addl $'0', %edx
    orl $32, %edx
    subl $'a', %edx
    cmpl $5, %edx
    ja .Linput_hex_invalid
    addl $10, %edx
.Linput_hex_accum:
    shll $4, %eax
    orl %edx, %eax
    cmpq %rsi, %r12
    jb .Linput_hex_digit
    ret  # asff: allow — private leaf helper returns to the parser without touching rsp.
.Linput_hex_invalid:
    movl $-1, %eax
    ret  # asff: allow — private leaf helper returns to the parser without touching rsp.
.size openresponses_input, .-openresponses_input

# rdi = cursor, rsi = end; advance over whitespace.
.Ljson_space:
    cmpq %rsi, %rdi
    jae .Ljson_space_done
    movzbl (%rdi), %eax
    cmpb $32, %al
    je .Ljson_space_byte
    cmpb $9, %al
    je .Ljson_space_byte
    cmpb $10, %al
    je .Ljson_space_byte
    cmpb $13, %al
    jne .Ljson_space_done
.Ljson_space_byte:
    incq %rdi
    jmp .Ljson_space
.Ljson_space_done:
    ret

# rdi = opening quote, rsi = end, rdx = destination, rcx = capacity.
.globl openresponses_decode_text
.type openresponses_decode_text,@function
openresponses_decode_text:
    testq %rcx, %rcx
    jz .Linput_no_space
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq %rdi, %r12
    movq %rsi, %r13
    movq %rdx, %r14
    movq %rdx, %r9
    leaq -1(%rdx,%rcx), %r15
    cmpq %r13, %r12
    jae .Linput_invalid
    cmpb $'"', (%r12)
    jne .Linput_invalid
    jmp .Linput_value
.size openresponses_decode_text, .-openresponses_decode_text

# rdi = value, rsi = end; return the byte after a value, or zero.
.globl openresponses_value_end
.type openresponses_value_end,@function
openresponses_value_end:
.Ljson_value_end:
    movq %rdi, %rax
    xorl %r8d, %r8d              # container depth
    xorl %r9d, %r9d              # inside string
.Ljson_value_scan:
    cmpq %rsi, %rax
    jae .Ljson_value_boundary
    movzbl (%rax), %ecx
    testl %r9d, %r9d
    jnz .Ljson_value_string
    cmpb $'"', %cl
    je .Ljson_value_open_string
    cmpb $'{', %cl
    je .Ljson_value_open
    cmpb $'[', %cl
    je .Ljson_value_open
    cmpb $'}', %cl
    je .Ljson_value_close
    cmpb $']', %cl
    je .Ljson_value_close
    testl %r8d, %r8d
    jnz .Ljson_value_next
    cmpb $',', %cl
    je .Ljson_value_boundary
    cmpb $32, %cl
    jbe .Ljson_value_boundary
.Ljson_value_next:
    incq %rax
    jmp .Ljson_value_scan
.Ljson_value_open:
    incl %r8d
    jmp .Ljson_value_next
.Ljson_value_close:
    testl %r8d, %r8d
    jz .Ljson_value_boundary
    decl %r8d
    jnz .Ljson_value_next
    incq %rax
    ret
.Ljson_value_open_string:
    movl $1, %r9d
    jmp .Ljson_value_next
.Ljson_value_string:
    cmpb $92, %cl
    je .Ljson_value_escape
    cmpb $'"', %cl
    jne .Ljson_value_next
    xorl %r9d, %r9d
    testl %r8d, %r8d
    jnz .Ljson_value_next
    incq %rax
    ret
.Ljson_value_escape:
    incq %rax
    cmpq %rsi, %rax
    jb .Ljson_value_next
.Ljson_value_boundary:
    orl %r9d, %r8d
    jnz .Ljson_bad_value
    cmpq %rdi, %rax
    ja .Ljson_value_done
.Ljson_bad_value:
    xorl %eax, %eax
.Ljson_value_done:
    ret
.size openresponses_value_end, .-openresponses_value_end

# rdi = object, rsi = end, rdx = NUL-terminated ASCII key.
# Return the matching value pointer or zero.
.globl openresponses_find_field
.type openresponses_find_field,@function
openresponses_find_field:
    pushq %r12
    pushq %r13
    pushq %r14
    subq $16, %rsp
    movq %rsi, %r13
    movq %rdx, %r14
    call .Ljson_space
    cmpq %r13, %rdi
    jae .Ljson_field_none
    cmpb $'{', (%rdi)
    jne .Ljson_field_none
.Ljson_field_next:
    incq %rdi
    call .Ljson_space
    cmpq %r13, %rdi
    jae .Ljson_field_none
    cmpb $'"', (%rdi)
    jne .Ljson_field_none
    call .Ljson_value_end
    testq %rax, %rax
    jz .Ljson_field_none
    movq %rax, %r12
    leaq 1(%rdi), %r8
    leaq -1(%rax), %r9
    movq %r14, %rcx
    xorl %edx, %edx
.Ljson_field_match:
    cmpq %r9, %r8
    je .Ljson_field_matched
    movzbl (%rcx), %eax
    testl %eax, %eax
    jz .Ljson_field_colon
    cmpb (%r8), %al
    jne .Ljson_field_colon
    incq %r8
    incq %rcx
    jmp .Ljson_field_match
.Ljson_field_matched:
    cmpb $0, (%rcx)
    sete %dl
.Ljson_field_colon:
    movl %edx, (%rsp)
    movq %r12, %rdi
    call .Ljson_space
    cmpq %r13, %rdi
    jae .Ljson_field_none
    cmpb $':', (%rdi)
    jne .Ljson_field_none
    incq %rdi
    call .Ljson_space
    cmpq %r13, %rdi
    jae .Ljson_field_none
    cmpl $0, (%rsp)
    jne .Ljson_field_found
    call .Ljson_value_end
    testq %rax, %rax
    jz .Ljson_field_none
    movq %rax, %rdi
    call .Ljson_space
    cmpq %r13, %rdi
    jae .Ljson_field_none
    cmpb $',', (%rdi)
    je .Ljson_field_next
.Ljson_field_none:
    xorl %edi, %edi
.Ljson_field_found:
    movq %rdi, %rax
    addq $16, %rsp
    popq %r14
    popq %r13
    popq %r12
    ret
.size openresponses_find_field, .-openresponses_find_field

.Ljson_latest_user_text:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq $8, %rsp
    movq %rsi, %r13
    xorl %r15d, %r15d
.Ljson_user_next:
    incq %rdi
    movq %r13, %rsi
    call .Ljson_space
    cmpq %r13, %rdi
    jae .Ljson_user_bad
    cmpb $']', (%rdi)
    je .Ljson_user_done
    movq %rdi, %r12
    call .Ljson_value_end
    testq %rax, %rax
    jz .Ljson_user_bad
    movq %rax, %r14
    movq %r12, %rdi
    movq %r14, %rsi
    leaq .Ljson_key_role(%rip), %rdx
    call openresponses_find_field
    testq %rax, %rax
    jz .Ljson_user_advance
    leaq 6(%rax), %rcx
    cmpq %r14, %rcx
    ja .Ljson_user_advance
    cmpl $0x65737522, (%rax)     # '"use'
    jne .Ljson_user_advance
    cmpw $0x2272, 4(%rax)       # 'r"'
    jne .Ljson_user_advance
    xorl %r15d, %r15d
    movq %r12, %rdi
    movq %r14, %rsi
    leaq .Ljson_key_content(%rip), %rdx
    call openresponses_find_field
    testq %rax, %rax
    jz .Ljson_user_advance
    cmpb $'"', (%rax)
    je .Ljson_user_emit
    cmpb $'[', (%rax)
    jne .Ljson_user_advance
    movq %rax, %rdi
    movq %r14, %rsi
    call .Ljson_content_text
.Ljson_user_emit:
    movq %rax, %r15
.Ljson_user_advance:
    movq %r14, %rdi
    movq %r13, %rsi
    call .Ljson_space
    cmpq %r13, %rdi
    jae .Ljson_user_bad
    cmpb $',', (%rdi)
    je .Ljson_user_next
    cmpb $']', (%rdi)
    je .Ljson_user_done
.Ljson_user_bad:
    xorl %r15d, %r15d
.Ljson_user_done:
    movq %r15, %rax
    addq $8, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    ret

.Ljson_content_text:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq $8, %rsp
    movq %rsi, %r13
    xorl %r15d, %r15d
.Ljson_content_next:
    incq %rdi
    movq %r13, %rsi
    call .Ljson_space
    cmpq %r13, %rdi
    jae .Ljson_content_bad
    cmpb $']', (%rdi)
    je .Ljson_content_done
    movq %rdi, %r12
    call .Ljson_value_end
    testq %rax, %rax
    jz .Ljson_content_bad
    movq %rax, %r14
    movq %r12, %rdi
    movq %r14, %rsi
    leaq .Ljson_key_type(%rip), %rdx
    call openresponses_find_field
    testq %rax, %rax
    jz .Ljson_content_advance
    leaq 12(%rax), %rcx
    cmpq %r14, %rcx
    ja .Ljson_content_advance
    movabsq $0x745f7475706e6922, %rcx  # '"input_t'
    cmpq %rcx, (%rax)
    jne .Ljson_content_advance
    cmpl $0x22747865, 8(%rax)    # 'ext"'
    jne .Ljson_content_advance
    movq %r12, %rdi
    movq %r14, %rsi
    leaq .Ljson_key_text(%rip), %rdx
    call openresponses_find_field
    testq %rax, %rax
    jz .Ljson_content_advance
    cmpb $'"', (%rax)
    cmoveq %rax, %r15
.Ljson_content_advance:
    movq %r14, %rdi
    movq %r13, %rsi
    call .Ljson_space
    cmpq %r13, %rdi
    jae .Ljson_content_bad
    cmpb $',', (%rdi)
    je .Ljson_content_next
    cmpb $']', (%rdi)
    je .Ljson_content_done
.Ljson_content_bad:
    xorl %r15d, %r15d
.Ljson_content_done:
    movq %r15, %rax
    addq $8, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    ret

.Ljson_key_role: .asciz "role"
.Ljson_key_content: .asciz "content"
.Ljson_key_type: .asciz "type"
.Ljson_key_text: .asciz "text"

# rdi = destination, rsi = capacity, rdx = response descriptor.
# rax = JSON length (excluding NUL), -EINVAL or -ENOSPC.
.section .text.openresponses_encode,"axG",@progbits,openresponses_encode,comdat
.globl openresponses_encode
.type openresponses_encode,@function

.macro openresponses_literal name
    leaq \name(%rip), %rsi
    movl $(\name\()_end - \name), %edx
    call .Lencode_raw
.endm

.macro openresponses_field pointer, length
    movq \pointer(%r15), %rsi
    movq \length(%r15), %rdx
    call .Lencode_quote
.endm

openresponses_encode:
    xorl %ecx, %ecx
    jmp .Lencode_response
.size openresponses_encode, .-openresponses_encode

# Encode text cut short by the output or context budget.
.globl openresponses_encode_incomplete
.type openresponses_encode_incomplete,@function
openresponses_encode_incomplete:
    movl $2, %ecx
    jmp .Lencode_response
.size openresponses_encode_incomplete, .-openresponses_encode_incomplete

# Encode a completed response consisting of one function call.
.globl openresponses_encode_tool_response
.type openresponses_encode_tool_response,@function
openresponses_encode_tool_response:
    movl $1, %ecx
    jmp .Lencode_tool_response
.size openresponses_encode_tool_response, .-openresponses_encode_tool_response

# Encode a completed response with a custom tool's free-form input.
.globl openresponses_encode_custom_tool_response
.type openresponses_encode_custom_tool_response,@function
openresponses_encode_custom_tool_response:
    movl $3, %ecx
.Lencode_tool_response:
    testq %rdx, %rdx
    jz .Lencode_invalid
    cmpq $0, OPENRESPONSES_TOOL(%rdx)
    je .Lencode_invalid
.Lencode_response:
    testq %rsi, %rsi
    jz .Lencode_no_space
    testq %rdx, %rdx
    jz .Lencode_invalid
    cmpq $0, OPENRESPONSES_MODEL(%rdx)
    je .Lencode_invalid
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq $16, %rsp
    movl %ecx, %ebx
    movq %rdi, %r12
    movq %rdi, %r13
    leaq -1(%rdi,%rsi), %r14
    movq %rdx, %r15
    movb $0, (%r12)
    openresponses_literal .Lresponse_start
    movq OPENRESPONSES_SEQ(%r15), %rax
    call .Lencode_unsigned
    cmpl $2, %ebx
    je .Lencode_incomplete_header
    openresponses_literal .Lresponse_model
    jmp .Lencode_model
.Lencode_incomplete_header:
    openresponses_literal .Lresponse_incomplete
.Lencode_model:
    openresponses_field OPENRESPONSES_MODEL, OPENRESPONSES_MODEL_LEN
    openresponses_literal .Lresponse_output
    cmpl $2, %ebx
    je .Lencode_message
    cmpq $0, OPENRESPONSES_TOOL(%r15)
    je .Lencode_message
.Lencode_with_tool:
    call .Lencode_tool_item
    testl %ebx, %ebx
    jne .Lencode_usage
    openresponses_literal .Lresponse_item_sep
.Lencode_message:
    call .Lencode_message_item
.Lencode_usage:
    openresponses_literal .Lresponse_usage
    movq OPENRESPONSES_INPUT_TOKENS(%r15), %rax
    call .Lencode_unsigned
    openresponses_literal .Lresponse_output_tokens
    movq OPENRESPONSES_TEXT_TOKENS(%r15), %rax
    call .Lencode_unsigned
    openresponses_literal .Lresponse_total_tokens
    movq OPENRESPONSES_INPUT_TOKENS(%r15), %rax
    addq OPENRESPONSES_TEXT_TOKENS(%r15), %rax
    jnc .Lencode_total
    movq $-1, %rax
.Lencode_total:
    call .Lencode_unsigned
    openresponses_literal .Lresponse_end
    jmp .Lencode_finish
.size openresponses_encode_custom_tool_response, .-openresponses_encode_custom_tool_response

# rdi = buffer, rsi = capacity, rdx = descriptor.
# rcx = 0 for a completed message, 1 for a function call, 2 for an incomplete
# message, or 3 for a custom tool call.
.globl openresponses_encode_item
.type openresponses_encode_item,@function
openresponses_encode_item:
    testq %rsi, %rsi
    jz .Lencode_no_space
    testq %rdx, %rdx
    jz .Lencode_invalid
    cmpq $3, %rcx
    ja .Lencode_invalid
    testb $1, %cl
    jz .Lencode_item_begin
    cmpq $0, OPENRESPONSES_TOOL(%rdx)
    je .Lencode_invalid
.Lencode_item_begin:
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq $16, %rsp
    movq %rdi, %r12
    movq %rdi, %r13
    leaq -1(%rdi,%rsi), %r14
    movq %rdx, %r15
    movb $0, (%r12)
    movl %ecx, %ebx
    testb $1, %cl
    jz .Lencode_item_message
    call .Lencode_tool_item
    jmp .Lencode_finish
.Lencode_item_message:
    call .Lencode_message_item
.Lencode_finish:
    movq $-28, %rax
    testq %r13, %r13
    jz .Lencode_done
    movb $0, (%r13)
    movq %r13, %rax
    subq %r12, %rax
.Lencode_done:
    addq $16, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    ret
.Lencode_no_space:
    movq $-28, %rax
    ret
.Lencode_invalid:
    movq $-22, %rax
    ret
.size openresponses_encode_item, .-openresponses_encode_item

# rdi=destination, rsi=capacity, rdx=bytes, rcx=length. Write one JSON string.
.globl openresponses_quote_text
.type openresponses_quote_text,@function
openresponses_quote_text:
    testq %rsi, %rsi
    jz .Lencode_no_space
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq $16, %rsp
    movq %rdi, %r12
    movq %rdi, %r13
    leaq -1(%rdi,%rsi), %r14
    movq %rdx, %rsi
    movq %rcx, %rdx
    call .Lencode_quote
    jmp .Lencode_finish
.size openresponses_quote_text, .-openresponses_quote_text

# Encode the leading SSE frames for a single assistant text item at index zero.
# rdi = destination, rsi = capacity, rdx = descriptor. Returns byte count or error.
.globl openresponses_encode_text_events
.type openresponses_encode_text_events,@function
openresponses_encode_text_events:
    testq %rsi, %rsi
    jz .Lencode_no_space
    testq %rdx, %rdx
    jz .Lencode_invalid
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq $16, %rsp
    movq %rdi, %r12
    movq %rdi, %r13
    leaq -1(%rdi,%rsi), %r14
    movq %rdx, %r15
    movb $0, (%r12)

    openresponses_literal .Lsse_item_added
    movq OPENRESPONSES_SEQ(%r15), %rax
    call .Lencode_unsigned
    openresponses_literal .Lsse_item_added_close
    openresponses_literal .Lsse_part_added
    movq OPENRESPONSES_SEQ(%r15), %rax
    call .Lencode_unsigned
    openresponses_literal .Lsse_part_added_close
    openresponses_literal .Lsse_text_delta
    movq OPENRESPONSES_SEQ(%r15), %rax
    call .Lencode_unsigned
    openresponses_literal .Lsse_delta_value
    openresponses_field OPENRESPONSES_TEXT, OPENRESPONSES_TEXT_LEN
    openresponses_literal .Lsse_frame_close
    jmp .Lencode_finish
.size openresponses_encode_text_events, .-openresponses_encode_text_events

.Lencode_tool_item:
    subq $8, %rsp
    cmpl $3, %ebx
    je .Lencode_custom_id
    openresponses_literal .Lresponse_tool_id
    jmp .Lencode_call_id
.Lencode_custom_id:
    openresponses_literal .Lresponse_custom_id
.Lencode_call_id:
    movq OPENRESPONSES_SEQ(%r15), %rax
    call .Lencode_unsigned
    openresponses_literal .Lresponse_call_id
    movq OPENRESPONSES_SEQ(%r15), %rax
    call .Lencode_unsigned
    cmpl $3, %ebx
    je .Lencode_custom_name
    openresponses_literal .Lresponse_tool_name
    openresponses_field OPENRESPONSES_TOOL, OPENRESPONSES_TOOL_LEN
    openresponses_literal .Lresponse_tool_args
    jmp .Lencode_call_input
.Lencode_custom_name:
    openresponses_literal .Lresponse_custom_name
    openresponses_field OPENRESPONSES_TOOL, OPENRESPONSES_TOOL_LEN
    openresponses_literal .Lresponse_custom_input
.Lencode_call_input:
    openresponses_field OPENRESPONSES_ARGS, OPENRESPONSES_ARGS_LEN
    openresponses_literal .Lresponse_tool_end
    addq $8, %rsp
    ret
.Lencode_message_item:
    subq $8, %rsp
    openresponses_literal .Lresponse_message
    movq OPENRESPONSES_SEQ(%r15), %rax
    call .Lencode_unsigned
    cmpl $2, %ebx
    je .Lencode_incomplete_item
    openresponses_literal .Lresponse_text
    jmp .Lencode_message_content
.Lencode_incomplete_item:
    openresponses_literal .Lresponse_incomplete_text
.Lencode_message_content:
    openresponses_field OPENRESPONSES_TEXT, OPENRESPONSES_TEXT_LEN
    openresponses_literal .Lresponse_message_end_json
    addq $8, %rsp
    ret

# Append rsi[0..rdx) if there is room. A zero cursor records overflow.
.Lencode_raw:
    testq %r13, %r13
    jz .Lencode_raw_done
    movq %r14, %rax
    subq %r13, %rax
    cmpq %rdx, %rax
    jb .Lencode_overflow
    movq %r13, %rdi
    movq %rdx, %rcx
    rep movsb
    movq %rdi, %r13  # asff: allow — the private helper updates the encoder's saved cursor.
.Lencode_raw_done:
    ret
.Lencode_overflow:
    xorl %r13d, %r13d
    movb $0, (%r12)
    ret

# Append unsigned rax using at most 20 bytes of stack.
.Lencode_unsigned:
    subq $24, %rsp
    leaq 24(%rsp), %rsi
    movl $10, %ecx
.Lencode_digit:
    xorl %edx, %edx
    divq %rcx
    decq %rsi
    addb $'0', %dl
    movb %dl, (%rsi)
    testq %rax, %rax
    jne .Lencode_digit
    leaq 24(%rsp), %rdx
    subq %rsi, %rdx
    call .Lencode_raw
    addq $24, %rsp
    ret

# Append a JSON string. C0 bytes become \u00XX. Quotes and backslashes are escaped.
.Lencode_quote:
    pushq %rbx
    movq %rsi, %r8
    leaq (%rsi,%rdx), %r9
    openresponses_literal .Lresponse_quote
.Lencode_quote_byte:
    testq %r13, %r13
    jz .Lencode_quote_end
    cmpq %r9, %r8
    jae .Lencode_quote_end
    movzbl (%r8), %ebx
    cmpb $32, %bl
    jb .Lencode_control_byte
    cmpb $'"', %bl
    je .Lencode_escape_byte
    cmpb $92, %bl
    jne .Lencode_copy_byte
.Lencode_escape_byte:
    openresponses_literal .Lresponse_backslash
.Lencode_copy_byte:
    movq %r8, %rsi
    movl $1, %edx
    call .Lencode_raw
    jmp .Lencode_quote_next
.Lencode_control_byte:
    openresponses_literal .Lresponse_control
    leaq .Lresponse_hex(%rip), %r10
    movl %ebx, %ecx
    shrl $4, %ecx
    leaq (%r10,%rcx), %rsi
    movl $1, %edx
    call .Lencode_raw
    andl $15, %ebx  # asff: allow — .Lencode_quote saves rbx and restores it below.
    leaq (%r10,%rbx), %rsi
    movl $1, %edx
    call .Lencode_raw
.Lencode_quote_next:
    incq %r8
    jmp .Lencode_quote_byte
.Lencode_quote_end:
    openresponses_literal .Lresponse_quote
    popq %rbx
    ret  # asff: allow — all paths to this return have one push and one pop.

.purgem openresponses_field
.purgem openresponses_literal

.subsection 1
.Lsse_item_added:
    .ascii "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"sequence_number\":0,\"output_index\":0,\"item\":{\"id\":\"msg_"
.Lsse_item_added_end:
.Lsse_item_added_close:
    .ascii "\",\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}}\n\n"
.Lsse_item_added_close_end:
.Lsse_part_added:
    .ascii "event: response.content_part.added\ndata: {\"type\":\"response.content_part.added\",\"sequence_number\":1,\"output_index\":0,\"content_index\":0,\"item_id\":\"msg_"
.Lsse_part_added_end:
.Lsse_part_added_close:
    .ascii "\",\"part\":{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}}\n\n"
.Lsse_part_added_close_end:
.Lsse_text_delta:
    .ascii "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"sequence_number\":2,\"output_index\":0,\"content_index\":0,\"item_id\":\"msg_"
.Lsse_text_delta_end:
.Lsse_delta_value:
    .ascii "\",\"delta\":"
.Lsse_delta_value_end:
.Lsse_frame_close:
    .ascii "}\n\n"
.Lsse_frame_close_end:
.Lresponse_start:
    .ascii "{\"id\":\"resp_"
.Lresponse_start_end:
.Lresponse_model:
    .ascii "\",\"object\":\"response\",\"status\":\"completed\",\"model\":"
.Lresponse_model_end:
.Lresponse_incomplete:
    .ascii "\",\"object\":\"response\",\"status\":\"incomplete\",\"incomplete_details\":{\"reason\":\"max_output_tokens\"},\"model\":"
.Lresponse_incomplete_end:
.Lresponse_output:
    .ascii ",\"output\":["
.Lresponse_output_end:
.Lresponse_tool_id:
    .ascii "{\"id\":\"fc_"
.Lresponse_tool_id_end:
.Lresponse_custom_id:
    .ascii "{\"id\":\"ctc_"
.Lresponse_custom_id_end:
.Lresponse_call_id:
    .ascii "\",\"call_id\":\"call_"
.Lresponse_call_id_end:
.Lresponse_tool_name:
    .ascii "\",\"type\":\"function_call\",\"status\":\"completed\",\"name\":"
.Lresponse_tool_name_end:
.Lresponse_custom_name:
    .ascii "\",\"type\":\"custom_tool_call\",\"status\":\"completed\",\"name\":"
.Lresponse_custom_name_end:
.Lresponse_tool_args:
    .ascii ",\"arguments\":"
.Lresponse_tool_args_end:
.Lresponse_custom_input:
    .ascii ",\"input\":"
.Lresponse_custom_input_end:
.Lresponse_tool_end:
    .ascii "}"
.Lresponse_tool_end_end:
.Lresponse_item_sep:
    .ascii ","
.Lresponse_item_sep_end:
.Lresponse_message:
    .ascii "{\"id\":\"msg_"
.Lresponse_message_end:
.Lresponse_text:
    .ascii "\",\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":"
.Lresponse_text_end:
.Lresponse_incomplete_text:
    .ascii "\",\"type\":\"message\",\"status\":\"incomplete\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":"
.Lresponse_incomplete_text_end:
.Lresponse_message_end_json:
    .ascii ",\"annotations\":[]}]}"
.Lresponse_message_end_json_end:
.Lresponse_usage:
    .ascii "],\"usage\":{\"input_tokens\":"
.Lresponse_usage_end:
.Lresponse_output_tokens:
    .ascii ",\"output_tokens\":"
.Lresponse_output_tokens_end:
.Lresponse_total_tokens:
    .ascii ",\"total_tokens\":"
.Lresponse_total_tokens_end:
.Lresponse_end:
    .ascii "}}\n"
.Lresponse_end_end:
.Lresponse_quote:
    .byte 34
.Lresponse_quote_end:
.Lresponse_backslash:
    .byte 92
.Lresponse_backslash_end:
.Lresponse_control:
    .byte 92
    .ascii "u00"
.Lresponse_control_end:
.Lresponse_hex:
    .ascii "0123456789abcdef"
.subsection 0

.else
.extern openresponses_input
.extern openresponses_decode_text
.extern openresponses_value_end
.extern openresponses_find_field
.extern openresponses_encode
.extern openresponses_encode_tool_response
.extern openresponses_encode_item
.extern openresponses_quote_text
.extern openresponses_encode_text_events
.endif

.endif
