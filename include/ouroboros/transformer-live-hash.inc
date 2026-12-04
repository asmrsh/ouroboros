; SipHash-2-4 over a bounded byte string.
; rdi/rsi: data and length, rdx/rcx: two key words, rax: digest.
%macro SIP_ROUND 0
    add r8, r9
    rol r9, 13
    xor r9, r8
    rol r8, 32
    add r10, r11
    rol r11, 16
    xor r11, r10
    add r8, r11
    rol r11, 21
    xor r11, r8
    add r10, r9
    rol r9, 17
    xor r9, r10
    rol r10, 32
%endmacro

receipt_commitment:
    mov r8, 0x736f6d6570736575
    mov r9, 0x646f72616e646f6d
    mov r10, 0x6c7967656e657261
    mov r11, 0x7465646279746573
    xor r8, rdx
    xor r9, rcx
    xor r10, rdx
    xor r11, rcx
    mov rax, rsi
    shl rax, 56
.word:
    cmp rsi, 8
    jb .tail
    mov rdx, [rdi]
    xor r11, rdx
    SIP_ROUND
    SIP_ROUND
    xor r8, rdx
    add rdi, 8
    sub rsi, 8
    jmp .word
.tail:
    xor ecx, ecx
.byte:
    test rsi, rsi
    jz .finish
    movzx edx, byte [rdi]
    shl rdx, cl
    or rax, rdx
    add ecx, 8
    inc rdi
    dec rsi
    jmp .byte
.finish:
    xor r11, rax
    SIP_ROUND
    SIP_ROUND
    xor r8, rax
    xor r10, 255
    SIP_ROUND
    SIP_ROUND
    SIP_ROUND
    SIP_ROUND
    mov rax, r8
    xor rax, r9
    xor rax, r10
    xor rax, r11
    ret
%unmacro SIP_ROUND 0
