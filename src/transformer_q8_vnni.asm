; AVX-VNNI fast path for llm.asm's batched Q8_0 projections with FP16 scales.
bits 64
default rel
%include "constants.inc"

extern g_ctx, q8b_n, q8b_xq, q8b_xs, q8b_out_stride
extern __real_matmul_q8_0_range_any
global __wrap_matmul_q8_0_range_any, ouro_transformer_has_vnni

section .bss
ouro_transformer_has_vnni: resb 1

section .text

; Match llm.asm's scale order and eight independent dot-product lanes.
; Quantized activations fit in [-127, 127], so the original pair sum never
; saturates int16. VNNI computes the same four-product sum in int32.
%macro q8_vnni_dot 1
    vmovdqa ymm4, [r11 + rbx + %1]
    vpabsb ymm5, ymm4
    vmovdqu ymm6, [rax + rbx + %1]
    vpsignb ymm6, ymm6, ymm4
    vpxor xmm7, xmm7, xmm7
    {vex} vpdpbusd ymm7, ymm5, ymm6
    vcvtdq2ps ymm7, ymm7
%endmacro

%macro q8_vnni_accumulate 3
    q8_vnni_dot %1
    vpermilps ymm8, ymm12, %2
    vfmadd231ps %3, ymm7, ymm8
%endmacro

; Each token keeps the original four FP32 accumulators and reduction
; order. Pairing only shares the signed weight load across two tokens.
%macro q8_vnni_pair_dot 4
    vmovdqa ymm8, [r11 + rbx + %1 + %2]
    vpabsb ymm9, ymm8
    vpsignb ymm10, ymm15, ymm8
    vpxor xmm11, xmm11, xmm11
    {vex} vpdpbusd ymm11, ymm9, ymm10
    vcvtdq2ps ymm11, ymm11
    vfmadd231ps %3, ymm11, %4
%endmacro

%macro q8_vnni_pair_block 4
    vmovdqu ymm15, [rax + rbx + %1]
    vpermilps ymm14, ymm12, %2
    q8_vnni_pair_dot %1, 0, %3, ymm14
    vpermilps ymm14, ymm13, %2
    q8_vnni_pair_dot %1, Q8B_XQ_STRIDE, %4, ymm14
%endmacro

%macro q8_vnni_pair_store 5
    vaddps %1, %1, %2
    vaddps %3, %3, %4
    vaddps %1, %1, %3
    vhaddps %1, %1, %1
    vhaddps %1, %1, %1
    vextractf128 xmm11, %1, 1
    vaddss %5, %5, xmm11
    vmovss [rdi], %5
    add rdi, [q8b_out_stride]
%endmacro

; (weights, unused, output, K, first_row, end_row)
; Only route FP16-scale batches here. llm.asm retains the other weight layouts
; and its separate kernels for the single-token decode path.
__wrap_matmul_q8_0_range_any:
    cmp byte [ouro_transformer_has_vnni], 0
    je __real_matmul_q8_0_range_any
    cmp qword [q8b_n], 0
    je __real_matmul_q8_0_range_any
    cmp dword [g_ctx + CTX_SCALE_SHIFT], 4
    jne __real_matmul_q8_0_range_any
    cmp r9, r8
    jle .empty

    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rsi, r9
    sub rsi, r8
    lea rdx, [rdx + r8 * 4]
    mov r15, rcx
    mov r13, rcx
    and r13, -128
    mov r14, rcx
    shr r14, 4
    add r14, rcx
    mov rax, r8
    imul rax, r14
    add rax, rdi

align 16
.row:
    lea r12, [rax + r14]
    lea r8, [rax + r15]
    lea r11, [q8b_xq]
    lea rbp, [q8b_xs]
    mov rdi, rdx
    xor r10d, r10d
.dispatch:
    mov rcx, [q8b_n]
    sub rcx, r10
    cmp rcx, 2
    jae .pair_token
.token:
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    vxorps ymm2, ymm2, ymm2
    vxorps ymm3, ymm3, ymm3
    xor ebx, ebx
    xor r9d, r9d
    test r13, r13
    jz .tail
align 16
.four_blocks:
    vmovq xmm12, [r8 + r9]
    vcvtph2ps xmm12, xmm12
    vmulps xmm12, xmm12, [rbp + r9 * 2]
    vinsertf128 ymm12, ymm12, xmm12, 1
    q8_vnni_accumulate 0, 0x00, ymm0
    q8_vnni_accumulate 32, 0x55, ymm1
    q8_vnni_accumulate 64, 0xaa, ymm2
    q8_vnni_accumulate 96, 0xff, ymm3
    add rbx, 128
    add r9, 8
    cmp rbx, r13
    jb .four_blocks

.tail:
    cmp rbx, r15
    jae .reduce
    q8_vnni_dot 0
    movzx ecx, word [r8 + r9]
    vmovd xmm8, ecx
    vcvtph2ps xmm8, xmm8
    vmulss xmm8, xmm8, [rbp + r9 * 2]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm0, ymm7, ymm8
    add rbx, 32
    add r9, 2
    jmp .tail

.reduce:
    vaddps ymm0, ymm0, ymm1
    vaddps ymm2, ymm2, ymm3
    vaddps ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss xmm0, xmm0, xmm1
    vmovss [rdi], xmm0
    add rdi, [q8b_out_stride]
    add r11, Q8B_XQ_STRIDE
    add rbp, Q8B_XS_STRIDE
    inc r10
.next:
    add rdx, 4
    mov rax, r12
    dec rsi
    jnz .row
    jmp .return

align 16
.pair_token:
    vxorps xmm0, xmm0, xmm0
    vxorps xmm1, xmm1, xmm1
    vxorps xmm2, xmm2, xmm2
    vxorps xmm3, xmm3, xmm3
    vxorps xmm4, xmm4, xmm4
    vxorps xmm5, xmm5, xmm5
    vxorps xmm6, xmm6, xmm6
    vxorps xmm7, xmm7, xmm7
    xor ebx, ebx
    xor r9d, r9d
    test r13, r13
    jz .pair_tail
align 16
.pair_four_blocks:
    vmovq xmm12, [r8 + r9]
    vcvtph2ps xmm12, xmm12
    vmovaps xmm13, xmm12
    vmulps xmm12, xmm12, [rbp + r9 * 2]
    vmulps xmm13, xmm13, [rbp + r9 * 2 + Q8B_XS_STRIDE]
    vinsertf128 ymm12, ymm12, xmm12, 1
    vinsertf128 ymm13, ymm13, xmm13, 1
    q8_vnni_pair_block 0,  0x00, ymm0, ymm4
    q8_vnni_pair_block 32, 0x55, ymm1, ymm5
    q8_vnni_pair_block 64, 0xaa, ymm2, ymm6
    q8_vnni_pair_block 96, 0xff, ymm3, ymm7
    add rbx, 128
    add r9, 8
    cmp rbx, r13
    jb .pair_four_blocks
.pair_tail:
    cmp rbx, r15
    jae .pair_reduce
    vmovdqu ymm15, [rax + rbx]
    movzx ecx, word [r8 + r9]
    vmovd xmm12, ecx
    vcvtph2ps xmm12, xmm12
    vmulss xmm13, xmm12, [rbp + r9 * 2 + Q8B_XS_STRIDE]
    vmulss xmm12, xmm12, [rbp + r9 * 2]
    vbroadcastss ymm14, xmm12
    q8_vnni_pair_dot 0, 0, ymm0, ymm14
    vbroadcastss ymm14, xmm13
    q8_vnni_pair_dot 0, Q8B_XQ_STRIDE, ymm4, ymm14
    add rbx, 32
    add r9, 2
    jmp .pair_tail
.pair_reduce:
    q8_vnni_pair_store ymm0, ymm1, ymm2, ymm3, xmm0
    q8_vnni_pair_store ymm4, ymm5, ymm6, ymm7, xmm4
    add r11, 2 * Q8B_XQ_STRIDE
    add rbp, 2 * Q8B_XS_STRIDE
    add r10, 2
    cmp r10, [q8b_n]
    jb .dispatch
    jmp .next

.return:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
.empty:
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
