# src/ouroboros.s — `ouroboros`: Pure x86_64 GAS Self-Modifying Adversarial RL & Bootstrap Engine
# Powered by `hotplug` (live .text self-modification) + `jit` (W^X native x86_64 codegen). Zero libc.

.include "hotplug/hotplug.inc"
.include "jit/jit.inc"

.equ SYS_WRITE,         1
.equ SYS_EXIT,          60
.equ SYS_CLOCK_GETTIME, 228
.equ CLOCK_MONOTONIC,   1

.equ GENOME_INSNS,      8
.equ GENOME_BYTES,      32
.equ NUM_PROBES,        8
.equ PROP_CANDS,        64
.equ SOLV_POP,          256
.equ SOLV_MAX_STEPS,    40
.equ MAX_ARCHIVE,       64

# UMG opcodes (4-bit op, 0..14):
#  0=NOP, 1=MOV, 2=XOR, 3=AND, 4=OR, 5=ADD, 6=SUB, 7=NOT,
#  8=SHL, 9=SHR, 10=XOR_IMM, 11=ADD_IMM, 12=ROR, 13=MUL, 14=MAX

.section .rodata
ou_ver:        .ascii "ouroboros 0.1.0 (x86_64-linux-gas, hotplug+jit self-modifying adversarial RL)\n"
.equ ou_ver_len, . - ou_ver
ou_help:
    .ascii "Usage: ouroboros [--gens N] [--seed S] [--version] [--help]\n"
    .ascii "  Pure x86_64 assembly adversarial Proposer/Solver co-evolution.\n"
    .ascii "  Compiles discovered genomes via `jit` and rewrites live `.text` via `hotplug`.\n"
.equ ou_help_len, . - ou_help

ou_f_ver1:     .asciz "--version"
ou_f_ver2:     .asciz "-V"
ou_f_help1:    .asciz "--help"
ou_f_help2:    .asciz "-h"
ou_f_gens:     .asciz "--gens"
ou_f_seed:     .asciz "--seed"

ou_banner:     .ascii "=== ouroboros v0.1.0 | pure x86_64 self-modifying adversarial RL (CPU) ===\n"
.equ ou_banner_len, . - ou_banner
ou_gen_pre:    .asciz "[gen "
ou_gen_mid1:   .asciz "] zpd="
ou_gen_mid2:   .asciz " sig=0x"
ou_gen_mid3:   .asciz " | loss="
ou_gen_mid4:   .asciz " steps="
ou_gen_hp:     .asciz " | HOTPLUG #"
ou_gen_jit:    .asciz " jit="
ou_gen_ver:    .asciz "B verified=OK | "
ou_gen_miss:   .asciz " | Frontier (unsolved)\n"
ou_sum_1:      .asciz "=== Summary: gens="
ou_sum_2:      .asciz " hotplug_rewrites="
ou_sum_3:      .asciz " concepts="
ou_sum_4:      .asciz " evals="
ou_sum_5:      .asciz " elapsed="
ou_sum_6:      .asciz " ms ===\n"
ou_nl:         .asciz "\n"
ou_sp:         .asciz " "
ou_hex:        .ascii "0123456789abcdef"

# 4-char padded opcode mnemonics (15 * 4 = 60 bytes)
ou_op_names:
    .ascii "NOP MOV XOR AND OR  ADD SUB NOT SHL SHR XOI ADI ROR MUL MAX "

# 8 diverse 64-bit probe inputs (bootstrap sensory probes)
.align 8
ou_probes:
    .quad 0
    .quad 1
    .quad 2
    .quad 3
    .quad 7
    .quad 42
    .quad 255
    .quad 0x123456789abcdef0

# JIT prologue: xor %ecx,%ecx; xor %edx,%edx; xor %esi,%esi; mov %rdi,%rax
jit_sn_prol:
    .byte 0x31, 0xC9, 0x31, 0xD2, 0x31, 0xF6, 0x48, 0x89, 0xF8
.equ jit_sn_prol_len, . - jit_sn_prol

.section .bss
.align 16
ou_rng_state:      .skip 8
ou_gens:           .skip 8
ou_total_evals:    .skip 8
ou_hotplug_cnt:    .skip 8
ou_archive_cnt:    .skip 8
ou_cur_jit:        .skip 8
ou_hook_slot:      .skip 64          # hotplug_hook restore slot

ou_prop_genome:    .skip 32          # current Proposer challenge genome
ou_prop_cand:      .skip 32          # scratch Proposer candidate
ou_prop_best:      .skip 32          # best Proposer candidate this gen
ou_prop_targets:   .skip 64          # 8 * u64 targets for current challenge
ou_cand_targets:   .skip 64          # 8 * u64 scratch targets

ou_solv_best:      .skip 32          # current best Solver genome
ou_solv_cand:      .skip 32          # scratch Solver mutant

ou_archive_sigs:   .skip 512         # 64 * u64 FNV-1a fingerprints
ou_archive_gens:   .skip 2048        # 64 * 32B mastered genomes
ou_num_buf:        .skip 32

.section .text

# =============================================================================
# LIVE SELF-MODIFIED FUNCTION SLOT: ouro_active_solver(rdi=x) -> rax=f(x)
# Initially returns identity (x). Every time Solver masters a new challenge,
# `hotplug_hook(ouro_active_solver, new_jit_fn, &ou_hook_slot)` rewrites the
# first 14 bytes of THIS function in-place inside .text!
# =============================================================================
.p2align 4
.globl ouro_active_solver
ouro_active_solver:
    movq  %rdi, %rax
    ret
    nop
    nop
    nop
    nop
    nop
    nop
    nop
    nop
    nop
    nop
    nop
    nop
    nop
    nop

# =============================================================================
# Basic I/O & PRNG helpers (zero libc)
# =============================================================================
ouro_write:
    movq  $SYS_WRITE, %rax
    syscall
    ret

ouro_strlen:
    xorq  %rax, %rax
.Losl_l:
    cmpb  $0, (%rdi,%rax,1)
    je    .Losl_d
    incq  %rax
    jmp   .Losl_l
.Losl_d:
    ret

ouro_print:
    pushq %rdi
    call  ouro_strlen
    movq  %rax, %rdx
    popq  %rsi
    movq  $1, %rdi
    jmp   ouro_write

ouro_streq:
    xorq  %rcx, %rcx
.Lose_l:
    movzbl (%rdi,%rcx,1), %eax
    movzbl (%rsi,%rcx,1), %edx
    cmpb  %dl, %al
    jne   .Lose_no
    testb %al, %al
    jz    .Lose_yes
    incq  %rcx
    jmp   .Lose_l
.Lose_yes:
    movq  $1, %rax
    ret
.Lose_no:
    xorq  %rax, %rax
    ret

ouro_parse_u64:
    xorq  %rax, %rax
.Lopu_l:
    movzbl (%rdi), %ecx
    cmpb  $'0', %cl
    jb    .Lopu_d
    cmpb  $'9', %cl
    ja    .Lopu_d
    imulq $10, %rax, %rax
    subq  $'0', %rcx
    addq  %rcx, %rax
    incq  %rdi
    jmp   .Lopu_l
.Lopu_d:
    ret

ouro_print_u64:
    pushq %rbx
    movq  %rdi, %rax
    leaq  ou_num_buf(%rip), %r8
    testq %rax, %rax
    jnz   .Lopu_c
    movb  $'0', (%r8)
    movq  $1, %rdx
    jmp   .Lopu_w
.Lopu_c:
    xorq  %rcx, %rcx
    movq  $10, %rbx
.Lopu_div:
    xorq  %rdx, %rdx
    divq  %rbx
    addb  $'0', %dl
    movb  %dl, (%r8,%rcx,1)
    incq  %rcx
    testq %rax, %rax
    jnz   .Lopu_div
    movq  %rcx, %rdx
    xorq  %r9, %r9
    leaq  -1(%rcx), %r10
.Lopu_rev:
    cmpq  %r10, %r9
    jae   .Lopu_w
    movb  (%r8,%r9,1), %bl
    movb  (%r8,%r10,1), %r11b
    movb  %r11b, (%r8,%r9,1)
    movb  %bl, (%r8,%r10,1)
    incq  %r9
    decq  %r10
    jmp   .Lopu_rev
.Lopu_w:
    movq  $1, %rdi
    movq  %r8, %rsi
    call  ouro_write
    popq  %rbx
    ret

ouro_print_hex8:
    pushq %r12
    movq  %rdi, %r12
    leaq  ou_num_buf(%rip), %rsi
    leaq  ou_hex(%rip), %r8
    movq  $7, %rcx
.Loph_l:
    movq  %r12, %rax
    andq  $15, %rax
    movzbl (%r8,%rax,1), %edx
    movb  %dl, (%rsi,%rcx,1)
    shrq  $4, %r12
    decq  %rcx
    jns   .Loph_l
    movq  $1, %rdi
    movq  $8, %rdx
    call  ouro_write
    popq  %r12
    ret

ouro_now_ms:
    subq  $24, %rsp
    movq  $SYS_CLOCK_GETTIME, %rax
    movq  $CLOCK_MONOTONIC, %rdi
    movq  %rsp, %rsi
    syscall
    movq  0(%rsp), %rax
    imulq $1000, %rax, %rax
    movq  8(%rsp), %rcx
    xorq  %rdx, %rdx
    movq  $1000000, %r8
    xchgq %rax, %rcx
    divq  %r8
    addq  %rcx, %rax
    addq  $24, %rsp
    ret

# xorshift64* PRNG -> rax
ouro_rand:
    movq  ou_rng_state(%rip), %rax
    movq  %rax, %rcx
    shrq  $12, %rcx
    xorq  %rcx, %rax
    movq  %rax, %rcx
    shlq  $25, %rcx
    xorq  %rcx, %rax
    movq  %rax, %rcx
    shrq  $27, %rcx
    xorq  %rcx, %rax
    movq  %rax, ou_rng_state(%rip)
    movabsq $0x2545F4914F6CDD1D, %rcx
    imulq %rcx, %rax
    ret

# ouro_copy_genome(rdi=dst, rsi=src)
ouro_copy_genome:
    movq  0(%rsi), %rax
    movq  %rax, 0(%rdi)
    movq  8(%rsi), %rax
    movq  %rax, 8(%rdi)
    movq  16(%rsi), %rax
    movq  %rax, 16(%rdi)
    movq  24(%rsi), %rax
    movq  %rax, 24(%rdi)
    ret

# ouro_mutate_genome(rdi=genome, rsi=n_muts)
# Mutates 1..n_muts instruction slots randomly (biased toward clean opcodes + small immediates).
ouro_mutate_genome:
    pushq %r12
    pushq %r13
    pushq %r14
    movq  %rdi, %r12
    movq  %rsi, %r13
.Lomg_l:
    testq %r13, %r13
    jz    .Lomg_d
    call  ouro_rand
    movq  %rax, %r14
    movq  %r14, %rcx
    andq  $7, %rcx              # slot 0..7

    # op = (rand >> 8) % 15
    movq  %r14, %rax
    shrq  $8, %rax
    xorq  %rdx, %rdx
    movq  $15, %r8
    divq  %r8                   # rdx = op (0..14)
    movq  %rdx, %r9

    # dst = (rand >> 16) & 3 (bias 50% toward r0 so mutations affect output)
    movq  %r14, %rax
    shrq  $16, %rax
    testq $4, %rax
    jz    .Lomg_d0
    andq  $3, %rax
    jmp   .Lomg_dset
.Lomg_d0:
    xorq  %rax, %rax
.Lomg_dset:
    shlq  $8, %rax
    orq   %rax, %r9

    # src = (rand >> 20) & 3
    movq  %r14, %rax
    shrq  $20, %rax
    andq  $3, %rax
    shlq  $16, %rax
    orq   %rax, %r9

    # imm = (rand >> 24) & 0x0F (compact 0..15 constants for tractable search)
    movq  %r14, %rax
    shrq  $24, %rax
    andq  $15, %rax
    shlq  $24, %rax
    orq   %rax, %r9

    movl  %r9d, (%r12,%rcx,4)
    decq  %r13
    jmp   .Lomg_l
.Lomg_d:
    popq  %r14
    popq  %r13
    popq  %r12
    ret

# =============================================================================
# ouro_vm_exec(rdi=genome, rsi=input_x) -> rax = output vm_r0
# =============================================================================
ouro_vm_exec:
    pushq %rbp
    movq  %rsp, %rbp
    pushq %rbx
    pushq %r12
    subq  $40, %rsp             # [rsp..31] = vm_r[0..3]

    movq  %rsi, 0(%rsp)         # r0 = x
    movq  $0, 8(%rsp)           # r1 = 0
    movq  $0, 16(%rsp)          # r2 = 0
    movq  $0, 24(%rsp)          # r3 = 0

    xorq  %r12, %r12            # pc = 0
.Love_loop:
    cmpq  $GENOME_INSNS, %r12
    jae   .Love_done
    movl  (%rdi,%r12,4), %eax
    movl  %eax, %edx
    andl  $15, %edx             # op
    jz    .Love_next            # 0 = NOP

    movl  %eax, %r8d
    shrl  $8, %r8d
    andl  $3, %r8d              # dst
    movl  %eax, %r9d
    shrl  $16, %r9d
    andl  $3, %r9d              # src
    movl  %eax, %r10d
    shrl  $24, %r10d
    andl  $255, %r10d           # imm8

    movq  (%rsp,%r8,8), %rax    # a = vm[dst]
    movq  (%rsp,%r9,8), %rbx    # b = vm[src]

    cmpq  $1, %rdx
    je    .Love_mov
    cmpq  $2, %rdx
    je    .Love_xor
    cmpq  $3, %rdx
    je    .Love_and
    cmpq  $4, %rdx
    je    .Love_or
    cmpq  $5, %rdx
    je    .Love_add
    cmpq  $6, %rdx
    je    .Love_sub
    cmpq  $7, %rdx
    je    .Love_not
    cmpq  $8, %rdx
    je    .Love_shl
    cmpq  $9, %rdx
    je    .Love_shr
    cmpq  $10, %rdx
    je    .Love_xori
    cmpq  $11, %rdx
    je    .Love_addi
    cmpq  $12, %rdx
    je    .Love_ror
    cmpq  $13, %rdx
    je    .Love_mul
    cmpq  $14, %rdx
    je    .Love_max
    jmp   .Love_next

.Love_mov:
    movq  %rbx, %rax
    jmp   .Love_wb
.Love_xor:
    xorq  %rbx, %rax
    jmp   .Love_wb
.Love_and:
    andq  %rbx, %rax
    jmp   .Love_wb
.Love_or:
    orq   %rbx, %rax
    jmp   .Love_wb
.Love_add:
    addq  %rbx, %rax
    jmp   .Love_wb
.Love_sub:
    subq  %rbx, %rax
    jmp   .Love_wb
.Love_not:
    notq  %rax
    jmp   .Love_wb
.Love_shl:
    movl  %r10d, %ecx
    andl  $7, %ecx
    shlq  %cl, %rax
    jmp   .Love_wb
.Love_shr:
    movl  %r10d, %ecx
    andl  $7, %ecx
    shrq  %cl, %rax
    jmp   .Love_wb
.Love_xori:
    xorq  %r10, %rax
    jmp   .Love_wb
.Love_addi:
    addq  %r10, %rax
    jmp   .Love_wb
.Love_ror:
    movl  %r10d, %ecx
    andl  $7, %ecx
    rorq  %cl, %rax
    jmp   .Love_wb
.Love_mul:
    imulq %rbx, %rax
    jmp   .Love_wb
.Love_max:
    cmpq  %rbx, %rax
    cmovbq %rbx, %rax

.Love_wb:
    movq  %rax, (%rsp,%r8,8)
.Love_next:
    incq  %r12
    jmp   .Love_loop

.Love_done:
    movq  0(%rsp), %rax
    addq  $40, %rsp
    popq  %r12
    popq  %rbx
    popq  %rbp
    ret

# =============================================================================
# ouro_eval_loss(rdi=genome, rsi=targets_arr) -> rax = bitwise Hamming loss (0 = mastery)
# =============================================================================
ouro_eval_loss:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq  %rdi, %r12            # genome
    movq  %rsi, %r13            # targets
    xorq  %r14, %r14            # k = 0
    xorq  %r15, %r15            # total_loss
    incq  ou_total_evals(%rip)
.Loel_l:
    cmpq  $NUM_PROBES, %r14
    jae   .Loel_d
    leaq  ou_probes(%rip), %rax
    movq  (%rax,%r14,8), %rsi
    movq  %r12, %rdi
    call  ouro_vm_exec
    xorq  (%r13,%r14,8), %rax
    popcntq %rax, %rax
    addq  %rax, %r15
    incq  %r14
    jmp   .Loel_l
.Loel_d:
    movq  %r15, %rax
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    ret

# =============================================================================
# ouro_compute_targets(rdi=genome, rsi=out_targets) -> rax = FNV-1a 64-bit signature
# =============================================================================
ouro_compute_targets:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq  %rdi, %r12
    movq  %rsi, %r13
    xorq  %r14, %r14
    movabsq $0xcbf29ce484222325, %r15
.Loct_l:
    cmpq  $NUM_PROBES, %r14
    jae   .Loct_d
    leaq  ou_probes(%rip), %rax
    movq  (%rax,%r14,8), %rsi
    movq  %r12, %rdi
    call  ouro_vm_exec
    movq  %rax, (%r13,%r14,8)
    xorq  %rax, %r15
    movabsq $0x100000001b3, %rcx
    imulq %rcx, %r15
    incq  %r14
    jmp   .Loct_l
.Loct_d:
    movq  %r15, %rax
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    ret

# Internal: ouro_sig_in_archive(rdi=sig) -> rax = 1 if seen, 0 if novel
ouro_sig_in_archive:
    movq  ou_archive_cnt(%rip), %rcx
    leaq  ou_archive_sigs(%rip), %rdx
    xorq  %r8, %r8
.Losia_l:
    cmpq  %rcx, %r8
    jae   .Losia_no
    cmpq  %rdi, (%rdx,%r8,8)
    je    .Losia_yes
    incq  %r8
    jmp   .Losia_l
.Losia_yes:
    movq  $1, %rax
    ret
.Losia_no:
    xorq  %rax, %rax
    ret

# =============================================================================
# NATIVE x86_64 JIT COMPILER: ouro_jit_compile(rdi=genome) -> rax=jit_buf, rdx=fn_ptr
# Maps UMG registers r0..r3 -> real hardware registers %rax(0), %rcx(1), %rdx(2), %rsi(6)!
# Emits W^X native x86_64 machine code via `jit`.
# =============================================================================
# Helper: reg_code(rdi=0..3) -> rax = x86_64 reg encoding (0, 1, 2, 6)
ouro_reg_enc:
    cmpq  $3, %rdi
    je    .Lore_rsi
    movq  %rdi, %rax
    ret
.Lore_rsi:
    movq  $6, %rax
    ret

# Helper: emit_rr(rdi=jit, rsi=opcode_byte, rdx=dst_enc, rcx=src_enc)
# Emits: 48 <opcode> <ModRM: 11 | src<<3 | dst>
ouro_emit_rr:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq  %rdi, %r12
    movq  %rsi, %r13
    movq  %rdx, %r14
    movq  %rcx, %r15

    movq  %r12, %rdi
    movq  $0x48, %rsi
    call  jit_emit_u8
    movq  %r12, %rdi
    movq  %r13, %rsi
    call  jit_emit_u8
    movq  %r15, %rsi
    shlq  $3, %rsi
    orq   %r14, %rsi
    orq   $0xC0, %rsi
    movq  %r12, %rdi
    call  jit_emit_u8

    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    ret

.globl ouro_jit_compile
ouro_jit_compile:
    pushq %rbp
    movq  %rsp, %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq  $24, %rsp             # [0]=dst_enc, [8]=src_enc, [16]=imm8

    movq  %rdi, %r12            # genome

    movq  $4096, %rdi
    call  jit_create
    testq %rax, %rax
    jz    .Lojc_fail
    movq  %rax, %r13            # jit_buf

    # Emit prologue: zero rcx, rdx, rsi; mov rdi -> rax
    movq  %r13, %rdi
    leaq  jit_sn_prol(%rip), %rsi
    movq  $jit_sn_prol_len, %rdx
    call  jit_emit_bytes

    xorq  %r14, %r14            # pc = 0
.Lojc_loop:
    cmpq  $GENOME_INSNS, %r14
    jae   .Lojc_fin
    movl  (%r12,%r14,4), %ebx
    movl  %ebx, %r15d
    andl  $15, %r15d            # op
    jz    .Lojc_next            # NOP

    movl  %ebx, %edi
    shrl  $8, %edi
    andl  $3, %edi
    call  ouro_reg_enc
    movq  %rax, 0(%rsp)         # dst_enc

    movl  %ebx, %edi
    shrl  $16, %edi
    andl  $3, %edi
    call  ouro_reg_enc
    movq  %rax, 8(%rsp)         # src_enc

    movl  %ebx, %eax
    shrl  $24, %eax
    andl  $255, %eax
    movq  %rax, 16(%rsp)        # imm8

    cmpq  $1, %r15              # MOV: 48 89 ModRM
    je    .Lojc_mov
    cmpq  $2, %r15              # XOR: 48 31 ModRM
    je    .Lojc_xor
    cmpq  $3, %r15              # AND: 48 21 ModRM
    je    .Lojc_and
    cmpq  $4, %r15              # OR:  48 09 ModRM
    je    .Lojc_or
    cmpq  $5, %r15              # ADD: 48 01 ModRM
    je    .Lojc_add
    cmpq  $6, %r15              # SUB: 48 29 ModRM
    je    .Lojc_sub
    cmpq  $7, %r15              # NOT: 48 F7 (D0|dst)
    je    .Lojc_not
    cmpq  $8, %r15              # SHL: 48 C1 (E0|dst) imm
    je    .Lojc_shl
    cmpq  $9, %r15              # SHR: 48 C1 (E8|dst) imm
    je    .Lojc_shr
    cmpq  $10, %r15             # XOR_IMM: 48 81 (F0|dst) imm32
    je    .Lojc_xori
    cmpq  $11, %r15             # ADD_IMM: 48 81 (C0|dst) imm32
    je    .Lojc_addi
    cmpq  $12, %r15             # ROR: 48 C1 (C8|dst) imm
    je    .Lojc_ror
    cmpq  $13, %r15             # MUL: 48 0F AF (C0|dst<<3|src)
    je    .Lojc_mul
    cmpq  $14, %r15             # MAX: cmp src,dst (48 39) + cmovb dst,src (48 0F 42)
    je    .Lojc_max
    jmp   .Lojc_next

.Lojc_mov:
    movq  $0x89, %rsi
    jmp   .Lojc_do_rr
.Lojc_xor:
    movq  $0x31, %rsi
    jmp   .Lojc_do_rr
.Lojc_and:
    movq  $0x21, %rsi
    jmp   .Lojc_do_rr
.Lojc_or:
    movq  $0x09, %rsi
    jmp   .Lojc_do_rr
.Lojc_add:
    movq  $0x01, %rsi
    jmp   .Lojc_do_rr
.Lojc_sub:
    movq  $0x29, %rsi
.Lojc_do_rr:
    movq  %r13, %rdi
    movq  0(%rsp), %rdx
    movq  8(%rsp), %rcx
    call  ouro_emit_rr
    jmp   .Lojc_next

.Lojc_not:
    movq  %r13, %rdi
    movq  $0x48, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0xF7, %rsi
    call  jit_emit_u8
    movq  0(%rsp), %rsi
    orq   $0xD0, %rsi
    movq  %r13, %rdi
    call  jit_emit_u8
    jmp   .Lojc_next

.Lojc_shl:
    movq  $0xE0, %r15
    jmp   .Lojc_do_sh
.Lojc_shr:
    movq  $0xE8, %r15
    jmp   .Lojc_do_sh
.Lojc_ror:
    movq  $0xC8, %r15
.Lojc_do_sh:
    movq  %r13, %rdi
    movq  $0x48, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0xC1, %rsi
    call  jit_emit_u8
    movq  0(%rsp), %rsi
    orq   %r15, %rsi
    movq  %r13, %rdi
    call  jit_emit_u8
    movq  16(%rsp), %rsi
    andq  $7, %rsi
    movq  %r13, %rdi
    call  jit_emit_u8
    jmp   .Lojc_next

.Lojc_xori:
    movq  $0xF0, %r15
    jmp   .Lojc_do_imm32
.Lojc_addi:
    movq  $0xC0, %r15
.Lojc_do_imm32:
    movq  %r13, %rdi
    movq  $0x48, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0x81, %rsi
    call  jit_emit_u8
    movq  0(%rsp), %rsi
    orq   %r15, %rsi
    movq  %r13, %rdi
    call  jit_emit_u8
    movq  16(%rsp), %rsi
    movq  %r13, %rdi
    call  jit_emit_u32
    jmp   .Lojc_next

.Lojc_mul:
    movq  %r13, %rdi
    movq  $0x48, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0x0F, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0xAF, %rsi
    call  jit_emit_u8
    movq  0(%rsp), %rsi         # reg = dst
    shlq  $3, %rsi
    orq   8(%rsp), %rsi         # rm = src
    orq   $0xC0, %rsi
    movq  %r13, %rdi
    call  jit_emit_u8
    jmp   .Lojc_next

.Lojc_max:
    # cmpq src, dst (48 39 [11|src<<3|dst])
    movq  %r13, %rdi
    movq  $0x39, %rsi
    movq  0(%rsp), %rdx
    movq  8(%rsp), %rcx
    call  ouro_emit_rr
    # cmovbq src, dst (48 0F 42 [11|dst<<3|src])
    movq  %r13, %rdi
    movq  $0x48, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0x0F, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0x42, %rsi
    call  jit_emit_u8
    movq  0(%rsp), %rsi
    shlq  $3, %rsi
    orq   8(%rsp), %rsi
    orq   $0xC0, %rsi
    movq  %r13, %rdi
    call  jit_emit_u8

.Lojc_next:
    incq  %r14
    jmp   .Lojc_loop

.Lojc_fin:
    movq  %r13, %rdi
    movq  $0xC3, %rsi           # ret (result is already in %rax!)
    call  jit_emit_u8

    movq  %r13, %rdi
    call  jit_finalize
    testq %rax, %rax
    jz    .Lojc_free_fail
    movq  %rax, %rdx            # fn_ptr
    movq  %r13, %rax            # jit_buf
    jmp   .Lojc_done

.Lojc_free_fail:
    movq  %r13, %rdi
    call  jit_destroy
.Lojc_fail:
    xorq  %rax, %rax
    xorq  %rdx, %rdx
.Lojc_done:
    addq  $24, %rsp
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
    popq  %rbp
    ret

# =============================================================================
# ouro_print_genome(rdi=genome) — prints non-NOP mnemonics cleanly
# =============================================================================
ouro_print_genome:
    pushq %r12
    pushq %r13
    movq  %rdi, %r12
    xorq  %r13, %r13
.Lopg_l:
    cmpq  $GENOME_INSNS, %r13
    jae   .Lopg_d
    movl  (%r12,%r13,4), %eax
    andl  $15, %eax
    jz    .Lopg_n
    leaq  ou_op_names(%rip), %rsi
    leaq  (%rsi,%rax,4), %rsi
    movq  $1, %rdi
    movq  $4, %rdx
    call  ouro_write
.Lopg_n:
    incq  %r13
    jmp   .Lopg_l
.Lopg_d:
    popq  %r13
    popq  %r12
    ret

# =============================================================================
# PROPOSER: ouro_propose() -> rax=best_zpd_score, rdx=best_sig
# Evolves a novel challenge that stumps the LIVE hotplugged `ouro_active_solver`
# while staying in the learnable Zone of Proximal Development!
# =============================================================================
ouro_propose:
    pushq %rbp
    movq  %rsp, %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq  $24, %rsp             # [0]=best_score, [8]=best_sig

    movq  $-1, 0(%rsp)
    movq  $0, 8(%rsp)
    xorq  %r12, %r12            # cand idx = 0

.Lopr_loop:
    cmpq  $PROP_CANDS, %r12
    jae   .Lopr_done

    # Seed candidate from Archive (bootstrap!) or current proposer genome
    movq  ou_archive_cnt(%rip), %rax
    testq %rax, %rax
    jz    .Lopr_seed_cur
    call  ouro_rand
    xorq  %rdx, %rdx
    divq  ou_archive_cnt(%rip)
    shlq  $5, %rdx
    leaq  ou_archive_gens(%rip), %rsi
    addq  %rdx, %rsi
    leaq  ou_prop_cand(%rip), %rdi
    call  ouro_copy_genome
    jmp   .Lopr_mut

.Lopr_seed_cur:
    leaq  ou_prop_cand(%rip), %rdi
    leaq  ou_prop_genome(%rip), %rsi
    call  ouro_copy_genome

.Lopr_mut:
    # 1..2 mutations so curriculum grows smoothly from current concepts!
    call  ouro_rand
    andq  $1, %rax
    incq  %rax
    leaq  ou_prop_cand(%rip), %rdi
    movq  %rax, %rsi
    call  ouro_mutate_genome

    # Compute targets + FNV-1a signature
    leaq  ou_prop_cand(%rip), %rdi
    leaq  ou_cand_targets(%rip), %rsi
    call  ouro_compute_targets
    movq  %rax, %r13            # sig

    # Reject trivial constant functions (all 8 targets identical)
    leaq  ou_cand_targets(%rip), %rcx
    movq  0(%rcx), %rax
    cmpq  8(%rcx), %rax
    jne   .Lopr_not_const
    cmpq  40(%rcx), %rax
    je    .Lopr_next

.Lopr_not_const:
    # Measure loss of the LIVE self-modified `ouro_active_solver` on this challenge!
    xorq  %r14, %r14            # k = 0
    xorq  %r15, %r15            # live_loss = 0
.Lopr_live_l:
    cmpq  $NUM_PROBES, %r14
    jae   .Lopr_score
    leaq  ou_probes(%rip), %rax
    movq  (%rax,%r14,8), %rdi
    call  ouro_active_solver
    leaq  ou_cand_targets(%rip), %rcx
    xorq  (%rcx,%r14,8), %rax
    popcntq %rax, %rax
    addq  %rax, %r15
    incq  %r14
    jmp   .Lopr_live_l

.Lopr_score:
    # ZPD reward: peak around live_loss=48 (stumps current solver, still learnable!)
    testq %r15, %r15
    jz    .Lopr_next            # already solved by live solver -> boring
    movq  $256, %rbx
    movq  %r15, %rax
    subq  $48, %rax
    jns   .Lopr_abs
    negq  %rax
.Lopr_abs:
    subq  %rax, %rbx
    cmpq  $1, %rbx
    jge   .Lopr_nov
    movq  $1, %rbx

.Lopr_nov:
    # Novelty bonus (+200) if signature not yet in Discovered Concept Archive
    movq  %r13, %rdi
    call  ouro_sig_in_archive
    testq %rax, %rax
    jnz   .Lopr_cmp
    addq  $200, %rbx

.Lopr_cmp:
    cmpq  0(%rsp), %rbx
    jle   .Lopr_next
    movq  %rbx, 0(%rsp)
    movq  %r13, 8(%rsp)
    leaq  ou_prop_best(%rip), %rdi
    leaq  ou_prop_cand(%rip), %rsi
    call  ouro_copy_genome

.Lopr_next:
    incq  %r12
    jmp   .Lopr_loop

.Lopr_done:
    # Install best proposal as current challenge & compute targets
    leaq  ou_prop_genome(%rip), %rdi
    leaq  ou_prop_best(%rip), %rsi
    call  ouro_copy_genome
    leaq  ou_prop_genome(%rip), %rdi
    leaq  ou_prop_targets(%rip), %rsi
    call  ouro_compute_targets
    movq  %rax, %rdx            # sig
    movq  0(%rsp), %rax         # best_zpd_score
    addq  $24, %rsp
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
    popq  %rbp
    ret

# =============================================================================
# SOLVER: ouro_solve() -> rax=best_loss, rdx=steps_used
# Evolves `ou_solv_best` via (1+256) evolutionary RL to match `ou_prop_targets`.
# =============================================================================
ouro_solve:
    pushq %rbp
    movq  %rsp, %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq  $16, %rsp

    leaq  ou_solv_best(%rip), %rdi
    leaq  ou_prop_targets(%rip), %rsi
    call  ouro_eval_loss
    movq  %rax, %r12            # best_loss
    xorq  %r13, %r13            # step = 0

.Losv_step:
    testq %r12, %r12
    jz    .Losv_done
    cmpq  $SOLV_MAX_STEPS, %r13
    jae   .Losv_done

    xorq  %r14, %r14            # pop idx = 0
.Losv_pop:
    cmpq  $SOLV_POP, %r14
    jae   .Losv_next_step

    # 80% mutate current best; 20% pull from Archive for concept recombination
    leaq  ou_solv_cand(%rip), %rdi
    leaq  ou_solv_best(%rip), %rsi
    cmpq  $200, %r14
    jb    .Losv_cp
    movq  ou_archive_cnt(%rip), %rax
    testq %rax, %rax
    jz    .Losv_cp
    call  ouro_rand
    xorq  %rdx, %rdx
    divq  ou_archive_cnt(%rip)
    shlq  $5, %rdx
    leaq  ou_archive_gens(%rip), %rsi
    addq  %rdx, %rsi
.Losv_cp:
    call  ouro_copy_genome

    # 1..2 mutations
    call  ouro_rand
    andq  $1, %rax
    incq  %rax
    leaq  ou_solv_cand(%rip), %rdi
    movq  %rax, %rsi
    call  ouro_mutate_genome

    leaq  ou_solv_cand(%rip), %rdi
    leaq  ou_prop_targets(%rip), %rsi
    call  ouro_eval_loss
    cmpq  %r12, %rax
    jae   .Losv_next_pop

    movq  %rax, %r12
    leaq  ou_solv_best(%rip), %rdi
    leaq  ou_solv_cand(%rip), %rsi
    call  ouro_copy_genome
    testq %r12, %r12
    jz    .Losv_done

.Losv_next_pop:
    incq  %r14
    jmp   .Losv_pop

.Losv_next_step:
    incq  %r13
    jmp   .Losv_step

.Losv_done:
    movq  %r12, %rax
    movq  %r13, %rdx
    addq  $16, %rsp
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
    popq  %rbp
    ret

# =============================================================================
# ENTRY POINT: _start
# =============================================================================
.globl _start
_start:
    movq  0(%rsp), %r12         # argc
    leaq  8(%rsp), %r13         # argv
    andq  $-16, %rsp

    # Defaults: gens=15, seed=0x5eed1337cafe42
    movq  $15, ou_gens(%rip)
    movabsq $0x5eed1337cafe42, %rax
    movq  %rax, ou_rng_state(%rip)

    # Parse CLI args
    movq  $1, %rbx
.Larg_l:
    cmpq  %r12, %rbx
    jae   .Lrun_engine
    movq  (%r13,%rbx,8), %r14

    movq  %r14, %rdi
    leaq  ou_f_ver1(%rip), %rsi
    call  ouro_streq
    testq %rax, %rax
    jnz   .Lshow_ver

    movq  %r14, %rdi
    leaq  ou_f_ver2(%rip), %rsi
    call  ouro_streq
    testq %rax, %rax
    jnz   .Lshow_ver

    movq  %r14, %rdi
    leaq  ou_f_help1(%rip), %rsi
    call  ouro_streq
    testq %rax, %rax
    jnz   .Lshow_help

    movq  %r14, %rdi
    leaq  ou_f_help2(%rip), %rsi
    call  ouro_streq
    testq %rax, %rax
    jnz   .Lshow_help

    movq  %r14, %rdi
    leaq  ou_f_gens(%rip), %rsi
    call  ouro_streq
    testq %rax, %rax
    jnz   .Lset_gens

    movq  %r14, %rdi
    leaq  ou_f_seed(%rip), %rsi
    call  ouro_streq
    testq %rax, %rax
    jnz   .Lset_seed

    incq  %rbx
    jmp   .Larg_l

.Lset_gens:
    incq  %rbx
    cmpq  %r12, %rbx
    jae   .Lrun_engine
    movq  (%r13,%rbx,8), %rdi
    call  ouro_parse_u64
    testq %rax, %rax
    jz    .Larg_next
    movq  %rax, ou_gens(%rip)
    jmp   .Larg_next

.Lset_seed:
    incq  %rbx
    cmpq  %r12, %rbx
    jae   .Lrun_engine
    movq  (%r13,%rbx,8), %rdi
    call  ouro_parse_u64
    testq %rax, %rax
    jz    .Larg_next
    movq  %rax, ou_rng_state(%rip)

.Larg_next:
    incq  %rbx
    jmp   .Larg_l

.Lshow_ver:
    movq  $1, %rdi
    leaq  ou_ver(%rip), %rsi
    movq  $ou_ver_len, %rdx
    call  ouro_write
    jmp   .Lexit_ok

.Lshow_help:
    movq  $1, %rdi
    leaq  ou_help(%rip), %rsi
    movq  $ou_help_len, %rdx
    call  ouro_write
    jmp   .Lexit_ok

.Lrun_engine:
    call  ouro_now_ms
    movq  %rax, %r15            # start_ms

    movq  $1, %rdi
    leaq  ou_banner(%rip), %rsi
    movq  $ou_banner_len, %rdx
    call  ouro_write

    # Main Adversarial Co-Evolution & Self-Modification Loop
    movq  $1, %r12              # gen = 1
.Lgen_loop:
    cmpq  ou_gens(%rip), %r12
    ja    .Lgen_summary

    # 1. Proposer invents a novel ZPD challenge
    call  ouro_propose
    pushq %rax                  # zpd_score
    pushq %rdx                  # sig

    # 2. Solver attempts to synthesize a program matching Proposer's targets
    call  ouro_solve
    movq  %rax, %r13            # best_loss
    movq  %rdx, %r14            # steps

    # Print generation telemetry
    leaq  ou_gen_pre(%rip), %rdi
    call  ouro_print
    movq  %r12, %rdi
    call  ouro_print_u64
    leaq  ou_gen_mid1(%rip), %rdi
    call  ouro_print
    movq  8(%rsp), %rdi         # zpd_score
    call  ouro_print_u64
    leaq  ou_gen_mid2(%rip), %rdi
    call  ouro_print
    movq  0(%rsp), %rdi         # sig
    call  ouro_print_hex8
    leaq  ou_gen_mid3(%rip), %rdi
    call  ouro_print
    movq  %r13, %rdi
    call  ouro_print_u64
    leaq  ou_gen_mid4(%rip), %rdi
    call  ouro_print
    movq  %r14, %rdi
    call  ouro_print_u64

    popq  %rbx                  # rbx = sig
    popq  %rax                  # drop zpd_score

    testq %r13, %r13
    jnz   .Lgen_unsolved

    # 3. MASTERY! Compile Solver's winning genome to native x86_64 via `jit`
    leaq  ou_solv_best(%rip), %rdi
    call  ouro_jit_compile
    testq %rax, %rax
    jz    .Lgen_unsolved
    pushq %rax                  # new jit_buf
    pushq %rdx                  # new fn_ptr

    # 4. LIVE SELF-MODIFICATION via `hotplug_hook(ouro_active_solver, new_fn)`!
    leaq  ou_hook_slot(%rip), %rdi
    call  hotplug_is_active
    testq %rax, %rax
    jz    .Lgen_do_hook
    leaq  ou_hook_slot(%rip), %rdi
    call  hotplug_restore

.Lgen_do_hook:
    movq  ou_cur_jit(%rip), %rdi
    testq %rdi, %rdi
    jz    .Lgen_install_hook
    call  jit_destroy

.Lgen_install_hook:
    popq  %rdx                  # new fn_ptr
    popq  %rax                  # new jit_buf
    movq  %rax, ou_cur_jit(%rip)

    leaq  ou_hook_slot(%rip), %rdi
    leaq  ouro_active_solver(%rip), %rsi
    call  hotplug_hook
    testq %rax, %rax
    js    .Lgen_unsolved

    # 5. Live-verify the self-modified `ouro_active_solver` on all 8 probes!
    xorq  %rcx, %rcx
.Lgen_ver_l:
    cmpq  $NUM_PROBES, %rcx
    jae   .Lgen_ver_ok
    pushq %rcx
    leaq  ou_probes(%rip), %rax
    movq  (%rax,%rcx,8), %rdi
    call  ouro_active_solver
    popq  %rcx
    leaq  ou_prop_targets(%rip), %rdx
    cmpq  (%rdx,%rcx,8), %rax
    jne   .Lgen_unsolved
    incq  %rcx
    jmp   .Lgen_ver_l

.Lgen_ver_ok:
    incq  ou_hotplug_cnt(%rip)

    # Record novel concept into Archive (bootstrap memory for future generations!)
    movq  %rbx, %rdi
    call  ouro_sig_in_archive
    testq %rax, %rax
    jnz   .Lgen_print_hp
    movq  ou_archive_cnt(%rip), %rcx
    cmpq  $MAX_ARCHIVE, %rcx
    jae   .Lgen_print_hp
    leaq  ou_archive_sigs(%rip), %rdx
    movq  %rbx, (%rdx,%rcx,8)
    movq  %rcx, %rax
    shlq  $5, %rax
    leaq  ou_archive_gens(%rip), %rdi
    addq  %rax, %rdi
    leaq  ou_solv_best(%rip), %rsi
    call  ouro_copy_genome
    incq  ou_archive_cnt(%rip)

.Lgen_print_hp:
    leaq  ou_gen_hp(%rip), %rdi
    call  ouro_print
    movq  ou_hotplug_cnt(%rip), %rdi
    call  ouro_print_u64
    leaq  ou_gen_jit(%rip), %rdi
    call  ouro_print
    movq  ou_cur_jit(%rip), %rdi
    call  jit_pos
    movq  %rax, %rdi
    call  ouro_print_u64
    leaq  ou_gen_ver(%rip), %rdi
    call  ouro_print
    leaq  ou_solv_best(%rip), %rdi
    call  ouro_print_genome
    leaq  ou_nl(%rip), %rdi
    call  ouro_print
    jmp   .Lgen_next

.Lgen_unsolved:
    leaq  ou_gen_miss(%rip), %rdi
    call  ouro_print

.Lgen_next:
    incq  %r12
    jmp   .Lgen_loop

.Lgen_summary:
    # Restore original .text entry & free JIT buffer cleanly
    leaq  ou_hook_slot(%rip), %rdi
    call  hotplug_is_active
    testq %rax, %rax
    jz    .Lsum_free_jit
    leaq  ou_hook_slot(%rip), %rdi
    call  hotplug_restore
.Lsum_free_jit:
    movq  ou_cur_jit(%rip), %rdi
    testq %rdi, %rdi
    jz    .Lsum_print
    call  jit_destroy

.Lsum_print:
    call  ouro_now_ms
    subq  %r15, %rax
    movq  %rax, %r14            # elapsed_ms

    leaq  ou_sum_1(%rip), %rdi
    call  ouro_print
    movq  ou_gens(%rip), %rdi
    call  ouro_print_u64
    leaq  ou_sum_2(%rip), %rdi
    call  ouro_print
    movq  ou_hotplug_cnt(%rip), %rdi
    call  ouro_print_u64
    leaq  ou_sum_3(%rip), %rdi
    call  ouro_print
    movq  ou_archive_cnt(%rip), %rdi
    call  ouro_print_u64
    leaq  ou_sum_4(%rip), %rdi
    call  ouro_print
    movq  ou_total_evals(%rip), %rdi
    call  ouro_print_u64
    leaq  ou_sum_5(%rip), %rdi
    call  ouro_print
    movq  %r14, %rdi
    call  ouro_print_u64
    leaq  ou_sum_6(%rip), %rdi
    call  ouro_print

.Lexit_ok:
    movq  $SYS_EXIT, %rax
    xorq  %rdi, %rdi
    syscall
