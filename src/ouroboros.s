# src/ouroboros.s — `ouroboros`: Pure x86_64 GAS Self-Modifying Adversarial RL & Bootstrap Engine
# Powered by `hotplug` (live .text self-modification) + `jit` (W^X native x86_64 codegen). Zero libc.

.include "hotplug/hotplug.inc"
.include "jit/jit.inc"

.equ SYS_READ,          0
.equ SYS_WRITE,         1
.equ SYS_OPEN,          2
.equ SYS_CLOSE,         3
.equ SYS_RT_SIGACTION,  13
.equ SYS_RT_SIGRETURN,  15
.equ SYS_EXIT,          60
.equ SYS_RENAME,        82
.equ SYS_CLOCK_GETTIME, 228
.equ CLOCK_MONOTONIC,   1

.equ SIG_HUP,           1
.equ SIG_INT,           2
.equ SIG_TERM,          15
.equ SA_RESTORER,       0x04000000
.equ O_RDONLY,          0
.equ O_WR_CREAT_TRUNC,  0x241           # O_WRONLY|O_CREAT|O_TRUNC
.equ FILE_MODE_0644,    0x1A4           # 0644
.equ SNAP_MAGIC,        0x4F52554F      # "OURO" little-endian
.equ SNAP_VERSION,      2
.equ SNAP_TOTAL_BYTES,  4944
.equ BASIS_SLOTS,       4

.equ GENOME_INSNS,      8
.equ GENOME_BYTES,      32
.equ NUM_PROBES,        8
.equ PROP_CANDS,        64
.equ SOLV_POP,          256
.equ SOLV_MAX_STEPS,    40
.equ MAX_ARCHIVE,       64

# UMG opcodes (4-bit op, 0..15):
#  0=NOP, 1=MOV, 2=XOR, 3=AND, 4=OR, 5=ADD, 6=SUB, 7=NOT,
#  8=SHL, 9=SHR, 10=XOR_IMM, 11=ADD_IMM, 12=ROR, 13=MUL, 14=MAX,
#  15=CAL (invoke previously JIT-compiled native x86_64 concept in Archive!)

.equ NN_IN,             8
.equ NN_HID,            16
.equ NN_OUT,            16

.section .rodata
ou_ver:        .ascii "ouroboros 0.3.0 (x86_64-linux-gas, neural-guided hotplug+jit + atomic checkpoint)\n"
.equ ou_ver_len, . - ou_ver
ou_help:
    .ascii "Usage: ouroboros [--gens N] [--seed S] [--state FILE] [--save-every-s SEC] [--version] [--help]\n"
    .ascii "  Pure x86_64 assembly neural-guided adversarial Proposer/Solver co-evolution.\n"
    .ascii "  --gens 0            Run continuously until SIGINT/SIGTERM (Ctrl-C / kill).\n"
    .ascii "  --state FILE        Resume from FILE if present; atomically save on exit/signal.\n"
    .ascii "  --save-every-s SEC  Optional low-frequency periodic save (0 = save on exit only).\n"
    .ascii "  Memory is hard-capped (~260 KB); zero disk I/O during normal evolution.\n"
.equ ou_help_len, . - ou_help

ou_f_ver1:     .asciz "--version"
ou_f_ver2:     .asciz "-V"
ou_f_help1:    .asciz "--help"
ou_f_help2:    .asciz "-h"
ou_f_gens:     .asciz "--gens"
ou_f_seed:     .asciz "--seed"
ou_f_state:    .asciz "--state"
ou_f_save_s:   .asciz "--save-every-s"
ou_f_serve:    .asciz "--serve"

ou_banner:     .ascii "=== ouroboros v0.3.0 | pure x86_64 neural-guided self-modifying RL (CPU) ===\n"
.equ ou_banner_len, . - ou_banner
ou_resumed_1:  .asciz "[state] resumed from "
ou_resumed_2:  .asciz " (gen="
ou_resumed_3:  .asciz " concepts="
ou_resumed_4:  .asciz " nn_updates="
ou_resumed_5:  .asciz ")\n"
ou_saved_1:    .asciz "[state] saved "
ou_saved_2:    .asciz " bytes -> "
ou_saved_3:    .asciz " (atomic)\n"
ou_sig_msg:    .asciz "[signal] graceful shutdown requested; flushing state...\n"
ou_tmp_sfx:    .asciz ".tmp"
ou_gen_pre:    .asciz "[gen "
ou_gen_mid1:   .asciz "] zpd="
ou_gen_mid2:   .asciz " sig=0x"
ou_gen_mid3:   .asciz " | loss="
ou_gen_mid4:   .asciz " steps="
ou_gen_hp:     .asciz " | HOTPLUG #"
ou_gen_jit:    .asciz " jit="
ou_gen_dep:    .asciz "B depth="
ou_gen_nnw:    .asciz " nn_w="
ou_gen_ver:    .asciz " verified=OK | "
ou_gen_miss:   .asciz " | Frontier (unsolved)\n"
ou_sum_1:      .asciz "=== Summary: gens="
ou_sum_2:      .asciz " hotplug_rewrites="
ou_sum_3:      .asciz " concepts="
ou_sum_4:      .asciz " basis="
ou_sum_5:      .asciz " graph_rewrites="
ou_sum_6:      .asciz " max_depth="
ou_sum_7:      .asciz " nn_updates="
ou_sum_8:      .asciz " evals="
ou_sum_9:      .asciz " elapsed="
ou_sum_10:     .asciz " ms ===\n"
ou_basis_p1:   .asciz "  [basis] PROMOTE B"
ou_basis_p2:   .asciz " (depth="
ou_basis_p3:   .asciz " total_promotions="
ou_basis_p4:   .asciz ")\n"
ou_meta_g1:    .asciz "  [meta] GRAPH_HOTPLUG #"
ou_meta_g2:    .asciz " jit="
ou_meta_g3:    .asciz "B act="
ou_meta_g4:    .asciz " skip="
ou_meta_g5:    .asciz " shift="
ou_meta_g6:    .asciz "/"
ou_meta_g7:    .asciz " score="
ou_meta_g8:    .asciz "->"
ou_nl:         .asciz "\n"
ou_sp:         .asciz " "
ou_hex:        .ascii "0123456789abcdef"

# 4-char padded opcode mnemonics (16 * 4 = 64 bytes)
ou_op_names:
    .ascii "NOP MOV XOR AND OR  ADD SUB NOT SHL SHR XOI ADI ROR MUL MAX CAL "
ou_bas_mnem:
    .ascii "BAS "
.globl ouro_act_names
ouro_act_names:
ou_act_names:
    .ascii "ReLU    Abs     Quad    XorFold PopGate BasisB  "
.globl ouro_skip_names
ouro_skip_names:
ou_skip_names:
    .ascii "Serial  SkipAdd SkipSub SkipGate"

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

# Branchless native x86_64 activation JIT templates: act(rdi=x) -> rax in [0, 128]
jit_act_relu:
    .byte 0x48, 0x89, 0xF8, 0x31, 0xC9, 0x48, 0x85, 0xC0, 0x48, 0x0F, 0x48, 0xC1
    .byte 0xB9, 0x80, 0x00, 0x00, 0x00, 0x48, 0x39, 0xC8, 0x48, 0x0F, 0x4F, 0xC1, 0xC3
.equ jit_act_relu_len, . - jit_act_relu

jit_act_abs:
    .byte 0x48, 0x89, 0xF8, 0x48, 0x89, 0xC1, 0x48, 0xF7, 0xD9, 0x48, 0x85, 0xC0, 0x48, 0x0F, 0x48, 0xC1
    .byte 0xB9, 0x80, 0x00, 0x00, 0x00, 0x48, 0x39, 0xC8, 0x48, 0x0F, 0x4F, 0xC1, 0xC3
.equ jit_act_abs_len, . - jit_act_abs

jit_act_quad:
    .byte 0x48, 0x89, 0xF8, 0x48, 0x0F, 0xAF, 0xC0, 0x48, 0xC1, 0xF8, 0x06
    .byte 0xB9, 0x80, 0x00, 0x00, 0x00, 0x48, 0x39, 0xC8, 0x48, 0x0F, 0x4F, 0xC1, 0xC3
.equ jit_act_quad_len, . - jit_act_quad

jit_act_xorfold:
    .byte 0x48, 0x89, 0xF8, 0x48, 0x89, 0xC1, 0x48, 0xC1, 0xF9, 0x03, 0x48, 0x31, 0xC8
    .byte 0x25, 0x7F, 0x00, 0x00, 0x00, 0xC3
.equ jit_act_xorfold_len, . - jit_act_xorfold

jit_act_popgate:
    .byte 0x48, 0x89, 0xF8, 0x25, 0xFF, 0xFF, 0x00, 0x00, 0xF3, 0x48, 0x0F, 0xB8, 0xC0
    .byte 0x48, 0xC1, 0xE0, 0x03, 0xC3
.equ jit_act_popgate_len, . - jit_act_popgate

.section .bss
.align 16
.globl ouro_total_gens
.globl ouro_total_evals
.globl ouro_hotplug_cnt
.globl ouro_archive_cnt
.globl ouro_max_depth
.globl ouro_nn_updates
.globl ouro_basis_cnt
.globl ouro_basis_promotions
.globl ouro_graph_rewrites
.globl ouro_graph_best_score
.globl ouro_stop_requested
.globl ouro_graph_genome
ou_rng_state:        .skip 8
ou_gens:             .skip 8          # target gens for this run (0 = infinite until signal)
ouro_total_gens:
ou_total_gens:       .skip 8          # cumulative gens across checkpoints
ouro_total_evals:
ou_total_evals:      .skip 8
ouro_hotplug_cnt:
ou_hotplug_cnt:      .skip 8
ouro_archive_cnt:
ou_archive_cnt:      .skip 8
ouro_max_depth:
ou_max_depth:        .skip 8
ouro_nn_updates:
ou_nn_updates:       .skip 8
ouro_basis_cnt:
ou_basis_cnt:        .skip 8          # active dynamic math basis primitives (0..4)
ouro_basis_promotions:
ou_basis_promotions: .skip 8          # total math basis promotions
ouro_graph_rewrites:
ou_graph_rewrites:   .skip 8          # total neural computational graph hotplug rewrites
ouro_graph_best_score:
ou_graph_best_score: .skip 8          # best meta-graph fitness score
ou_serve_port:       .skip 8          # native OpenResponses + Web Observer HTTP port (0 = off)

ouro_stop_requested:
ou_stop_requested:   .skip 8          # set by SIGINT/SIGTERM/SIGHUP handler (async-signal-safe)
ou_state_path:       .skip 8          # pointer to --state FILE (0 = disabled)
ou_save_every_ms:    .skip 8          # optional periodic save interval in ms (0 = exit/signal only)
ou_last_save_ms:     .skip 8          # timestamp of last checkpoint save

ou_cur_jit:          .skip 8
ou_cur_jit_owned:    .skip 8          # 1 if ou_cur_jit is NOT stored in archive_jits
ou_cur_fn:           .skip 8
ou_hook_slot:        .skip 64         # hotplug_hook restore slot for ouro_active_solver

ou_policy_jit:       .skip 8          # JIT buffer for active neural computational graph
ou_policy_fn:        .skip 8          # native fn_ptr for active policy graph
ou_act_jit:          .skip 8          # JIT buffer for active native activation function
ou_act_fn:           .skip 8          # native fn_ptr for activation(rdi=x)->rax
ou_policy_hook_slot: .skip 64         # hotplug_hook restore slot for ouro_active_policy

ouro_graph_genome:
ou_graph_genome:     .skip 16         # [0]=act, [1]=skip, [2]=l1_sh, [3]=l2_sh, [4]=bias, [5]=basis_slot
ou_graph_cand:       .skip 16         # scratch candidate graph genome
ou_graph_best_cand:  .skip 16         # best candidate graph genome in meta step

ou_prop_genome:      .skip 32         # current Proposer challenge genome
ou_prop_cand:        .skip 32         # scratch Proposer candidate
ou_prop_best:        .skip 32         # best Proposer candidate this gen
ou_prop_targets:     .skip 64         # 8 * u64 targets for current challenge
ou_cand_targets:     .skip 64         # 8 * u64 scratch targets

ou_solv_best:        .skip 32         # current best Solver genome
ou_solv_cand:        .skip 32         # scratch Solver mutant

# Dynamic Mutable Math Basis (4 hot-swappable native JIT math primitives B0..B3)
ou_basis_gens:       .skip 128        # 4 * 32B promoted basis genomes
ou_basis_fns:        .skip 32         # 4 * fn_ptr (native x86_64 JIT functions)
ou_basis_jits:       .skip 32         # 4 * jit_buf (owned if rebuilt on resume, else 0)
ou_basis_depths:     .skip 32         # 4 * u64 concept depths

ou_archive_sigs:     .skip 512        # 64 * u64 FNV-1a fingerprints
ou_archive_gens:     .skip 2048       # 64 * 32B mastered genomes
ou_archive_fns:      .skip 512        # 64 * fn_ptr (permanent native x86_64 JIT concepts!)
ou_archive_jits:     .skip 512        # 64 * jit_buf (freed cleanly on exit)
ou_archive_depths:   .skip 512        # 64 * u64 hierarchical bootstrap depth

# Pure-ASM Self-Modifying Neural Policy Network (fixed-point int32, zero float, zero libc)
ou_nn_feat:          .skip 32         # 8 * int32
ou_nn_hid:           .skip 64         # 16 * int32
ou_nn_logits:        .skip 64         # 16 * int32
ou_nn_probs:         .skip 64         # 16 * int32 (clamped positive sampling weights)
ou_nn_w1:            .skip 512        # 8 * 16 * int32
ou_nn_w2:            .skip 1024       # 16 * 16 * int32
ou_nn_op_cnt:        .skip 64         # 16 * int32 (winning genome opcode histogram)
ou_num_buf:          .skip 32
ou_tmp_path:         .skip 256        # "<state>.tmp" scratch buffer
ou_snap_buf:         .skip 5120       # fixed 5 KB atomic checkpoint buffer (zero heap alloc!)

.section .text

# =============================================================================
# LIVE SELF-MODIFIED FUNCTION SLOT #1: ouro_active_solver(rdi=x) -> rax=f(x)
# Rewritten in-place inside .text via `hotplug_hook` on every mastered concept!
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
    ret

# =============================================================================
# LIVE SELF-MODIFIED FUNCTION SLOT #2: ouro_active_policy() -> updates ou_nn_probs[]
# Rewritten in-place inside .text via `hotplug_hook` whenever Meta-Evolution
# discovers a better Neural Computational Graph (activation + skip + shift)!
# =============================================================================
.p2align 4
.globl ouro_active_policy
ouro_active_policy:
    jmp   ouro_nn_forward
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
    ret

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
# =============================================================================
# PURE-ASM 2-LAYER NEURAL POLICY NETWORK (zero float, zero libc)
#   Input : 8-dim sensory feature vector extracted from 8 target probes
#   Hidden: 16 ReLU neurons (W1: 8x16 int32)
#   Output: 16 opcode logits (W2: 16x16 int32, op 0..15 including OP_CALL!)
#   Update: Online REINFORCE policy gradient on every mastered concept
# =============================================================================

# ouro_nn_init() — small zero-mean random init in [-16, +15]
ouro_nn_init:
    pushq %r12
    xorq  %r12, %r12
    leaq  ou_nn_w1(%rip), %rdi
.Lnni_w1:
    cmpq  $128, %r12
    jae   .Lnni_w2_init
    pushq %rdi
    call  ouro_rand
    popq  %rdi
    andl  $31, %eax
    subl  $16, %eax
    movl  %eax, (%rdi,%r12,4)
    incq  %r12
    jmp   .Lnni_w1
.Lnni_w2_init:
    xorq  %r12, %r12
    leaq  ou_nn_w2(%rip), %rdi
.Lnni_w2:
    cmpq  $256, %r12
    jae   .Lnni_done
    pushq %rdi
    call  ouro_rand
    popq  %rdi
    andl  $31, %eax
    subl  $16, %eax
    movl  %eax, (%rdi,%r12,4)
    incq  %r12
    jmp   .Lnni_w2
.Lnni_done:
    popq  %r12
    ret

# ouro_nn_extract_features(rdi=targets_arr) -> populates ou_nn_feat[0..7]
ouro_nn_extract_features:
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq  %rdi, %r12            # targets[8]

    # f[0]: avg popcount across 8 targets; f[3]: odd count*8; f[4]: msb count*8; f[6]: small(<256) count*8
    xorq  %rbx, %rbx            # sum_pop
    xorq  %r13, %r13            # odd_cnt
    xorq  %r14, %r14            # msb_cnt
    xorq  %r15, %r15            # small_cnt
    xorq  %rcx, %rcx
.Lnef_l:
    cmpq  $NUM_PROBES, %rcx
    jae   .Lnef_store
    movq  (%r12,%rcx,8), %rax
    popcntq %rax, %rdx
    addq  %rdx, %rbx
    testq $1, %rax
    jz    .Lnef_nodd
    addq  $8, %r13
.Lnef_nodd:
    testq %rax, %rax
    jns   .Lnef_nmsb
    addq  $8, %r14
.Lnef_nmsb:
    cmpq  $256, %rax
    jae   .Lnef_nsm
    addq  $8, %r15
.Lnef_nsm:
    incq  %rcx
    jmp   .Lnef_l

.Lnef_store:
    shrq  $3, %rbx              # avg popcnt (0..64)
    leaq  ou_nn_feat(%rip), %rsi
    movl  %ebx, 0(%rsi)
    movl  %r13d, 12(%rsi)
    movl  %r14d, 16(%rsi)
    movl  %r15d, 24(%rsi)

    # f[1]: popcnt(t[1] ^ t[0])
    movq  8(%r12), %rax
    xorq  0(%r12), %rax
    popcntq %rax, %rax
    movl  %eax, 4(%rsi)

    # f[2]: popcnt(t[7] ^ t[6])
    movq  56(%r12), %rax
    xorq  48(%r12), %rax
    popcntq %rax, %rax
    movl  %eax, 8(%rsi)

    # f[5]: monotonic increasing pairs * 8
    xorq  %rdx, %rdx
    xorq  %rcx, %rcx
.Lnef_m:
    cmpq  $7, %rcx
    jae   .Lnef_md
    movq  8(%r12,%rcx,8), %rax
    cmpq  (%r12,%rcx,8), %rax
    jb    .Lnef_mn
    addq  $8, %rdx
.Lnef_mn:
    incq  %rcx
    jmp   .Lnef_m
.Lnef_md:
    movl  %edx, 20(%rsi)
    movl  $32, 28(%rsi)         # f[7]: bias neuron

    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
    ret

# ouro_nn_forward() — computes hid[16] = ReLU(feat*W1>>6), logits[16] = hid*W2>>6, probs[16]
ouro_nn_forward:
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15

    # Layer 1: h[j] = ReLU((sum_{i=0..7} feat[i] * W1[i*16 + j]) >> 6)
    xorq  %r12, %r12            # j = 0..15
    leaq  ou_nn_feat(%rip), %r14
    leaq  ou_nn_w1(%rip), %r15
.Lnnf_h:
    cmpq  $NN_HID, %r12
    jae   .Lnnf_o_init
    xorq  %rbx, %rbx            # acc
    xorq  %r13, %r13            # i = 0..7
.Lnnf_hi:
    cmpq  $NN_IN, %r13
    jae   .Lnnf_hd
    movslq (%r14,%r13,4), %rax
    movq  %r13, %rcx
    shlq  $4, %rcx
    addq  %r12, %rcx
    movslq (%r15,%rcx,4), %rdx
    imulq %rdx, %rax
    addq  %rax, %rbx
    incq  %r13
    jmp   .Lnnf_hi
.Lnnf_hd:
    sarq  $6, %rbx
    testq %rbx, %rbx
    jns   .Lnnf_hpos
    xorq  %rbx, %rbx            # ReLU
.Lnnf_hpos:
    cmpq  $128, %rbx
    jle   .Lnnf_hst
    movq  $128, %rbx
.Lnnf_hst:
    leaq  ou_nn_hid(%rip), %rax
    movl  %ebx, (%rax,%r12,4)
    incq  %r12
    jmp   .Lnnf_h

    # Layer 2: logit[k] = (sum_{j=0..15} h[j] * W2[j*16 + k]) >> 6
.Lnnf_o_init:
    xorq  %r12, %r12            # k = 0..15
    leaq  ou_nn_hid(%rip), %r14
    leaq  ou_nn_w2(%rip), %r15
.Lnnf_o:
    cmpq  $NN_OUT, %r12
    jae   .Lnnf_done
    xorq  %rbx, %rbx
    xorq  %r13, %r13            # j = 0..15
.Lnnf_oj:
    cmpq  $NN_HID, %r13
    jae   .Lnnf_od
    movslq (%r14,%r13,4), %rax
    movq  %r13, %rcx
    shlq  $4, %rcx
    addq  %r12, %rcx
    movslq (%r15,%rcx,4), %rdx
    imulq %rdx, %rax
    addq  %rax, %rbx
    incq  %r13
    jmp   .Lnnf_oj
.Lnnf_od:
    sarq  $6, %rbx
    leaq  ou_nn_logits(%rip), %rax
    movl  %ebx, (%rax,%r12,4)

    # prob[k] = clamp(32 + logit[k], 4, 512); if k==15 and archive_cnt==0 -> 0
    addq  $32, %rbx
    cmpq  $4, %rbx
    jge   .Lnnf_pmax
    movq  $4, %rbx
.Lnnf_pmax:
    cmpq  $512, %rbx
    jle   .Lnnf_pcall
    movq  $512, %rbx
.Lnnf_pcall:
    cmpq  $15, %r12
    jne   .Lnnf_pst
    cmpq  $0, ou_archive_cnt(%rip)
    jne   .Lnnf_pst
    xorq  %rbx, %rbx
.Lnnf_pst:
    leaq  ou_nn_probs(%rip), %rax
    movl  %ebx, (%rax,%r12,4)
    incq  %r12
    jmp   .Lnnf_o

.Lnnf_done:
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
    ret

# ouro_nn_sample_op() -> rax = opcode (0..15) sampled from ou_nn_probs[]
ouro_nn_sample_op:
    pushq %r12
    leaq  ou_nn_probs(%rip), %r12
    xorq  %rcx, %rcx
    xorq  %rdx, %rdx            # total weight
.Lnns_sum:
    cmpq  $NN_OUT, %rcx
    jae   .Lnns_draw
    movslq (%r12,%rcx,4), %rax
    addq  %rax, %rdx
    incq  %rcx
    jmp   .Lnns_sum
.Lnns_draw:
    testq %rdx, %rdx
    jz    .Lnns_fb
    pushq %rdx
    call  ouro_rand
    popq  %rcx
    xorq  %rdx, %rdx
    divq  %rcx                  # rdx = r in [0, total)
    xorq  %rcx, %rcx
    xorq  %r8, %r8              # cum
.Lnns_pick:
    cmpq  $NN_OUT, %rcx
    jae   .Lnns_fb
    movslq (%r12,%rcx,4), %rax
    addq  %rax, %r8
    cmpq  %r8, %rdx
    jb    .Lnns_hit
    incq  %rcx
    jmp   .Lnns_pick
.Lnns_hit:
    movq  %rcx, %rax
    popq  %r12
    ret
.Lnns_fb:
    movq  $1, %rax
    popq  %r12
    ret

# ouro_nn_update(rdi=winning_genome) — Online REINFORCE policy gradient update on W2 & W1
ouro_nn_update:
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq  %rdi, %r12

    # Build opcode histogram cnt[0..15] from winning genome
    leaq  ou_nn_op_cnt(%rip), %rdi
    xorq  %rcx, %rcx
.Lnnu_z:
    cmpq  $NN_OUT, %rcx
    jae   .Lnnu_hist
    movl  $0, (%rdi,%rcx,4)
    incq  %rcx
    jmp   .Lnnu_z
.Lnnu_hist:
    xorq  %rcx, %rcx
.Lnnu_hl:
    cmpq  $GENOME_INSNS, %rcx
    jae   .Lnnu_w2
    movl  (%r12,%rcx,4), %eax
    andl  $15, %eax
    incl  (%rdi,%rax,4)
    incq  %rcx
    jmp   .Lnnu_hl

    # Update W2[j,k] += (cnt[k] > 0 ? +3 : -1) * (hid[j] > 0 ? 1 : 0), clamped to [-256, 256]
.Lnnu_w2:
    xorq  %r13, %r13            # j = 0..15
    leaq  ou_nn_hid(%rip), %r14
    leaq  ou_nn_w2(%rip), %r15
.Lnnu_j:
    cmpq  $NN_HID, %r13
    jae   .Lnnu_w1
    movl  (%r14,%r13,4), %eax
    testl %eax, %eax
    jz    .Lnnu_jn              # ReLU inactive -> zero gradient
    xorq  %rbx, %rbx            # k = 0..15
.Lnnu_k:
    cmpq  $NN_OUT, %rbx
    jae   .Lnnu_jn
    movl  (%rdi,%rbx,4), %edx   # cnt[k]
    movq  $-1, %rsi
    testl %edx, %edx
    jz    .Lnnu_apply
    movq  $4, %rsi
.Lnnu_apply:
    movq  %r13, %rcx
    shlq  $4, %rcx
    addq  %rbx, %rcx
    movslq (%r15,%rcx,4), %rax
    addq  %rsi, %rax
    cmpq  $256, %rax
    jle   .Lnnu_clmin
    movq  $256, %rax
.Lnnu_clmin:
    cmpq  $-256, %rax
    jge   .Lnnu_stw2
    movq  $-256, %rax
.Lnnu_stw2:
    movl  %eax, (%r15,%rcx,4)
    incq  %rbx
    jmp   .Lnnu_k
.Lnnu_jn:
    incq  %r13
    jmp   .Lnnu_j

    # Hebbian-modulated W1[i,j] update for active hidden units
.Lnnu_w1:
    xorq  %r13, %r13            # i = 0..7
    leaq  ou_nn_feat(%rip), %r14
    leaq  ou_nn_w1(%rip), %r15
.Lnnu_i:
    cmpq  $NN_IN, %r13
    jae   .Lnnu_done
    movslq (%r14,%r13,4), %rdx
    sarq  $4, %rdx              # scaled input feature (0..4)
    testq %rdx, %rdx
    jz    .Lnnu_in
    xorq  %rbx, %rbx            # j = 0..15
.Lnnu_wj:
    cmpq  $NN_HID, %rbx
    jae   .Lnnu_in
    leaq  ou_nn_hid(%rip), %rax
    cmpl  $0, (%rax,%rbx,4)
    je    .Lnnu_wjn
    movq  %r13, %rcx
    shlq  $4, %rcx
    addq  %rbx, %rcx
    movslq (%r15,%rcx,4), %rax
    addq  %rdx, %rax
    cmpq  $256, %rax
    jle   .Lnnu_w1st
    movq  $256, %rax
.Lnnu_w1st:
    movl  %eax, (%r15,%rcx,4)
.Lnnu_wjn:
    incq  %rbx
    jmp   .Lnnu_wj
.Lnnu_in:
    incq  %r13
    jmp   .Lnnu_i

.Lnnu_done:
    incq  ou_nn_updates(%rip)
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
    ret

# ouro_nn_wnorm() -> rax = L1 norm of W2 weights (telemetry of policy learning)
.globl ouro_nn_wnorm
ouro_nn_wnorm:
    leaq  ou_nn_w2(%rip), %rdi
    xorq  %rcx, %rcx
    xorq  %rax, %rax
.Lnnw_l:
    cmpq  $256, %rcx
    jae   .Lnnw_d
    movslq (%rdi,%rcx,4), %rdx
    testq %rdx, %rdx
    jns   .Lnnw_p
    negq  %rdx
.Lnnw_p:
    addq  %rdx, %rax
    incq  %rcx
    jmp   .Lnnw_l
.Lnnw_d:
    ret

# ouro_resolve_call_fn(rdi=imm8) -> rax=fn_ptr, rdx=depth
# If (imm8 & 0x80) and basis_cnt > 0: resolves dynamic Math Basis primitive B[slot]!
# Otherwise resolves Archive concept fn_ptr.
ouro_resolve_call_fn:
    testq $0x80, %rdi
    jz    .Lorcf_arch
    movq  ou_basis_cnt(%rip), %rcx
    testq %rcx, %rcx
    jz    .Lorcf_arch
    movq  %rdi, %rax
    andq  $0x7F, %rax
    xorq  %rdx, %rdx
    divq  %rcx                  # rdx = basis slot
    leaq  ou_basis_fns(%rip), %r8
    movq  (%r8,%rdx,8), %rax
    leaq  ou_basis_depths(%rip), %r8
    movq  (%r8,%rdx,8), %rdx
    ret
.Lorcf_arch:
    movq  ou_archive_cnt(%rip), %rcx
    testq %rcx, %rcx
    jz    .Lorcf_none
    movq  %rdi, %rax
    andq  $0x7F, %rax
    xorq  %rdx, %rdx
    divq  %rcx                  # rdx = archive idx
    leaq  ou_archive_fns(%rip), %r8
    movq  (%r8,%rdx,8), %rax
    leaq  ou_archive_depths(%rip), %r8
    movq  (%r8,%rdx,8), %rdx
    ret
.Lorcf_none:
    xorq  %rax, %rax
    xorq  %rdx, %rdx
    ret

# ouro_genome_depth(rdi=genome) -> rax = hierarchical bootstrap depth (1 + max called concept/basis depth)
ouro_genome_depth:
    pushq %r12
    pushq %r13
    pushq %r14
    movq  %rdi, %r12
    movq  $1, %r13              # base depth = 1
    xorq  %r14, %r14
.Logd_l:
    cmpq  $GENOME_INSNS, %r14
    jae   .Logd_d
    movl  (%r12,%r14,4), %eax
    movl  %eax, %edx
    andl  $15, %edx
    cmpl  $15, %edx             # OP_CALL?
    jne   .Logd_n
    shrl  $24, %eax
    andl  $255, %eax
    movq  %rax, %rdi
    call  ouro_resolve_call_fn
    testq %rax, %rax
    jz    .Logd_n
    incq  %rdx
    cmpq  %r13, %rdx
    jbe   .Logd_n
    movq  %rdx, %r13
.Logd_n:
    incq  %r14
    jmp   .Logd_l
.Logd_d:
    movq  %r13, %rax
    popq  %r14
    popq  %r13
    popq  %r12
    ret

# Mutates 1..n_muts instruction slots (rdx=1 uses Neural Policy Network; rdx=0 uniform exploration)
ouro_mutate_genome:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq  %rdi, %r12
    movq  %rsi, %r13
    movq  %rdx, %r15            # use_nn flag
.Lomg_l:
    testq %r13, %r13
    jz    .Lomg_d
    call  ouro_rand
    movq  %rax, %r14
    movq  %r14, %rcx
    andq  $7, %rcx              # slot 0..7

    testq %r15, %r15
    jz    .Lomg_unif
    pushq %rcx
    call  ouro_nn_sample_op
    popq  %rcx
    movq  %rax, %r9
    jmp   .Lomg_op_ok

.Lomg_unif:
    # Uniform across 0..14 (or 0..15 when archive_cnt > 0 for OP_CALL/BAS bootstrap!)
    movq  $15, %r8
    cmpq  $0, ou_archive_cnt(%rip)
    je    .Lomg_div
    movq  $16, %r8
.Lomg_div:
    movq  %r14, %rax
    shrq  $8, %rax
    xorq  %rdx, %rdx
    divq  %r8                   # rdx = op
    movq  %rdx, %r9

.Lomg_op_ok:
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

    # imm = (rand >> 24) & 0x0F; if op==15 and basis_cnt>0, 50% set 0x80 to invoke dynamic Math Basis!
    movq  %r14, %rax
    shrq  $24, %rax
    andq  $15, %rax
    movq  %r9, %rdx
    andq  $15, %rdx
    cmpq  $15, %rdx
    jne   .Lomg_imm_ok
    cmpq  $0, ou_basis_cnt(%rip)
    je    .Lomg_imm_ok
    testq $0x10000000, %r14
    jz    .Lomg_imm_ok
    orq   $0x80, %rax
.Lomg_imm_ok:
    shlq  $24, %rax
    orq   %rax, %r9

    movl  %r9d, (%r12,%rcx,4)
    decq  %r13
    jmp   .Lomg_l
.Lomg_d:
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    ret

# =============================================================================
# ouro_vm_exec(rdi=genome, rsi=input_x) -> rax = output vm_r0
# Supports OP_CALL (op=15): directly invokes previously JIT-compiled native
# x86_64 concept machine code from ou_archive_fns[]!
# =============================================================================
ouro_vm_exec:
    pushq %rbp
    movq  %rsp, %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    subq  $32, %rsp             # [rsp..31] = vm_r[0..3], 16-byte aligned!

    movq  %rdi, %r13            # save genome across OP_CALL native calls!
    movq  %rsi, 0(%rsp)         # r0 = x
    movq  $0, 8(%rsp)           # r1 = 0
    movq  $0, 16(%rsp)          # r2 = 0
    movq  $0, 24(%rsp)          # r3 = 0

    xorq  %r12, %r12            # pc = 0
.Love_loop:
    cmpq  $GENOME_INSNS, %r12
    jae   .Love_done
    movl  (%r13,%r12,4), %eax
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
    cmpq  $15, %rdx
    je    .Love_call
    jmp   .Love_next

.Love_call:
    movq  %r8, %r14             # preserve dst index across resolve + native call
    movq  %r10, %rdi            # imm8
    call  ouro_resolve_call_fn
    testq %rax, %rax
    jz    .Love_call_skip
    movq  %rax, %r11            # native x86_64 JIT fn_ptr (Archive or Math Basis!)
    movq  %rbx, %rdi            # arg = vm[src]
    call  *%r11
    movq  %r14, %r8
    jmp   .Love_wb
.Love_call_skip:
    movq  %r14, %r8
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
    addq  $32, %rsp
    popq  %r14
    popq  %r13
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
    cmpq  $15, %r15             # CAL: native nested call into Archive JIT concept!
    je    .Lojc_call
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
    jmp   .Lojc_next

.Lojc_call:
    # Emit native x86_64 call to Archive concept OR dynamic Math Basis primitive:
    #   push %rax; push %rcx; push %rdx; push %rsi; sub $8, %rsp   (16B aligned!)
    #   movq src_disp(%rsp), %rdi
    #   movabs $fn_ptr, %r11
    #   call *%r11
    #   movq %rax, dst_disp(%rsp)
    #   add $8, %rsp; pop %rsi; pop %rdx; pop %rcx; pop %rax
    movq  16(%rsp), %rdi        # imm8
    call  ouro_resolve_call_fn
    testq %rax, %rax
    jz    .Lojc_next
    movq  %rax, %r15            # r15 = fn_ptr (u64)

    # Compute stack slot disp for raw dst/src reg index (0..3 -> 32,24,16,8)
    # Re-extract raw dst/src from %ebx:
    movl  %ebx, %eax
    shrl  $16, %eax
    andl  $3, %eax              # raw src 0..3
    movq  $4, %rcx
    subq  %rax, %rcx
    shlq  $3, %rcx              # src_disp = (4 - src)*8
    pushq %rcx                  # [rsp+0] = src_disp

    movl  %ebx, %eax
    shrl  $8, %eax
    andl  $3, %eax              # raw dst 0..3
    movq  $4, %rcx
    subq  %rax, %rcx
    shlq  $3, %rcx              # dst_disp = (4 - dst)*8
    pushq %rcx                  # [rsp+0] = dst_disp, [rsp+8] = src_disp

    # Emit: 50 51 52 56 48 83 EC 08 (push rax,rcx,rdx,rsi; sub $8,%rsp)
    movq  %r13, %rdi
    movq  $0x50, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0x51, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0x52, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0x56, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0x48, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0x83, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0xEC, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0x08, %rsi
    call  jit_emit_u8

    # Emit: 48 8B 7C 24 <src_disp>  (movq src_disp(%rsp), %rdi)
    movq  %r13, %rdi
    movq  $0x48, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0x8B, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0x7C, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0x24, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  8(%rsp), %rsi         # src_disp
    call  jit_emit_u8

    # Emit: 49 BB <imm64 fn_ptr>  (movabs $fn_ptr, %r11)
    movq  %r13, %rdi
    movq  $0x49, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0xBB, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  %r15, %rsi
    call  jit_emit_u64

    # Emit: 41 FF D3  (call *%r11)
    movq  %r13, %rdi
    movq  $0x41, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0xFF, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0xD3, %rsi
    call  jit_emit_u8

    # Emit: 48 89 44 24 <dst_disp>  (movq %rax, dst_disp(%rsp))
    movq  %r13, %rdi
    movq  $0x48, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0x89, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0x44, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0x24, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  0(%rsp), %rsi         # dst_disp
    call  jit_emit_u8

    # Emit: 48 83 C4 08 5E 5A 59 58  (add $8,%rsp; pop rsi,rdx,rcx,rax)
    movq  %r13, %rdi
    movq  $0x48, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0x83, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0xC4, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0x08, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0x5E, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0x5A, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0x59, %rsi
    call  jit_emit_u8
    movq  %r13, %rdi
    movq  $0x58, %rsi
    call  jit_emit_u8

    addq  $16, %rsp             # drop saved dst_disp, src_disp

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
    movl  (%r12,%r13,4), %ecx
    movl  %ecx, %eax
    andl  $15, %eax
    jz    .Lopg_n
    cmpl  $15, %eax
    jne   .Lopg_std
    testl $0x80000000, %ecx     # imm8 & 0x80 -> dynamic Math Basis primitive!
    jz    .Lopg_std
    cmpq  $0, ou_basis_cnt(%rip)
    je    .Lopg_std
    leaq  ou_bas_mnem(%rip), %rsi
    jmp   .Lopg_w
.Lopg_std:
    leaq  ou_op_names(%rip), %rsi
    leaq  (%rsi,%rax,4), %rsi
.Lopg_w:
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
    xorq  %rdx, %rdx            # uniform exploration (incl. OP_CALL)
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

    # Run LIVE self-modified Neural Computational Graph (`ouro_active_policy` in .text)!
    leaq  ou_prop_targets(%rip), %rdi
    call  ouro_nn_extract_features
    call  ouro_active_policy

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

    # 1..2 mutations: 50% Neural-Policy-Guided (rdx=1), 50% Uniform Exploration (rdx=0)
    call  ouro_rand
    andq  $1, %rax
    incq  %rax
    leaq  ou_solv_cand(%rip), %rdi
    movq  %rax, %rsi
    movq  %r14, %rdx
    andq  $1, %rdx              # alternate NN-guided / uniform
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
# SELF-MODIFYING NEURAL COMPUTATIONAL GRAPH ENGINE (Meta-Evolution + JIT + Hotplug)
# Evolves activation functions (incl. promoted Math Basis primitives!), skip/gating
# topology, and quantization shifts — compiles to native x86_64 and hotplugs
# `ouro_active_policy` live in `.text`!
# =============================================================================

ouro_graph_init:
    leaq  ou_graph_genome(%rip), %rdi
    movb  $0, 0(%rdi)           # act_kind = 0 (ReLU)
    movb  $0, 1(%rdi)           # skip_kind = 0 (Serial)
    movb  $6, 2(%rdi)           # l1_shift = 6
    movb  $6, 3(%rdi)           # l2_shift = 6
    movb  $32, 4(%rdi)          # bias_base = 32
    movb  $0, 5(%rdi)           # basis_slot = 0
    movq  $0, 8(%rdi)
    ret

# ouro_nn_run_compiled(rdi=act_fn, rsi=skip_kind, rdx=l1_sh, rcx=l2_sh, r8=bias_base)
ouro_nn_run_compiled:
    pushq %rbp
    movq  %rsp, %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq  $40, %rsp             # [0]=act_fn, [8]=skip, [16]=l1_sh, [24]=l2_sh, [32]=bias

    movq  %rdi, 0(%rsp)
    movq  %rsi, 8(%rsp)
    movq  %rdx, 16(%rsp)
    movq  %rcx, 24(%rsp)
    movq  %r8, 32(%rsp)

    # Layer 1: h[j] = act_fn((sum_{i=0..7} feat[i] * W1[i*16+j]) >> l1_sh)
    xorq  %r12, %r12
    leaq  ou_nn_feat(%rip), %r14
    leaq  ou_nn_w1(%rip), %r15
.Lnrc_h:
    cmpq  $NN_HID, %r12
    jae   .Lnrc_o_init
    xorq  %rbx, %rbx
    xorq  %r13, %r13
.Lnrc_hi:
    cmpq  $NN_IN, %r13
    jae   .Lnrc_hact
    movslq (%r14,%r13,4), %rax
    movq  %r13, %rcx
    shlq  $4, %rcx
    addq  %r12, %rcx
    movslq (%r15,%rcx,4), %rdx
    imulq %rdx, %rax
    addq  %rax, %rbx
    incq  %r13
    jmp   .Lnrc_hi
.Lnrc_hact:
    movq  16(%rsp), %rcx        # l1_sh
    sarq  %cl, %rbx
    movq  %rbx, %rdi
    movq  0(%rsp), %r11         # native JIT activation function!
    call  *%r11
    leaq  ou_nn_hid(%rip), %rdx
    movl  %eax, (%rdx,%r12,4)
    incq  %r12
    jmp   .Lnrc_h

    # Layer 2 + Dynamic Skip/Gating Topology
.Lnrc_o_init:
    xorq  %r12, %r12
    leaq  ou_nn_hid(%rip), %r14
    leaq  ou_nn_w2(%rip), %r15
.Lnrc_o:
    cmpq  $NN_OUT, %r12
    jae   .Lnrc_done
    xorq  %rbx, %rbx
    xorq  %r13, %r13
.Lnrc_oj:
    cmpq  $NN_HID, %r13
    jae   .Lnrc_oskip
    movslq (%r14,%r13,4), %rax
    movq  %r13, %rcx
    shlq  $4, %rcx
    addq  %r12, %rcx
    movslq (%r15,%rcx,4), %rdx
    imulq %rdx, %rax
    addq  %rax, %rbx
    incq  %r13
    jmp   .Lnrc_oj
.Lnrc_oskip:
    movq  24(%rsp), %rcx        # l2_sh
    sarq  %cl, %rbx

    # Apply evolved computational-graph skip/gate topology
    movq  8(%rsp), %rax         # skip_kind
    testq %rax, %rax
    jz    .Lnrc_ost
    movq  %r12, %rdx
    andq  $7, %rdx
    leaq  ou_nn_feat(%rip), %rcx
    movslq (%rcx,%rdx,4), %rcx  # feat[k & 7]
    cmpq  $1, %rax              # SkipAdd: logit += feat >> 1
    jne   .Lnrc_sk2
    sarq  $1, %rcx
    addq  %rcx, %rbx
    jmp   .Lnrc_ost
.Lnrc_sk2:
    cmpq  $2, %rax              # SkipSub: logit -= feat >> 1
    jne   .Lnrc_sk3
    sarq  $1, %rcx
    subq  %rcx, %rbx
    jmp   .Lnrc_ost
.Lnrc_sk3:
    # SkipGate (bilinear attention): logit += (feat[k&7] * hid[k]) >> 6
    movslq (%r14,%r12,4), %rdx
    imulq %rdx, %rcx
    sarq  $6, %rcx
    addq  %rcx, %rbx

.Lnrc_ost:
    leaq  ou_nn_logits(%rip), %rax
    movl  %ebx, (%rax,%r12,4)

    addq  32(%rsp), %rbx        # + bias_base
    cmpq  $4, %rbx
    jge   .Lnrc_pmax
    movq  $4, %rbx
.Lnrc_pmax:
    cmpq  $512, %rbx
    jle   .Lnrc_pcall
    movq  $512, %rbx
.Lnrc_pcall:
    cmpq  $15, %r12
    jne   .Lnrc_pst
    cmpq  $0, ou_archive_cnt(%rip)
    jne   .Lnrc_pst
    xorq  %rbx, %rbx
.Lnrc_pst:
    leaq  ou_nn_probs(%rip), %rax
    movl  %ebx, (%rax,%r12,4)
    incq  %r12
    jmp   .Lnrc_o

.Lnrc_done:
    addq  $40, %rsp
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
    popq  %rbp
    ret

# ouro_act_jit_compile(rdi=act_kind, rsi=basis_slot) -> rax=jit_buf, rdx=fn_ptr
ouro_act_jit_compile:
    pushq %r12
    pushq %r13
    pushq %r14
    movq  %rdi, %r12            # act_kind
    movq  %rsi, %r13            # basis_slot

    movq  $4096, %rdi
    call  jit_create
    testq %rax, %rax
    jz    .Loaj_fail
    movq  %rax, %r14            # jit_buf

    cmpq  $0, %r12
    je    .Loaj_relu
    cmpq  $1, %r12
    je    .Loaj_abs
    cmpq  $2, %r12
    je    .Loaj_quad
    cmpq  $3, %r12
    je    .Loaj_xor
    cmpq  $4, %r12
    je    .Loaj_pop

    # act_kind == 5: BasisB — directly invoke dynamically promoted Math Basis primitive!
    movq  ou_basis_cnt(%rip), %rcx
    testq %rcx, %rcx
    jz    .Loaj_xor             # fallback until first basis primitive promoted
    movq  %r13, %rax
    xorq  %rdx, %rdx
    divq  %rcx
    leaq  ou_basis_fns(%rip), %rax
    movq  (%rax,%rdx,8), %r12   # basis fn_ptr
    testq %r12, %r12
    jz    .Loaj_xor

    # Emit: sub $8,%rsp; movabs $basis_fn,%r11; call *%r11; add $8,%rsp; and $127,%eax; ret
    movq  %r14, %rdi
    movq  $0x48, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0x83, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0xEC, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0x08, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0x49, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0xBB, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  %r12, %rsi
    call  jit_emit_u64
    movq  %r14, %rdi
    movq  $0x41, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0xFF, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0xD3, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0x48, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0x83, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0xC4, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0x08, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0x25, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $127, %rsi
    call  jit_emit_u32
    movq  %r14, %rdi
    movq  $0xC3, %rsi
    call  jit_emit_u8
    jmp   .Loaj_fin

.Loaj_relu:
    movq  %r14, %rdi
    leaq  jit_act_relu(%rip), %rsi
    movq  $jit_act_relu_len, %rdx
    call  jit_emit_bytes
    jmp   .Loaj_fin
.Loaj_abs:
    movq  %r14, %rdi
    leaq  jit_act_abs(%rip), %rsi
    movq  $jit_act_abs_len, %rdx
    call  jit_emit_bytes
    jmp   .Loaj_fin
.Loaj_quad:
    movq  %r14, %rdi
    leaq  jit_act_quad(%rip), %rsi
    movq  $jit_act_quad_len, %rdx
    call  jit_emit_bytes
    jmp   .Loaj_fin
.Loaj_xor:
    movq  %r14, %rdi
    leaq  jit_act_xorfold(%rip), %rsi
    movq  $jit_act_xorfold_len, %rdx
    call  jit_emit_bytes
    jmp   .Loaj_fin
.Loaj_pop:
    movq  %r14, %rdi
    leaq  jit_act_popgate(%rip), %rsi
    movq  $jit_act_popgate_len, %rdx
    call  jit_emit_bytes

.Loaj_fin:
    movq  %r14, %rdi
    call  jit_finalize
    testq %rax, %rax
    jz    .Loaj_free
    movq  %rax, %rdx
    movq  %r14, %rax
    popq  %r14
    popq  %r13
    popq  %r12
    ret
.Loaj_free:
    movq  %r14, %rdi
    call  jit_destroy
.Loaj_fail:
    xorq  %rax, %rax
    xorq  %rdx, %rdx
    popq  %r14
    popq  %r13
    popq  %r12
    ret

# ouro_policy_jit_compile(rdi=&graph_genome, rsi=act_fn_ptr) -> rax=jit_buf, rdx=fn_ptr
# Compiles the computational graph configuration into native x86_64 machine code!
ouro_policy_jit_compile:
    pushq %r12
    pushq %r13
    pushq %r14
    movq  %rdi, %r12            # graph_genome
    movq  %rsi, %r13            # act_fn_ptr

    movq  $4096, %rdi
    call  jit_create
    testq %rax, %rax
    jz    .Lopj_fail
    movq  %rax, %r14

    # movabs $act_fn_ptr, %rdi (48 BF imm64)
    movq  %r14, %rdi
    movq  $0x48, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0xBF, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  %r13, %rsi
    call  jit_emit_u64

    # movq $skip_kind, %rsi (48 C7 C6 imm32)
    movq  %r14, %rdi
    movq  $0x48, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0xC7, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0xC6, %rsi
    call  jit_emit_u8
    movzbl 1(%r12), %esi
    movq  %r14, %rdi
    call  jit_emit_u32

    # movq $l1_shift, %rdx (48 C7 C2 imm32)
    movq  %r14, %rdi
    movq  $0x48, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0xC7, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0xC2, %rsi
    call  jit_emit_u8
    movzbl 2(%r12), %esi
    movq  %r14, %rdi
    call  jit_emit_u32

    # movq $l2_shift, %rcx (48 C7 C1 imm32)
    movq  %r14, %rdi
    movq  $0x48, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0xC7, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0xC1, %rsi
    call  jit_emit_u8
    movzbl 3(%r12), %esi
    movq  %r14, %rdi
    call  jit_emit_u32

    # movq $bias_base, %r8 (49 C7 C0 imm32)
    movq  %r14, %rdi
    movq  $0x49, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0xC7, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0xC0, %rsi
    call  jit_emit_u8
    movzbl 4(%r12), %esi
    movq  %r14, %rdi
    call  jit_emit_u32

    # movabs $ouro_nn_run_compiled, %r11; jmp *%r11 (49 BB imm64; 41 FF E3)
    movq  %r14, %rdi
    movq  $0x49, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0xBB, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    leaq  ouro_nn_run_compiled(%rip), %rsi
    call  jit_emit_u64
    movq  %r14, %rdi
    movq  $0x41, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0xFF, %rsi
    call  jit_emit_u8
    movq  %r14, %rdi
    movq  $0xE3, %rsi
    call  jit_emit_u8

    movq  %r14, %rdi
    call  jit_finalize
    testq %rax, %rax
    jz    .Lopj_free
    movq  %rax, %rdx
    movq  %r14, %rax
    popq  %r14
    popq  %r13
    popq  %r12
    ret
.Lopj_free:
    movq  %r14, %rdi
    call  jit_destroy
.Lopj_fail:
    xorq  %rax, %rax
    xorq  %rdx, %rdx
    popq  %r14
    popq  %r13
    popq  %r12
    ret

# ouro_install_policy_graph(rdi=&graph_genome) -> rax = total JIT bytes (0 on fail)
# Compiles activation + policy graph to native x86_64, hotplugs `ouro_active_policy`
# in `.text`, and frees previous policy/act JIT pages (strictly bounded memory!).
ouro_install_policy_graph:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq  $24, %rsp             # [0]=new_act_jit, [8]=new_pol_jit, [16]=new_pol_fn
    movq  %rdi, %r12

    movzbl 0(%r12), %edi        # act_kind
    movzbl 5(%r12), %esi        # basis_slot
    call  ouro_act_jit_compile
    testq %rax, %rax
    jz    .Loipg_fail
    movq  %rax, 0(%rsp)         # new_act_jit
    movq  %rdx, %r13            # new_act_fn

    movq  %r12, %rdi
    movq  %r13, %rsi
    call  ouro_policy_jit_compile
    testq %rax, %rax
    jz    .Loipg_fail_act
    movq  %rax, 8(%rsp)         # new_pol_jit
    movq  %rdx, 16(%rsp)        # new_pol_fn

    # Restore previous policy hook if active
    leaq  ou_policy_hook_slot(%rip), %rdi
    call  hotplug_is_active
    testq %rax, %rax
    jz    .Loipg_free_old
    leaq  ou_policy_hook_slot(%rip), %rdi
    call  hotplug_restore

.Loipg_free_old:
    movq  ou_policy_jit(%rip), %rdi
    testq %rdi, %rdi
    jz    .Loipg_free_old_act
    call  jit_destroy
.Loipg_free_old_act:
    movq  ou_act_jit(%rip), %rdi
    testq %rdi, %rdi
    jz    .Loipg_hook
    call  jit_destroy

.Loipg_hook:
    movq  0(%rsp), %rax
    movq  %rax, ou_act_jit(%rip)
    movq  %r13, ou_act_fn(%rip)
    movq  8(%rsp), %rax
    movq  %rax, ou_policy_jit(%rip)
    movq  16(%rsp), %rdx
    movq  %rdx, ou_policy_fn(%rip)

    leaq  ou_policy_hook_slot(%rip), %rdi
    leaq  ouro_active_policy(%rip), %rsi
    call  hotplug_hook
    testq %rax, %rax
    js    .Loipg_fail

    # Return combined native JIT bytes (act_jit + policy_jit)
    movq  ou_act_jit(%rip), %rdi
    call  jit_pos
    movq  %rax, %r14
    movq  ou_policy_jit(%rip), %rdi
    call  jit_pos
    addq  %r14, %rax
    addq  $24, %rsp
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    ret

.Loipg_fail_act:
    movq  0(%rsp), %rdi
    call  jit_destroy
.Loipg_fail:
    xorq  %rax, %rax
    addq  $24, %rsp
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    ret

# ouro_eval_graph_score(rdi=&graph_genome) -> rax = average policy alignment score on recent archive
ouro_eval_graph_score:
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq  $24, %rsp             # [0]=tmp_act_jit, [8]=tmp_act_fn, [16]=score
    movq  %rdi, %r12
    movq  $0, 16(%rsp)

    movq  ou_archive_cnt(%rip), %rax
    testq %rax, %rax
    jz    .Loegs_done

    movzbl 0(%r12), %edi
    movzbl 5(%r12), %esi
    call  ouro_act_jit_compile
    testq %rax, %rax
    jz    .Loegs_done
    movq  %rax, 0(%rsp)
    movq  %rdx, 8(%rsp)

    # Evaluate on up to last 4 archived concepts
    movq  ou_archive_cnt(%rip), %r13
    movq  %r13, %r14
    subq  $4, %r14
    jns   .Loegs_loop
    xorq  %r14, %r14
.Loegs_loop:
    cmpq  %r13, %r14
    jae   .Loegs_clean

    # Compute targets of archived concept r14 -> ou_cand_targets
    movq  %r14, %rax
    shlq  $5, %rax
    leaq  ou_archive_gens(%rip), %r15
    addq  %rax, %r15
    movq  %r15, %rdi
    leaq  ou_cand_targets(%rip), %rsi
    call  ouro_compute_targets

    leaq  ou_cand_targets(%rip), %rdi
    call  ouro_nn_extract_features

    movq  8(%rsp), %rdi         # tmp_act_fn
    movzbl 1(%r12), %esi        # skip_kind
    movzbl 2(%r12), %edx        # l1_sh
    movzbl 3(%r12), %ecx        # l2_sh
    movzbl 4(%r12), %r8d        # bias_base
    call  ouro_nn_run_compiled

    # Score = sum of prob[op] for non-NOP ops in concept genome r15, normalized by total prob
    xorq  %rbx, %rbx            # total_prob
    xorq  %rcx, %rcx
    leaq  ou_nn_probs(%rip), %r8
.Loegs_tp:
    cmpq  $NN_OUT, %rcx
    jae   .Loegs_hit
    movslq (%r8,%rcx,4), %rax
    addq  %rax, %rbx
    incq  %rcx
    jmp   .Loegs_tp
.Loegs_hit:
    testq %rbx, %rbx
    jz    .Loegs_next
    xorq  %r9, %r9              # hit_prob
    xorq  %rcx, %rcx
.Loegs_hl:
    cmpq  $GENOME_INSNS, %rcx
    jae   .Loegs_add
    movl  (%r15,%rcx,4), %eax
    andl  $15, %eax
    jz    .Loegs_hn
    movslq (%r8,%rax,4), %rdx
    addq  %rdx, %r9
.Loegs_hn:
    incq  %rcx
    jmp   .Loegs_hl
.Loegs_add:
    movq  %r9, %rax
    imulq $1000, %rax, %rax
    xorq  %rdx, %rdx
    divq  %rbx
    addq  %rax, 16(%rsp)

.Loegs_next:
    incq  %r14
    jmp   .Loegs_loop

.Loegs_clean:
    movq  0(%rsp), %rdi
    call  jit_destroy
.Loegs_done:
    movq  16(%rsp), %rax
    addq  $24, %rsp
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
    ret

# ouro_evolve_graph() — Meta-evolves the neural computational graph & hotplugs `.text`!
ouro_evolve_graph:
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15

    cmpq  $2, ou_archive_cnt(%rip)
    jb    .Loeg_done

    leaq  ou_graph_genome(%rip), %rdi
    call  ouro_eval_graph_score
    movq  %rax, %r12            # old_score
    movq  %rax, %r13            # best_score
    xorq  %r14, %r14            # improved = 0
    xorq  %r15, %r15            # trial = 0

.Loeg_trial:
    cmpq  $6, %r15
    jae   .Loeg_apply

    # Copy current graph genome -> ou_graph_cand & mutate 1..2 architectural genes
    movq  ou_graph_genome(%rip), %rax
    movq  %rax, ou_graph_cand(%rip)
    movq  ou_graph_genome+8(%rip), %rax
    movq  %rax, ou_graph_cand+8(%rip)

    call  ouro_rand
    movq  %rax, %rbx
    leaq  ou_graph_cand(%rip), %rdi

    # Mutate activation kind (0..5; 5 = BasisB when basis_cnt > 0)
    testq $1, %rbx
    jz    .Loeg_m_skip
    movq  %rbx, %rax
    shrq  $4, %rax
    xorq  %rdx, %rdx
    movq  $5, %rcx
    cmpq  $0, ou_basis_cnt(%rip)
    je    .Loeg_adiv
    movq  $6, %rcx
.Loeg_adiv:
    divq  %rcx
    movb  %dl, 0(%rdi)
    movq  %rbx, %rax
    shrq  $12, %rax
    andq  $3, %rax
    movb  %al, 5(%rdi)          # basis_slot

.Loeg_m_skip:
    testq $2, %rbx
    jz    .Loeg_m_sh
    movq  %rbx, %rax
    shrq  $16, %rax
    andq  $3, %rax
    movb  %al, 1(%rdi)          # skip_kind 0..3

.Loeg_m_sh:
    testq $4, %rbx
    jz    .Loeg_eval
    movq  %rbx, %rax
    shrq  $20, %rax
    xorq  %rdx, %rdx
    movq  $3, %rcx
    divq  %rcx
    addq  $5, %rdx              # l1_sh in {5,6,7}
    movb  %dl, 2(%rdi)
    movq  %rbx, %rax
    shrq  $24, %rax
    xorq  %rdx, %rdx
    divq  %rcx
    addq  $5, %rdx              # l2_sh in {5,6,7}
    movb  %dl, 3(%rdi)

.Loeg_eval:
    leaq  ou_graph_cand(%rip), %rdi
    call  ouro_eval_graph_score
    cmpq  %r13, %rax
    jbe   .Loeg_next
    movq  %rax, %r13
    movq  $1, %r14
    movq  ou_graph_cand(%rip), %rax
    movq  %rax, ou_graph_best_cand(%rip)
    movq  ou_graph_cand+8(%rip), %rax
    movq  %rax, ou_graph_best_cand+8(%rip)

.Loeg_next:
    incq  %r15
    jmp   .Loeg_trial

.Loeg_apply:
    testq %r14, %r14
    jz    .Loeg_done

    # Commit winning computational graph, JIT-compile, and HOTPLUG `ouro_active_policy`!
    movq  ou_graph_best_cand(%rip), %rax
    movq  %rax, ou_graph_genome(%rip)
    movq  ou_graph_best_cand+8(%rip), %rax
    movq  %rax, ou_graph_genome+8(%rip)
    movq  %r13, ou_graph_best_score(%rip)

    leaq  ou_graph_genome(%rip), %rdi
    call  ouro_install_policy_graph
    testq %rax, %rax
    jz    .Loeg_done
    movq  %rax, %rbx            # jit_bytes
    incq  ou_graph_rewrites(%rip)

    # Telemetry: [meta] GRAPH_HOTPLUG #N jit=XXB act=... skip=... shift=l1/l2 score=old->new
    leaq  ou_meta_g1(%rip), %rdi
    call  ouro_print
    movq  ou_graph_rewrites(%rip), %rdi
    call  ouro_print_u64
    leaq  ou_meta_g2(%rip), %rdi
    call  ouro_print
    movq  %rbx, %rdi
    call  ouro_print_u64
    leaq  ou_meta_g3(%rip), %rdi
    call  ouro_print
    leaq  ou_graph_genome(%rip), %rax
    movzbl 0(%rax), %eax
    shlq  $3, %rax
    leaq  ou_act_names(%rip), %rsi
    addq  %rax, %rsi
    movq  $1, %rdi
    movq  $8, %rdx
    call  ouro_write
    leaq  ou_meta_g4(%rip), %rdi
    call  ouro_print
    leaq  ou_graph_genome(%rip), %rax
    movzbl 1(%rax), %eax
    shlq  $3, %rax
    leaq  ou_skip_names(%rip), %rsi
    addq  %rax, %rsi
    movq  $1, %rdi
    movq  $8, %rdx
    call  ouro_write
    leaq  ou_meta_g5(%rip), %rdi
    call  ouro_print
    leaq  ou_graph_genome(%rip), %rax
    movzbl 2(%rax), %edi
    call  ouro_print_u64
    leaq  ou_meta_g6(%rip), %rdi
    call  ouro_print
    leaq  ou_graph_genome(%rip), %rax
    movzbl 3(%rax), %edi
    call  ouro_print_u64
    leaq  ou_meta_g7(%rip), %rdi
    call  ouro_print
    movq  %r12, %rdi
    call  ouro_print_u64
    leaq  ou_meta_g8(%rip), %rdi
    call  ouro_print
    movq  %r13, %rdi
    call  ouro_print_u64
    leaq  ou_nl(%rip), %rdi
    call  ouro_print

.Loeg_done:
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
    ret

# =============================================================================
# DYNAMIC MATH BASIS PROMOTION: ouro_basis_promote(rdi=genome, rsi=fn_ptr, rdx=depth)
# Promotes a discovered composite concept into a first-class hardware-JIT
# Math Basis primitive B0..B3! Zero extra memory (reuses Archive JIT page).
# =============================================================================
ouro_basis_promote:
    pushq %r12
    pushq %r13
    pushq %r14
    movq  %rdi, %r12            # genome
    movq  %rsi, %r13            # fn_ptr
    movq  %rdx, %r14            # depth

    movq  ou_basis_promotions(%rip), %rax
    andq  $3, %rax              # slot = promotions % 4
    movq  %rax, %rcx

    leaq  ou_basis_fns(%rip), %r8
    movq  %r13, (%r8,%rcx,8)
    leaq  ou_basis_depths(%rip), %r8
    movq  %r14, (%r8,%rcx,8)
    movq  %rcx, %rax
    shlq  $5, %rax
    leaq  ou_basis_gens(%rip), %rdi
    addq  %rax, %rdi
    movq  %r12, %rsi
    call  ouro_copy_genome

    incq  ou_basis_promotions(%rip)
    cmpq  $BASIS_SLOTS, ou_basis_cnt(%rip)
    jae   .Lobp_log
    incq  ou_basis_cnt(%rip)

.Lobp_log:
    leaq  ou_basis_p1(%rip), %rdi
    call  ouro_print
    movq  ou_basis_promotions(%rip), %rdi
    decq  %rdi
    andq  $3, %rdi
    call  ouro_print_u64
    leaq  ou_basis_p2(%rip), %rdi
    call  ouro_print
    movq  %r14, %rdi
    call  ouro_print_u64
    leaq  ou_basis_p3(%rip), %rdi
    call  ouro_print
    movq  ou_basis_promotions(%rip), %rdi
    call  ouro_print_u64
    leaq  ou_basis_p4(%rip), %rdi
    call  ouro_print

    popq  %r14
    popq  %r13
    popq  %r12
    ret

# =============================================================================
# GRACEFUL SIGNAL HANDLING (SIGINT/SIGTERM/SIGHUP) & ATOMIC CHECKPOINTING
# Zero disk I/O during evolution; single atomic ~5 KB write+rename on exit/signal!
# =============================================================================
ouro_sig_handler:
    movq  $1, ou_stop_requested(%rip)
    ret

ouro_sig_restorer:
    movq  $SYS_RT_SIGRETURN, %rax
    syscall

# ouro_install_one_sig(rdi=signum)
ouro_install_one_sig:
    subq  $40, %rsp             # 32B kernel_sigaction + alignment
    leaq  ouro_sig_handler(%rip), %rax
    movq  %rax, 0(%rsp)         # sa_handler
    movq  $SA_RESTORER, %rax
    movq  %rax, 8(%rsp)         # sa_flags
    leaq  ouro_sig_restorer(%rip), %rax
    movq  %rax, 16(%rsp)        # sa_restorer
    movq  $0, 24(%rsp)          # sa_mask
    movq  $SYS_RT_SIGACTION, %rax
    movq  %rsp, %rsi
    xorq  %rdx, %rdx
    movq  $8, %r10
    syscall
    addq  $40, %rsp
    ret

ouro_install_signals:
    movq  $SIG_INT, %rdi
    call  ouro_install_one_sig
    movq  $SIG_TERM, %rdi
    call  ouro_install_one_sig
    movq  $SIG_HUP, %rdi
    call  ouro_install_one_sig
    ret

# ouro_memcpy(rdi=dst, rsi=src, rdx=len)
ouro_memcpy:
    xorq  %rcx, %rcx
.Lomc_l:
    cmpq  %rdx, %rcx
    jae   .Lomc_d
    movzbl (%rsi,%rcx,1), %eax
    movb  %al, (%rdi,%rcx,1)
    incq  %rcx
    jmp   .Lomc_l
.Lomc_d:
    ret

# ouro_state_save() — Atomically flushes 4944-byte snapshot to <state>.tmp then rename()!
ouro_state_save:
    pushq %rbx
    pushq %r12
    pushq %r13
    movq  ou_state_path(%rip), %r12
    testq %r12, %r12
    jz    .Loss_done

    # Pack complete state into fixed BSS ou_snap_buf (4944 bytes, zero heap alloc)
    leaq  ou_snap_buf(%rip), %rbx
    movl  $SNAP_MAGIC, 0(%rbx)
    movl  $SNAP_VERSION, 4(%rbx)
    movq  ou_rng_state(%rip), %rax
    movq  %rax, 8(%rbx)
    movq  ou_total_gens(%rip), %rax
    movq  %rax, 16(%rbx)
    movq  ou_total_evals(%rip), %rax
    movq  %rax, 24(%rbx)
    movq  ou_hotplug_cnt(%rip), %rax
    movq  %rax, 32(%rbx)
    movq  ou_archive_cnt(%rip), %rax
    movq  %rax, 40(%rbx)
    movq  ou_max_depth(%rip), %rax
    movq  %rax, 48(%rbx)
    movq  ou_nn_updates(%rip), %rax
    movq  %rax, 56(%rbx)
    movq  ou_basis_cnt(%rip), %rax
    movq  %rax, 64(%rbx)
    movq  ou_basis_promotions(%rip), %rax
    movq  %rax, 72(%rbx)
    movq  ou_graph_rewrites(%rip), %rax
    movq  %rax, 80(%rbx)
    movq  ou_graph_best_score(%rip), %rax
    movq  %rax, 88(%rbx)

    leaq  96(%rbx), %rdi
    leaq  ou_graph_genome(%rip), %rsi
    movq  $16, %rdx
    call  ouro_memcpy
    leaq  112(%rbx), %rdi
    leaq  ou_prop_genome(%rip), %rsi
    movq  $32, %rdx
    call  ouro_memcpy
    leaq  144(%rbx), %rdi
    leaq  ou_solv_best(%rip), %rsi
    movq  $32, %rdx
    call  ouro_memcpy
    leaq  176(%rbx), %rdi
    leaq  ou_basis_gens(%rip), %rsi
    movq  $128, %rdx
    call  ouro_memcpy
    leaq  304(%rbx), %rdi
    leaq  ou_basis_depths(%rip), %rsi
    movq  $32, %rdx
    call  ouro_memcpy
    leaq  336(%rbx), %rdi
    leaq  ou_nn_w1(%rip), %rsi
    movq  $512, %rdx
    call  ouro_memcpy
    leaq  848(%rbx), %rdi
    leaq  ou_nn_w2(%rip), %rsi
    movq  $1024, %rdx
    call  ouro_memcpy
    leaq  1872(%rbx), %rdi
    leaq  ou_archive_sigs(%rip), %rsi
    movq  $512, %rdx
    call  ouro_memcpy
    leaq  2384(%rbx), %rdi
    leaq  ou_archive_gens(%rip), %rsi
    movq  $2048, %rdx
    call  ouro_memcpy
    leaq  4432(%rbx), %rdi
    leaq  ou_archive_depths(%rip), %rsi
    movq  $512, %rdx
    call  ouro_memcpy

    # Build "<state_path>.tmp" in ou_tmp_path (fallback to state_path if >= 250B)
    movq  %r12, %rdi
    call  ouro_strlen
    movq  %rax, %r13
    cmpq  $250, %r13
    jae   .Loss_direct
    leaq  ou_tmp_path(%rip), %rdi
    movq  %r12, %rsi
    movq  %r13, %rdx
    call  ouro_memcpy
    leaq  ou_tmp_path(%rip), %rdi
    addq  %r13, %rdi
    leaq  ou_tmp_sfx(%rip), %rsi
    movq  $5, %rdx              # ".tmp\0"
    call  ouro_memcpy
    leaq  ou_tmp_path(%rip), %r13
    jmp   .Loss_open
.Loss_direct:
    movq  %r12, %r13

.Loss_open:
    movq  $SYS_OPEN, %rax
    movq  %r13, %rdi
    movq  $O_WR_CREAT_TRUNC, %rsi
    movq  $FILE_MODE_0644, %rdx
    syscall
    testq %rax, %rax
    js    .Loss_done
    movq  %rax, %rbx            # fd

    movq  $SYS_WRITE, %rax
    movq  %rbx, %rdi
    leaq  ou_snap_buf(%rip), %rsi
    movq  $SNAP_TOTAL_BYTES, %rdx
    syscall

    movq  $SYS_CLOSE, %rax
    movq  %rbx, %rdi
    syscall

    cmpq  %r12, %r13
    je    .Loss_log
    movq  $SYS_RENAME, %rax
    movq  %r13, %rdi
    movq  %r12, %rsi
    syscall

.Loss_log:
    leaq  ou_saved_1(%rip), %rdi
    call  ouro_print
    movq  $SNAP_TOTAL_BYTES, %rdi
    call  ouro_print_u64
    leaq  ou_saved_2(%rip), %rdi
    call  ouro_print
    movq  %r12, %rdi
    call  ouro_print
    leaq  ou_saved_3(%rip), %rdi
    call  ouro_print

.Loss_done:
    popq  %r13
    popq  %r12
    popq  %rbx
    ret

# ouro_state_load() -> rax = 1 if resumed, 0 if fresh start
# Loads snapshot and rebuilds all native JIT Archive concepts, Math Basis primitives,
# and hotplugs both `ouro_active_policy` and `ouro_active_solver`!
ouro_state_load:
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    movq  ou_state_path(%rip), %r12
    testq %r12, %r12
    jz    .Losl_fresh

    movq  $SYS_OPEN, %rax
    movq  %r12, %rdi
    movq  $O_RDONLY, %rsi
    xorq  %rdx, %rdx
    syscall
    testq %rax, %rax
    js    .Losl_fresh
    movq  %rax, %r13            # fd

    movq  $SYS_READ, %rax
    movq  %r13, %rdi
    leaq  ou_snap_buf(%rip), %rsi
    movq  $SNAP_TOTAL_BYTES, %rdx
    syscall
    movq  %rax, %r14            # bytes read

    movq  $SYS_CLOSE, %rax
    movq  %r13, %rdi
    syscall

    cmpq  $SNAP_TOTAL_BYTES, %r14
    jne   .Losl_fresh

    leaq  ou_snap_buf(%rip), %rbx
    cmpl  $SNAP_MAGIC, 0(%rbx)
    jne   .Losl_fresh
    cmpl  $SNAP_VERSION, 4(%rbx)
    jne   .Losl_fresh

    movq  8(%rbx), %rax
    movq  %rax, ou_rng_state(%rip)
    movq  16(%rbx), %rax
    movq  %rax, ou_total_gens(%rip)
    movq  24(%rbx), %rax
    movq  %rax, ou_total_evals(%rip)
    movq  32(%rbx), %rax
    movq  %rax, ou_hotplug_cnt(%rip)
    movq  40(%rbx), %rax
    cmpq  $MAX_ARCHIVE, %rax
    jbe   .Losl_ac_ok
    movq  $MAX_ARCHIVE, %rax
.Losl_ac_ok:
    movq  %rax, %r14            # saved_archive_cnt
    movq  48(%rbx), %rax
    movq  %rax, ou_max_depth(%rip)
    movq  56(%rbx), %rax
    movq  %rax, ou_nn_updates(%rip)
    movq  64(%rbx), %rax
    cmpq  $BASIS_SLOTS, %rax
    jbe   .Losl_bc_ok
    movq  $BASIS_SLOTS, %rax
.Losl_bc_ok:
    movq  %rax, %r13            # saved_basis_cnt
    movq  72(%rbx), %rax
    movq  %rax, ou_basis_promotions(%rip)
    movq  80(%rbx), %rax
    movq  %rax, ou_graph_rewrites(%rip)
    movq  88(%rbx), %rax
    movq  %rax, ou_graph_best_score(%rip)

    leaq  ou_graph_genome(%rip), %rdi
    leaq  96(%rbx), %rsi
    movq  $16, %rdx
    call  ouro_memcpy
    leaq  ou_prop_genome(%rip), %rdi
    leaq  112(%rbx), %rsi
    movq  $32, %rdx
    call  ouro_memcpy
    leaq  ou_solv_best(%rip), %rdi
    leaq  144(%rbx), %rsi
    movq  $32, %rdx
    call  ouro_memcpy
    leaq  ou_basis_gens(%rip), %rdi
    leaq  176(%rbx), %rsi
    movq  $128, %rdx
    call  ouro_memcpy
    leaq  ou_basis_depths(%rip), %rdi
    leaq  304(%rbx), %rsi
    movq  $32, %rdx
    call  ouro_memcpy
    leaq  ou_nn_w1(%rip), %rdi
    leaq  336(%rbx), %rsi
    movq  $512, %rdx
    call  ouro_memcpy
    leaq  ou_nn_w2(%rip), %rdi
    leaq  848(%rbx), %rsi
    movq  $1024, %rdx
    call  ouro_memcpy
    leaq  ou_archive_sigs(%rip), %rdi
    leaq  1872(%rbx), %rsi
    movq  $512, %rdx
    call  ouro_memcpy
    leaq  ou_archive_gens(%rip), %rdi
    leaq  2384(%rbx), %rsi
    movq  $2048, %rdx
    call  ouro_memcpy
    leaq  ou_archive_depths(%rip), %rdi
    leaq  4432(%rbx), %rsi
    movq  $512, %rdx
    call  ouro_memcpy

    # Rebuild Archive native JIT functions sequentially (0 -> r14-1) so OP_CALL chains resolve!
    movq  $0, ou_archive_cnt(%rip)
    movq  $0, ou_basis_cnt(%rip)
    xorq  %rbx, %rbx
.Losl_reb_arch:
    cmpq  %r14, %rbx
    jae   .Losl_reb_basis_init
    movq  %rbx, %rax
    shlq  $5, %rax
    leaq  ou_archive_gens(%rip), %rdi
    addq  %rax, %rdi
    call  ouro_jit_compile
    testq %rax, %rax
    jz    .Losl_reb_basis_init
    leaq  ou_archive_jits(%rip), %rcx
    movq  %rax, (%rcx,%rbx,8)
    leaq  ou_archive_fns(%rip), %rcx
    movq  %rdx, (%rcx,%rbx,8)
    incq  ou_archive_cnt(%rip)
    incq  %rbx
    jmp   .Losl_reb_arch

    # Rebuild dynamic Math Basis native JIT functions (0 -> r13-1)
.Losl_reb_basis_init:
    xorq  %rbx, %rbx
.Losl_reb_basis:
    cmpq  %r13, %rbx
    jae   .Losl_reb_hooks
    movq  %rbx, %rax
    shlq  $5, %rax
    leaq  ou_basis_gens(%rip), %rdi
    addq  %rax, %rdi
    call  ouro_jit_compile
    testq %rax, %rax
    jz    .Losl_reb_hooks
    leaq  ou_basis_jits(%rip), %rcx
    movq  %rax, (%rcx,%rbx,8)
    leaq  ou_basis_fns(%rip), %rcx
    movq  %rdx, (%rcx,%rbx,8)
    incq  ou_basis_cnt(%rip)
    incq  %rbx
    jmp   .Losl_reb_basis

.Losl_reb_hooks:
    # Hotplug restored computational graph into `ouro_active_policy`
    leaq  ou_graph_genome(%rip), %rdi
    call  ouro_install_policy_graph

    # Hotplug last mastered concept into `ouro_active_solver` if archive non-empty
    movq  ou_archive_cnt(%rip), %rax
    testq %rax, %rax
    jz    .Losl_log
    decq  %rax
    leaq  ou_archive_fns(%rip), %rcx
    movq  (%rcx,%rax,8), %rdx
    movq  %rdx, ou_cur_fn(%rip)
    movq  $0, ou_cur_jit_owned(%rip)
    leaq  ou_hook_slot(%rip), %rdi
    leaq  ouro_active_solver(%rip), %rsi
    call  hotplug_hook

.Losl_log:
    leaq  ou_resumed_1(%rip), %rdi
    call  ouro_print
    movq  %r12, %rdi
    call  ouro_print
    leaq  ou_resumed_2(%rip), %rdi
    call  ouro_print
    movq  ou_total_gens(%rip), %rdi
    call  ouro_print_u64
    leaq  ou_resumed_3(%rip), %rdi
    call  ouro_print
    movq  ou_archive_cnt(%rip), %rdi
    call  ouro_print_u64
    leaq  ou_resumed_4(%rip), %rdi
    call  ouro_print
    movq  ou_nn_updates(%rip), %rdi
    call  ouro_print_u64
    leaq  ou_resumed_5(%rip), %rdi
    call  ouro_print

    movq  $1, %rax
    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
    ret

.Losl_fresh:
    xorq  %rax, %rax
    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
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

    movq  %r14, %rdi
    leaq  ou_f_state(%rip), %rsi
    call  ouro_streq
    testq %rax, %rax
    jnz   .Lset_state

    movq  %r14, %rdi
    leaq  ou_f_save_s(%rip), %rsi
    call  ouro_streq
    testq %rax, %rax
    jnz   .Lset_save_s

    movq  %r14, %rdi
    leaq  ou_f_serve(%rip), %rsi
    call  ouro_streq
    testq %rax, %rax
    jnz   .Lset_serve

    incq  %rbx
    jmp   .Larg_l

.Lset_gens:
    incq  %rbx
    cmpq  %r12, %rbx
    jae   .Lrun_engine
    movq  (%r13,%rbx,8), %rdi
    call  ouro_parse_u64
    movq  %rax, ou_gens(%rip)   # 0 = infinite until SIGINT/SIGTERM!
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
    jmp   .Larg_next

.Lset_state:
    incq  %rbx
    cmpq  %r12, %rbx
    jae   .Lrun_engine
    movq  (%r13,%rbx,8), %rax
    movq  %rax, ou_state_path(%rip)
    jmp   .Larg_next

.Lset_save_s:
    incq  %rbx
    cmpq  %r12, %rbx
    jae   .Lrun_engine
    movq  (%r13,%rbx,8), %rdi
    call  ouro_parse_u64
    imulq $1000, %rax, %rax
    movq  %rax, ou_save_every_ms(%rip)
    jmp   .Larg_next

.Lset_serve:
    incq  %rbx
    cmpq  %r12, %rbx
    jae   .Lrun_engine
    movq  (%r13,%rbx,8), %rdi
    call  ouro_parse_u64
    movq  %rax, ou_serve_port(%rip)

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
    # Install graceful signal handlers (SIGINT / SIGTERM / SIGHUP)
    call  ouro_install_signals

    movq  $1, %rdi
    leaq  ou_banner(%rip), %rsi
    movq  $ou_banner_len, %rdx
    call  ouro_write

    # Try resuming from --state checkpoint; otherwise fresh init + initial policy graph hotplug
    call  ouro_state_load
    testq %rax, %rax
    jnz   .Lrun_timer
    call  ouro_nn_init
    call  ouro_graph_init
    leaq  ou_graph_genome(%rip), %rdi
    call  ouro_install_policy_graph

.Lrun_timer:
    # Start native pure-ASM non-blocking OpenResponses + Web Observer HTTP server if --serve PORT
    movq  ou_serve_port(%rip), %rdi
    testq %rdi, %rdi
    jz    .Lrun_timer_go
    call  ouro_http_init
.Lrun_timer_go:
    call  ouro_now_ms
    movq  %rax, %r15            # start_ms
    movq  %rax, ou_last_save_ms(%rip)

    # Main Adversarial Co-Evolution & Self-Modification Loop
    movq  $1, %r12              # local gen = 1
.Lgen_loop:
    cmpq  $0, ou_stop_requested(%rip)
    jne   .Lgen_sig_stop
    movq  ou_gens(%rip), %rax
    testq %rax, %rax
    jz    .Lgen_go              # gens == 0 -> continuous until signal!
    cmpq  %rax, %r12
    ja    .Lgen_summary
.Lgen_go:
    incq  ou_total_gens(%rip)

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
    cmpq  $0, ou_cur_jit_owned(%rip)
    je    .Lgen_install_hook
    movq  ou_cur_jit(%rip), %rdi
    testq %rdi, %rdi
    jz    .Lgen_install_hook
    call  jit_destroy
    movq  $0, ou_cur_jit_owned(%rip)

.Lgen_install_hook:
    popq  %rdx                  # new fn_ptr
    popq  %rax                  # new jit_buf
    movq  %rax, ou_cur_jit(%rip)
    movq  %rdx, ou_cur_fn(%rip)
    movq  $1, ou_cur_jit_owned(%rip)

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

    # Online REINFORCE update of the Pure-ASM Neural Policy Network!
    leaq  ou_solv_best(%rip), %rdi
    call  ouro_nn_update

    # Compute hierarchical bootstrap depth of winning genome
    leaq  ou_solv_best(%rip), %rdi
    call  ouro_genome_depth
    movq  %rax, %r13            # r13 = depth
    cmpq  ou_max_depth(%rip), %r13
    jbe   .Lgen_rec_arch
    movq  %r13, ou_max_depth(%rip)

.Lgen_rec_arch:
    # Record novel concept + permanent native JIT fn_ptr into Archive for OP_CALL bootstrap!
    movq  %rbx, %rdi
    call  ouro_sig_in_archive
    testq %rax, %rax
    jnz   .Lgen_print_hp
    movq  ou_archive_cnt(%rip), %rcx
    cmpq  $MAX_ARCHIVE, %rcx
    jae   .Lgen_print_hp
    leaq  ou_archive_sigs(%rip), %rdx
    movq  %rbx, (%rdx,%rcx,8)
    leaq  ou_archive_fns(%rip), %rdx
    movq  ou_cur_fn(%rip), %rax
    movq  %rax, (%rdx,%rcx,8)
    leaq  ou_archive_jits(%rip), %rdx
    movq  ou_cur_jit(%rip), %rax
    movq  %rax, (%rdx,%rcx,8)
    leaq  ou_archive_depths(%rip), %rdx
    movq  %r13, (%rdx,%rcx,8)
    movq  $0, ou_cur_jit_owned(%rip)    # Archive now owns this JIT page permanently!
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
    leaq  ou_gen_dep(%rip), %rdi
    call  ouro_print
    movq  %r13, %rdi
    call  ouro_print_u64
    leaq  ou_gen_nnw(%rip), %rdi
    call  ouro_print
    call  ouro_nn_wnorm
    movq  %rax, %rdi
    call  ouro_print_u64
    leaq  ou_gen_ver(%rip), %rdi
    call  ouro_print
    leaq  ou_solv_best(%rip), %rdi
    call  ouro_print_genome
    leaq  ou_nl(%rip), %rdi
    call  ouro_print

    # Dynamic Math Basis promotion: promote archived (permanently owned) depth >= 2 or every 4th concept!
    cmpq  $0, ou_cur_jit_owned(%rip)
    jne   .Lgen_next
    cmpq  $2, %r13
    jae   .Lgen_do_basis
    movq  ou_archive_cnt(%rip), %rax
    testq %rax, %rax
    jz    .Lgen_next
    andq  $3, %rax
    jnz   .Lgen_next
.Lgen_do_basis:
    leaq  ou_solv_best(%rip), %rdi
    movq  ou_cur_fn(%rip), %rsi
    movq  %r13, %rdx
    call  ouro_basis_promote
    jmp   .Lgen_next

.Lgen_unsolved:
    leaq  ou_gen_miss(%rip), %rdi
    call  ouro_print

.Lgen_next:
    # Meta-Evolution of Neural Computational Graph every 5 gens!
    movq  %r12, %rax
    xorq  %rdx, %rdx
    movq  $5, %rcx
    divq  %rcx
    testq %rdx, %rdx
    jnz   .Lgen_poll_http
    call  ouro_evolve_graph

.Lgen_poll_http:
    # Non-blocking poll of native OpenResponses + Web Observer HTTP server
    cmpq  $0, ou_serve_port(%rip)
    je    .Lgen_chk_save
    call  ouro_http_poll

.Lgen_chk_save:
    # Optional low-frequency periodic save (only if --save-every-s > 0; 0 = zero disk I/O during run)
    movq  ou_save_every_ms(%rip), %rax
    testq %rax, %rax
    jz    .Lgen_inc
    call  ouro_now_ms
    movq  %rax, %rcx
    subq  ou_last_save_ms(%rip), %rcx
    cmpq  ou_save_every_ms(%rip), %rcx
    jb    .Lgen_inc
    movq  %rax, ou_last_save_ms(%rip)
    call  ouro_state_save

.Lgen_inc:
    incq  %r12
    jmp   .Lgen_loop

.Lgen_sig_stop:
    leaq  ou_sig_msg(%rip), %rdi
    call  ouro_print

.Lgen_summary:
    # Atomic checkpoint save on exit/signal (if --state FILE was set)
    call  ouro_state_save

    # Close native HTTP server if running
    cmpq  $0, ou_serve_port(%rip)
    je    .Lsum_rest_solver
    call  ouro_http_close

.Lsum_rest_solver:
    # Restore BOTH .text hotplug slots & cleanly free all JIT buffers (zero leaks!)
    leaq  ou_hook_slot(%rip), %rdi
    call  hotplug_is_active
    testq %rax, %rax
    jz    .Lsum_rest_policy
    leaq  ou_hook_slot(%rip), %rdi
    call  hotplug_restore
.Lsum_rest_policy:
    leaq  ou_policy_hook_slot(%rip), %rdi
    call  hotplug_is_active
    testq %rax, %rax
    jz    .Lsum_free_pol
    leaq  ou_policy_hook_slot(%rip), %rdi
    call  hotplug_restore
.Lsum_free_pol:
    movq  ou_policy_jit(%rip), %rdi
    testq %rdi, %rdi
    jz    .Lsum_free_act
    call  jit_destroy
.Lsum_free_act:
    movq  ou_act_jit(%rip), %rdi
    testq %rdi, %rdi
    jz    .Lsum_free_cur
    call  jit_destroy
.Lsum_free_cur:
    cmpq  $0, ou_cur_jit_owned(%rip)
    je    .Lsum_free_basis
    movq  ou_cur_jit(%rip), %rdi
    testq %rdi, %rdi
    jz    .Lsum_free_basis
    call  jit_destroy
.Lsum_free_basis:
    xorq  %r12, %r12
.Lsum_fb_l:
    cmpq  $BASIS_SLOTS, %r12
    jae   .Lsum_free_arch
    leaq  ou_basis_jits(%rip), %rax
    movq  (%rax,%r12,8), %rdi
    testq %rdi, %rdi
    jz    .Lsum_fb_n
    call  jit_destroy
.Lsum_fb_n:
    incq  %r12
    jmp   .Lsum_fb_l
.Lsum_free_arch:
    xorq  %r12, %r12
.Lsum_fa_l:
    cmpq  ou_archive_cnt(%rip), %r12
    jae   .Lsum_print
    leaq  ou_archive_jits(%rip), %rax
    movq  (%rax,%r12,8), %rdi
    testq %rdi, %rdi
    jz    .Lsum_fa_n
    call  jit_destroy
.Lsum_fa_n:
    incq  %r12
    jmp   .Lsum_fa_l

.Lsum_print:
    call  ouro_now_ms
    subq  %r15, %rax
    movq  %rax, %r14            # elapsed_ms

    leaq  ou_sum_1(%rip), %rdi
    call  ouro_print
    movq  ou_total_gens(%rip), %rdi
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
    movq  ou_basis_cnt(%rip), %rdi
    call  ouro_print_u64
    leaq  ou_sum_5(%rip), %rdi
    call  ouro_print
    movq  ou_graph_rewrites(%rip), %rdi
    call  ouro_print_u64
    leaq  ou_sum_6(%rip), %rdi
    call  ouro_print
    movq  ou_max_depth(%rip), %rdi
    call  ouro_print_u64
    leaq  ou_sum_7(%rip), %rdi
    call  ouro_print
    movq  ou_nn_updates(%rip), %rdi
    call  ouro_print_u64
    leaq  ou_sum_8(%rip), %rdi
    call  ouro_print
    movq  ou_total_evals(%rip), %rdi
    call  ouro_print_u64
    leaq  ou_sum_9(%rip), %rdi
    call  ouro_print
    movq  %r14, %rdi
    call  ouro_print_u64
    leaq  ou_sum_10(%rip), %rdi
    call  ouro_print

.Lexit_ok:
    movq  $SYS_EXIT, %rax
    xorq  %rdi, %rdi
    syscall
