# gpu/ouro_gpu.s — 100% Pure x86_64 GAS CUDA Driver API Worker (ZERO C code!)
# Embeds gpu/ouro_kernel.ptx via .incbin, initializes NVIDIA RTX 4060 via libcuda.so.1,
# and evaluates 4096-genome batches over raw binary stdin/stdout pipes.

.equ SYS_READ,       0
.equ SYS_WRITE,      1
.equ BATCH_N,        4096
.equ GENOMES_BYTES,  131072     # 4096 * 32
.equ PROBES_BYTES,   64         # 8 * 8
.equ TARGETS_BYTES,  64         # 8 * 8
.equ LOSSES_BYTES,   16384      # 4096 * 4
.equ REQ_BYTES,      131200     # 64 + 64 + 131072

.section .rodata
fn_name:     .asciz "ouro_gpu_eval_pop"
ptx_blob:
.incbin "gpu/ouro_kernel.ptx"
.byte 0                         # NUL terminator for cuModuleLoadData

.section .bss
.align 16
cu_dev:      .skip 8
cu_ctx:      .skip 8
cu_mod:      .skip 8
cu_fn:       .skip 8
d_genomes:   .skip 8
d_probes:    .skip 8
d_targets:   .skip 8
d_losses:    .skip 8
h_count:     .skip 8
h_probes:    .skip 64
h_targets:   .skip 64
h_genomes:   .skip 131072
h_losses:    .skip 16384
k_params:    .skip 48           # 5 pointers to kernel arguments

.section .text

# read_exact(rdi=fd, rsi=buf, rdx=len) -> rax = 0 ok, -1 eof/err
read_exact:
    pushq %r12
    pushq %r13
    pushq %r14
    movq  %rdi, %r12
    movq  %rsi, %r13
    movq  %rdx, %r14
    xorq  %rcx, %rcx
.Lre_l:
    cmpq  %r14, %rcx
    jae   .Lre_ok
    pushq %rcx
    movq  $SYS_READ, %rax
    movq  %r12, %rdi
    leaq  (%r13,%rcx,1), %rsi
    movq  %r14, %rdx
    subq  %rcx, %rdx
    syscall
    popq  %rcx
    cmpq  $0, %rax
    jle   .Lre_err
    addq  %rax, %rcx
    jmp   .Lre_l
.Lre_ok:
    xorq  %rax, %rax
    jmp   .Lre_d
.Lre_err:
    movq  $-1, %rax
.Lre_d:
    popq  %r14
    popq  %r13
    popq  %r12
    ret

# write_exact(rdi=fd, rsi=buf, rdx=len) -> rax = 0 ok, -1 err
write_exact:
    pushq %r12
    pushq %r13
    pushq %r14
    movq  %rdi, %r12
    movq  %rsi, %r13
    movq  %rdx, %r14
    xorq  %rcx, %rcx
.Lwe_l:
    cmpq  %r14, %rcx
    jae   .Lwe_ok
    pushq %rcx
    movq  $SYS_WRITE, %rax
    movq  %r12, %rdi
    leaq  (%r13,%rcx,1), %rsi
    movq  %r14, %rdx
    subq  %rcx, %rdx
    syscall
    popq  %rcx
    cmpq  $0, %rax
    jle   .Lwe_err
    addq  %rax, %rcx
    jmp   .Lwe_l
.Lwe_ok:
    xorq  %rax, %rax
    jmp   .Lwe_d
.Lwe_err:
    movq  $-1, %rax
.Lwe_d:
    popq  %r14
    popq  %r13
    popq  %r12
    ret

.globl main
main:
    pushq %rbp
    movq  %rsp, %rbp
    subq  $48, %rsp             # extra stack args for cuLaunchKernel (11 args!)

    # 1. cuInit(0)
    xorq  %rdi, %rdi
    call  cuInit@PLT
    testl %eax, %eax
    jnz   .Lfail

    # 2. cuDeviceGet(&cu_dev, 0)
    leaq  cu_dev(%rip), %rdi
    xorq  %rsi, %rsi
    call  cuDeviceGet@PLT
    testl %eax, %eax
    jnz   .Lfail

    # 3. cuCtxCreate_v2(&cu_ctx, 0, cu_dev)
    leaq  cu_ctx(%rip), %rdi
    xorq  %rsi, %rsi
    movl  cu_dev(%rip), %edx
    call  cuCtxCreate_v2@PLT
    testl %eax, %eax
    jnz   .Lfail

    # 4. cuModuleLoadData(&cu_mod, ptx_blob)
    leaq  cu_mod(%rip), %rdi
    leaq  ptx_blob(%rip), %rsi
    call  cuModuleLoadData@PLT
    testl %eax, %eax
    jnz   .Lfail

    # 5. cuModuleGetFunction(&cu_fn, cu_mod, "ouro_gpu_eval_pop")
    leaq  cu_fn(%rip), %rdi
    movq  cu_mod(%rip), %rsi
    leaq  fn_name(%rip), %rdx
    call  cuModuleGetFunction@PLT
    testl %eax, %eax
    jnz   .Lfail

    # 6. Allocate VRAM buffers
    leaq  d_genomes(%rip), %rdi
    movq  $GENOMES_BYTES, %rsi
    call  cuMemAlloc_v2@PLT
    testl %eax, %eax
    jnz   .Lfail

    leaq  d_probes(%rip), %rdi
    movq  $PROBES_BYTES, %rsi
    call  cuMemAlloc_v2@PLT
    testl %eax, %eax
    jnz   .Lfail

    leaq  d_targets(%rip), %rdi
    movq  $TARGETS_BYTES, %rsi
    call  cuMemAlloc_v2@PLT
    testl %eax, %eax
    jnz   .Lfail

    leaq  d_losses(%rip), %rdi
    movq  $LOSSES_BYTES, %rsi
    call  cuMemAlloc_v2@PLT
    testl %eax, %eax
    jnz   .Lfail

    # Prepare static kernel parameter pointer array
    movl  $BATCH_N, h_count(%rip)
    leaq  d_genomes(%rip), %rax
    movq  %rax, k_params+0(%rip)
    leaq  d_probes(%rip), %rax
    movq  %rax, k_params+8(%rip)
    leaq  d_targets(%rip), %rax
    movq  %rax, k_params+16(%rip)
    leaq  d_losses(%rip), %rax
    movq  %rax, k_params+24(%rip)
    leaq  h_count(%rip), %rax
    movq  %rax, k_params+32(%rip)

    # Signal ready to parent: write 4-byte magic "GPU!" to stdout
    movl  $0x21555047, 0(%rsp)
    movq  $1, %rdi
    movq  %rsp, %rsi
    movq  $4, %rdx
    call  write_exact
    testq %rax, %rax
    jnz   .Lexit_ok

    # Main batch-processing loop: read [probes(64B) | targets(64B) | genomes(131072B)] from stdin
.Lbatch_loop:
    xorq  %rdi, %rdi
    leaq  h_probes(%rip), %rsi
    movq  $REQ_BYTES, %rdx
    call  read_exact
    testq %rax, %rax
    jnz   .Lexit_ok

    # Upload probes, targets, genomes to RTX 4060 VRAM
    movq  d_probes(%rip), %rdi
    leaq  h_probes(%rip), %rsi
    movq  $PROBES_BYTES, %rdx
    call  cuMemcpyHtoD_v2@PLT

    movq  d_targets(%rip), %rdi
    leaq  h_targets(%rip), %rsi
    movq  $TARGETS_BYTES, %rdx
    call  cuMemcpyHtoD_v2@PLT

    movq  d_genomes(%rip), %rdi
    leaq  h_genomes(%rip), %rsi
    movq  $GENOMES_BYTES, %rdx
    call  cuMemcpyHtoD_v2@PLT

    # Launch 16 blocks x 256 threads = 4096 parallel CUDA threads!
    # cuLaunchKernel(fn, 16, 1, 1, 256, 1, 1, 0, 0, k_params, 0)
    movq  cu_fn(%rip), %rdi
    movl  $16, %esi             # gridDimX
    movl  $1, %edx              # gridDimY
    movl  $1, %ecx              # gridDimZ
    movl  $256, %r8d            # blockDimX
    movl  $1, %r9d              # blockDimY
    movq  $1, 0(%rsp)           # blockDimZ
    movq  $0, 8(%rsp)           # sharedMemBytes
    movq  $0, 16(%rsp)          # hStream
    leaq  k_params(%rip), %rax
    movq  %rax, 24(%rsp)        # kernelParams
    movq  $0, 32(%rsp)          # extra
    call  cuLaunchKernel@PLT
    testl %eax, %eax
    jnz   .Lfail

    call  cuCtxSynchronize@PLT

    # Copy 4096 losses back to host
    leaq  h_losses(%rip), %rdi
    movq  d_losses(%rip), %rsi
    movq  $LOSSES_BYTES, %rdx
    call  cuMemcpyDtoH_v2@PLT

    # Write 16384 bytes of losses to stdout
    movq  $1, %rdi
    leaq  h_losses(%rip), %rsi
    movq  $LOSSES_BYTES, %rdx
    call  write_exact
    testq %rax, %rax
    jnz   .Lexit_ok
    jmp   .Lbatch_loop

.Lexit_ok:
    xorl  %eax, %eax
    addq  $48, %rsp
    popq  %rbp
    ret

.Lfail:
    movl  $1, %eax
    addq  $48, %rsp
    popq  %rbp
    ret
