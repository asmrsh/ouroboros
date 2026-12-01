# `ouroboros`

**Self-Modifying Pure x86_64 Assembly Adversarial RL & Open-Ended Machine-Code Bootstrap Engine**

- **100% Pure x86_64 Linux GAS Assembly** — zero libc, zero C, zero Rust, powered by [`hotplug`](https://github.com/asmrsh/hotplug) + [`jit`](https://github.com/asmrsh/jit)
- **Zero Pre-Assumed Math** — starts from an all-`NOP` identity seed and discovers compositional register-machine programs autonomously
- **True Live `.text` Self-Modification** — compiles mastered genomes to native x86_64 W^X machine code via `jit`, then calls `hotplug_hook(ouro_active_solver, jit_fn)` to rewrite its own executable `.text` entry point in-place and immediately verifies it live
- **~4,000,000 program evaluations/sec** on a single CPU core (~13 ms for 30 generations / 50,911 evals)

## Architecture

1. **Universal Micro-Genome (UMG)**: 8 × 32-bit register-machine instructions (`op[0:3]`, `dst[8:9]`, `src[16:17]`, `imm[24:31]`) over 4 × 64-bit registers (`r0..r3`) and 15 bit/register primitives (`NOP, MOV, XOR, AND, OR, ADD, SUB, NOT, SHL, SHR, XOR_IMM, ADD_IMM, ROR, MUL, MAX`).
2. **Proposer (出题者 — `ouro_propose`)**: Seeds candidates from the **Discovered Concept Archive** (open-ended bootstrap), mutates them, rejects trivial constant functions, evaluates them against the **live hotplugged `ouro_active_solver`**, and maximizes **Zone of Proximal Development (ZPD) + FNV-1a Novelty** reward.
3. **Solver (解题者 — `ouro_solve`)**: Runs `(1+256)` evolutionary RL with `popcntq` bitwise Hamming loss and Archive recombination to synthesize a program matching all 8 probes (`loss == 0`).
4. **Live Self-Modification (`ouro_jit_compile` + `hotplug_hook`)**: Emits native x86_64 machine code into a `jit` W^X page, patches `ouro_active_solver` in `.text` via `hotplug_hook`, verifies all 8 probes by calling `ouro_active_solver` directly, and appends the newly discovered concept to the Archive.

## Quick Start

```sh
# Run directly via asmr
asmr x ouroboros --gens 30 --seed 42

# Or build & test from source
asmr sync
asmr build
asmr test
./build/ouroboros --gens 30 --seed 42
```

### Sample Output

```text
=== ouroboros v0.1.0 | pure x86_64 self-modifying adversarial RL (CPU) ===
[gen 1] zpd=455 sig=0x4057c120 | loss=0 steps=6 | HOTPLUG #1 jit=27B verified=OK | AND XOR SHL XOR SHR
[gen 2] zpd=455 sig=0x5f4e0e3d | loss=0 steps=7 | HOTPLUG #2 jit=28B verified=OK | AND SHL SHL XOR SHR
[gen 4] zpd=456 sig=0x4e62fd2d | loss=2 steps=40 | Frontier (unsolved)
[gen 10] zpd=456 sig=0x0ea2916e | loss=0 steps=5 | HOTPLUG #9 jit=48B verified=OK | AND MAX SHL XOR MOV SHR ADI ADI
[gen 28] zpd=456 sig=0x92b44550 | loss=0 steps=1 | HOTPLUG #26 jit=45B verified=OK | AND MAX SHL XOR MOV SHR ADI ROR
=== Summary: gens=30 hotplug_rewrites=28 concepts=28 evals=50911 elapsed=13 ms ===
```

> Experimental pure-PTX (`gpu/ouro_kernel.ptx`) and Vulkan compute (`gpu/ouro_vk.comp`) kernels are included in `gpu/` for future GPU scaling; the default build and tests run purely on CPU with zero external runtime dependencies.

