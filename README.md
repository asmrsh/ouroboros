# `ouroboros`

**Self-Modifying Pure x86_64 Assembly Neural-Guided Adversarial RL & Hierarchical JIT Bootstrap Engine**

- **100% Pure x86_64 Linux GAS Assembly** — zero libc, zero C, zero float, powered by [`hotplug`](https://github.com/asmrsh/hotplug) + [`jit`](https://github.com/asmrsh/jit)
- **Built-In Pure-ASM 2-Layer Neural Policy Network** — fixed-point `int32` MLP (`8 -> 16 ReLU -> 16 opcode logits`) trained online via REINFORCE policy gradients on every mastered concept
- **Hierarchical Native JIT Bootstrap (`OP_CALL` / `CAL`)** — every discovered concept stays live as a native x86_64 JIT function pointer in the Archive; later generations invoke earlier native JIT concepts directly via `movabs $fn_ptr, %r11; call *%r11` (nested native machine-code composition!)
- **True Live `.text` Self-Modification** — patches its own `ouro_active_solver` entry point in `.text` via `hotplug_hook` and immediately verifies all 8 sensory probes live
- **~3,100,000 program evaluations/sec** on a single CPU core (~16 ms for 30 generations / 50,044 evals + 28 neural updates + 28 live `.text` hotplugs)

## Architecture

1. **Universal Micro-Genome (UMG)**: 8 × 32-bit register-machine instructions (`op[0:3]`, `dst[8:9]`, `src[16:17]`, `imm[24:31]`) over 4 × 64-bit registers (`r0..r3`) and 16 opcodes (`NOP, MOV, XOR, AND, OR, ADD, SUB, NOT, SHL, SHR, XOR_IMM, ADD_IMM, ROR, MUL, MAX, CAL`).
2. **Pure-ASM Neural Policy Network (`ouro_nn_*`)**: Extracts an 8-dimensional bit-level sensory feature vector from the Proposer's target probes (popcount density, avalanche deltas, parity, sign bits, monotonicity, small-value density, bias), runs a 2-layer ReLU MLP (`W1[8×16]`, `W2[16×16]`) to sample opcode probabilities, and performs online REINFORCE + Hebbian weight updates upon mastery.
3. **Adversarial Co-Evolution (`ouro_propose` vs `ouro_solve`)**: Proposer maximizes Zone of Proximal Development (ZPD) + FNV-1a Novelty against the live self-modified `ouro_active_solver`; Solver combines Neural-Policy-Guided mutations (50%) with uniform exploration (50%) and Archive recombination.
4. **Live Self-Modification & Concept Bootstrap (`ouro_jit_compile` + `hotplug_hook`)**: Compiles mastered genomes (including nested `CAL` calls to previous native JIT functions) into W^X x86_64 machine code, rewrites `ouro_active_solver` in `.text` in-place via `hotplug_hook`, verifies all 8 probes live, and archives the native function pointer for deeper compositional depth (`depth=2+`).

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

### Sample Output (`v0.2.0`)

```text
=== ouroboros v0.2.0 | pure x86_64 neural-guided self-modifying RL (CPU) ===
[gen 1] zpd=456 sig=0x8f341bb4 | loss=0 steps=3 | HOTPLUG #1 jit=25B depth=1 nn_w=2029 verified=OK | SHL OR  ROR MUL
[gen 4] zpd=456 sig=0x4057c120 | loss=0 steps=5 | HOTPLUG #4 jit=67B depth=2 nn_w=2328 verified=OK | ROR CAL SHL SHR AND ADD
[gen 15] zpd=454 sig=0x40b149e3 | loss=0 steps=3 | HOTPLUG #15 jit=74B depth=2 nn_w=3864 verified=OK | MUL ADI CAL SHL SHR AND ADD
[gen 22] zpd=456 sig=0x1d53dda3 | loss=0 steps=1 | HOTPLUG #22 jit=71B depth=2 nn_w=5096 verified=OK | ROR CAL XOI NOT SHL SHR
=== Summary: gens=30 hotplug_rewrites=28 concepts=28 max_depth=2 nn_updates=28 evals=50044 elapsed=16 ms ===
```

> Experimental pure-PTX (`gpu/ouro_kernel.ptx`) and Vulkan compute (`gpu/ouro_vk.comp`) kernels are included in `gpu/` for future GPU scaling; the default build and tests run purely on CPU with zero external runtime dependencies.

