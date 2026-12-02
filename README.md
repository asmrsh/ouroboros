# `ouroboros`

**Self-Modifying Pure x86_64 Assembly Computational-Graph & Math-Basis Meta-Bootstrap Agent with Native OpenResponses Protocol**

- **100% Pure x86_64 Linux GAS Assembly** — zero libc, zero C, zero runtime dependencies, powered by [`hotplug`](https://github.com/asmrsh/hotplug) + [`jit`](https://github.com/asmrsh/jit)
- **Dual `.text` Self-Modification (`hotplug_hook`)**:
  1. `ouro_active_solver` — rewrites its own native x86_64 solver entry point on every mastered concept
  2. `ouro_active_policy` — compiles and hotplugs its own **neural computational graph** (activation operator: `ReLU / Abs / Quad / XorFold / PopGate / BasisB`, skip/gating topology: `Serial / SkipAdd / SkipSub / SkipGate`, and layer shifts) directly in `.text` every 5 generations
- **Dynamic Mathematical Basis (`B0..B3`)**: Automatically promotes high-depth native JIT concepts into reusable mathematical basis primitives (`BAS` opcode), recursively composing **depth-7+** native x86_64 machine-code chains
- **Native OpenResponses Protocol (`POST /v1/responses`) + Live Web Observer (`GET /`)**: Built-in non-blocking pure-ASM Linux TCP/HTTP server (`--serve PORT`) so external agents and humans can inspect live evolution, evaluate inputs directly against the live `.text`-hotplugged `ouro_active_solver`, and trigger graceful shutdowns
- **Hard Memory Cap & Zero Disk Wear**: ~**332 KB `VmRSS`** hard ceiling even during infinite `--gens 0` evolution, **0 disk writes during training**, and async-signal-safe (`SIGINT`/`SIGTERM`/`SIGHUP`) **4,944-byte atomic checkpointing** (`<state>.tmp` + `rename()`)

## Quick Start

```sh
# Run directly via asmr
asmr x ouroboros --gens 40 --seed 42

# Continuous evolution + live Web Observer + native OpenResponses API + atomic checkpoint
./build/ouroboros --gens 0 --serve 8765 --state brain.ouro
```

Open `http://127.0.0.1:8765` in a browser for the live Web Observer dashboard, or call the native **OpenResponses** endpoint from any agent:

```sh
curl -s -X POST http://127.0.0.1:8765/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"ouroboros-0.3.0","input":"eval 42"}'
```

Supported OpenResponses `input` commands:
- `eval <N>` — executes the live self-modified `.text` `ouro_active_solver(N)` native machine code and returns the result + active graph/basis metadata
- `status` — returns live generation, hotplug count, active computational graph, math basis count, max compositional depth, and live JIT probe
- `stop` — schedules a graceful shutdown that atomically flushes the 4,944-byte `.ouro` checkpoint before exiting

## CLI Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--gens N` | `30` | Generations to run (`0` = infinite continuous evolution) |
| `--seed N` | `42` | Initial xorshift64* PRNG seed |
| `--state FILE` | *(none)* | Atomic 4,944-byte checkpoint file (auto-resumes if present, auto-saves on exit/`SIGINT`/`SIGTERM`/`SIGHUP`) |
| `--save-every-s S` | `0` | Optional periodic checkpoint interval in seconds (`0` = zero mid-run disk I/O) |
| `--serve PORT` | `0` | Start native pure-ASM OpenResponses (`POST /v1/responses`) & Web Observer (`GET /`, `GET /api/state`) server |

## Sample Run (`v0.3.0`)

```text
=== ouroboros v0.3.0 | pure x86_64 self-modifying graph + math-basis + OpenResponses ===
  [basis] PROMOTE B0 (depth=2 total_promotions=1)
  [meta] GRAPH_HOTPLUG #1 jit=67B act=PopGate  skip=Serial   shift=6/6 score=2864->2974
  [meta] GRAPH_HOTPLUG #4 jit=69B act=PopGate  skip=SkipSub  shift=5/7 score=3155->3276
[gen 70] zpd=456 sig=0x94d03bbd | loss=0 steps=0 | HOTPLUG #60 jit=113B depth=6 nn_w=14059 verified=OK | AND MUL SHL ROR ADD ADI BAS BAS
[state] saved 4944 bytes -> brain.ouro (atomic)
=== Summary: gens=483 hotplug_rewrites=359 concepts=64 basis=4 graph_rewrites=15 max_depth=7 nn_updates=359 evals=2081013 elapsed=539 ms ===
```

> Experimental pure-PTX (`gpu/ouro_kernel.ptx`) and Vulkan compute (`gpu/ouro_vk.comp`) kernels are included in `gpu/` for future GPU scaling; the default build and tests run purely on CPU with zero external runtime dependencies.

## Documentation

[Project documentation](https://asmrsh.github.io/ouroboros/) is generated from the package manifest and assembly source. Run `asmr docs` to open the same reference locally.
