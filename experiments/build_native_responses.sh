#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 || $# > 2 )); then
    printf 'Usage: bash experiments/build_native_responses.sh PATH_TO_LLM_ASM [OUTPUT]\n' >&2
    exit 2
fi
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
llm=$(realpath -- "$1")
output=$(realpath -m -- "${2:-$root/build/ouroboros-transformer}")
if ! nasm=$(command -v "${NASM:-nasm}"); then
    printf 'Install NASM or pass its executable in NASM.\n' >&2
    exit 2
fi
nasm=$(realpath -- "$nasm")
cd -- "$root"
if [[ ! -f .asmr/lib/libhotplug.a || ! -f .asmr/lib/libjit.a ]]; then
    asmr sync
fi
mkdir -p build "$(dirname -- "$output")"
work=$(mktemp -d "$root/build/.native-responses.XXXXXXXX")
clean() {
    find "$work" -maxdepth 1 -type f -delete
    rmdir -- "$work"
}
trap clean EXIT
objects=()
for source in src/*.s; do
    object="$work/${source##*/}.o"
    as --fatal-warnings -I include -I .asmr/include "$source" -o "$object"
    objects+=("$object")
done
for name in syscalls math matmul threads tokenizer pretok transformer; do
    object="$work/$name.o"
    "$nasm" -f elf64 -I "$llm/shared/" -DFAST_Q8=1 -DAVX1=0 "$llm/shared/$name.asm" -o "$object"
    objects+=("$object")
done
backend_defines=()
wrappers=(--wrap=matmul_q8_0_range_any)
# llm.asm's paired-attention kernel is optional across compatible checkouts.
if nm --defined-only "$work/transformer.o" | awk '$3 == "ga_pair" { found = 1 } END { exit !found }'; then
    objcopy --globalize-symbol=ga_pair "$work/transformer.o"
    backend_defines+=(-DOURO_PAIRED_ATTENTION=1)
    wrappers+=(--wrap=tp_gqa_attn)
fi
for name in transformer_backend transformer_prompt transformer_tools transformer_q8_vnni transformer_live transformer_live_state; do
    object="$work/$name.o"
    (cd -- "$work" && "$nasm" -f elf64 -I "$root/include/" -I "$llm/shared/" -I "$llm/" -DFAST_Q8=1 -DAVX1=0 \
        "${backend_defines[@]}" "$root/src/$name.asm" -o "$object")
    objects+=("$object")
done
ld -z noexecstack "${wrappers[@]}" -o "$work/ouroboros-transformer" "${objects[@]}" \
    .asmr/lib/libhotplug.a .asmr/lib/libjit.a
mv -T -- "$work/ouroboros-transformer" "$output"
printf '%s\n' "$output"
