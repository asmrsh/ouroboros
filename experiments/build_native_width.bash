#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 || $# > 2 )) || [[ ! $1 =~ ^[1-9][0-9]{0,2}$ ]] ||
  [[ $# == 2 && $2 != --code-bytes && $2 != --utf8-bytes ]]; then
  printf 'Usage: bash experiments/build_native_width.bash EVEN_WIDTH [--code-bytes|--utf8-bytes]\n' >&2
  exit 2
fi
width=$1
if (( width < 2 || width > 256 || width % 2 )); then
  printf 'The width must be even and between 2 and 256.\n' >&2
  exit 2
fi

cd "$(dirname "$0")/.."
out="build/native-width-$width"
code=0
utf8=0
scalar=${OURO_FORCE_SCALAR:-0}
if [[ $scalar != 0 && $scalar != 1 ]]; then
  printf 'OURO_FORCE_SCALAR must be 0 or 1.\n' >&2
  exit 2
fi
case "${2:-}" in
  --code-bytes) out+="-code"; code=1 ;;
  --utf8-bytes) out+="-utf8"; code=1; utf8=1 ;;
esac
if (( scalar )); then
  out+="-scalar"
fi
mkdir -p "$out"
work=$(mktemp -d "$out/.build.XXXXXX")
trap 'rm -f -- "$work"/*.o "$work/ouroboros"; rmdir -- "$work"' EXIT
objects=()
for source in src/*.s; do
  object="$work/${source##*/}.o"
  as --64 --fatal-warnings --defsym "OURO_MIND_WIDTH=$width" --defsym "OURO_MIND_CODE=$code" \
    --defsym "OURO_MIND_UTF8=$utf8" --defsym "OURO_FORCE_SCALAR=$scalar" \
    -I include -I .asmr/include "$source" -o "$object"
  objects+=("$object")
done
ld -m elf_x86_64 -static -z noexecstack -o "$work/ouroboros" "${objects[@]}" \
  --start-group .asmr/lib/libhotplug.a .asmr/lib/libjit.a --end-group
mv -f -- "$work/ouroboros" "$out/ouroboros"
printf '%s\n' "$out/ouroboros"
