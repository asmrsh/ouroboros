#!/usr/bin/env bash
set -euo pipefail
mkdir -p build
as gpu/ouro_gpu.s -o build/ouro_gpu.o
gcc -no-pie build/ouro_gpu.o -lcuda -o build/ouroboros-gpu
echo "✓ Built pure-assembly RTX 4060 PTX GPU worker -> build/ouroboros-gpu"
