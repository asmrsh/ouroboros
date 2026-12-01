#!/usr/bin/env bash
set -euo pipefail

# 1. Version check
./build/ouroboros --version | grep -q "ouroboros 0.1.0"

# 2. Run 20 generations of self-modifying adversarial RL on CPU
out=$(./build/ouroboros --gens 20 --seed 1337)
echo "$out"

# Verify live JIT compilation + hotplug .text self-modification actually succeeded!
echo "$out" | grep -q "HOTPLUG #1"
echo "$out" | grep -q "verified=OK"
echo "$out" | grep -q "Summary: gens=20"

echo "ouroboros self-modifying adversarial RL tests passed!"
