#!/usr/bin/env bash
set -euo pipefail

# 1. Version check
./build/ouroboros --version | grep -q "ouroboros 0.2.0"

# 2. Run 30 generations of neural-guided self-modifying adversarial RL on CPU
out=$(./build/ouroboros --gens 30 --seed 42)
echo "$out"

# Verify live JIT compilation, hotplug .text self-modification, neural policy updates, and hierarchical OP_CALL bootstrap!
echo "$out" | grep -q "HOTPLUG #1"
echo "$out" | grep -q "verified=OK"
echo "$out" | grep -q "depth=2"
echo "$out" | grep -q "CAL "
echo "$out" | grep -q "nn_updates="
echo "$out" | grep -q "Summary: gens=30"

echo "ouroboros v0.2.0 neural-guided self-modifying RL tests passed!"
