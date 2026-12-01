#!/usr/bin/env bash
set -euo pipefail

# 1. Version check
./build/ouroboros --version | grep -q "ouroboros 0.3.0"

# 2. Run 40 generations with atomic state checkpointing
STATE_FILE="/tmp/ouro_test_$$.ouro"
rm -f "$STATE_FILE" "${STATE_FILE}.tmp"
out=$(./build/ouroboros --gens 40 --seed 42 --state "$STATE_FILE")
echo "$out"

# Verify live JIT compilation, hotplug .text self-modification (solver + computational graph),
# dynamic math basis promotion, hierarchical CAL/BAS composition, and atomic checkpoint save!
echo "$out" | grep -q "HOTPLUG #1"
echo "$out" | grep -q "GRAPH_HOTPLUG #1"
echo "$out" | grep -q "PROMOTE B0"
echo "$out" | grep -q "verified=OK"
echo "$out" | grep -q "BAS "
echo "$out" | grep -q "saved 4944 bytes"
echo "$out" | grep -q "Summary: gens=40"
test -f "$STATE_FILE"

# 3. Resume from checkpoint and evolve 10 more generations
out2=$(./build/ouroboros --gens 10 --seed 99 --state "$STATE_FILE")
echo "$out2"
echo "$out2" | grep -q "resumed from $STATE_FILE (gen=40"
echo "$out2" | grep -q "Summary: gens=50"

# 4. Native OpenResponses HTTP + Web Observer + graceful stop test
PORT=18766
./build/ouroboros --gens 0 --seed 42 --serve "$PORT" --state "$STATE_FILE" > /tmp/ouro_srv_$$.log 2>&1 &
SRV_PID=$!
sleep 0.35

state_json=$(curl -fsS "http://127.0.0.1:${PORT}/api/state")
echo "$state_json" | grep -q '"protocol":"openresponses"'
echo "$state_json" | grep -q '"disk_writes_during_run":0'

or_eval=$(curl -fsS -X POST "http://127.0.0.1:${PORT}/v1/responses" \
  -H 'Content-Type: application/json' \
  -d '{"model":"ouroboros-0.3.0","input":"eval 42"}')
echo "$or_eval" | grep -q '"object":"response"'
echo "$or_eval" | grep -q '"status":"completed"'
echo "$or_eval" | grep -q 'ouro_active_solver(42) ='

curl -fsS "http://127.0.0.1:${PORT}/" | grep -q "Ouroboros v0.3.0"

or_stop=$(curl -fsS -X POST "http://127.0.0.1:${PORT}/v1/responses" \
  -H 'Content-Type: application/json' \
  -d '{"model":"ouroboros-0.3.0","input":"stop"}')
echo "$or_stop" | grep -q 'Graceful shutdown scheduled'
wait "$SRV_PID" || true

rm -f "$STATE_FILE" "${STATE_FILE}.tmp" /tmp/ouro_srv_$$.log
echo "ouroboros v0.3.0 full self-modifying graph + basis + checkpoint + OpenResponses tests passed!"
