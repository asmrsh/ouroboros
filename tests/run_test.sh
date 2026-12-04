#!/usr/bin/env bash
set -euo pipefail

# 1. Version check
./build/ouroboros --version | grep -q "ouroboros 0.4.0"

# 2. Run 80 generations with atomic state checkpointing
STATE_FILE="/tmp/ouro_test_$$.ouro"
rm -f "$STATE_FILE" "${STATE_FILE}.tmp"
out=$(./build/ouroboros --gens 80 --seed 42 --state "$STATE_FILE")
echo "$out" | grep -E "mind:|FIXED-POINT|HOTPLUG #1 |GRAPH_HOTPLUG #1 |PROMOTE B0|saved 17568|Summary:"

# Verify live JIT compilation, hotplug .text self-modification (solver + computational graph),
# dynamic math basis promotion, Quine self-decompile fixed-point, learnable speech+tools, and checkpoint save!
echo "$out" | grep -q "HOTPLUG #1"
echo "$out" | grep -q "GRAPH_HOTPLUG #1"
echo "$out" | grep -q "PROMOTE B0"
echo "$out" | grep -q "FIXED-POINT 100%"
echo "$out" | grep -q 'add 7 5 -> \[tool:math_add  \] "sum=12"'
echo "$out" | grep -q 'eval 42 -> \[tool:jit_eval  \] "jit='
echo "$out" | grep -q 'status -> \[tool:introspect\] "gen=80"'
echo "$out" | grep -q "saved 17568 bytes"
echo "$out" | grep -q "Summary: gens=80"
test -f "$STATE_FILE"

# 3. Resume from checkpoint and evolve 10 more generations
out2=$(./build/ouroboros --gens 10 --seed 99 --state "$STATE_FILE")
echo "$out2" | grep -q "resumed from $STATE_FILE (gen=80"
echo "$out2" | grep -q "Summary: gens=90"

# The native model proposes a change to its recurrent structure and installs it.
arch_state="$STATE_FILE.arch"
arch_out=$(./build/ouroboros --gens 100 --seed 13 --state "$arch_state")
echo "$arch_out" | grep -Eq 'ARCH_HOTPLUG #1 .*rec=ResSkip'
arch_resume=$(./build/ouroboros --gens 1 --seed 99 --state "$arch_state")
echo "$arch_resume" | grep -Eq '\[mind:init\] acc=[1-9][0-9]*% arch=ReLU +/ResSkip +hotplugs=1'

# Version 2 had the same engine data through byte 4944, with no model tail.
legacy_state="$STATE_FILE.legacy"
head -c 4944 "$STATE_FILE" > "$legacy_state"
printf '\002' | dd of="$legacy_state" bs=1 seek=4 conv=notrunc status=none
legacy_resume=$(./build/ouroboros --gens 1 --state "$legacy_state")
echo "$legacy_resume" | grep -Fq "resumed from $legacy_state (gen=90"
test "$(wc -c < "$legacy_state")" = 17568

mind_legacy="$STATE_FILE.mind-legacy"
head -c 17464 "$STATE_FILE" > "$mind_legacy"
printf '\003' | dd of="$mind_legacy" bs=1 seek=4 conv=notrunc status=none
mind_resume=$(./build/ouroboros --gens 1 --state "$mind_legacy")
echo "$mind_resume" | grep -Eq '\[mind:init\] acc=[1-9][0-9]*% .*sum=12'
test "$(wc -c < "$mind_legacy")" = 17568

corrupt_state="$STATE_FILE.corrupt"
head -c 17567 "$STATE_FILE" > "$corrupt_state"
if ./build/ouroboros --gens 1 --state "$corrupt_state"; then
  echo "Truncated checkpoint was accepted" >&2
  exit 1
fi
test "$(wc -c < "$corrupt_state")" = 17567

# Reuse the exported OULM layout, which omits the live tool-feedback matrix.
weights_file="$STATE_FILE.oulm"
{
  printf 'OULM\001\000\000\000'
  dd if="$STATE_FILE" bs=1 skip=4944 count=6912 status=none
  dd if="$STATE_FILE" bs=1 skip=12624 count=4800 status=none
} > "$weights_file"
import_out=$(./build/ouroboros --gens 1 --seed 42 --mind-weights "$weights_file")
echo "$import_out" | grep -Eq '\[mind:init\].*add 7 5 -> \[tool:math_add  \] "sum=12"'

# Native corpus training writes the recurrent core only when requested.
(
  text_dir=$(mktemp -d)
  trap 'rm -f "$text_dir/train.txt" "$text_dir/eval.txt" "$text_dir/readout.ouro" "$text_dir/core.ouro" "$text_dir/accepted.ouro" "$text_dir/code.ouro" "$text_dir/assembled.o"; rmdir "$text_dir"' EXIT
  for _ in {1..48}; do
    printf 'the water is cold.\nthe air is warm.\n'
  done > "$text_dir/train.txt"
  printf '\nfirst\r\nnext' > "$text_dir/eval.txt"
  readout="$text_dir/readout.ouro"
  core="$text_dir/core.ouro"
  text_out=$(./build/ouroboros --seed 42 --state "$readout" --text-train "$text_dir/train.txt")
  grep -Eq '^\[text:train\] [0-9]+/1728$' <<< "$text_out"
  text_out=$(./build/ouroboros --seed 42 --state "$core" --text-train "$text_dir/train.txt" \
    --train-core --text-eval "$text_dir/eval.txt")
  expected_score=$(grep -E '^\[text:eval\] [0-9]+/11$' <<< "$text_out")

  compare_weight_range() {
    local offset=$1 length=$2
    cmp -s <(dd if="$readout" bs=1 skip="$offset" count="$length" status=none) \
      <(dd if="$core" bs=1 skip="$offset" count="$length" status=none)
  }
  compare_weight_range 4944 4608 && exit 1  # embedding
  compare_weight_range 9552 2304 && exit 1  # recurrent weights
  compare_weight_range 11856 768           # tool-feedback weights

  state_before=$(stat -c '%i %s %y' "$core")
  text_out=$(./build/ouroboros --state "$core" --text-eval "$text_dir/eval.txt")
  grep -Fxq "$expected_score" <<< "$text_out"
  test "$(stat -c '%i %s %y' "$core")" = "$state_before"

  # The default vocabulary cannot guess these source bytes by predicting a space.
  printf 'A\t(\n\036B)\n' > "$text_dir/train.txt"
  text_out=$(./build/ouroboros --state "$core" --code-text --text-eval "$text_dir/train.txt")
  grep -Eq '^\[text:eval\] [0-2]/9$' <<< "$text_out"

  # Only the reply and EOS count as targets. The final row has no newline.
  printf 'a long prompt\tyes\r\na second prompt\tno' > "$text_dir/train.txt"
  text_out=$(./build/ouroboros --state "$core" --dialogue-tsv --train-core --keep-prompt \
    --text-train "$text_dir/train.txt" --text-eval "$text_dir/train.txt")
  grep -Eq '^\[text:train\] [0-9]+/7$' <<< "$text_out"
  expected_score=$(grep -E '^\[text:eval\] [0-9]+/7$' <<< "$text_out")
  # Byte five of the architecture genome records the enabled decoder mode.
  test "$(od -An -tu1 -j 17429 -N 1 "$core" | tr -d ' ')" = 1
  text_out=$(./build/ouroboros --state "$core" --dialogue-tsv --text-eval "$text_dir/train.txt")
  grep -Fxq "$expected_score" <<< "$text_out"

  # Leading-tab replay rows use exactly the same BOS, targets and scoring as flat text.
  printf '\tfirst\r\n\tnext' > "$text_dir/train.txt"
  text_out=$(./build/ouroboros --state "$core" --dialogue-tsv --text-eval "$text_dir/train.txt")
  grep -Fxq "$(./build/ouroboros --state "$core" --text-eval "$text_dir/eval.txt" | grep '^\[text:eval\]')" <<< "$text_out"
  printf 'u: red now\036a: ok\036u: echo\tyes\r\n\tice.\nanother prompt\tno' > "$text_dir/train.txt"
  mixed_before=$(dd if="$core" bs=1 skip=4944 count=12480 status=none | sha256sum)
  text_out=$(./build/ouroboros --state "$core" --dialogue-tsv --train-core --text-softmax \
    --text-train "$text_dir/train.txt")
  grep -Eq '^\[text:train\] [0-9]+/12$' <<< "$text_out"
  test "$(dd if="$core" bs=1 skip=4944 count=12480 status=none | sha256sum)" != "$mixed_before"

  state_before=$(stat -c '%i %s %y' "$core")
  printf 'hello\tyes\nmalformed row' > "$text_dir/train.txt"
  if ./build/ouroboros --state "$core" --dialogue-tsv --text-train "$text_dir/train.txt"; then
    echo "Malformed dialogue training row was accepted" >&2
    exit 1
  fi
  test "$(stat -c '%i %s %y' "$core")" = "$state_before"

  # Dialogue-only fine-tuning changes the separate head and preserves the base weights.
  base_before=$(dd if="$core" bs=1 skip=4944 count=12480 status=none | sha256sum)
  for _ in {1..32}; do
    printf 'red now\twarm.\nblue now\tcold.\n'
  done > "$text_dir/train.txt"
  text_out=$(./build/ouroboros --state "$core" --separate-dialogue-head --dialogue-tsv --pool-prompt --text-softmax \
    --text-train "$text_dir/train.txt" --text-eval "$text_dir/train.txt")
  expected_score=$(grep -E '^\[text:eval\] [0-9]+/384$' <<< "$text_out")
  test "$(wc -c < "$core")" = 22368
  test "$(od -An -tu1 -j 17429 -N 1 "$core" | tr -d ' ')" = 2
  test "$(dd if="$core" bs=1 skip=4944 count=12480 status=none | sha256sum)" = "$base_before"
  cmp -s <(dd if="$core" bs=1 skip=12624 count=4800 status=none) \
    <(dd if="$core" bs=1 skip=17568 count=4800 status=none) && exit 1
  text_out=$(./build/ouroboros --state "$core" --dialogue-tsv --text-eval "$text_dir/train.txt")
  grep -Fxq "$expected_score" <<< "$text_out"

  head -c 22367 "$core" > "$text_dir/train.txt"
  if ./build/ouroboros --state "$text_dir/train.txt" --text-eval "$text_dir/eval.txt"; then
    echo "Truncated dialogue head was accepted" >&2
    exit 1
  fi

  # Save an improving candidate, then verify a worse update leaves it byte-identical.
  accepted="$text_dir/accepted.ouro"
  for _ in {1..500}; do
    printf 'first phrase\tyes\nsecond phrase\tyes\n'
  done > "$text_dir/train.txt"
  printf 'third phrase\tyes\n' > "$text_dir/eval.txt"
  gain=(--state "$accepted" --seed 42 --dialogue-tsv --text-softmax --train-core
    --keep-prompt --accept-reply-gain --text-train "$text_dir/train.txt" --text-eval "$text_dir/eval.txt")
  text_out=$(./build/ouroboros "${gain[@]}")
  grep -Fxq '[reply:base] 0/1' <<< "$text_out"
  grep -Fxq '[reply:eval] 1/1' <<< "$text_out"
  accepted_digest=$(sha256sum "$accepted")
  accepted_file=$(stat -c '%i %y' "$accepted")
  for _ in {1..600}; do
    printf 'training phrase\tzzzzzzzz\n'
  done > "$text_dir/train.txt"
  text_out=$(./build/ouroboros "${gain[@]}")
  grep -Fxq '[reply:base] 1/1' <<< "$text_out"
  grep -Fxq '[reply:eval] 0/1' <<< "$text_out"
  test "$(sha256sum "$accepted")" = "$accepted_digest"
  test "$(stat -c '%i %y' "$accepted")" = "$accepted_file"

  printf 'third phrase\tye.\n' > "$text_dir/train.txt"
  text_out=$(./build/ouroboros --state "$accepted" --dialogue-tsv --reply-search 32 \
    --text-train "$text_dir/train.txt" --text-eval "$text_dir/eval.txt")
  grep -Fxq '[reply:train] 0/1' <<< "$text_out"
  grep -Fxq '[reply:prefix-bytes] 2' <<< "$text_out"
  grep -Fxq '[reply:eval] 1/1' <<< "$text_out"
  test "$(sha256sum "$accepted")" = "$accepted_digest"
  test "$(stat -c '%i %y' "$accepted")" = "$accepted_file"

  # The code-byte build trains and generates the same raw missing span.
  code_bin=$(bash experiments/build_native_width.bash 48 --code-bytes)
  for _ in {1..768}; do
    printf 'code1:\036\037movq $1, \t\036\037ret\036\t%%rax\n'
  done > "$text_dir/train.txt"
  printf 'code1:\036\037movq $1, \t\036\037ret\036\t%%rax\n' > "$text_dir/eval.txt"
  code_state="$text_dir/code.ouro"
  text_out=$("$code_bin" --seed 42 --state "$code_state" --infill-tsv --text-softmax \
    --train-core --text-train "$text_dir/train.txt" --reply-eval --text-eval "$text_dir/eval.txt")
  grep -Fxq '[reply:eval] 1/1' <<< "$text_out"
  code_digest=$(sha256sum "$code_state")
  code_file=$(stat -c '%i %y' "$code_state")
  text_out=$("$code_bin" --state "$code_state" --infill-tsv --reply-arch-search \
    --text-train "$text_dir/train.txt" --text-eval "$text_dir/eval.txt")
  grep -Fxq '[reply:base] 1/1' <<< "$text_out"
  grep -Fq '[reply:weights-only] ' <<< "$text_out"
  grep -Eq '^Architecture (search|candidate).*Candidate discarded\.$' <<< "$text_out"
  test "$(sha256sum "$code_state")" = "$code_digest"
  test "$(stat -c '%i %y' "$code_state")" = "$code_file"
  prefix=$'code1:\n\tmovq $1, '
  suffix=$'\n\tret\n'
  middle=$("$code_bin" --state "$code_state" --infill "$prefix" "$suffix")
  test "$middle" = '%rax'
  python3 -B - "$code_bin" "$code_state" "$prefix" "$suffix" "$text_dir/eval.txt" <<'PY'
import json
from pathlib import Path
import socket
from struct import pack_into
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

binary, model, prefix, suffix, guard = sys.argv[1:]
command = [binary, "--state", model, "--infill", prefix, suffix]
assert subprocess.check_output([*command, "--infill-candidates", "1"]) == b"%rax\x00"
raw = subprocess.check_output([*command, "--infill-candidates", "8"])
assert raw.endswith(b"\x00")
candidates = raw[:-1].split(b"\x00")
assert candidates[0] == b"%rax"
assert 1 < len(candidates) == len(set(candidates)) <= 8

with socket.socket() as probe:
    probe.bind(("127.0.0.1", 0))
    port = str(probe.getsockname()[1])
base = f"http://127.0.0.1:{port}/v1"
tools = [{"type": "function", "name": "verify_infill"}]
apply_tool = {"type": "function", "name": "verify_apply_infill"}

def post(history, offered=tools):
    body = json.dumps({"input": history, "tools": offered, "stream": True}).encode()
    request = Request(base + "/responses", body, {"Content-Type": "application/json"})
    with urlopen(request, timeout=3) as response:
        events = [json.loads(line[6:]) for line in response.read().splitlines()
                  if line.startswith(b"data: ")]
    return events[-1]["response"]["output"][0]

serve = [binary, "--state", model, "--serve-only", "--serve", port, "--infill-guard"]
guard_rows = Path(guard).read_bytes()
bad_guard = Path(guard).with_name("bad-guard.tsv")
try:
    for invalid_rows in (b"malformed\n", guard_rows.replace(b"%rax", b"%rcx"), guard_rows * 65):
        bad_guard.write_bytes(invalid_rows)
        rejected = subprocess.run([*serve, bad_guard], capture_output=True, timeout=3)
        assert rejected.returncode == 2 and b"--infill-guard requires" in rejected.stdout
finally:
    bad_guard.unlink(missing_ok=True)

with subprocess.Popen([*serve, guard],
                      stdout=subprocess.DEVNULL) as server:
    try:
        for _ in range(40):
            try:
                with urlopen(base + "/models", timeout=1):
                    break
            except OSError:
                time.sleep(0.05)
        user = {"role": "user", "content": "infill:\n" + prefix + "\x1e" + suffix}
        first = post([user], [*tools, apply_tool])
        assert first["type"] == "function_call" and first["name"] == "verify_infill"
        assert json.loads(first["arguments"]) == {"fragment": "%rax"}
        receipt = {"type": "function_call_output", "call_id": first["call_id"], "output": "pass"}
        finished = post([user, first, receipt])
        assert finished["type"] == "message"
        assert finished["content"][0]["text"] == "%rax"
        second = post([user, first, {**receipt, "output": "fail"}])
        assert second["type"] == "function_call" and second["name"] == "verify_infill"
        assert second["call_id"] != first["call_id"]
        assert json.loads(second["arguments"])["fragment"] == candidates[1].decode("ascii")
        try:
            post([user, first, {**receipt, "call_id": "foreign"}])
        except HTTPError as error:
            assert error.code == 400
        else:
            raise AssertionError("A foreign verifier receipt was accepted")

        learn = {**user, "content": "infill-learn:\n" + prefix + "\x1e" + suffix}
        proposal = post([learn])
        assert proposal["type"] == "function_call" and proposal["name"] == "verify_infill"
        assert json.loads(proposal["arguments"]) == {"fragment": "%rax"}
        failure = {**receipt, "call_id": proposal["call_id"], "output": "fail"}
        challenger = post([learn, proposal, failure])
        contestant = json.loads(challenger["arguments"])["fragment"]
        assert contestant != "%rax"
        conflict = {**receipt, "call_id": challenger["call_id"]}
        completed = post([learn, proposal, failure, challenger, conflict])
        assert completed["content"][0]["text"] == contestant
        assert json.loads(post([learn])["arguments"]) == {"fragment": "%rax"}
        learned = post([learn, proposal, {**receipt, "call_id": proposal["call_id"]}])
        assert learned["type"] == "message" and learned["content"][0]["text"] == "%rax"

        edit = {"role": "user", "content": "infill-apply:\n`test.s`\x1e" + prefix + "\x1e" + suffix}
        proposal = post([edit], [apply_tool])
        assert proposal["name"] == "verify_apply_infill"
        fields = {"path": "test.s", "prefix": prefix, "suffix": suffix, "fragment": "%rax"}
        assert json.loads(proposal["arguments"]) == fields
        applied = {"type": "function_call_output", "call_id": proposal["call_id"], "output": "applied"}
        complete = post([edit, proposal, applied], [apply_tool])
        assert complete["type"] == "message" and complete["content"][0]["text"] == "%rax"
        stale = post([edit, proposal, {**applied, "output": "stale"}], [apply_tool])
        assert stale["type"] == "message"
        assert stale["content"][0]["text"] == "Source changed before the candidate could be applied."
        rejected = post([edit, proposal, {**applied, "output": "fail"}], [apply_tool])
        assert rejected["name"] == "verify_apply_infill"
        assert json.loads(rejected["arguments"])["fragment"] == candidates[1].decode("ascii")
        for switched in ({**fields, "path": "another.s"}, {**fields, "suffix": "wrong"}):
            try:
                post([edit, {**proposal, "arguments": json.dumps(switched)}, applied], [apply_tool])
            except HTTPError as error:
                assert error.code == 400
            else:
                raise AssertionError("A write receipt with changed arguments was accepted")
    finally:
        server.terminate()
        server.wait(timeout=3)
assert subprocess.check_output(command) == b"%rax"

# A controlled recurrent layer emits different spans with the same weights.
# The first unit selects 'a'. Only the trailing residual group retains 'b'.
width, vocab, weights = 48, 105, 4944
head = weights + 4 * (width * vocab + width * width + width * 8)
genome = head + 4 * (width * vocab + vocab)
fixture = bytearray(Path(model).read_bytes())
fixture[weights:genome] = bytes(genome - weights)
lf_token = 42
for unit in (0, width - 1):
    pack_into("<i", fixture, weights + 4 * (lf_token * width + unit), 24)
pack_into("<i", fixture, head + 4, 64)
pack_into("<i", fixture, head + 4 * ((width - 1) * vocab + 2), 32)
pack_into("<i", fixture, head + 4 * width * vocab, 8)
pack_into("<Q", fixture, genome + 8, 1)  # Restore the installed JIT step on load.

with TemporaryDirectory(dir=Path(model).parent) as trial_dir:
    state, train, select, valid = (Path(trial_dir) / name for name in ("state", "train", "select", "valid"))
    trial = [binary, "--state", state]
    for primary, split, tail, expected in ((0, 0, 0, b"a"), (1, 0, 0, b"aa"), (0, 24, 1, b"ab")):
        fixture[genome:genome + 8] = bytes((0, primary, 6, 1, 0, 0, split, tail))
        state.write_bytes(fixture)
        assert subprocess.check_output([*trial, "--infill", "p", "s"]) == expected
    for split, tail in ((48, 1), (24, 4), (0, 1), (24, 0)):
        fixture[genome + 6:genome + 8] = bytes((split, tail))
        state.write_bytes(fixture)
        bad = subprocess.run([*trial, "--infill", "p", "s"], capture_output=True, timeout=3)
        assert bad.returncode == 2

    fixture[genome + 6:genome + 8] = b"\0\0"
    state.write_bytes(fixture)
    train.write_bytes(b"p\ts\tab\n")
    select.write_bytes(b"r\tu\tab\n")
    valid.write_bytes(b"q\tt\tab\n")
    result = subprocess.check_output([*trial, "--infill-tsv", "--reply-arch-search", "--text-softmax",
                                      "--text-train", train, "--text-eval", valid], timeout=3)
    assert b"[reply:base] 0/1\n" in result and b"[reply:weights-only] 0/1\n" in result
    assert b"[reply:eval] 1/1\n" in result
    learned_genome = state.read_bytes()[genome:genome + 8]
    assert 0 < learned_genome[6] < width and learned_genome[1] != learned_genome[7]
    assert subprocess.check_output([*trial, "--infill", "unseen", "text"], timeout=3) == b"ab"

    # Select again from the same starting point with recurrent and embedding updates.
    state.write_bytes(fixture)
    core_search = [*trial, "--infill-tsv", "--reply-arch-search", "--train-core", "--text-softmax",
                   "--reply-select", select, "--text-train", train, "--text-eval", valid]
    result = subprocess.check_output(core_search, timeout=3)
    assert b"[reply:base] 0/1\n" in result and b"[reply:weights-only] 0/1\n" in result
    assert b"[reply:eval] 1/1\n" in result
    saved = state.read_bytes()
    learned_genome = saved[genome:genome + 8]
    assert 0 < learned_genome[6] < width and learned_genome[1] != learned_genome[7]
    assert saved[weights:head] != fixture[weights:head]
    assert subprocess.check_output([*trial, "--infill", "unseen", "text"], timeout=3) == b"ab"
    select.write_bytes(b"malformed\n")
    failed = subprocess.run(core_search, capture_output=True, timeout=3)
    assert failed.returncode == 2 and state.read_bytes() == saved

    # Exercise backpropagation through the residual group with a new label.
    train.write_bytes(b"p\ts\tac\n" * 32)
    core = subprocess.check_output([*trial, "--infill-tsv", "--train-core", "--text-softmax",
                                    "--text-train", train], timeout=3)
    assert b"[text:train] " in core
    updated = state.read_bytes()
    assert updated[weights:head] != saved[weights:head]
    assert updated[genome:genome + 8] == learned_genome
    incompatible = bytearray(updated)
    incompatible[genome + 7] = 2
    state.write_bytes(incompatible)
    core = subprocess.run([*trial, "--infill-tsv", "--train-core", "--text-train", train],
                          capture_output=True, timeout=3)
    assert core.returncode == 2 and b"Core training supports ReLU" in core.stdout
PY
  printf '%s%s%s' "$prefix" "$middle" "$suffix" > "$text_dir/train.txt"
  as --64 --fatal-warnings -o "$text_dir/assembled.o" "$text_dir/train.txt"

  utf8_bin=$(bash experiments/build_native_width.bash 48 --utf8-bytes)
  python3 -B - "$utf8_bin" "$code_bin" <<'PY'
from contextlib import contextmanager
import json
from pathlib import Path
import random
import socket
from struct import pack_into
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

binary, ascii_binary = sys.argv[1:]
prompt, expected = "请问候🙂", "你好🌍é"

@contextmanager
def serve(state):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = str(probe.getsockname()[1])
    url = f"http://127.0.0.1:{port}/v1"
    with subprocess.Popen([binary, "--state", state, "--serve-only", "--serve", port],
                          stdout=subprocess.DEVNULL) as process:
        try:
            for _ in range(40):
                try:
                    with urlopen(url + "/models", timeout=1):
                        break
                except OSError:
                    time.sleep(0.05)
            yield url
        finally:
            process.terminate()
            process.wait(timeout=3)

def post(url, *, ensure_ascii=True, **payload):
    data = json.dumps(payload, ensure_ascii=ensure_ascii).encode("utf-8")
    req = Request(url + "/responses", data, {"Content-Type": "application/json"})
    with urlopen(req, timeout=3) as response:
        raw = response.read().decode("utf-8", errors="strict")
    if payload.get("stream"):
        raw = [line[6:] for line in raw.splitlines() if line.startswith("data: ")][-1]
        result = json.loads(raw)["response"]
    else:
        result = json.loads(raw)
    return result["output"]

def ask(url, *, limit=None, stream=False, ensure_ascii=True):
    payload = {"input": prompt, "stream": stream}
    if limit is not None:
        payload["max_output_tokens"] = limit
    return post(url, ensure_ascii=ensure_ascii, **payload)[0]["content"][0]["text"]

with TemporaryDirectory() as work:
    work = Path(work)
    state, corpus, evaluate = (work / n for n in ("model", "train.tsv", "eval.tsv"))
    row = f"{prompt}\t{expected}\n"
    corpus.write_text(row * 768, encoding="utf-8")
    evaluate.write_text(row, encoding="utf-8")
    fit = subprocess.check_output([binary, "--state", state, "--seed", "42", "--dialogue-tsv",
                                   "--train-core", "--text-softmax", "--pool-prompt",
                                   "--text-train", corpus, "--reply-eval", "--text-eval", evaluate], timeout=5)
    assert b"[reply:eval] 1/1\n" in fit
    wrong_build = subprocess.run([ascii_binary, "--state", state, "--dialogue-tsv", "--text-eval", evaluate],
                                 capture_output=True, timeout=3)
    assert wrong_build.returncode == 2
    with serve(state) as url:
        assert ask(url) == expected
        assert ask(url, stream=True, ensure_ascii=False) == expected
        data = expected.encode("utf-8")
        for limit in range(1, len(data) + 1):
            assert ask(url, limit=limit) == data[:limit].decode("utf-8", errors="ignore")

    # Force invalid start bytes or out-of-range first continuations to outrank legal bytes.
    width, vocab, weights = 48, 222, 4944
    bias = weights + 4 * (width * vocab * 2 + width * width + width * 8)
    dialogue_weights = state.read_bytes()
    empty_logits = bytearray(dialogue_weights)
    empty_logits[weights:bias + vocab * 4] = bytes(bias + vocab * 4 - weights)
    missing_evidence = bytearray(empty_logits)
    pack_into("<i", missing_evidence, bias + 4 * 215, 128)  # Copy token.
    pack_into("<i", missing_evidence, bias + 4, 32)          # 'a' is the next choice.
    state.write_bytes(missing_evidence)
    with serve(state) as url:
        assert ask(url, limit=1) == "a"
    for lead, bad, allowed, size in ((0xE0, 0x80, 0xA0, 3), (0xED, 0xBF, 0x9F, 3),
                                     (0xF0, 0x80, 0x90, 4), (0xF4, 0x90, 0x8F, 4)):
        fixture = bytearray(empty_logits)
        pack_into("<i", fixture, bias, 80)  # EOS must wait for a complete code point.
        for byte, score in ((0xC0, 128), (lead, 96), (bad, 64), (allowed, 32)):
            pack_into("<i", fixture, bias + 4 * (98 + byte - 0x80), score)
        state.write_bytes(fixture)
        with serve(state) as url:
            assert ask(url, limit=size - 1) == ""
            expected_bytes = bytes((lead, allowed, *([bad] * (size - 2))))
            assert ask(url, limit=size) == expected_bytes.decode("utf-8")

    # Train the selector independently from the preserved UTF-8 dialogue model.
    state.write_bytes(dialogue_weights)
    examples = []
    for name in ("native_terminal_curriculum.tsv", "native_terminal_curriculum_zh.tsv"):
        examples.extend(line.split("\t", 1) for line in (Path("experiments") / name).read_text().splitlines())
    rng = random.Random(42)
    with serve(state) as url:
        for _ in range(32):
            for label, request in rng.sample(examples, len(examples)):
                post(url, input=f"teach:external {request}=>{label}")

    unicode_bytes = 3 * (512 + 1024) * 4
    trained = state.read_bytes()
    assert any(trained[-unicode_bytes:])
    tools = [{"type": "function", "name": "exec_command"}]
    with serve(state) as url:
        assert ask(url) == expected
        for text, command in (
            ("请用终端读取 `count lines.txt`，逐字返回内容。", "exec -- cat -- 'count lines.txt'"),
            ("用终端核对 `read contents.txt` 的行数。", "exec -- wc -l < 'read contents.txt'"),
            ("请列出目录 `release queue` 的条目。", "exec -- ls -1 -- 'release queue'"),
        ):
            (call,) = post(url, input=text, stream=True, tools=tools)
            assert call["type"] == "function_call" and call["name"] == "exec_command", (text, call)
            assert json.loads(call["arguments"]) == {"cmd": command}, (text, call)
        abstained = post(url, input="不用打开 `report.txt`，这只是文件名示例。", stream=True, tools=tools)
        assert all(item["type"] != "function_call" for item in abstained)

        for clause, command, output in (
            ("然后读取里面唯一的文件并返回全文。", "exec -- cat -- '交付材料/执行 记录.txt'", "第一行\n第二行"),
            ("接着统计其中唯一文件的行数，只返回数字。", "exec -- wc -l < '交付材料/执行 记录.txt'", "2"),
        ):
            user = {"role": "user", "content": "请列出目录 `交付材料` 的条目，" + clause}
            (listing,) = post(url, input=[user], stream=True, tools=tools)
            assert listing["type"] == "function_call" and listing["name"] == "exec_command"
            assert json.loads(listing["arguments"]) == {"cmd": "exec -- ls -1 -- '交付材料'"}
            receipt = {"type": "function_call_output", "call_id": listing["call_id"],
                       "output": "Process exited with code 0\nOutput:\n执行 记录.txt\n"}
            (followup,) = post(url, input=[user, listing, receipt], stream=True, tools=tools)
            assert followup["type"] == "function_call" and followup["call_id"] != listing["call_id"]
            assert json.loads(followup["arguments"]) == {"cmd": command}
            final = {**receipt, "call_id": followup["call_id"],
                     "output": f"Process exited with code 0\nOutput:\n{output}\n"}
            (answer,) = post(url, input=[user, listing, receipt, followup, final], stream=True, tools=tools)
            assert answer["content"][0]["text"] == output
            for unusable in ("Process exited with code 1\nOutput:\n执行 记录.txt\n",
                             "Process exited with code 0\nOutput:\n甲.txt\n乙.txt\n",
                             "Process exited with code 0\nOutput:\n子目录/记录.txt\n"):
                items = post(url, input=[user, listing, {**receipt, "output": unusable}], stream=True, tools=tools)
                assert all(item["type"] != "function_call" for item in items)
            forged = {**listing, "arguments": json.dumps({"cmd": "exec -- ls -1 -- '另一个目录'"})}
            items = post(url, input=[user, forged, receipt], stream=True, tools=tools)
            assert all(item["type"] != "function_call" for item in items)

        user = {"role": "user", "content": (
            "请用终端读取 `观察记录.txt`，逐字返回内容，然后用终端核对 `交付材料/执行 记录.txt` 的行数。")}
        (first,) = post(url, input=[user], stream=True, tools=tools)
        assert json.loads(first["arguments"]) == {"cmd": "exec -- cat -- '观察记录.txt'"}
        first_output = {"type": "function_call_output", "call_id": first["call_id"],
                        "output": "Process exited with code 0\nOutput:\n实测内容\n"}
        (second,) = post(url, input=[user, first, first_output], stream=True, tools=tools)
        assert json.loads(second["arguments"]) == {"cmd": "exec -- wc -l < '交付材料/执行 记录.txt'"}
        second_output = {"type": "function_call_output", "call_id": second["call_id"],
                         "output": "Process exited with code 0\nOutput:\n3\n"}
        (complete,) = post(url, input=[user, first, first_output, second, second_output], stream=True, tools=tools)
        assert complete["content"][0]["text"] == "1. 实测内容\n2. 3"
        (disabled,) = post(url, input=[user, first, first_output], stream=True, tools=tools, tool_choice="none")
        assert disabled["content"][0]["text"] == "实测内容"
        failed = {**first_output, "output": "Process exited with code 1\nOutput:\n读取失败\n"}
        (stopped,) = post(url, input=[user, first, failed], stream=True, tools=tools)
        assert stopped["content"][0]["text"] == "读取失败"
        failed_count = {**second_output, "output": "Process exited with code 1\nOutput:\n统计失败\n"}
        (partial,) = post(url, input=[user, first, first_output, second, failed_count], stream=True, tools=tools)
        assert partial["content"][0]["text"] == "1. 实测内容\n2 (failed). 统计失败"
        for invalid in (
            [user, second, second_output],
            [user, first, first_output, second, {**second_output, "call_id": first["call_id"]}],
            [user, first, first_output, {**second, "call_id": first["call_id"]},
             {**second_output, "call_id": first["call_id"]}],
        ):
            try:
                post(url, input=invalid, stream=True, tools=tools)
            except HTTPError as error:
                assert error.code == 400
            else:
                raise AssertionError("Accepted receipts outside the requested sequence")

    # Last version's UTF-8 tool checkpoints had no Unicode weight section.
    legacy = bytearray(trained[:-unicode_bytes])
    pack_into("<I", legacy, 4, int.from_bytes(trained[4:8], "little") - 1)
    state.write_bytes(legacy)
    with serve(state) as url:
        assert ask(url) == expected
    upgraded = state.read_bytes()
    assert len(upgraded) == len(trained) and not any(upgraded[-unicode_bytes:])

    # Score and serve the same copy target with values absent from training.
    copy_state = work / "evidence.ouro"
    transcript = "u: 请读取文件\x1ea: 已读完\x1eu: 刚才读到了什么？"
    label = "刚才读到：\x1d。"
    corpus.write_text(f"{transcript}\t旧结果\t{label}\n" * 1400, encoding="utf-8")
    unseen = ["新内容🙂", "第二个结果甲"]
    evaluate.write_text("".join(f"{transcript}\t{value}\t{label}\n" for value in unseen), encoding="utf-8")
    copy_score = [binary, "--state", copy_state, "--evidence-tsv", "--reply-eval", "--text-eval", evaluate]
    fit = subprocess.check_output([*copy_score, "--seed", "42", "--train-core", "--keep-prompt",
                                   "--text-softmax", "--text-train", corpus], timeout=8)
    assert b"[reply:eval] 2/2\n" in fit
    assert b"[reply:eval] 2/2\n" in subprocess.check_output(copy_score, timeout=3)
    saved = copy_state.read_bytes()
    for bad_row in (f"{transcript}\t{label}\n", f"{transcript}\t\t{label}\n",
                    f"{transcript}\t{'a' * 129}\t{label}\n"):
        corpus.write_text(bad_row, encoding="utf-8")
        invalid = subprocess.run([*copy_score, "--text-train", corpus], capture_output=True, timeout=3)
        assert invalid.returncode == 2 and copy_state.read_bytes() == saved

    previous_user = {"role": "user", "content": "请读取文件"}
    previous_call = {"type": "function_call", "name": "exec_command", "call_id": "reading",
                     "arguments": json.dumps({"cmd": "exec -- cat -- '记录.txt'"})}
    previous_assistant = {"role": "assistant", "content": "已读完"}
    question = {"role": "user", "content": "刚才读到了什么？"}
    with serve(copy_state) as url:
        for value in unseen:
            receipt = {"type": "function_call_output", "call_id": "reading",
                       "output": f"Process exited with code 0\nOutput:\n{value}\n"}
            history = [previous_user, previous_call, receipt, previous_assistant, question]
            (answer,) = post(url, input=history, stream=True, tools=tools)
            assert answer["type"] == "message"
            assert answer["content"][0]["text"] == f"刚才读到：{value}。"
PY
)

# Check fixed-point equivalence with a width whose recurrent matrix has a scalar tail.
(
  vector_test=$(mktemp -d)
  trap 'unlink "$vector_test/corpus"; unlink "$vector_test/scalar.ouro"; unlink "$vector_test/vector.ouro"; rmdir "$vector_test"' EXIT
  vector_bin=$(OURO_FORCE_SCALAR=0 bash experiments/build_native_width.bash 50 --utf8-bytes)
  scalar_bin=$(OURO_FORCE_SCALAR=1 bash experiments/build_native_width.bash 50 --utf8-bytes)
  for _ in {1..12}; do
    printf '中英文 token\t你好🌍\nCount the lines\tthree\n'
  done > "$vector_test/corpus"
  common=(--seed 42 --dialogue-tsv --pool-prompt --train-core --text-softmax --text-train "$vector_test/corpus")
  "$vector_bin" "${common[@]}" --state "$vector_test/vector.ouro" > /dev/null
  "$scalar_bin" "${common[@]}" --state "$vector_test/scalar.ouro" > /dev/null
  cmp "$vector_test/vector.ouro" "$vector_test/scalar.ouro"
)

# 4. Native OpenResponses HTTP, tool calls, and graceful stop
PORT=18766
./build/ouroboros --serve-only --seed 42 --serve "$PORT" --state "$STATE_FILE" > /tmp/ouro_srv_$$.log 2>&1 &
SRV_PID=$!
trap 'kill "$SRV_PID" 2>/dev/null || true; wait "$SRV_PID" 2>/dev/null || true' EXIT
sleep 0.5

base_url="http://127.0.0.1:${PORT}"
for path in / /index.html /api/state /favicon.ico; do
  test "$(curl -sS --max-time 5 -o /dev/null -w '%{http_code}' "$base_url$path")" = 404
done
test "$(curl -sS --max-time 5 -o /dev/null -w '%{http_code}' -X POST "$base_url/api/stop")" = 404
test "$(curl -sS --max-time 5 -o /dev/null -w '%{http_code}' -X OPTIONS "$base_url/")" = 404
test "$(curl -sS --max-time 5 -o /dev/null -w '%{http_code}' -X OPTIONS "$base_url/v1/responses")" = 204
curl -fsS --max-time 5 "$base_url/v1/models?client_version=0.162.1" |
  python3 -B -c 'import json, sys; assert json.load(sys.stdin)["models"][0]["slug"] == "ouroboros-0.4.0"'

python3 -B - "$PORT" <<'PY'
import json
import socket
import sys
import time

body = json.dumps({
    "stream": True,
    "metadata": {"padding": "x" * 45000},
    "input": [
        {"role": "user", "content": "stop"},
        {"role": "assistant", "content": "ignored"},
        {"role": "user", "content": [{"type": "input_text", "text": "add 7 5"}]},
    ],
}).encode()
header = f"POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(body)}\r\n\r\n".encode()
with socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=3) as client:
    for part in (header[:-1], header[-1:] + body[:13], body[13:20000], body[20000:]):
        client.sendall(part)
        time.sleep(0.02)
    with client.makefile("rb") as response:
        headers, stream = response.read().split(b"\r\n\r\n", 1)
assert b"200 OK" in headers and b"Content-Type: text/event-stream" in headers
events = [json.loads(line.removeprefix(b"data: ")) for line in stream.splitlines() if line.startswith(b"data: ")]
assert [event["type"] for event in events] == ["response.output_item.done", "response.completed"]
assert events[0]["item"]["type"] == "message"
assert events[1]["response"]["usage"]["input_tokens"] == len("u: stop\na: ignored\nu: add 7 5")
assert events[1]["response"]["output"] == [events[0]["item"]]
PY

or_add=$(curl -fsS -X POST "http://127.0.0.1:${PORT}/v1/responses" \
  -H 'Content-Type: application/json' \
  -d '{"model":"ouroboros-0.4.0","input":"add 7 5"}')
echo "$or_add"
echo "$or_add" | grep -q '"object":"response"'
echo "$or_add" | grep -q '"status":"completed"'
echo "$or_add" | grep -q '"type":"message"'
echo "$or_add" | grep -q 'sum=12'
if echo "$or_add" | grep -q '"type":"function_call"'; then exit 1; fi

or_teach=$(curl -fsS -X POST "http://127.0.0.1:${PORT}/v1/responses" \
  -H 'Content-Type: application/json' \
  -d '{"model":"ouroboros-0.4.0","input":"teach:ping=>pong"}')
echo "$or_teach" | grep -q 'Learned online via gradient update.'

python3 -B - "$PORT" <<'PY'
import json
from pathlib import Path
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen

endpoint = f"http://127.0.0.1:{sys.argv[1]}/v1/responses"
tools = [{"type": "function", "name": "exec_command"}]

def post_response(**body):
    request = Request(endpoint, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=3) as response:
        raw = response.read()
    if body.get("stream"):
        events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith(b"data: ")]
        completed = events[-1]["response"]["output"]
        assert events[0]["item"] == completed[0]
        return events[-1]["response"]
    return json.loads(raw)

def post(**body):
    return post_response(**body)["output"]

cases = [line.split("\t", 1) for line in Path("experiments/native_terminal_curriculum.tsv").read_text().splitlines()]
baseline = [item["content"] for item in post(input="add 7 5") if item["type"] == "message"]
limited = post(input="add 7 5", max_output_tokens=2)
assert len(limited) == 1 and limited[0]["type"] == "message"
assert limited[0]["content"][0]["text"] == "s"
limited_stream = post(input="add 7 5", max_output_tokens=2, stream=True)
assert len(limited_stream) == 1 and limited_stream[0]["type"] == "message"
assert limited_stream[0]["content"] == limited[0]["content"]
for invalid_limit in (0, -1, 1.5, "2"):
    try:
        post(input="hi", max_output_tokens=invalid_limit)
    except HTTPError as error:
        assert error.code == 400
    else:
        raise AssertionError(f"Invalid output budget accepted: {invalid_limit!r}")
for _ in range(32):
    for action, example in cases:
        post(input=f"teach:external {example}=>{action}")
assert [item["content"] for item in post(input="add 7 5") if item["type"] == "message"] == baseline

for prompt, expected_cmd in (
    ("Count the lines in `receiving note.txt` in the terminal. Return only the number.",
     "exec -- wc -l < 'receiving note.txt'"),
    ("List entries in the directory `delivery queue` using the terminal. Give only the names.",
     "exec -- ls -1 -- 'delivery queue'"),
):
    (action,) = post(stream=True, input=prompt, tools=tools)
    assert action["type"] == "function_call" and action["name"] == "exec_command"
    assert json.loads(action["arguments"])["cmd"] == expected_cmd

def user(prompt):
    return {"role": "user", "content": [{"type": "input_text", "text": prompt}]}

listing = "List entries in the directory `delivery queue` using the terminal"
for next_clause, expected in (
    ("read the only file using the terminal. Reply with its exact contents.",
     "exec -- cat -- 'delivery queue/only file.txt'"),
    ("count the lines in the only file. Return only the number.",
     "exec -- wc -l < 'delivery queue/only file.txt'"),
):
    turn = user(f"{listing} then {next_clause}")
    (first_call,) = post(stream=True, input=[turn], tools=tools)
    assert json.loads(first_call["arguments"]) == {"cmd": "exec -- ls -1 -- 'delivery queue'"}
    listing_receipt = {"type": "function_call_output", "call_id": first_call["call_id"],
                       "output": "Process exited with code 0\nOutput:\nonly file.txt\n"}
    (followup,) = post(stream=True, input=[turn, first_call, listing_receipt], tools=tools)
    assert followup["type"] == "function_call" and followup["call_id"] != first_call["call_id"]
    assert json.loads(followup["arguments"]) == {"cmd": expected}
    assert post(stream=True, input=[turn, first_call, listing_receipt], tools=[])[0]["type"] == "message"
    for failed in (
        "Process exited with code 1\nOutput:\nonly file.txt\n",
        "Process exited with code 0\nOutput:\nonly file.txt\nother.txt\n",
        "Process exited with code 0\nOutput:\nnested/only file.txt\n",
        "Process exited with code 0\nOutput:\nquoted'name.txt\n",
    ):
        receipt = {**listing_receipt, "output": failed}
        assert post(stream=True, input=[turn, first_call, receipt], tools=tools)[0]["type"] == "message"
    mismatched_call = {**first_call, "arguments": json.dumps({"cmd": "exec -- ls -1 -- 'wrong folder'"})}
    assert post(stream=True, input=[turn, mismatched_call, listing_receipt], tools=tools)[0]["type"] == "message"
    final_receipt = {**listing_receipt, "call_id": followup["call_id"],
                     "output": "Process exited with code 0\nOutput:\nRECEIPT-CHAIN\n"}
    (final_reply,) = post(stream=True, input=[turn, first_call, listing_receipt, followup, final_receipt], tools=tools)
    assert final_reply["content"][0]["text"] == "RECEIPT-CHAIN"

history = [user("x" * 200), {"role": "assistant", "content": "y" * 200}, user("z" * 200), user("hi")]
bounded = post_response(stream=True, input=history)
assert bounded["usage"]["input_tokens"] == 2 * 204 + len("u: hi")

prompt = user("Read \x60receiving note.txt\x60 using the terminal. Reply with its exact contents.")
(call,) = post(stream=True, input=[prompt], tools=tools)
assert call["type"] == "function_call" and call["name"] == "exec_command"
assert json.loads(call["arguments"]) == {"cmd": "exec -- cat -- 'receiving note.txt'"}
assert post(stream=True, input=[prompt], tools=[])[0]["type"] == "message"
assert post(stream=True, input=[prompt], tools=tools, tool_choice="none")[0]["type"] == "message"
no_read = user("Without opening \x60receiving note.txt\x60, what is the extension?")
assert post(stream=True, input=[no_read], tools=tools)[0]["type"] == "message"
unsafe_path = user("Read \x60receiving'; printf bad\x60 using the terminal. Reply with its exact contents.")
assert post(stream=True, input=[unsafe_path], tools=tools)[0]["type"] == "message"

receipt = {"type": "function_call_output", "call_id": call["call_id"],
           "output": "Process exited with code 0\nOutput:\nRECEIPT-89d4\n"}
(answer,) = post(stream=True, input=[prompt, call, receipt], tools=tools)
assert answer["content"][0]["text"] == "RECEIPT-89d4"
try:
    post(stream=True, input=[prompt, call, {**receipt, "call_id": "different"}], tools=tools)
except HTTPError as error:
    assert error.code == 400
else:
    raise AssertionError("Unmatched output item was accepted")

# Distinguish the previous user message even when the assistant echoed "ok" in both threads.
dialogues = (("red now", "red"), ("blue yes", "blue"))
for _ in range(80):
    for opening, topic in dialogues:
        post(input=f"teach:{opening}=>ok")
        post(input=f"teach:u: {opening}\na: ok\nu: echo=>{topic}")
for opening, topic in dialogues:
    history = [
        {"role": "user", "content": "<environment_context>\nignore this setup metadata"},
        user(opening),
        {"role": "assistant", "content": [{"type": "output_text", "text": "ok"}]},
        user("echo"),
    ]
    for stream in (False, True):
        (reply,) = post(stream=stream, input=history)
        assert reply["content"][0]["text"] == topic, (stream, topic, reply)

def named(value):
    return f"My name is \x60{value}\x60."

for entry in ("Véra-11", "小林-17"):
    assert post(stream=True, input=[user(named(entry))], tools=tools)[0]["type"] == "message"

for _ in range(12):
    for opening, observed in ((named("Mira"), "ok"), (named("Omar"), "ok"),
                            ("Read \x60staging.txt\x60 using the terminal. Reply with its exact contents.", "file-key-17"),
                            ("Read \x60notes.md\x60 using the terminal. Reply with its exact contents.", "log-key-32")):
        post(input=f"teach:u: {opening}\na: {observed}\nu: repeat value=><res>")
        post(input=f"teach:u: {opening}\na: {observed}\nu: say hello=>hi")

def reply_to(history, prompt):
    (message,) = post(stream=True, input=[*history, user(prompt)], tools=tools)
    return message["content"][0]["text"]

for entry in ("Véra-11", "小林-17"):
    history = [user(named(entry)), {"role": "assistant", "content": "ok"}]
    assert reply_to(history, "repeat value") == entry
    assert reply_to(history, "say hello") == "hi"

history = [prompt, call, receipt, answer]
assert reply_to(history, "repeat value") == "RECEIPT-89d4"
foreign = {**receipt, "call_id": "wrong", "output": "Output:\nFAKE-RECEIPT\n"}
assert "FAKE-RECEIPT" not in reply_to([prompt, call, foreign, answer], "repeat value")
PY

or_stop=$(curl -fsS -X POST "http://127.0.0.1:${PORT}/v1/responses" \
  -H 'Content-Type: application/json' \
  -d '{"model":"ouroboros-0.4.0","input":"stop"}')
echo "$or_stop" | grep -q 'Graceful shutdown scheduled'
wait "$SRV_PID"
grep -q 'Summary: gens=90 ' /tmp/ouro_srv_$$.log
test "$(wc -c < "$STATE_FILE")" = 20848
trap - EXIT

rm -f "$STATE_FILE" "$arch_state" "$legacy_state" "$mind_legacy" "$corrupt_state" "$weights_file" /tmp/ouro_srv_$$.log
echo "ouroboros v0.4.0 full learnable speech+tool + Quine + OpenResponses tests passed!"
