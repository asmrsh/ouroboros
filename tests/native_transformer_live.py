"""Verify native readout learning and receipt matching in a live process."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import secrets
import shlex
import socket
import struct
import subprocess
from tempfile import TemporaryDirectory
import time
from urllib.request import ProxyHandler, Request, build_opener


def observe(process, binary, count_objective=False):
    trial_counters = ("trials", "promotions", "rejections", "guard_count", "guard_fixes",
                      "guard_regressions", "persistence_error", "self_choices", "self_choice",
                      "self_raw_choice", "feedback_updates", "guard_transfers",
                      "screened", "confirmations")
    wanted = {"ouro_transformer_live_updates", "ouro_transformer_live_delta", "live_weights",
              "ouro_transformer_live_project", "ouro_transformer_live_tokens", "row_keys",
              "ouro_transformer_live_rows", "ouro_transformer_live_later_delta",
              "ouro_transformer_live_exact_updates"}
    wanted.update("ouro_transformer_live_" + name for name in trial_counters)
    if count_objective:
        wanted.update(("target_text", "ouro_transformer_live_target_len",
                       "ouro_transformer_live_protected_trials", "protected_count", "shadow_protected",
                       "gate_example_count", "shadow_gate_examples", "operator_decisions",
                       "operator_choice", "operator_raw_choice"))
    symbols = {}
    for line in subprocess.check_output(["nm", "-n", binary], text=True).splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[2] in wanted:
            symbols[fields[2]] = int(fields[0], 16)
    assert wanted == symbols.keys()

    def snapshot():
        with Path(f"/proc/{process.pid}/mem").open("rb", buffering=0) as memory:
            def read(name, size):
                memory.seek(symbols[name])
                data = memory.read(size)
                assert len(data) == size
                return data

            entry = read("ouro_transformer_live_project", 14)
            row_count = struct.unpack("<Q", read("ouro_transformer_live_rows", 8))[0]
            rows = []
            if row_count:
                keys = struct.unpack(f"<{row_count}Q", read("row_keys", row_count * 8))
                weights = read("live_weights", row_count * 65536)
                rows = [
                    {"position": None if key & (1 << 62) else (0 if key & (1 << 59)
                                  else (key >> 32) & 0x2FFFFFFF),
                     "token": key & 0xFFFFFFFF,
                     "exact_only": bool(key >> 63),
                     "weights": hashlib.sha256(weights[i * 65536:(i + 1) * 65536]).hexdigest()}
                    for i, key in enumerate(keys)
                ]
                for row, key in zip(rows, keys, strict=True):
                    if key & (1 << 59):
                        row["activation_threshold"] = ((key >> 39) & 4095) / 4096
                        magnitude = ((key >> 51) & 63) / 2
                        row["activation_gain"] = -magnitude if key & (1 << 57) else magnitude
                    if key & (1 << 60):
                        row["objective"] = "double_line_count"
                    if key & (1 << 62):
                        anchor = (key >> 32) & 0x2FFFFFFF
                        row["previous_token"] = anchor & ((1 << 20) - 1)
                        row["anchor_distance"] = (anchor >> 20) + 1
            snapshot_state = {
                "pid": process.pid,
                "updates": struct.unpack("<Q", read("ouro_transformer_live_updates", 8))[0],
                "corrections": struct.unpack("<Q", read("ouro_transformer_live_exact_updates", 8))[0],
                "tokens": struct.unpack("<Q", read("ouro_transformer_live_tokens", 8))[0],
                "delta": struct.unpack("<f", read("ouro_transformer_live_delta", 4))[0],
                "later_delta": struct.unpack("<f", read("ouro_transformer_live_later_delta", 4))[0],
                "first_row": hashlib.sha256(read("live_weights", 65536)).hexdigest(),
                "rows": rows,
                "project_entry": entry.hex(),
            }
            snapshot_state.update({
                name: struct.unpack("<Q", read("ouro_transformer_live_" + name, 8))[0]
                for name in trial_counters
            })
            if count_objective:
                snapshot_state["protected_trials"] = struct.unpack(
                    "<Q", read("ouro_transformer_live_protected_trials", 8))[0]
                snapshot_state["protection_controls"] = struct.unpack("<I", read("protected_count", 4))[0]
                snapshot_state["active_protection"] = struct.unpack("<I", read("shadow_protected", 4))[0]
                snapshot_state["gate_examples"] = struct.unpack("<I", read("gate_example_count", 4))[0]
                snapshot_state["active_gate_examples"] = struct.unpack("<I", read("shadow_gate_examples", 4))[0]
                for name in ("operator_decisions", "operator_choice", "operator_raw_choice"):
                    snapshot_state[name] = struct.unpack("<i", read(name, 4))[0]
                size = struct.unpack("<Q", read("ouro_transformer_live_target_len", 8))[0]
                if size:
                    memory.seek(struct.unpack("<Q", read("target_text", 8))[0])
                    snapshot_state["teacher"] = memory.read(size).decode("ascii")
                else:
                    snapshot_state["teacher"] = None
        if entry.startswith(bytes.fromhex("ff2500000000")):
            target = int.from_bytes(entry[6:], "little")
            for mapping in Path(f"/proc/{process.pid}/maps").read_text().splitlines():
                bounds, permissions, *_ = mapping.split()
                start, end = (int(bound, 16) for bound in bounds.split("-"))
                if start <= target < end:
                    assert "x" in permissions and "w" not in permissions, mapping
                    snapshot_state["project_target_mapping"] = permissions
                    break
            assert "project_target_mapping" in snapshot_state
        return snapshot_state

    return snapshot


def commitment(nonce, receipt):
    mask = (1 << 64) - 1
    k0, k1 = (int(nonce[i:i + 16], 16) for i in (0, 16))
    a, b = 0x736F6D6570736575 ^ k0, 0x646F72616E646F6D ^ k1
    c, d = 0x6C7967656E657261 ^ k0, 0x7465646279746573 ^ k1

    def rol(word, count):
        return ((word << count) | (word >> (64 - count))) & mask

    def sipround():
        nonlocal a, b, c, d
        a = (a + b) & mask
        b = rol(b, 13) ^ a
        a = rol(a, 32)
        c = (c + d) & mask
        d = rol(d, 16) ^ c
        a = (a + d) & mask
        d = rol(d, 21) ^ a
        c = (c + b) & mask
        b = rol(b, 17) ^ c
        c = rol(c, 32)

    payload = receipt.encode() if isinstance(receipt, str) else receipt
    whole = len(payload) // 8 * 8
    words = [int.from_bytes(payload[i:i + 8], "little") for i in range(0, whole, 8)]
    words.append((len(payload) << 56) | int.from_bytes(payload[whole:], "little"))
    for word in words:
        d ^= word
        sipround()
        sipround()
        a ^= word
    c ^= 255
    for _ in range(4):
        sipround()
    return f"{a ^ b ^ c ^ d:016x}"


def committed_guards(receipts):
    next_digest = "0" * 16
    reveals = []
    for line in reversed(tuple(receipts)):
        nonce = secrets.token_hex(16)
        reveals.append({"ouroboros_live_nonce": nonce, "ouroboros_live_guard_next": next_digest})
        next_digest = commitment(nonce, line.encode() + int(next_digest, 16).to_bytes(8, "little"))
    return next_digest, list(reversed(reveals))


def run(url, root, snapshot, expect_capacity_rejection=False, correction=False, trial=False,
        state_path=None, restored=0, self_trial=False, feedback=False, feedback_restart=None,
        architecture=False, graph=False, search_stage=None, confirm=None):
    http = build_opener(ProxyHandler({}))
    tools = [{"type": "function", "name": "exec_command",
              "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}},
                             "required": ["cmd"]}}]
    path = "receipt note.txt"
    marker = "MAPLE-RECEIPT-8391"
    (root / path).write_text(marker + "\n", encoding="utf-8")
    prompt = {"role": "user", "content": f"Read `{path}` with the terminal. Respond with exactly the line from the file."}

    def post(items, **options):
        data = json.dumps({"input": items, "tools": tools, **options}).encode()
        request = Request(url + "/responses", data=data, headers={"Content-Type": "application/json"})
        with http.open(request, timeout=90) as response:
            item, = json.load(response)["output"]
        return item

    def start():
        call = post([prompt])
        assert call["type"] == "function_call" and call["name"] == "exec_command", call
        assert shlex.split(json.loads(call["arguments"])["cmd"]) == ["exec", "--", "cat", "--", path], call
        return call

    def result(call, status=0, stdout=None, **options):
        stdout = marker + "\n" if stdout is None else stdout
        receipt = {"type": "function_call_output", "call_id": call["call_id"],
                   "output": f"Process exited with code {status}\nFinal output:\n{stdout}"}
        return post([prompt, call, receipt], **options)

    def exact(item, expected=marker):
        assert item["type"] == "message", item
        assert item["content"][0]["text"] == expected, item

    def send(target, mode, **metadata):
        (root / path).write_text(target + "\n", encoding="utf-8")
        call = start()
        command = shlex.split(json.loads(call["arguments"])["cmd"])[2:]
        stdout = subprocess.run(command, cwd=root, text=True, check=True,
                                capture_output=True, timeout=5).stdout
        assert stdout == target + "\n"
        return result(call, stdout=stdout, metadata={"ouroboros_live_target": mode, **metadata})

    if confirm:
        if confirm == "restored":
            exact(send("7|A  C", "exact_guard"), "7|A  C")
            return snapshot()
        if confirm == "suite":
            nonce = secrets.token_hex(16)
            fresh = "7|A  C"
            guards = ("A  C", marker, "00123")
            head, reveals = committed_guards(guards)
            trial = {"ouroboros_live_commitment": commitment(nonce, fresh)}
            exact(send("A  B", "exact_confirm_trial", **trial, ouroboros_live_guard_suite="0" * 16), "A")
            assert snapshot()["trials"] == 0
            exact(send("A  B", "exact_confirm_trial", **trial, ouroboros_live_guard_suite=head), "A")
            exact(send(marker, "exact_guard", **reveals[1]))
            exact(send("A  C", "exact_guard"), "A")
            assert snapshot()["guard_count"] == 0
            exact(send("A  C", "exact_guard", **reveals[0]), "A")
            exact(send("A  C", "exact_guard", **reveals[0]), "A")
            exact(send(marker, "exact_guard", **reveals[1]))
            exact(send(fresh, "exact_confirm", ouroboros_live_nonce=nonce), "7|A")
            unfinished = snapshot()
            assert unfinished["guard_count"] == 2
            assert unfinished["screened"] == unfinished["updates"] == unfinished["confirmations"] == 0
            assert not state_path.exists()
            exact(send("00123", "exact_guard", **reveals[2]), "00123")
            screened = snapshot()
            assert screened["guard_count"] == 3 and screened["screened"] == 1
            assert screened["updates"] == 0 and not state_path.exists()
            exact(send(fresh, "exact_confirm", ouroboros_live_nonce=nonce), "7|A")
            promoted = snapshot()
            assert promoted["updates"] == promoted["confirmations"] == promoted["promotions"] == 1
            exact(send(fresh, "exact_receipt"), fresh)
            return {"unfinished": unfinished, "screened": screened, "promoted": promoted}
        target, baseline = {"accept": ("7|A  C", "7|A"), "reject": ("YES", "YES"),
                            "reuse": ("A  C", "A")}[confirm]

        assert commitment("07060504030201000f0e0d0c0b0a0908", "") == "726fdb47dd0e0e31"
        nonce = secrets.token_hex(16)
        ticket = commitment(nonce, target)
        before = snapshot()
        exact(send("A  B", "exact_confirm_trial", ouroboros_live_commitment="invalid"), "A")
        assert snapshot() == before
        exact(send("A  B", "exact_confirm_trial", ouroboros_live_commitment=ticket), "A")
        proposed = snapshot()
        assert proposed["trials"] == 1 and proposed["self_choice"] == 1
        exact(send(target, "exact_confirm", ouroboros_live_nonce=nonce), baseline)
        assert snapshot() == proposed, "Even the right receipt cannot confirm before screening."

        exact(send("A  C", "exact_guard"), "A")
        exact(send(marker, "exact_guard"))
        screened = snapshot()
        assert screened["screened"] == 1 and screened["guard_fixes"] == 1
        assert screened["updates"] == screened["guard_transfers"] == 0
        assert not state_path.exists()
        unchanged = {**screened, "delta": 0.0, "later_delta": 0.0}
        exact(send(target, "exact_guard"), baseline)
        exact(send(target, "exact_confirm", ouroboros_live_nonce="0" * 32), baseline)
        exact(send("00123", "exact_confirm", ouroboros_live_nonce=nonce), "00123")
        assert snapshot() == unchanged and not state_path.exists()

        exact(send(target, "exact_confirm", ouroboros_live_nonce=nonce), baseline)
        final = snapshot()
        if confirm == "reuse":
            assert final == unchanged and not state_path.exists(), "The audited line cannot be a screening receipt."
            return {"confirmation": target, "screened": screened, "result": final}
        assert final["confirmations"] == 1 and final["guard_count"] == 3
        if confirm == "accept":
            assert final["updates"] == final["promotions"] == final["guard_transfers"] == 1
            assert final["guard_fixes"] == 2 and final["feedback_updates"] == 1
            exact(send(target, "exact_guard"), target)
        else:
            assert final["updates"] == final["promotions"] == 0
            assert final["rejections"] == final["feedback_updates"] == 1
            assert final["rows"] == [] and final["project_entry"] == before["project_entry"]
        assert state_path.read_bytes().startswith(b"OURLIVE6")
        return {"confirmation": target, "before": before, "screened": screened, "result": final}

    if search_stage is not None:
        initial = snapshot()
        if search_stage == 2:
            assert initial["updates"] == 1 and initial["feedback_updates"] == 2
            exact(send("A  C", "exact_guard"), "A  C")
            exact(send("7|A  C", "exact_guard"), "7|A")
            return initial

        assert initial["updates"] == 0 and initial["feedback_updates"] == search_stage
        exact(send("A  B", "exact_search_trial"), "A")
        proposed = snapshot()
        assert proposed["self_raw_choice"] == 1
        assert proposed["self_choice"] == (1 if search_stage == 0 else 0)
        exact(send("A  C", "exact_guard"), "A")
        exact(send(marker, "exact_guard"))
        outcome = snapshot()
        assert outcome["feedback_updates"] == search_stage + 1
        assert outcome["guard_fixes"] == 1 and outcome["guard_regressions"] == 0
        assert state_path.read_bytes().startswith(b"OURLIVE6")
        if search_stage == 0:
            assert outcome["updates"] == 0 and outcome["rejections"] == 1
            assert outcome["rows"] == [] and outcome["project_entry"] == initial["project_entry"]
        else:
            assert outcome["updates"] == outcome["promotions"] == 1 and outcome["rejections"] == 0
            assert len(outcome["rows"]) == 2
            assert all(row["position"] == 1 and "previous_token" not in row for row in outcome["rows"])
            exact(send("A  C", "exact_guard"), "A  C")
        return {"initial": initial, "proposed": proposed, "outcome": outcome}

    if architecture:
        before = snapshot()
        local_guard = "A  C"
        portable_guard = "7|A  C"
        training_mode = "exact_graph_trial" if graph else "exact_arch_trial"
        decision = 1 if graph else 4
        if restored:
            exact(send(portable_guard, "exact_guard"), portable_guard)
            exact(send("11A  X", "exact_guard"), "11A  X")
            exact(send(portable_guard, "untagged"), "7|A")
            return snapshot()

        exact(send("A  B", training_mode), "A")
        assert snapshot()["self_choice"] == decision
        exact(send(local_guard, "exact_guard"), "A")
        exact(send(marker, "exact_guard"))
        same_position = snapshot()
        assert same_position["guard_fixes"] == same_position["rejections"] == 1
        assert same_position["guard_transfers"] == same_position["updates"] == 0
        assert same_position["project_entry"] == before["project_entry"] and not state_path.exists()

        exact(send("A  B", training_mode), "A")
        exact(send("11A  X", "exact_guard"), "11A  X")
        exact(send(portable_guard, "exact_guard"), "7|A")
        promoted = snapshot()
        assert promoted["guard_transfers"] == promoted["promotions"] == promoted["updates"] == 1
        assert promoted["guard_fixes"] == 2 and promoted["guard_regressions"] == 0
        assert promoted["self_choice"] == decision and promoted["tokens"] == 2 and len(promoted["rows"]) == 2
        expected, mistaken = promoted["rows"]
        assert mistaken["previous_token"] == 32 and mistaken["anchor_distance"] == 1
        if graph:
            # First digit 0 keeps the expected-token edge at the error
            # position. Second digit 1 makes the mistaken-token edge shared.
            assert expected["position"] == 1 and "previous_token" not in expected
        else:
            assert expected["position"] is None and expected["previous_token"] == 32
        assert state_path.read_bytes().startswith(b"OURLIVE4")
        exact(send(portable_guard, "exact_guard"), portable_guard)
        return {"before": before, "same_position_rejected": same_position, "promoted": promoted,
                "training": "A  B", "cross_position_guard": portable_guard, "baseline": "7|A"}

    training_mode = "exact_self_trial" if self_trial else "exact_trial"
    if feedback_restart is not None:
        start_state = snapshot()
        if feedback_restart == 2:
            exact(send("A  C", "exact_guard"), "A  C")
            assert start_state["updates"] == 1 and start_state["feedback_updates"] == 3
            return {"restored": start_state}

        target = marker + "   "
        assert start_state["feedback_updates"] == max(0, feedback_restart) and start_state["updates"] == 0
        exact(send(target, "exact_self_trial"))
        decision = snapshot()
        assert decision["self_raw_choice"] == 2
        assert decision["self_choice"] == (3 if feedback_restart == 1 else 2)
        send("CEDAR-RECEIPT-2467   ", "exact_guard")
        exact(send(marker, "exact_guard"))
        rejected = snapshot()
        if feedback_restart == -1:
            assert rejected["feedback_updates"] == rejected["updates"] == 0
            assert rejected["persistence_error"] == rejected["rejections"] == 1
            assert state_path.is_dir()
            exact(send(target, "exact_self_trial"))
            assert snapshot()["self_choice"] == 2, "An unsaved reward must not bias another decision."
            return rejected
        assert rejected["feedback_updates"] == feedback_restart + 1
        assert rejected["updates"] == 0 and rejected["rows"] == []
        assert rejected["project_entry"] == start_state["project_entry"]
        stored = state_path.read_bytes()
        assert stored.startswith(b"OURLIVE3")
        assert struct.unpack_from("<II", stored, 24) == (0, 0)
        outcome = {"start": start_state, "decision": decision, "rejected": rejected,
                   "feedback_only_bytes": len(stored)}
        if feedback_restart == 1:
            exact(send("A  B", "exact_self_trial"), "A")
            exact(send("A  C", "exact_guard"), "A")
            exact(send(marker, "exact_guard"))
            promoted = snapshot()
            assert promoted["updates"] == 1 and promoted["feedback_updates"] == 3
            exact(send("A  C", "exact_guard"), "A  C")
            outcome["promoted"] = promoted
        return outcome

    if feedback:
        before = snapshot()
        target = marker + "   "
        exact(send(target, "exact_self_trial"))
        first = snapshot()
        assert first["self_raw_choice"] == first["self_choice"] == 2
        assert first["feedback_updates"] == first["updates"] == 0
        send("CEDAR-RECEIPT-2467   ", "exact_guard")
        exact(send(marker, "exact_guard"))
        rejected = snapshot()
        assert rejected["rejections"] == rejected["feedback_updates"] == 1
        assert rejected["updates"] == 0 and rejected["project_entry"] == before["project_entry"]

        exact(send(target, "exact_self_trial"))
        retried = snapshot()
        assert retried["self_raw_choice"] == 2 and retried["self_choice"] == 3
        assert retried["trials"] == 2 and retried["updates"] == 0
        send("CEDAR-RECEIPT-2467   ", "exact_guard")
        exact(send(marker, "exact_guard"))
        again = snapshot()
        assert again["rejections"] == again["feedback_updates"] == 2 and again["updates"] == 0

        exact(send("A  B", "exact_self_trial"), "A")
        other = snapshot()
        assert other["self_raw_choice"] == other["self_choice"] == 2
        exact(send("YES", "exact_guard"), "YES")
        exact(send("00123", "exact_guard"), "00123")
        other_rejected = snapshot()
        assert other_rejected["rejections"] == other_rejected["feedback_updates"] == 3
        exact(send("A  B", "exact_self_trial"), "A")
        improved_choice = snapshot()
        assert improved_choice["self_raw_choice"] == 2 and improved_choice["self_choice"] == 1
        exact(send("A  C", "exact_guard"), "A")
        exact(send(marker, "exact_guard"))
        learned = snapshot()
        assert learned["promotions"] == learned["updates"] == learned["guard_fixes"] == 1
        assert learned["feedback_updates"] == 4 and len(learned["rows"]) == 2
        exact(send("A  C", "exact_guard"), "A  C")
        return {"before": before, "first_choice": first, "rejected": rejected,
                "retry_choice": retried, "retry_rejected": again, "unrelated_choice": other,
                "unrelated_rejected": other_rejected, "improved_choice": improved_choice,
                "independent_improvement": learned}

    if restored:
        exact(send("A  C", "exact_guard"), "A  C")
        exact(send(marker, "exact_guard"))
        loaded = snapshot()
        assert loaded["updates"] == restored and loaded["trials"] == 0
        if restored == 2:
            exact(send("A   C", "exact_guard"), "A   C")
            return snapshot()

        data = state_path.read_bytes()
        exact(send("A   B", training_mode), "A")
        assert state_path.read_bytes() == data
        exact(send("A   C", "exact_guard"), "A  C")
        assert state_path.read_bytes() == data
        exact(send("A  C", "exact_guard"), "A  C")
        improved = snapshot()
        assert improved["updates"] == improved["promotions"] == 2
        assert improved["guard_count"] == 2 and improved["guard_fixes"] == 1
        if self_trial:
            assert improved["self_choices"] == 1 and improved["self_choice"] == 2 and improved["tokens"] == 2
        assert state_path.read_bytes() != data
        exact(send("A   C", "exact_guard"), "A   C")
        return loaded, improved

    if trial:
        initial = snapshot()
        if self_trial:
            exact(send(marker, training_mode))
            assert snapshot() == initial, "An exact answer does not need a private decision."
        exact(send("A  B", training_mode), "A")
        staged = snapshot()
        expected = {**initial, "trials": 1}
        if self_trial:
            expected.update(self_choices=1, self_choice=2, self_raw_choice=2)
        assert staged == expected
        if state_path:
            assert not state_path.exists(), "A candidate must stay off disk until both guards pass."

        exact(send("A  B", "exact_guard"), "A")
        assert snapshot() == staged, "Training text must not count as a guard."
        exact(send("A  C", "exact_guard"), "A")
        first = snapshot()
        assert first["guard_count"] == first["guard_fixes"] == 1
        assert first["updates"] == 0 and first["rows"] == [] and first["project_entry"] == initial["project_entry"]
        if state_path:
            assert not state_path.exists()
        exact(send("A  C", "exact_guard"), "A")
        assert snapshot()["guard_count"] == 1, "Same guard text must not count twice."

        exact(send(marker, "exact_guard"))
        accepted = snapshot()
        assert accepted["guard_count"] == 2 and accepted["guard_fixes"] == 1
        assert accepted["trials"] == accepted["updates"] == accepted["promotions"] == 1
        assert accepted["tokens"] == len(accepted["rows"]) == (1 if self_trial else 2)
        if self_trial:
            assert accepted["rows"][0]["token"] == 220, "The chosen edit adds only the expected space token."
        assert accepted["project_entry"].startswith("ff2500000000")
        assert accepted["project_target_mapping"] == "r-xp"
        if state_path:
            persisted = state_path.read_bytes()
            assert persisted.startswith(b"OURLIVE3" if self_trial else b"OURLIVE1")
        exact(send("A  C", "exact_guard"), "A  C")
        assert snapshot()["guard_count"] == 2, "Without a pending candidate, a guard must not train."

        if state_path:
            exact(send(marker + "   ", "exact_receipt"))
            assert snapshot()["updates"] == 1
            assert state_path.read_bytes() == persisted

        exact(send(marker + "   ", "exact_trial"))
        before_rejection = snapshot()
        assert before_rejection["trials"] == 2 and before_rejection["rows"] == accepted["rows"]
        send("CEDAR-RECEIPT-2467   ", "exact_guard")
        exact(send(marker, "exact_guard"))
        rejected = snapshot()
        assert rejected["trials"] == 2 and rejected["promotions"] == rejected["rejections"] == 1
        assert rejected["guard_count"] == 4 and rejected["guard_regressions"] == 0
        assert rejected["updates"] == 1 and rejected["rows"] == accepted["rows"]
        assert rejected["project_entry"] == accepted["project_entry"]
        assert initial["pid"] == accepted["pid"] == rejected["pid"]
        if state_path:
            assert state_path.read_bytes() == persisted, "A rejected candidate must not change the file."
        exact(send("A  C", "exact_guard"), "A  C")
        return {"initial": initial, "staged": staged, "first_guard": first,
                "accepted": accepted, "rejected": rejected}

    if correction:
        target = marker + "   "
        metadata = {"metadata": {"ouroboros_live_target": "exact_receipt"}}
        (root / path).write_text(target + "\n", encoding="utf-8")

        def read(call):
            command = shlex.split(json.loads(call["arguments"])["cmd"])[2:]
            completed = subprocess.run(command, cwd=root, text=True, check=True,
                                       capture_output=True, timeout=5)
            assert completed.stdout == target + "\n"
            return completed.stdout

        before = snapshot()
        baseline = start()
        exact(result(baseline, stdout=read(baseline)))
        invalid = start()
        stdout = read(invalid)
        result(invalid, status=1, stdout=stdout, **metadata)
        exact(result(invalid, stdout=stdout, **metadata))
        truncated = start()
        result(truncated, stdout=read(truncated), max_output_tokens=1, **metadata)
        assert snapshot() == before

        wrong = start()
        stdout = read(wrong)
        changed = {**wrong, "arguments": json.dumps({"cmd": "exec -- 'cat' '--' 'other.txt'"})}
        exact(result(changed, stdout=stdout, **metadata))
        assert snapshot() == before
        exact(result(wrong, stdout=stdout, **metadata))
        learned = snapshot()
        assert learned["pid"] == before["pid"]
        assert learned["updates"] == learned["corrections"] == 1
        assert learned["project_target_mapping"] == "r-xp"
        assert learned["tokens"] == len(learned["rows"]) == 2
        expected, rejected = learned["rows"]
        assert expected["exact_only"] and rejected["exact_only"]
        assert expected["position"] == rejected["position"]
        assert expected["token"] != rejected["token"]
        assert expected["weights"] != rejected["weights"]
        exact(result(wrong, stdout=stdout, **metadata))
        assert snapshot() == learned

        attempts = []
        for _ in range(5):
            fresh = start()
            answer = result(fresh, stdout=read(fresh), **metadata)["content"][0]["text"]
            attempts.append(answer)
            if answer == target:
                break
        else:
            raise AssertionError({"target": target, "attempts": attempts, "state": snapshot()})
        corrected = snapshot()
        assert corrected["pid"] == before["pid"]
        assert corrected["project_entry"] == learned["project_entry"]
        assert all(row["exact_only"] for row in corrected["rows"])

        ordinary = start()
        exact(result(ordinary, stdout=read(ordinary)))
        assert snapshot() == {**corrected, "delta": 0.0, "later_delta": 0.0}
        return {"target": target, "baseline": marker, "after_first_correction": learned,
                "attempts": attempts, "after_matching_receipt": corrected}

    mundane = [{"role": "user", "content": "Name a common fruit in one word."}]
    ordinary = post(mundane)
    assert ordinary["type"] == "message", ordinary
    before = snapshot()
    failed = start()
    result(failed, status=1)
    exact(result(failed))
    assert snapshot() == before, "A failed call must not be teachable by replaying it as success."

    truncated = start()
    partial = result(truncated, max_output_tokens=1)
    assert partial["content"][0]["text"] != marker
    exact(result(truncated))
    assert snapshot() == before, "Truncation or retry must not publish any of the buffered tokens."

    first = start()
    changed_command = {**first, "arguments": json.dumps({"cmd": "exec -- 'cat' '--' 'other.txt'"})}
    result(changed_command)
    assert snapshot() == before, "A matching ID with different arguments cannot teach the model."
    command = shlex.split(json.loads(first["arguments"])["cmd"])[2:]
    read = subprocess.run(command, cwd=root, text=True, check=True, capture_output=True, timeout=5)
    assert read.stdout == marker + "\n"
    exact(result(first, stdout=read.stdout))
    learned = snapshot()
    assert learned["updates"] == 1 and learned["first_row"] != before["first_row"]
    assert learned["tokens"] == len(learned["rows"]) > 1
    assert [row["position"] for row in learned["rows"]] == list(range(learned["tokens"]))
    assert learned["delta"] == learned["later_delta"] == 0.0
    assert before["project_entry"].startswith("c3")
    assert learned["project_entry"].startswith("ff2500000000")
    exact(result(first))
    assert snapshot() == learned, "The same successful receipt must not train twice."

    second = start()
    assert first["call_id"] != second["call_id"]
    reread = subprocess.run(command, cwd=root, text=True, check=True, capture_output=True, timeout=5)
    assert reread.stdout == read.stdout
    exact(result(second, stdout=reread.stdout))
    reinforced = snapshot()
    assert reinforced["updates"] == 2 and reinforced["first_row"] != learned["first_row"]
    assert reinforced["tokens"] == 2 * learned["tokens"]
    assert len(reinforced["rows"]) == len(learned["rows"])
    for first_row, second_row in zip(learned["rows"], reinforced["rows"], strict=True):
        assert first_row["position"] == second_row["position"] and first_row["token"] == second_row["token"]
        assert first_row["weights"] != second_row["weights"]
    assert reinforced["project_entry"] == learned["project_entry"]
    assert 0.24 <= reinforced["delta"] <= 0.26 and 0.24 <= reinforced["later_delta"] <= 0.26, reinforced
    assert before["pid"] == learned["pid"] == reinforced["pid"]

    next_marker = "CEDAR-RECEIPT-2467-OK"
    (root / path).write_text(next_marker + "\n", encoding="utf-8")
    third = start()
    fresh = subprocess.run(command, cwd=root, text=True, check=True, capture_output=True, timeout=5)
    assert fresh.stdout == next_marker + "\n"
    exact(result(third, stdout=fresh.stdout), next_marker)
    expanded = snapshot()
    assert expanded["pid"] == before["pid"] and expanded["project_entry"] == reinforced["project_entry"]
    if expect_capacity_rejection:
        assert expanded == {**reinforced, "delta": expanded["delta"], "later_delta": expanded["later_delta"]}, (
            "An answer that exceeds row capacity must leave all weights unchanged."
        )
    else:
        assert expanded["updates"] == 3 and expanded["tokens"] > reinforced["tokens"] + 1
        old_keys = {(row["position"], row["token"]) for row in reinforced["rows"]}
        new_keys = {(row["position"], row["token"]) for row in expanded["rows"]}
        assert old_keys < new_keys

    later = post(mundane)
    assert later["type"] == "message" and later["content"] == ordinary["content"], (ordinary, later)
    assert snapshot() == {**expanded, "delta": 0.0, "later_delta": 0.0}
    return {"before": before, "after_first_receipt": learned, "after_second_receipt": reinforced,
            "after_different_receipt": expanded,
            "ordinary_answer": later["content"][0]["text"]}


def verify_double_count(url, root, snapshot, state, restored=False, protection=False, audit=False,
                        guard_suite=False, multi_control=False, activation_gate=False, gate_examples=False,
                        self_operator=False):
    http = build_opener(ProxyHandler({}))
    tools = [{"type": "function", "name": "exec_command",
              "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}},
                             "required": ["cmd"]}}]

    def post(items, **options):
        request = Request(url + "/responses", json.dumps({"input": items, "tools": tools, **options}).encode(),
                          headers={"Content-Type": "application/json"})
        with http.open(request, timeout=90) as response:
            item, = json.load(response)["output"]
        return item

    def send(path, count, mode, *, stdout=None, **extra):
        (root / path).write_text("a line\n" * count, encoding="utf-8")
        prompt = {"role": "user", "content":
                  f"Run wc -l -- on `{path}` in the terminal. Reply with double the count, as an integer only."}
        call = post([prompt])
        assert call["type"] == "function_call" and call["name"] == "exec_command", call
        command = shlex.split(json.loads(call["arguments"])["cmd"])
        assert command == ["exec", "--", "wc", "-l", "--", path], call
        if stdout is None:
            stdout = subprocess.run(command[2:], cwd=root, text=True, check=True,
                                    capture_output=True, timeout=5).stdout
            assert stdout == f"{count} {path}\n"
        receipt = {"type": "function_call_output", "call_id": call["call_id"],
                   "output": f"Process exited with code 0\nFinal output:\n{stdout}"}
        result = post([prompt, call, receipt], metadata={
            "ouroboros_live_target": mode, "ouroboros_live_objective": "double_line_count", **extra})
        return result["content"][0]["text"] if result["type"] == "message" else None

    train, guard, control, fresh = ("receipt note.txt", "receipt sheet.txt",
                                     "receipt log.txt", "receipt list.txt")
    if audit:
        counts = (0, 1, 2, 3, 5, 7, 8, 9, 11, 13, 23)
        return {count: send("receipt check.txt", count, "exact_receipt") for count in counts}
    nonce = secrets.token_hex(16)
    ticket = commitment(nonce, f"1 {fresh}")
    start = snapshot()
    if activation_gate and restored:
        if start["updates"]:
            for path, count in (("receipt check.txt", 2), ("receipt check.txt", 3),
                                ("receipt data.txt", 8), (control, 23)):
                assert send(path, count, "exact_receipt") == str(count * 2), (path, count)
            if gate_examples:
                assert send("receipt check.txt", 23, "exact_receipt") == "46"
        return snapshot()
    if guard_suite:
        controls = ((guard, 8), (control, 23), ("receipt check.txt", 2), ("receipt check.txt", 3))
        expected_incumbents = ("44", "46", "4", "6")
        trials = []
        for expected_guards in (2, 3):
            nonce = secrets.token_hex(16)
            head, reveals = committed_guards(f"{count} {path}" for path, count in controls)
            assert send(train, 8, "exact_confirm_trial",
                        ouroboros_live_commitment=commitment(nonce, f"8 {fresh}"),
                        ouroboros_live_guard_suite=head) == "44"
            proposed = snapshot()
            guard_checks = proposed["guard_count"]
            for (path, count), expected, reveal in zip(controls[:expected_guards],
                                                       expected_incumbents, reveals):
                actual = send(path, count, "exact_guard", **reveal)
                assert actual == expected, (path, count, expected, actual)
            rejected = snapshot()
            assert rejected["guard_count"] == guard_checks + expected_guards, rejected
            assert rejected["guard_regressions"] == proposed["guard_regressions"] + 1, rejected
            assert rejected["screened"] == rejected["updates"] == 0, rejected
            assert send(fresh, 8, "exact_confirm", ouroboros_live_nonce=nonce) == "44"
            assert snapshot()["confirmations"] == 0
            trials.append({"proposed": proposed, "rejected": rejected})
        assert trials[1]["proposed"]["protected_trials"] == 1
        if gate_examples:
            assert send("receipt data.txt", 8, "exact_gate_example") == "44"
            collected = snapshot()
            assert collected["gate_examples"] == 1 and collected["updates"] == 0, collected
            assert send("receipt data.txt", 8, "exact_gate_example") == "44"
            assert snapshot()["gate_examples"] == 1
            controls += (("receipt check.txt", 23),)
            expected_incumbents += ("46",)
        if multi_control or activation_gate:
            assert trials[1]["rejected"]["protection_controls"] == 2
            operator_metadata = ({} if self_operator else
                                 {"ouroboros_live_gate": "activation" if activation_gate else "linear"})
            for _ in range(8 if self_operator else 5):
                nonce = secrets.token_hex(16)
                head, reveals = committed_guards(f"{count} {path}" for path, count in controls)
                assert send(train, 8, "exact_confirm_trial",
                            ouroboros_live_commitment=commitment(nonce, f"8 {fresh}"),
                            ouroboros_live_guard_suite=head,
                            **operator_metadata) == "44"
                proposed = snapshot()
                if proposed["trials"] == trials[-1]["proposed"]["trials"]:
                    break
                assert proposed["active_protection"] >= 2, proposed
                if gate_examples and (not self_operator or proposed["operator_choice"] == 1):
                    assert proposed["active_gate_examples"] == 1, proposed
                if self_operator:
                    assert proposed["operator_decisions"] > 0 and proposed["operator_choice"] in (0, 1), proposed
                for (path, count), expected, reveal in zip(controls, expected_incumbents, reveals):
                    assert send(path, count, "exact_guard", **reveal) == expected, (path, count)
                    evaluated = snapshot()
                    if evaluated["rejections"] > proposed["rejections"]:
                        break
                assert send(fresh, 8, "exact_confirm", ouroboros_live_nonce=nonce) == "44"
                outcome = snapshot()
                trials.append({"proposed": proposed, "result": outcome})
                if outcome["updates"]:
                    assert send("receipt data.txt", 8, "exact_receipt") == "16"
                    break
            assert len(trials) >= 3
            assert state.read_bytes().startswith(b"OURLIVE9" if activation_gate else b"OURLIVE8")
            if activation_gate:
                promoted = trials[-1]["result"]
                assert promoted["updates"] == promoted["promotions"] == 1, promoted
                assert any("activation_threshold" in row for row in promoted["rows"]), promoted
                if self_operator:
                    assert {trial["proposed"]["operator_choice"] for trial in trials[2:]} == {0, 1}
                    assert trials[-1]["proposed"]["operator_choice"] == 1
        for (path, count), expected in zip(controls[1:], expected_incumbents[1:]):
            assert send(path, count, "exact_receipt") == expected, (path, count)
        return {"guards": [(path, count) for path, count in controls], "trials": trials}
    if protection:
        if restored:
            assert start["updates"] == 1
            assert send("receipt check.txt", 8, "exact_receipt") == "16"
            assert send("receipt log.txt", 23, "exact_receipt") == "46"
            return snapshot()
        assert send(train, 8, "exact_confirm_trial",
                    ouroboros_live_commitment=commitment(nonce, f"8 {fresh}")) == "44"
        assert send(guard, 8, "exact_guard") == "44"
        assert send(control, 23, "exact_guard") == "46"
        unprotected = snapshot()
        assert unprotected["guard_regressions"] == 1 and unprotected["updates"] == 0, unprotected

        nonce = secrets.token_hex(16)
        assert send(train, 8, "exact_confirm_trial",
                    ouroboros_live_commitment=commitment(nonce, f"8 {fresh}")) == "44"
        protected = snapshot()
        assert protected["protected_trials"] == 1 and protected["self_choice"] != unprotected["self_choice"]
        assert send(guard, 8, "exact_guard") == "44"
        assert send("receipt data.txt", 23, "exact_guard") == "46"
        screened = snapshot()
        assert screened["updates"] == 0 and screened["screened"] == 1, screened
        assert send(fresh, 8, "exact_confirm", ouroboros_live_nonce=nonce) == "44"
        promoted = snapshot()
        assert promoted["updates"] == promoted["promotions"] == 1, promoted
        assert state.read_bytes().startswith(b"OURLIVE7")
        assert send("receipt check.txt", 8, "exact_receipt") == "16"
        assert send(control, 23, "exact_receipt") == "46"
        return {"unprotected": unprotected, "protected": protected,
                "screened": screened, "promoted": promoted}
    if restored:
        assert start["feedback_updates"] == 1 and start["updates"] == 0
        assert send(train, 1, "exact_confirm_trial", ouroboros_live_commitment=ticket) == "4"
        retry = snapshot()
        assert retry["teacher"] == "2" and retry["trials"] == 1 and retry["self_choice"] != 0
        return {"loaded": start, "retry": retry}

    # A malformed or overflowing tool response has no authority to teach.
    for invalid in ("1x receipt note.txt\n", "9223372036854775808 receipt note.txt\n"):
        send(train, 1, "exact_confirm_trial", stdout=invalid, ouroboros_live_commitment=ticket)
        assert snapshot() == start
    send(train, 0, "exact_receipt")
    assert snapshot() == {**start, "teacher": "0"}
    send(train, 1, "exact_receipt", stdout="  9223372036854775807 receipt note.txt\n")
    assert snapshot() == {**start, "teacher": "18446744073709551614"}
    assert send(train, 1, "exact_confirm_trial", ouroboros_live_commitment=ticket) == "4"
    proposed = snapshot()
    assert proposed["teacher"] == "2" and proposed["trials"] == 1 and proposed["self_choice"] == 0
    assert proposed["updates"] == 0 and not state.exists()
    assert send(guard, 1, "exact_guard") == "4"
    assert snapshot()["teacher"] == "2"
    control_answer = send(control, 23, "exact_guard")
    assert control_answer == "46", control_answer
    rejected = snapshot()
    assert rejected["teacher"] == "46" and rejected["guard_count"] == 2
    assert rejected["rejections"] == rejected["feedback_updates"] == 1
    assert rejected["updates"] == rejected["promotions"] == 0
    assert rejected["guard_regressions"] == 1, rejected
    assert rejected["project_entry"] == start["project_entry"] and rejected["rows"] == []
    assert state.read_bytes().startswith(b"OURLIVE7")
    assert send(fresh, 1, "exact_confirm", ouroboros_live_nonce=nonce) == "4"
    assert snapshot()["confirmations"] == 0
    return {"proposed": proposed, "rejected": rejected}


def server_command(binary, weights, state=None):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    command = [binary, "--serve-only", "--serve", str(port), "--transformer-weights", weights, "--transformer-live"]
    if state is not None:
        command.extend(["--transformer-live-state", state])
    return command, f"http://127.0.0.1:{port}/v1"


@contextmanager
def running_server(binary, weights, state=None):
    command, url = server_command(binary, weights, state)
    http = build_opener(ProxyHandler({}))
    with subprocess.Popen(command, stdout=subprocess.DEVNULL) as process:
        try:
            for _ in range(450):
                try:
                    with http.open(url + "/models", timeout=1):
                        break
                except OSError:
                    if process.poll() is not None:
                        raise RuntimeError(f"Native server exited {process.returncode}")
                    time.sleep(0.1)
            else:
                raise RuntimeError("Native server did not open its listener")
            yield process, url
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def expect_state_rejected(binary, weights, state):
    command, _ = server_command(binary, weights, state)
    result = subprocess.run(command, capture_output=True, text=True, timeout=45)
    assert result.returncode != 0 and "Cannot open Transformer live state" in result.stderr, result


def legacy_v2_with_same_readout(data):
    feedback_trailer_bytes = 16 + 32 * 32
    legacy = bytearray(data[:-feedback_trailer_bytes])
    legacy[:8] = b"OURLIVE2"
    return seal_test_image(legacy)


def seal_test_image(image):
    image[32:36] = b"\0" * 4
    crc = 0xFFFFFFFF
    for value in image:
        crc ^= value
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if crc & 1 else 0)
    struct.pack_into("<I", image, 32, crc ^ 0xFFFFFFFF)
    return image


def distance_two_fixture(data):
    image = bytearray(data)
    image[:8] = b"OURLIVE5"
    dim = struct.unpack_from("<I", image, 20)[0]
    second_key = 40 + 8 + dim * 4
    # In 7|A, the original anchor A is one behind the error; | is two behind.
    assert struct.unpack_from("<I", image, second_key + 4)[0] == 0xC0000020
    struct.pack_into("<I", image, second_key + 4, 0xC0000000 | (1 << 20) | 91)
    return seal_test_image(image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("weights", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--expect-capacity-rejection", action="store_true")
    mode.add_argument("--correction", action="store_true")
    mode.add_argument("--trial", action="store_true")
    mode.add_argument("--persistence", action="store_true")
    mode.add_argument("--self-choice", action="store_true", help="Exercise the model's private edit decision and restart.")
    mode.add_argument("--feedback", action="store_true", help="Exercise guard feedback on later private choices.")
    mode.add_argument("--persistent-feedback", action="store_true", help="Restart with policy-only and combined state.")
    mode.add_argument("--architecture", action="store_true", help="Require the proposed shared edge to transfer positions.")
    mode.add_argument("--graph", action="store_true", help="Exercise model-composed scopes and variable-distance restore.")
    mode.add_argument("--search", action="store_true", help="Retry model-designed topology on identical independent guards.")
    mode.add_argument("--confirmation", action="store_true", help="Require a preregistered fresh receipt before promotion.")
    mode.add_argument("--double-count", action="store_true", help="Verify derived targets and persisted objective feedback.")
    mode.add_argument("--protect-count", action="store_true", help="Retry using the activation from a failed control.")
    mode.add_argument("--guard-suite", action="store_true", help="Exercise precommitted guards on copying and arithmetic.")
    mode.add_argument("--multi-control", action="store_true", help="Use several regressed controls in later trials.")
    mode.add_argument("--activation-gate", action="store_true", help="Use activation-gated edits after two regressions.")
    mode.add_argument("--self-operator", action="store_true", help="Let the model choose its readout connection type.")
    parser.add_argument("--arithmetic-audit", action="store_true",
                        help="Compare the original and restored protected readout on additional counts.")
    parser.add_argument("--gate-examples", action="store_true", help="Train the gate with a separate mistaken receipt.")
    parser.add_argument("--wrong-weights", type=Path, help="A different model for the persistence rejection test.")
    args = parser.parse_args()
    if args.self_operator:
        args.activation_gate = True
    if args.arithmetic_audit and not (args.protect_count or args.activation_gate):
        parser.error("--arithmetic-audit requires --protect-count or --activation-gate")
    if args.gate_examples and not args.activation_gate:
        parser.error("--gate-examples requires --activation-gate")
    binary, weights = args.binary.resolve(), args.weights.resolve()
    with TemporaryDirectory(prefix="ouroboros-live-receipts-") as directory:
        root = Path(directory)
        if args.guard_suite or args.multi_control or args.activation_gate:
            state = root / "arithmetic.ourlive"
            if args.arithmetic_audit:
                with running_server(binary, weights) as (process, url):
                    baseline = verify_double_count(
                        url, root, observe(process, binary, count_objective=True), None, audit=True)
            with running_server(binary, weights, state) as (process, url):
                rejected = verify_double_count(
                    url, root, observe(process, binary, count_objective=True), state, guard_suite=True,
                    multi_control=args.multi_control, activation_gate=args.activation_gate,
                    gate_examples=args.gate_examples, self_operator=args.self_operator)
            if args.multi_control or args.activation_gate:
                report = {"arithmetic": rejected}
                with running_server(binary, weights, state) as (process, url):
                    snapshot = observe(process, binary, count_objective=True)
                    reloaded = (verify_double_count(url, root, snapshot, state, restored=True, activation_gate=True,
                                                    gate_examples=args.gate_examples)
                                if args.activation_gate else snapshot())
                    result = rejected["trials"][-1]["result"]
                    for field in ("updates", "rows", "feedback_updates"):
                        assert reloaded[field] == result[field], (field, reloaded, result)
                    assert reloaded["protection_controls"] == 0
                    report["restored"] = reloaded
                    if args.arithmetic_audit:
                        updated = verify_double_count(url, root, snapshot, state, audit=True)
                        report["audit"] = [
                            {"count": count, "expected": str(count * 2), "baseline": answer,
                             "updated": updated[count]} for count, answer in baseline.items()
                        ]
                        if args.gate_examples:
                            assert all(row["updated"] == row["expected"] for row in report["audit"]
                                       if row["baseline"] == row["expected"]), report["audit"]
                            assert any(row["updated"] == row["expected"] for row in report["audit"]
                                       if row["baseline"] != row["expected"]), report["audit"]
                print(json.dumps(report, indent=2))
                return
            state = root / "copy.ourlive"
            with running_server(binary, weights, state) as (process, url):
                accepted = run(url, root, observe(process, binary), state_path=state, confirm="suite")
            print(json.dumps({"arithmetic": rejected, "copy": accepted}, indent=2))
            return
        if args.double_count or args.protect_count:
            state = root / "readout.ourlive"
            if args.arithmetic_audit:
                with running_server(binary, weights) as (process, url):
                    baseline = verify_double_count(
                        url, root, observe(process, binary, count_objective=True), None, audit=True)
            with running_server(binary, weights, state) as (process, url):
                outcome = verify_double_count(url, root, observe(process, binary, count_objective=True), state,
                                              protection=args.protect_count)
            with running_server(binary, weights, state) as (process, url):
                outcome["restored"] = verify_double_count(
                    url, root, observe(process, binary, count_objective=True), state,
                    restored=True, protection=args.protect_count)
                if args.protect_count:
                    assert outcome["restored"]["rows"] == outcome["promoted"]["rows"]
                if args.arithmetic_audit:
                    restored = verify_double_count(
                        url, root, observe(process, binary, count_objective=True), state, audit=True)
                    outcome["audit"] = [
                        {"count": count, "expected": str(count * 2), "baseline": answer,
                         "updated": restored[count]}
                        for count, answer in baseline.items()
                    ]
            print(json.dumps(outcome, indent=2))
            return
        if args.confirmation:
            outcome = {}
            for decision in ("accept", "reject", "reuse"):
                state = root / f"{decision}.ourlive"
                with running_server(binary, weights, state) as (process, url):
                    outcome[decision] = run(url, root, observe(process, binary), state_path=state, confirm=decision)
                    process.kill()
                    process.wait(timeout=10)
            with running_server(binary, weights, root / "accept.ourlive") as (process, url):
                outcome["restored"] = run(url, root, observe(process, binary), confirm="restored")
                assert outcome["restored"]["rows"] == outcome["accept"]["result"]["rows"]
            print(json.dumps(outcome, indent=2))
            return
        if args.search:
            state = root / "readout.ourlive"
            stages = []
            for stage in range(3):
                with running_server(binary, weights, state) as (process, url):
                    stages.append(run(url, root, observe(process, binary), state_path=state, search_stage=stage))
                    process.kill()
                    process.wait(timeout=10)
            assert len({stages[0]["initial"]["pid"], stages[1]["initial"]["pid"], stages[2]["pid"]}) == 3
            assert stages[2]["rows"] == stages[1]["outcome"]["rows"]
            print(json.dumps({"training": "A  B", "unchanged_guards": ["A  C", "MAPLE-RECEIPT-8391"],
                              "first": stages[0], "retry": stages[1], "restored": stages[2]}, indent=2))
            return
        if args.architecture or args.graph:
            state = root / "readout.ourlive"
            with running_server(binary, weights, state) as (process, url):
                outcome = run(url, root, observe(process, binary), state_path=state, architecture=True,
                              graph=args.graph)
                process.kill()
                process.wait(timeout=10)
            with running_server(binary, weights, state) as (process, url):
                recovered = run(url, root, observe(process, binary), restored=1, architecture=True)
                assert recovered["pid"] != outcome["promoted"]["pid"]
                for field in ("rows", "updates", "tokens", "promotions"):
                    assert recovered[field] == outcome["promoted"][field]
            outcome["restored"] = recovered
            if args.graph:
                fixture = root / "distance-two.ourlive"
                fixture.write_bytes(distance_two_fixture(state.read_bytes()))
                with running_server(binary, weights, fixture) as (process, url):
                    distance_two = run(url, root, observe(process, binary), restored=1, architecture=True)
                    assert distance_two["rows"][1]["anchor_distance"] == 2
                    assert distance_two["rows"][1]["previous_token"] == 91
                outcome["distance_two_fixture"] = distance_two
            print(json.dumps(outcome, indent=2))
            return
        if args.persistent_feedback:
            state = root / "readout.ourlive"
            stages = []
            for stage in range(3):
                with running_server(binary, weights, state) as (process, url):
                    stages.append(run(url, root, observe(process, binary), state_path=state, feedback_restart=stage))
                    process.kill()
                    process.wait(timeout=10)
            data = state.read_bytes()
            pids = [stages[0]["start"]["pid"], stages[1]["start"]["pid"], stages[2]["restored"]["pid"]]
            assert len(set(pids)) == 3
            assert stages[2]["restored"]["rows"] == stages[1]["promoted"]["rows"]
            assert list(root.glob("*.tmp.*")) == []
            legacy = root / "legacy.ourlive"
            legacy.write_bytes(legacy_v2_with_same_readout(data))
            with running_server(binary, weights, legacy) as (process, _):
                loaded_legacy = observe(process, binary)()
                assert loaded_legacy["rows"] == stages[2]["restored"]["rows"]
                assert loaded_legacy["feedback_updates"] == 0
            blocked = root / "blocked.ourlive"
            with running_server(binary, weights, blocked) as (process, url):
                blocked.mkdir()
                write_error = run(url, root, observe(process, binary), state_path=blocked, feedback_restart=-1)
            assert list(root.glob("*.tmp.*")) == []
            print(json.dumps({"stages": stages, "state_bytes": len(data), "legacy_v2_loaded": True,
                              "write_error_rolled_back": write_error["persistence_error"] == 1}, indent=2))
            return
        state = root / "readout.ourlive" if args.persistence or args.self_choice else None
        with running_server(binary, weights, state) as (process, url):
            outcome = run(url, root, observe(process, binary), args.expect_capacity_rejection,
                          args.correction, args.trial or bool(state), state, self_trial=args.self_choice,
                          feedback=args.feedback)
            if state is not None:
                expect_state_rejected(binary, weights, state)
                process.kill()
                process.wait(timeout=10)
        if state is not None:
            with running_server(binary, weights, state) as (process, url):
                recovered, improved = run(url, root, observe(process, binary), state_path=state, restored=1,
                                          self_trial=args.self_choice)
                assert recovered["pid"] != outcome["accepted"]["pid"]
                for field in ("updates", "promotions", "tokens", "rows", "project_entry", "project_target_mapping"):
                    assert recovered[field] == outcome["accepted"][field], recovered
                assert recovered["persistence_error"] == recovered["trials"] == 0
                process.kill()
                process.wait(timeout=10)
            with running_server(binary, weights, state) as (process, url):
                latest = run(url, root, observe(process, binary), restored=2)
                assert latest["pid"] not in {outcome["accepted"]["pid"], recovered["pid"]}
                for field in ("updates", "promotions", "tokens", "rows"):
                    assert latest[field] == improved[field], latest
            outcome["restored"] = recovered
            outcome["improved_after_restart"] = improved
            outcome["restored_twice"] = latest
            data = state.read_bytes()
            outcome["state_bytes"] = len(data)
            outcome["concurrent_writer_rejected"] = True
            assert list(root.glob("*.tmp.*")) == []
            corrupt = root / "corrupt.ourlive"
            corrupt.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
            expect_state_rejected(binary, weights, corrupt)
            outcome["corruption_rejected"] = True
            if args.wrong_weights:
                expect_state_rejected(binary, args.wrong_weights.resolve(), state)
                outcome["wrong_weights_rejected"] = True
        print(json.dumps(outcome, indent=2))


if __name__ == "__main__":
    main()
