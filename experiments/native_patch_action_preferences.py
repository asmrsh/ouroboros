"""Build tool-action pairs from verified native repairs and their terminal receipts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
from tempfile import TemporaryDirectory

from benchmark_assembly_candidate_sampling import captured_prompts, verify_candidate
from benchmark_codex_ollama import native_patch_in_scope, native_source
from benchmark_codex_session import NATIVE_REPAIR_SCENARIOS, native_repair_kind, native_repair_session, single_file_read
from benchmark_native_repair import repairs
from grounded_repair_curriculum import run
from local_agent_cases import write_rows
from local_responses_gateway import (PATCH_TOOL_NAME, TOOL_NAME, RawQwen, completed_commands, conversation,
                                      current_request, selected_tools)
from native_repair_curriculum import codex_workspace_example
from probe_codex_local import command_argv


def encode_call(function):
    return f"<tool_call>\n{json.dumps(function, ensure_ascii=False)}\n</tool_call>"


def preference_rows(raw, seed, rounds, families):
    tools = selected_tools([{"name": TOOL_NAME}, {"type": "custom", "name": PATCH_TOOL_NAME}],
                           {PATCH_TOOL_NAME}, True, True)
    rng = Random(seed)
    for family in families:
        for index in range(rounds):
            with TemporaryDirectory(prefix="ouroboros-patch-preferences-") as directory:
                episode, source, repair = codex_workspace_example(
                    Path(directory), family, rng, english=index % 2 == 0, discover_check=True, native_patch=True)
            messages = episode["messages"]
            actions = list(zip(messages[2:-1:2], messages[3:-1:2], strict=True))
            functions = [call["tool_calls"][0]["function"] for call, _ in actions]
            doc, check, read, edit, rerun = functions
            if check != rerun:
                raise ValueError("Repair verification changed commands.")
            patch = edit["arguments"]["argv"][1]
            edit.update(name=PATCH_TOOL_NAME, arguments={"patch": patch})
            _, patch_receipt = actions[3]
            patch_receipt["name"] = PATCH_TOOL_NAME
            edits = [line for line in patch.splitlines() if line.startswith(("-", "+"))]
            old, new = edits
            noop = encode_call({"name": PATCH_TOOL_NAME, "arguments": {"patch": patch.replace(new, "+" + old[1:], 1)}})
            marker = messages[-1]["content"]
            chosen = (*map(encode_call, functions), marker)
            rejected = ("Fixed.", encode_call(doc), encode_call(check), encode_call(read), encode_call(edit),
                        encode_call(rerun))
            stages = ("discover_check", "reproduce", "read_source", "edit", "verify", "report")
            report = {"case": repair.symbol, "family": family, "initial_exit": 10, "final_exit": 0,
                      "regression_vectors": len(repair.regression), "source_sha256": sha256(source.encode()).hexdigest()}
            for stage, position, wanted, unwanted in zip(stages, range(2, len(messages), 2), chosen, rejected, strict=True):
                prefix = raw.payload("fixture", messages[:position], list(tools.values()), {},
                                     nonthinking_tools=True)["prompt"]
                example = {"rendered_prefix": prefix, "offers_tools": True}
                yield ({**example, "continuation": wanted}, {**example, "continuation": unwanted},
                       {**report, "scope": stage})
                if stage == "edit":
                    yield ({**example, "continuation": wanted}, {**example, "continuation": noop},
                           {**report, "scope": "one_instruction", "rejected_exit": 10})


def compact_wire_repair_history(body):
    history = []
    for message in conversation(body, exec_argv=True):
        if (message["role"] == "system" and message["content"].startswith("<permissions instructions>")) or (
                message["role"] == "user" and message["content"].startswith("<environment_context>")):
            continue
        if message["role"] == "tool" and len(history) >= 3 and history[-3:-1] == [history[-1], message]:
            history.pop()
        else:
            history.append(message)
    return history


def replay_native_patch(kind, patch):
    if not native_patch_in_scope(patch, kind):
        raise ValueError("The patch is outside the scope of the native fixture.")
    with TemporaryDirectory(prefix="ouroboros-observed-native-repair-") as directory:
        root = Path(directory)
        _, assess = native_repair_session(root, kind=kind, ordered=True)

        def command(argv, status=0):
            command_line, output = run(root, argv, expected_code=status)
            return {"command": command_line, "exitCode": status, "aggregatedOutput": output}

        check = ["python3", "-B", "check.py"]
        before = command(check, 10)
        source = command(["cat", "--", native_source(kind)])
        run(root, ["apply_patch", patch])
        evidence = assess(2, {"commands": [before, source, command(check)]})
    if not evidence["passed"]:
        raise ValueError("Replaying the patch failed the native workspace checks.")
    return evidence


def wire_example(raw, body, *, current_turn_only=False):
    tools = selected_tools(body["tools"], {PATCH_TOOL_NAME}, True, True)
    history = compact_wire_repair_history(body)
    if current_turn_only:
        latest_user = max(index for index, message in enumerate(history) if message["role"] == "user")
        history = [message for message in history[:latest_user] if message["role"] == "system"] + history[latest_user:]
    prefix = raw.payload("fixture", history, list(tools.values()), {},
                         nonthinking_tools=True)["prompt"]
    return {"rendered_prefix": prefix, "offers_tools": True}


def verified_wire_rows(raw, wire):
    report = wire.parent / "native_repair_guided-0.jsonl"
    repair = next(row for row in map(json.loads, report.read_text(encoding="utf-8").splitlines()) if row["turn"] == 4)
    state = repair["workspace_evidence"]
    if not repair["passed"] or not state["observed_failure_and_success"]:
        raise ValueError("Expected an observed repair with a passing regression do-over.")
    for row in map(json.loads, wire.read_text(encoding="utf-8").splitlines()):
        if row["scenario"] != "native_repair_guided" or row["seed"] != 0 or len(row["calls"]) < 2:
            continue
        patches = [item for item in row["response"]["output"] if item.get("name") == PATCH_TOOL_NAME]
        first, second = row["calls"][:2]
        if len(patches) != 1 or "The proposed patch was rejected" not in second["input"].get("prompt", ""):
            continue
        rejected = first["generated"]["response"].strip()
        failed_calls = RawQwen.message({"response": rejected}, (PATCH_TOOL_NAME,))["tool_calls"]
        patch = patches[0]["input"]
        if (len(failed_calls) != 1 or native_patch_in_scope(failed_calls[0]["function"]["arguments"]["patch"])
                or not native_patch_in_scope(patch)):
            raise ValueError("Expected a rejected first patch followed by an eligible replacement.")
        evidence = replay_native_patch("mdl_floor", patch)
        target = encode_call({"name": PATCH_TOOL_NAME, "arguments": {"patch": patch}})
        example = wire_example(raw, row["request"])
        yield ({**example, "continuation": target}, {**example, "continuation": rejected},
               {"case": "ouro_mdl_score", "scope": "actual_codex_verified_patch_recovery", "source": str(wire),
                "replayed_instruction": evidence["changed_instruction"]})


def failed_wire_rows(raw, wire, allowed_seeds):
    fixtures = {case.name: case for case in repairs()}
    for row in map(json.loads, wire.read_text(encoding="utf-8").splitlines()):
        scenario, seed = row["scenario"], row["seed"]
        if scenario != "native_repair_ordered_variant" or seed not in allowed_seeds or len(row["calls"]) != 1:
            continue
        body = row["request"]
        history = completed_commands(body["input"])
        kind = native_repair_kind(scenario, seed)
        path = native_source(kind)
        if len(history) != 2:
            continue
        ((check, _), status, diagnostic), ((read, _), read_status, source) = history
        if (command_argv(check) != ["python3", "-B", "check.py"] or status != "10" or read_status != "0"
                or "Native verification failed (status 10)." not in diagnostic.splitlines()
                or not single_file_read(read, path)):
            continue
        rejected = row["calls"][0]["generated"]["response"].strip()
        functions = RawQwen.message({"response": rejected}, (PATCH_TOOL_NAME,))["tool_calls"]
        if len(functions) != 1 or not isinstance(invalid := functions[0]["function"]["arguments"].get("patch"), str):
            continue
        if native_patch_in_scope(invalid, kind):
            continue
        case = fixtures[kind]
        old, = (line for line in source.splitlines() if line.lstrip().startswith(case.broken))
        new = old.replace(case.broken, case.reference, 1)
        patch = f"*** Begin Patch\n*** Update File: {path}\n@@\n-{old}\n+{new}\n*** End Patch"
        evidence = replay_native_patch(kind, patch)
        example = wire_example(raw, body)
        target = encode_call({"name": PATCH_TOOL_NAME, "arguments": {"patch": patch}})
        yield ({**example, "continuation": target}, {**example, "continuation": rejected},
               {"case": kind, "scope": "actual_codex_patch_rejected_after_read", "source": str(wire),
                "replayed_instruction": evidence["changed_instruction"], "source_sha256": sha256(source.encode()).hexdigest()})


def completed_wire_rows(raw, wire):
    verified = {}
    for row in map(json.loads, wire.read_text(encoding="utf-8").splitlines()):
        scenario, seed = row["scenario"], row["seed"]
        if scenario not in NATIVE_REPAIR_SCENARIOS or len(row["calls"]) != 1:
            continue
        body = row["request"]
        if not isinstance(body["input"], list) or not body["input"] or body["input"][-1].get("type") != "function_call_output":
            continue
        history = completed_commands(body["input"])
        if not history:
            continue
        (command, _), status, output = history[-1]
        marker = output.strip()
        if (command_argv(command) != ["python3", "-B", "check.py"] or status != "0"
                or not re.fullmatch(r"NATIVE-PASS-[0-9A-F]{12}", marker)):
            continue
        prompt = current_request(conversation(body, exec_argv=True))
        key = scenario, seed
        if key not in verified:
            report = wire.parent / f"{scenario}-{seed}.jsonl"
            records = map(json.loads, report.read_text(encoding="utf-8").splitlines())
            verified[key] = set()
            for entry in records:
                state = entry.get("workspace_evidence") or {}
                regression = state.get("native_result") or {}
                if state.get("passed") and (regression.get("phase"), regression.get("exit")) == ("test", 0):
                    verified[key].update((entry["prompt"], term) for term in entry["expected_terms"])
        if (prompt, marker) not in verified[key]:
            continue
        result = row["calls"][0]["generated"]
        rejected = result["response"].strip()
        if rejected == marker or (not rejected and (result.get("done_reason"), result.get("eval_count")) != ("stop", 1)):
            continue
        example = wire_example(raw, body)
        yield ({**example, "continuation": marker}, {**example, "continuation": rejected},
               {"case": f"{scenario}:{seed}", "scope": "actual_codex_report_after_regression", "source": str(wire),
                "verified_marker": marker})


def sampled_patch_rows(raw, wire, report):
    examples = {kind: (source, body) for kind, source, _, body in captured_prompts(wire)}
    cases = {case.name: case for case in repairs()}
    grouped = {}
    for entry in map(json.loads, report.read_text(encoding="utf-8").splitlines()):
        if isinstance(entry["proposal"], str):
            grouped.setdefault(entry["case"], {})[entry["proposal"]] = entry
    for kind, candidates in grouped.items():
        source, body = examples[kind]
        accepted = next((entry for entry in candidates.values() if entry["passed"]), None)
        if accepted is None:
            continue
        patch = accepted["proposal"]
        evidence = verify_candidate(cases[kind], source, patch)
        if (evidence["phase"], evidence["exit"]) != ("test", 0):
            raise ValueError(f"A previously accepted sampled patch no longer passes for {kind}.")
        example = wire_example(raw, body, current_turn_only=True)
        chosen = encode_call({"name": PATCH_TOOL_NAME, "arguments": {"patch": patch}})
        for rejected in candidates.values():
            if rejected["passed"]:
                continue
            other = rejected["proposal"]
            result = verify_candidate(cases[kind], source, other)
            if (result["phase"], result["exit"]) == ("test", 0):
                continue
            yield (
                {**example, "continuation": chosen},
                {**example, "continuation": encode_call({"name": PATCH_TOOL_NAME, "arguments": {"patch": other}})},
                {"case": kind, "scope": "sampled_codex_patch_regression_preference", "source": str(report),
                 "source_sha256": sha256(source.encode()).hexdigest(), "rejected_phase": result["phase"]},
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--verified-wire", type=Path,
                        help="Include a real Codex patch that passed after format feedback and independent replay")
    parser.add_argument("--failed-wire", type=Path, help="Include wrong patches contrasted with replayed fixes")
    parser.add_argument("--failed-seed", type=int, action="append", help="Select which observed cases may enter training")
    parser.add_argument("--completed-wire", type=Path, action="append", default=[],
                        help="Include incorrect replies after an observed and independently verified success")
    parser.add_argument("--sampled-patches", nargs=2, type=Path, metavar=("WIRE", "REPORT"),
                        help="Include sampled patch preferences after replaying their regression results")
    parser.add_argument("--stage", action="append", choices=("discover_check", "reproduce", "read_source", "edit",
                                                              "one_instruction", "verify", "report"),
                        help="Limit synthetic preferences to the selected stages")
    args = parser.parse_args()
    if args.output.exists() or args.rounds < 2:
        parser.error("Use a new output directory and at least two rounds for bilingual examples.")
    if bool(args.failed_wire) != bool(args.failed_seed):
        parser.error("Provide --failed-wire with an explicit set of --failed-seed values.")
    raw = RawQwen(args.tokenizer)
    splits = {
        "train": list(preference_rows(raw, 74601, args.rounds, ("affine", "negate", "invert"))),
        "dev": list(preference_rows(raw, 74602, args.rounds, ("signed_threshold",))),
    }
    if args.stage:
        splits = {split: [row for row in rows if row[2]["scope"] in args.stage] for split, rows in splits.items()}
    if args.verified_wire:
        observed = list(verified_wire_rows(raw, args.verified_wire))
        if not observed:
            raise ValueError("No verified patch recovery found in the Codex trace.")
        splits["train"].extend(observed)
    if args.failed_wire:
        observed = list(failed_wire_rows(raw, args.failed_wire, set(args.failed_seed)))
        if not observed:
            raise ValueError("No observed failures met the native preconditions.")
        splits["train"].extend(observed)
    for wire in args.completed_wire:
        observed = list(completed_wire_rows(raw, wire))
        if not observed:
            raise ValueError(f"No incorrect replies after verified completion in {wire}.")
        splits["train"].extend(observed)
    if args.sampled_patches:
        observed = list(sampled_patch_rows(raw, *args.sampled_patches))
        if not observed:
            raise ValueError("The sampled patches have no verified success and failure pairs.")
        splits["train"].extend(observed)
    args.output.mkdir()
    for split, rows in splits.items():
        directory = args.output / split
        directory.mkdir()
        chosen, rejected, evidence = zip(*rows, strict=True)
        records = (chosen, rejected, ({**row, "split": split} for row in evidence))
        for name, data in zip(("chosen", "rejected", "evidence"), records, strict=True):
            write_rows(directory / f"{name}.jsonl", data)
        print(f"{split}: {len(rows)} verified native repair preferences.")


if __name__ == "__main__":
    main()
