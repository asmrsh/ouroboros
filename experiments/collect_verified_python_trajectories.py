"""Collect verified Codex tool trajectories on the training-only Python repair cases."""

import argparse
import ast
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from secrets import token_hex
from tempfile import TemporaryDirectory

from agent_workflow_curriculum import transcript
from benchmark_codex_trainer_repair import build_case, grade
from benchmark_trainer_repair import repairs, replace_line, run_checks, verified_source
from local_agent_cases import TOOL_ARGV_ONLY
from probe_codex_local import codex_version, command_argv, execute
from python_patch_choices import TRIAL_ACCEPTED, TRIAL_REJECTED, trial_argv
from python_patch_generation import READ_FUNCTION, READ_FUNCTION_LAYOUT, named_function, parse, python_line_edit_messages
from python_repair_examples import pipeline_patch_examples
from trainer_repair_curriculum import training_repairs


CHECK = ["python3", "-B", "check.py"]
SCRATCH_PATH = re.compile(r"/[^\s\"']*ouroboros-verified-python-[^/\s\"']+/")


def training_cases(seed, count):
    held_out = {(case.file, case.function) for case in repairs()}
    for case in training_repairs():
        if (case.file, case.function) in held_out:
            raise ValueError(f"Training case overlaps the held-out set: {case.function}")
        yield "repository", case, None
    for family, case, broken, line, replacement in pipeline_patch_examples(count, seed):
        yield family, case, (replace_line(broken, line, replacement), broken)


def observed_trajectory(result, relative, broken):
    commands = [(command_argv(call.get("command") or ""), call["exit_code"], call["aggregated_output"] or "")
                for call in result["commands"]]
    marker = result["expected_marker"]
    if not result["workspace_intact"] or not result["observed_successful_recheck"] or len(commands) < 4:
        return None
    first, read, *trials, last = commands
    if (first[:2] != (CHECK, 1) or read != (["cat", "--", relative], 0, broken)
            or last != (CHECK, 0, marker + "\n")):
        return None
    previous = []
    for index, (argv, status, stdout) in enumerate(trials):
        if len(argv) != 10 or not argv[5].isdigit():
            return None
        choice = (int(argv[5]), argv[6])
        if argv != trial_argv(relative, broken, choice, CHECK):
            return None
        receipt, _, diagnostic = stdout.partition("\n")
        if index < len(trials) - 1:
            if (status, receipt) != (1, TRIAL_REJECTED):
                return None
            previous.append((*choice, diagnostic))
        elif (status, receipt, choice[0]) != (0, TRIAL_ACCEPTED, result["changed_line"]):
            return None
    return commands, previous, choice


def dataset_rows(result, prompt, relative, broken, metadata):
    if not result["passed"] or not result["verified_patch"]:
        return None
    observed = observed_trajectory(result, relative, broken)
    if observed is None:
        return None
    commands, rejected, (line, replacement) = observed
    def portable(content):
        return SCRATCH_PATH.sub("", content)

    observed_commands = commands[:2] + commands[-1:]
    terminal = transcript(prompt, [(argv, f"[exit code {status}]\n{portable(output)}" if status else portable(output))
                                   for argv, status, output in observed_commands], result["expected_marker"])
    terminal.update(metadata, tools=[TOOL_ARGV_ONLY])
    # The runtime supplies this edit and its receipt. The terminal model learns the check, read, recheck and reply.
    receipt = {"role": "tool", "name": "exec_command", "content": portable(commands[-2][2])}
    terminal["messages"].insert(-3, receipt)
    proposal_attempts = [(number, attempted, portable(failure)) for number, attempted, failure in rejected]
    patch = {**metadata, "rejected_edits": len(rejected),
             "messages": [*python_line_edit_messages(prompt, portable(commands[0][2]), broken, proposal_attempts),
                          {"role": "assistant", "content": json.dumps({"line": line, "replacement": replacement},
                                                                     ensure_ascii=False)}]}
    return terminal, patch


def native_patch_evidence(case, result, relative, broken):
    if not (result["workspace_intact"] and result["observed_successful_recheck"]
            and type(result["changed_line"]) is int and isinstance(result["applied_replacement"], str)):
        return None
    commands = [(command_argv(call.get("command") or ""), call["exit_code"], call["aggregated_output"] or "")
                for call in result["commands"]]
    if len(commands) < 3:
        return None
    first, read = commands[:2]
    marker = result["expected_marker"]
    node = named_function(broken, result["prompt"])
    observed = ast.get_source_segment(broken, node) if node else None
    if (not observed or first[:2] != (CHECK, 1) or "AssertionError" not in first[2]
            or read[:2] not in ((["python3", "-c", reader, relative, case.function], 0)
                               for reader in (READ_FUNCTION, READ_FUNCTION_LAYOUT))
            or read[2].strip("\r\n") != observed
            or commands[-1] != (CHECK, 0, marker + "\n")):
        return None
    offset = node.lineno - 1
    answer = json.dumps({"line": result["changed_line"] - offset, "replacement": result["applied_replacement"]},
                        ensure_ascii=False)
    target = parse(answer, observed)
    if target is None:
        return None
    return commands, observed, offset, answer, target


def native_patch_row(case, result, relative, broken, metadata):
    if not (result["passed"] and result["verified_patch"]):
        return None
    evidence = native_patch_evidence(case, result, relative, broken)
    if evidence is None:
        return None
    commands, observed, offset, answer, target = evidence
    if not run_checks(case, replace_line(broken, target[0] + offset, target[1]), regression=True)["passed"]:
        raise ValueError(f"Independent replay rejected a recorded native patch: {case.function}")
    return {**metadata, "capture_mode": "native_patch",
            "messages": [*python_line_edit_messages(result["prompt"], SCRATCH_PATH.sub("", commands[0][2]), observed),
                         {"role": "assistant", "content": answer}]}


def patch_preference(case, reference, result, observed, broken, metadata):
    commands, rejected, applied = observed
    if result["verified_patch"] and not rejected:
        return None
    if result["verified_patch"]:
        chosen, refused = applied, rejected[0][:2]
        reason = "trial_rolled_back"
    else:
        reference_lines = reference.splitlines()
        broken_lines = broken.splitlines()
        prefix = len(broken_lines) - len(reference_lines)
        (chosen,) = ((index, fixed) for index, (faulty, fixed) in enumerate(
            zip(broken_lines[prefix:], reference_lines, strict=True), prefix + 1) if faulty != fixed)
        refused = applied
        reason = "public_pass_independent_fail"
    if (chosen == refused or not run_checks(case, replace_line(broken, *chosen), regression=True)["passed"]
            or run_checks(case, replace_line(broken, *refused), regression=True)["passed"]):
        raise ValueError(f"Preference failed independent replay: {case.function}")
    history = python_line_edit_messages(result["prompt"], SCRATCH_PATH.sub("", commands[0][2]), broken)
    def sample(choice):
        line, replacement = choice
        answer = json.dumps({"line": line, "replacement": replacement}, ensure_ascii=False)
        return {**metadata, "messages": [*history, {"role": "assistant", "content": answer}]}

    evidence = {**metadata, "case": case.function, "scope": "python_line_edit", "reason": reason,
                "chosen_line": chosen[0], "rejected_line": refused[0]}
    return sample(chosen), sample(refused), evidence


def prepare(audit, output, seed, count):
    cases = {(family, case.file, case.function): (case, sources)
             for family, case, sources in training_cases(seed, count)}
    counts = Counter(tested=0, accepted=0, native_patch_examples=0, terminal_examples=0,
                     with_rejected_edits=0, public_pass_independent_fail=0, preference_pairs=0)
    output.mkdir()
    preferences = output / "preferences"
    preferences.mkdir()
    seen_cases = set()
    seen_sources = set()
    fields = ("split", "family", "source_file", "source_function", "source_sha256")
    with ((output / "terminal.jsonl").open("x", encoding="utf-8") as terminal,
          (output / "patch.jsonl").open("x", encoding="utf-8") as patch,
          (preferences / "chosen.jsonl").open("x", encoding="utf-8") as chosen,
          (preferences / "rejected.jsonl").open("x", encoding="utf-8") as refused,
          (preferences / "evidence.jsonl").open("x", encoding="utf-8") as evidence):
        for raw in audit.read_text(encoding="utf-8").splitlines():
            result = json.loads(raw)
            counts["tested"] += 1
            counts["public_pass_independent_fail"] += bool(
                result["observed_successful_recheck"] and not result["verified_patch"])
            key = (result["family"], result["source_file"], result["source_function"])
            if result["split"] != "train" or key not in cases or key in seen_cases:
                raise ValueError(f"Unexpected training case in audit: {key}")
            seen_cases.add(key)
            if not (result["workspace_intact"] and result["observed_successful_recheck"]):
                continue
            native = result.get("capture_mode") == "native_patch"
            if len(result["commands"]) < (3 if native else 4):
                raise ValueError(f"Missing tool history for successful trace: {key}")
            case, sources = cases[key]
            with TemporaryDirectory(prefix="ouroboros-verified-python-") as temporary:
                _, broken, _, expected_prompt = build_case(
                    case, Path(temporary), result["expected_marker"], sources=sources,
                    line_offset=0 if native else 3, explicit_first_check=native)
            digest = sha256(broken.encode()).hexdigest()
            if digest != result["source_sha256"] or digest in seen_sources:
                raise ValueError(f"Source identity mismatched or duplicated: {key}")
            seen_sources.add(digest)
            if result["prompt"] != expected_prompt or (not native and result["commands"][1]["aggregated_output"] != broken):
                raise ValueError(f"Audit does not match the original training fixture: {key}")
            metadata = {field: result[field] for field in fields}
            relative = f"experiments/{key[1]}"
            if native:
                if not result["verified_patch"]:
                    observed_native = native_patch_evidence(case, result, relative, broken)
                    if observed_native is not None:
                        commands, _, offset, _, (line, replacement) = observed_native
                        rejected_source = replace_line(broken, line + offset, replacement)
                        rejection = run_checks(case, rejected_source, regression=True)
                        if (rejection["exit"] == 1 and "AssertionError" in rejection["diagnostic"]
                                and run_checks(case, rejected_source)["passed"]):
                            reference = (sources if sources is not None else verified_source(case))[0]
                            pair = patch_preference(case, reference, result,
                                                    (commands, [], (line + offset, replacement)), broken,
                                                    {**metadata, "capture_mode": "native_patch"})
                            for handle, candidate in zip((chosen, refused, evidence), pair, strict=True):
                                print(json.dumps(candidate, ensure_ascii=False), file=handle)
                            counts["preference_pairs"] += 1
                row = native_patch_row(case, result, relative, broken, metadata)
                if row is not None:
                    print(json.dumps(row, ensure_ascii=False), file=patch)
                    counts["accepted"] += 1
                    counts["native_patch_examples"] += 1
                continue
            observed = observed_trajectory(result, relative, broken)
            if observed is None:
                continue
            reference = (sources if sources is not None else verified_source(case))[0]
            pair = patch_preference(case, reference, result, observed, broken, metadata)
            if pair:
                for handle, row in zip((chosen, refused, evidence), pair, strict=True):
                    print(json.dumps(row, ensure_ascii=False), file=handle)
                counts["preference_pairs"] += 1
            rows = dataset_rows(result, result["prompt"], relative, broken, metadata)
            if rows is None:
                continue
            target = parse(rows[1]["messages"][-1]["content"], broken)
            if target is None or not run_checks(case, replace_line(broken, *target), regression=True)["passed"]:
                raise ValueError(f"Independent replay rejected an exported patch: {key}")
            print(json.dumps(rows[0], ensure_ascii=False), file=terminal)
            print(json.dumps(rows[1], ensure_ascii=False), file=patch)
            counts["accepted"] += 1
            counts["terminal_examples"] += 1
            counts["with_rejected_edits"] += bool(rows[1]["rejected_edits"])
    summary = {**counts, "expected_cases": len(cases), "capture_complete": seen_cases == cases.keys(),
               "seed": seed, "pipeline_count": count, "audit": str(audit)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", help="Codex model alias used for live collection")
    parser.add_argument("output", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--base-url")
    source.add_argument("--from-audit", type=Path, help="Reverify and export a previously collected audit without inference")
    parser.add_argument("--seed", type=int, default=142637)
    parser.add_argument("--pipeline-count", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=80)
    parser.add_argument("--native-patch", action="store_true", help="Collect verified native patch proposals from Codex")
    parser.add_argument("--case", action="append", help="Collect only the named training fixture function")
    args = parser.parse_args()
    if args.output.exists() or args.pipeline_count < 0 or args.timeout < 1:
        parser.error("Use a new output directory, a nonnegative pipeline count, and a positive timeout.")
    if args.from_audit:
        prepare(args.from_audit, args.output, args.seed, args.pipeline_count)
        return
    if not args.model:
        parser.error("The model alias is required for live collection.")
    cases = list(training_cases(args.seed, args.pipeline_count))
    if args.case and not set(args.case).issubset({case.function for _, case, _ in cases}):
        parser.error("--case must name an existing training fixture function.")
    args.output.mkdir()
    version = codex_version()
    with (args.output / "audit.jsonl").open("x", encoding="utf-8") as audit:
        for family, case, sources in cases:
            if args.case and case.function not in args.case:
                continue
            with TemporaryDirectory(prefix="ouroboros-verified-python-") as directory:
                root = Path(directory)
                marker = f"TRAINER-PASS-{token_hex(6).upper()}"
                source, broken, fixtures, prompt = build_case(
                    case, root, marker, sources=sources, line_offset=0 if args.native_patch else 3,
                    explicit_first_check=args.native_patch)
                status, items, diagnostic = execute(args.model, args.base_url, args.timeout, root, prompt,
                                                    sandbox="workspace-write")
                result = grade(case, root, source, broken, fixtures, marker, status, items)
                metadata = {"split": "train", "family": family, "source_file": case.file,
                            "source_function": case.function, "source_sha256": sha256(broken.encode()).hexdigest()}
                relative = source.relative_to(root).as_posix()
                if args.native_patch:
                    metadata["capture_mode"] = "native_patch"
                    accepted = native_patch_row(case, {**result, "prompt": prompt}, relative, broken, metadata) is not None
                else:
                    accepted = result["passed"] and observed_trajectory(result, relative, broken) is not None
                print(json.dumps({**metadata, **result, "accepted": accepted,
                                  "model": args.model, "codex_version": version, "prompt": prompt,
                                  "diagnostic": diagnostic[-1200:] if status else ""}, ensure_ascii=False),
                      file=audit, flush=True)
                print(case.function, result["passed"], accepted, flush=True)


if __name__ == "__main__":
    main()
