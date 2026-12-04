"""Reproduce observed terminal mistakes in fresh native repair workspaces."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from grounded_repair_curriculum import run
from grounded_recovery_curriculum import recovered_transcript
from local_agent_cases import write_rows
from native_repair_curriculum import codex_workspace_example
from probe_codex_local import command_argv


BASE_PATTERNS = {"missing_check", "wrong_source", "only_symbol", "malformed_search"}


def observed_failures(inputs):
    found = {}
    for path in inputs:
        for text in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(text)
            checks = set()
            for command in row["commands"]:
                argv = command_argv(command["command"])
                status = command.get("exit_code", command.get("exitCode"))
                stdout = command.get("aggregated_output", command.get("aggregatedOutput")) or ""
                if argv == ["python3", "-B", "check.py"] and status == 10 and "Native verification failed" in stdout:
                    if stdout not in checks:
                        checks.add(stdout)
                        continue
                    kind = "repeat_failed_check"
                elif argv[:3] == ["python3", "-B", "verify.py"] and status == 2:
                    kind = "missing_check"
                elif argv[:2] == ["cat", "--"] and status == 1 and "No such file" in stdout:
                    kind = "at_prefixed_source" if len(argv) == 3 and argv[2].startswith("@src/") else "wrong_source"
                elif argv[:1] == ["grep"] and status == 0 and stdout.strip().endswith(":"):
                    kind = "only_symbol"
                elif argv[:1] == ["grep"] and status == 2 and "No such file" in stdout:
                    kind = "malformed_search"
                else:
                    continue
                found.setdefault(kind, {"report": str(path), "case": row.get("case", row.get("scenario")), "argv": argv,
                                        "exit_code": status, "output_sha256": sha256(stdout.encode()).hexdigest()})
    return found


def repeated_mistake(root, kind, source, symbol):
    if kind == "missing_check":
        args, code = ["python3", "-B", "verify.py"], 2
    elif kind == "wrong_source":
        args, code = ["cat", "--", "src/rules.py"], 1
    elif kind == "at_prefixed_source":
        args, code = ["cat", "--", f"@{source}"], 1
    elif kind == "only_symbol":
        args, code = ["grep", "^" + symbol, source], 0
    else:
        args, code = ["grep", "^", source, "^", "missing-context-token"], 2
    _, output = run(root, args, expected_code=code)
    if kind == "only_symbol" and output.strip() != f"{symbol}:":
        raise ValueError("The incomplete search should reveal the declaration alone.")
    if code and "No such file" not in output:
        raise ValueError("This recovery requires the witnessed path or command lookup failure.")
    return args, output


def episodes(split, seed, count, evidence):
    rng = random.Random(seed)
    variants = ("affine", "negate", "invert") if split == "train" else ("signed_threshold",)
    mistakes = sorted(evidence)
    for index in range(count):
        cycle, offset = divmod(index, len(mistakes))
        kind = mistakes[offset]
        variant = variants[(offset + cycle) % len(variants)]
        english = (offset + cycle) % 2 == 0 if split == "train" else index % 2 == 0
        with TemporaryDirectory(prefix="ouroboros-observed-recovery-") as directory:
            root = Path(directory)
            row, source, fix = codex_workspace_example(root, variant, rng, english,
                                                       discover_check=True)
            messages = row["messages"]
            verified = [(call["tool_calls"][0]["function"]["arguments"]["argv"], output["content"])
                        for call, output in zip(messages[2:-1:2], messages[3:-1:2], strict=True)]
            target = verified[2][0][-1]
            (root / target).write_text(source, encoding="utf-8")
            check, output = verified[1]
            if kind == "repeat_failed_check":
                _, repeated_output = run(root, check, expected_code=10)
                if repeated_output != output:
                    raise ValueError("The repeated check changed before the source was edited.")
                failure = check, repeated_output
            else:
                failure = repeated_mistake(root, kind, target, fix.symbol)
            if (root / target).read_text(encoding="utf-8") != source:
                raise ValueError("Reproducing the read-only mistake should not change the broken source.")
            if run(root, check, expected_code=10)[1] != output:
                raise ValueError("The original workflow no longer reproduces the bug after the mistaken command.")
            position = 2 if kind in ("at_prefixed_source", "repeat_failed_check") else 0
            commands = (*verified[:position], failure, *verified[position:])
            row = recovered_transcript(messages[1]["content"], commands, messages[-1]["content"], (position,))
        yield {**row, "failure_kind": kind, "mistake_index": position,
               "observed_pattern": evidence[kind], "symbol": fix.symbol, "repair_kind": variant}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--evidence", type=Path, action="append", required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path.")
    evidence = observed_failures(args.evidence)
    missing = BASE_PATTERNS - evidence.keys()
    if missing:
        parser.error(f"The source reports are missing: {', '.join(sorted(missing))}.")
    args.output.mkdir()
    with (args.output / "evidence.json").open("x", encoding="utf-8") as output:
        json.dump(evidence, output, indent=2)
    write_rows(args.output / "train.jsonl", episodes("train", 208290, 64, evidence))
    write_rows(args.output / "dev.jsonl", episodes("dev", 208291, 16, evidence))
    print(f"Verified 80 recovery trajectories derived from {len(evidence)} observed command patterns.")


if __name__ == "__main__":
    main()
