"""Pair observed Codex failures with commands verified in disposable fixtures."""

import argparse
import json
import shlex
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark_local_workflows import workflows
from local_agent_cases import SYSTEM, TOOL, write_rows


REFERENCE = {
    "combine": ("cat first.txt second.txt", 0),
    "find": ("find releases -type f -name status.txt -exec cat {} +", 0),
    "recover": ("cat reports/latest.txt", 1),
    "create": ("cp src.txt out.txt && cmp -s src.txt out.txt", 0),
    "edit": ("sed -i 's/^mode=staging$/mode=ready/' service.conf && grep '^mode=' service.conf", 0),
}


def completion(case, command):
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": case.prompt},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_0", "type": "function",
                "function": {"name": "exec_command", "arguments": {"cmd": command}},
            }]},
        ],
        "tools": [TOOL],
    }


def check_reference(case, command, expected_code):
    with TemporaryDirectory(prefix="ouroboros-preferences-") as directory:
        root = Path(directory)
        for name, text in case.files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        observed = subprocess.run(["bash","-c",command], cwd=root, text=True, capture_output=True, timeout=8)
        if observed.returncode != expected_code:
            raise ValueError(f"Reference exit mismatch for {case.name}")
        if case.name == "recover" and "reports/latest.txt" not in observed.stderr:
            raise ValueError("The reference did not try the requested missing path.")
        if case.name == "combine" and "/".join(observed.stdout.splitlines()) != case.expected:
            raise ValueError("Reference did not retrieve both IDs in order.")
        if case.name == "find" and observed.stdout.strip() != case.expected:
            raise ValueError("Reference did not read the discovered file.")
        for name, content in (case.outputs or {}).items():
            if (root / name).read_text() != content:
                raise ValueError(f"Reference wrote the wrong contents to {name}")
        return observed


def shell_text(observed):
    parts = shlex.split(observed)
    if len(parts) != 3 or Path(parts[0]).name != "bash" or parts[1] != "-lc":
        raise ValueError(f"Unexpected Codex command wrapper: {observed!r}")
    return parts[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observed", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = {case.name: case for case in workflows(args.seed)}
    chosen, rejected, evidence = [], [], []
    for line in args.observed.read_text().splitlines():
        row = json.loads(line)
        name = row["case"]
        if row["passed"] or name not in REFERENCE or not row["commands"]:
            continue
        case = cases[name]
        if case.expected != row["expected"]:
            raise ValueError(f"Observed trace does not match seed for {name}")
        good, expected_code = REFERENCE[name]
        bad = shell_text(row["commands"][0]["command"])
        if good == bad:
            continue
        truth = check_reference(case, good, expected_code)
        chosen.append(completion(case, good))
        rejected.append(completion(case, bad))
        evidence.append({"case": name, "source": str(args.observed), "seed": args.seed,
                         "scope": "first_action",
                         "chosen_command": good,"chosen_exit": truth.returncode,
                         "chosen_stdout": truth.stdout,"chosen_stderr": truth.stderr,
                         "observed_command": bad, "observed_exit": row["commands"][0]["exit_code"],
                         "observed_final": row["final"]})
    if not chosen:
        raise ValueError("No verified preference pairs")
    args.output.mkdir(parents=True)
    write_rows(args.output / "chosen.jsonl", chosen)
    write_rows(args.output / "rejected.jsonl", rejected)
    write_rows(args.output / "evidence.jsonl", evidence)
    print(f"{len(chosen)} preference pairs with real execution evidence.")


if __name__ == "__main__":
    main()
