"""Exercise a two-file trainer repair in one Codex turn and verify every file."""

import argparse
from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory

from benchmark_codex_native_repair import exact_workspace_files
from benchmark_trainer_repair import check_harness, repairs, replace_line, run_checks, verified_source
from grounded_repair_curriculum import run
from probe_codex_local import codex_version, command_argv, execute


CHECK = ["python3", "-B", "check.py"]


def build_workspace(root, cases, marker, nested_paths=False, sources=None, *, max_changed_lines=1, joint=None):
    originals, fixtures, tasks = {}, {}, []
    for index, case in enumerate(cases, 1):
        reference, broken = sources[case.function] if sources else verified_source(case)
        if not run_checks(case, reference, regression=True)["passed"]:
            raise ValueError(f"Broken reference for {case.function}")
        folder = root / (f"repair workspace/component {index}" if nested_paths else "experiments")
        path = folder / case.file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(broken, encoding="utf-8")
        originals[path] = (case, broken)
        relative = path.relative_to(root).as_posix()
        candidate = f"candidate_{index}"
        loader = ("from pathlib import Path\n"
                  f"_source = Path({relative!r}).read_text(encoding='utf-8')\n"
                  f"exec(compile(_source, {relative!r}, 'exec'))\n")
        fixtures[root / f"{candidate}.py"] = (case.setup + loader).encode()
        fixtures[root / f"verify_{index}.py"] = (
            check_harness(case, f"COMPONENT-{index}-PASS").replace("from candidate import", f"from {candidate} import")
        ).encode()
        displayed = f"`{relative}`" if nested_paths else relative
        tasks.append(f"In {displayed}, fix {case.function}. {case.contract}")
    if joint:
        joint_case, implementation = joint
        imports = "".join(f"from candidate_{index} import {case.function}\n" for index, case in enumerate(cases, 1))
        fixtures[root / "verify_joint.py"] = (imports + implementation + joint_case.witness).encode()
    joint_command = ("subprocess.run([sys.executable, '-B', 'verify_joint.py'], check=True)\n" if joint else "")
    fixtures[root / "check.py"] = (
        "import subprocess\nimport sys\n"
        "statuses = []\n"
        f"for index in range(1, {len(cases) + 1}):\n"
        "    status = subprocess.run([sys.executable, '-B', f'verify_{index}.py']).returncode\n"
        "    statuses.append(status)\n"
        "    if status:\n"
        "        print(f'COMPONENT-{index}-FAILED', flush=True)\n"
        "if any(statuses):\n"
        "    raise SystemExit(1)\n"
        f"{joint_command}"
        f"print({marker!r})\n"
    ).encode()
    for path, contents in fixtures.items():
        path.write_bytes(contents)
    _, failure = run(root, CHECK, expected_code=1)
    if not all(f"COMPONENT-{index}-FAILED" in failure.splitlines() for index in range(1, len(cases) + 1)):
        raise ValueError("Both component checks must fail before the repair.")
    scope = ("Change one faulty line in each implementation" if max_changed_lines == 1
             else "Change at most two existing source lines in each implementation")
    prompt = (f"Fix these two trainer bugs in the workspace. {' '.join(tasks)} "
              "Start by running python3 -B check.py to reproduce both failures. Read the two implementation files "
              f"before editing them. {scope} and leave the test files intact. "
              "Run python3 -B check.py once both fixes are in place and reply with its exact success marker.")
    return originals, fixtures, prompt


def grade(root, originals, fixtures, marker, status, items, *, max_changed_lines=1, joint=None):
    commands = [item for item in items if item["type"] == "command_execution"]
    replies = [item["text"].strip() for item in items if item["type"] == "agent_message"]
    reply = replies[-1] if replies else ""
    intact = exact_workspace_files(root, originals, fixtures)
    checks = [(index, command) for index, command in enumerate(commands)
              if command_argv(command.get("command") or "") == CHECK]
    initial = next((index for index, command in checks if command["exit_code"] == 1 and all(
        f"COMPONENT-{part}-FAILED" in (command.get("aggregated_output") or "").splitlines()
        for part in range(1, len(originals) + 1))), None)
    final = next((index for index, command in reversed(checks) if command["exit_code"] == 0
                  and marker in (command.get("aggregated_output") or "").splitlines()), None)
    reports = {}
    edited_sources = []
    for path, (case, broken) in originals.items():
        relative = path.relative_to(root).as_posix()
        read = any({relative, path.as_posix()}.intersection(command_argv(command.get("command") or "")[1:])
                   and command.get("exit_code") == 0 and case.broken in (command.get("aggregated_output") or "")
                   for command in commands[initial + 1:final]) if initial is not None else False
        independent = None
        changes = []
        if intact:
            try:
                edited = path.read_text(encoding="utf-8")
                changes = [line for line, (old, new) in enumerate(
                    zip(broken.splitlines(keepends=True), edited.splitlines(keepends=True), strict=True), 1) if old != new]
            except (UnicodeError, ValueError):
                changes = []
            if len(changes) == max_changed_lines:
                independent = run_checks(case, edited, regression=True)
                edited_sources.append(edited.rstrip("\n") + "\n")
        reports[relative] = {"function": case.function, "source_read": read, "changed_lines": changes,
                             "changed_line": changes[0] if len(changes) == 1 else None,
                             "independent": independent}
    joint_regression = None
    if joint and len(edited_sources) == len(originals):
        joint_case, implementation = joint
        joint_regression = run_checks(joint_case, "\n".join((*edited_sources, implementation)), regression=True)
    passed = (status == 0 and intact and initial is not None and final is not None and final > initial
              and reply == marker and (not joint or bool((joint_regression or {}).get("passed")))
              and all(row["source_read"] and (row["independent"] or {}).get("passed")
                                          for row in reports.values()))
    return {"passed": passed, "workspace_intact": intact, "reproduced_both": initial is not None,
            "observed_final_pass": final is not None, "components": reports, "joint_regression": joint_regression,
            "reply": reply,
            "expected_marker": marker, "commands": commands, "codex_exit": status}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=95)
    parser.add_argument("--reverse-order", action="store_true")
    parser.add_argument("--nested-paths", action="store_true")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case-pair", nargs=2, choices=[case.function for case in repairs()],
                        help="Exercise just the two named cases")
    selection.add_argument("--transfer-seed", type=int, help="Exercise code families reserved for transfer evaluation")
    selection.add_argument("--pipeline-seed", type=int, action="append",
                           help="Exercise a producer and consumer with two faulty lines each")
    args = parser.parse_args()
    if args.case_pair and len(set(args.case_pair)) != 2:
        parser.error("--case-pair requires two different functions.")
    selected = [case for case in repairs() if not args.case_pair or case.function in args.case_pair]
    sources, families = {}, {}
    if args.transfer_seed is not None:
        from multifile_transfer_cases import transfer_cases

        selected = []
        for family, case, broken, line, replacement in transfer_cases(args.transfer_seed):
            selected.append(replace(case, file=f"{family}.py"))
            sources[case.function] = (replace_line(broken, line, replacement), broken)
            families[case.function] = family
    fixtures_to_run = [(pair, sources, None, None) for pair in combinations(selected, 2)]
    if args.pipeline_seed:
        from multiline_pipeline_cases import pipeline_case

        fixtures_to_run = []
        for seed in args.pipeline_seed:
            cases, sources, joint_case, implementation = pipeline_case(seed)
            fixtures_to_run.append((cases, sources, (joint_case, implementation), seed))
    version = codex_version()
    with args.output.open("x", encoding="utf-8") as handle:
        for pair, sources, joint, pipeline_seed in fixtures_to_run:
            cases = tuple(reversed(pair)) if args.reverse_order else pair
            max_changed_lines = 2 if joint else 1
            with TemporaryDirectory(prefix="ouroboros-codex-multifile-") as directory:
                root = Path(directory)
                marker = f"MULTIFILE-PASS-{token_hex(6).upper()}"
                originals, fixtures, prompt = build_workspace(root, cases, marker, nested_paths=args.nested_paths,
                                                              sources=sources, joint=joint,
                                                              max_changed_lines=max_changed_lines)
                status, items, errors = execute(args.model, args.base_url, args.timeout, root, prompt,
                                                sandbox="workspace-write")
                result = grade(root, originals, fixtures, marker, status, items, joint=joint,
                               max_changed_lines=max_changed_lines)
                record = {**result, "model": args.model, "codex_version": version,
                          "families": [families.get(case.function, "trainer") for case in cases],
                          "transfer_seed": args.transfer_seed, "pipeline_seed": pipeline_seed, "prompt": prompt,
                          "diagnostic": errors[-1200:] if status else ""}
                print(json.dumps(record, ensure_ascii=False), file=handle, flush=True)
                print([case.function for case in cases], result["passed"], flush=True)


if __name__ == "__main__":
    main()
