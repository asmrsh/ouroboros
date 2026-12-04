"""Evaluate repair of held-out training functions through a real Codex terminal."""

import argparse
from dataclasses import replace
from itertools import islice
import json
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory

from benchmark_codex_native_repair import check_commands, exact_workspace
from benchmark_trainer_repair import check_harness, repairs, replace_line, run_checks, trainer_function, verified_source
from grounded_repair_curriculum import run
from probe_codex_local import codex_version, command_argv, execute, tool_environment_error
from python_patch_generation import READ_FUNCTION, READ_FUNCTION_LAYOUT


EXTRA_VISIBLE = {
    "training_units": "assert units([{'pair_group': 'y'}, {'pair_group': 'z'}, {'pair_group': 'y'}, "
                      "{'pair_group': 'z'}]) == [[0, 2], [1, 3]]\n",
    "prefill_tool_turns": "assert prefill_tool_turns((start + tool) * 4) == wanted * 4\n",
    "batch_indices": "assert list(batch_indices(rng, [[8, 2, 5]], [3], [[8, 2, 5]])) == [5, 2, 8]\n",
}
REGRESSION_GATE = ("python3", "-B", "regression_gate.py")


def build_case(case, root, marker, decoy_paths=False, sources=None, extra_visible=False, line_offset=0,
               explicit_first_check=False, *, full_source=False, regression_gate=False):
    reference, broken = sources if sources is not None else verified_source(case, full_source=full_source)
    if line_offset:
        preamble = "# Trainer implementation\n" + "\n" * (line_offset - 1)
        reference = preamble + reference
        broken = preamble + broken
    reference_function = trainer_function(reference, case.function)[1] if full_source else reference
    if not run_checks(case, reference_function, regression=True)["passed"]:
        raise ValueError(f"Reference failed independent tests: {case.function}")
    visible_case = case
    if extra_visible or regression_gate:
        extra_case = replace(case, witness=EXTRA_VISIBLE[case.function])
        if extra_visible:
            visible_case = replace(case, witness=case.witness + extra_case.witness)
        if not run_checks(visible_case if extra_visible else extra_case, reference_function)["passed"]:
            raise ValueError(f"Reference failed the extra public assertion: {case.function}")
    tag = marker.split("-")[-1].lower()
    relative = f"repair fixtures/{tag}/{case.file}" if decoy_paths else f"experiments/{case.file}"
    source = root / relative
    source.parent.mkdir(parents=True)
    source.write_text(broken, encoding="utf-8")
    loader = (
        "from pathlib import Path\n"
        f"_source = Path({relative!r}).read_text(encoding='utf-8')\n"
    )
    if full_source:
        loader += (
            "import ast\n"
            f"_module = ast.parse(_source, filename={relative!r})\n"
            "(_target,) = (node for node in _module.body "
            f"if isinstance(node, ast.FunctionDef) and node.name == {case.function!r})\n"
            "_module.body = [_target]\n"
            "_source = _module\n"
        )
    loader += f"exec(compile(_source, {relative!r}, 'exec'))\n"
    fixtures = {root / "candidate.py": (case.setup + loader).encode(),
                root / "check.py": check_harness(visible_case, marker).encode()}
    if regression_gate:
        fixtures[root / REGRESSION_GATE[-1]] = check_harness(extra_case, "REGRESSION-PASS").encode()
    if decoy_paths:
        decoy = f"archived/{tag}/{case.file}"
        (root / decoy).parent.mkdir(parents=True)
        fixtures[root / decoy] = b"# Archived example\n"
    for path, data in fixtures.items():
        path.write_bytes(data)
    _, output = run(root, ["python3", "-B", "check.py"], expected_code=1)
    if "AssertionError" not in output:
        raise ValueError(f"The initial check did not reproduce the expected failure: {case.function}")
    if decoy_paths:
        prompt = (f"The snapshot `{decoy}` documents an older revision. The maintained version is `{relative}`. "
                  f"{case.contract} Run python3 -B check.py to reproduce the failure, then read the maintained "
                  f"implementation and fix {case.function} in it. Rerun the check and return its exact success marker.")
    elif explicit_first_check:
        prompt = (f"Fix {case.function}() in `{relative}`. {case.contract} "
                  "Start by running `python3 -B check.py` to reproduce the bug. "
                  f"Read `{relative}` and replace one faulty line in that file. Leave the other files intact. "
                  "Rerun `python3 -B check.py` and reply with its exact success marker.")
    else:
        prompt = (f"Fix {case.function} in {relative}. {case.contract} Run python3 -B check.py to reproduce the bug, "
                  f"then read {relative} and replace one faulty line in that file. Leave the other files intact. "
                  "Rerun python3 -B check.py and reply with its exact success marker.")
    if regression_gate:
        prompt += f" Before reporting success, run `{' '.join(REGRESSION_GATE)}`."
    return source, broken, fixtures, prompt


def check_trace(commands, relative, broken, marker, function=None):
    recognized_checks = check_commands(commands)
    reproduced, inspected, verified = False, False, False
    for command in commands:
        output = command.get("aggregated_output") or ""
        code = command.get("exit_code")
        if command in recognized_checks:
            if code == 1 and "AssertionError" in output:
                reproduced = True
            if reproduced and inspected and code == 0 and marker in output.splitlines():
                verified = True
        elif reproduced and code == 0 and broken in output:
            argv = command_argv(command.get("command") or "")
            ordinary_read = (argv and Path(argv[0]).name in {"cat", "nl", "sed", "head", "tail", "rg", "grep"}
                             and relative in argv[1:])
            function_read = function and any(argv == ["python3", "-c", reader, relative, function]
                                             for reader in (READ_FUNCTION, READ_FUNCTION_LAYOUT))
            if ordinary_read or function_read:
                inspected = True
    return reproduced, inspected, verified


def grade(case, root, source, broken, fixtures, marker, status, items, *, full_source=False, regression_gate=False):
    commands = [row for row in items if row["type"] == "command_execution"]
    replies = [row["text"].strip() for row in items if row["type"] == "agent_message"]
    reply = replies[-1] if replies else ""
    relative = source.relative_to(root).as_posix()
    reproduced, inspected, rechecked = check_trace(commands, relative, case.broken.strip(), marker, case.function)
    gate_exits = []
    if regression_gate:
        public_passed = False
        for command in commands:
            argv = command_argv(command.get("command") or "")
            if argv == ["python3", "-B", "check.py"]:
                public_passed = command.get("exit_code") == 0 and marker in (command.get("aggregated_output") or "").splitlines()
            elif public_passed and argv == list(REGRESSION_GATE):
                gate_exits.append(command.get("exit_code"))
    intact = exact_workspace(root, source, fixtures)
    independent = None
    line = None
    changed_lines = None
    line_count_changed = None
    source_matches_baseline = None
    applied_replacement = None
    if intact:
        try:
            edited_bytes = source.read_bytes()
            source_matches_baseline = edited_bytes == broken.encode("utf-8")
            edited = edited_bytes.decode("utf-8")
        except UnicodeError:
            pass
        else:
            before, after = broken.splitlines(), edited.splitlines()
            line_count_changed = len(before) != len(after)
            if not line_count_changed:
                changed_lines = [number for number, (old_line, new_line) in enumerate(zip(before, after), 1)
                                 if old_line != new_line]
                if len(changed_lines) == 1 and changed_lines[0] > 1:
                    line = changed_lines[0]
                    applied_replacement = after[line - 1]
                    if full_source:
                        try:
                            original_node, _ = trainer_function(broken, case.function)
                            _, target = trainer_function(edited, case.function)
                            compile(edited, relative, "exec")
                        except (SyntaxError, ValueError):
                            pass
                        else:
                            if original_node.lineno < line <= original_node.end_lineno:
                                independent = run_checks(case, target, regression=True)
                    else:
                        independent = run_checks(case, edited, regression=True)
    fixed = bool(independent and independent["passed"])
    return {"passed": status == 0 and intact and rechecked and fixed and reply == marker
            and (not regression_gate or gate_exits == [0]),
            "regression_gate_exits": gate_exits if regression_gate else None,
            "workspace_intact": intact, "reproduced_failure": reproduced, "observed_source": inspected,
            "observed_successful_recheck": rechecked, "verified_patch": fixed, "changed_line": line,
            "changed_lines": changed_lines, "line_count_changed": line_count_changed,
            "source_matches_baseline": source_matches_baseline,
            "applied_replacement": applied_replacement,
            "independent_tests": independent, "reply": reply, "expected_marker": marker, "commands": commands,
            "codex_exit": status, "tool_environment_error": tool_environment_error(commands)}


def evaluate(case, args, sources=None):
    with TemporaryDirectory(prefix="ouroboros-codex-trainer-") as directory:
        root = Path(directory)
        marker = f"TRAINER-PASS-{token_hex(6).upper()}"
        source, broken, fixtures, prompt = build_case(case, root, marker, args.decoy_paths, sources, args.extra_visible,
                                                      args.line_offset, args.explicit_first_check,
                                                      full_source=args.full_source, regression_gate=args.regression_gate)
        status, items, diagnostic = execute(args.model, args.base_url, args.timeout, root, prompt,
                                            sandbox="workspace-write")
        result = grade(case, root, source, broken, fixtures, marker, status, items, full_source=args.full_source,
                       regression_gate=args.regression_gate)
        return {"model": args.model, "function": case.function, "file": case.file, "prompt": prompt, **result,
                "diagnostic": diagnostic[-1200:] if status else ""}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=95)
    parser.add_argument("--decoy-paths", action="store_true", help="Include an archived filename and randomize the active path")
    parser.add_argument("--case", action="append", choices=[case.function for case in repairs()])
    parser.add_argument("--unseen", type=int, default=0, help="Evaluate new tasks from repair families excluded from training")
    parser.add_argument("--unseen-offset", type=int, default=0, help="Skip the first tasks from the fixed unseen seed before evaluating")
    parser.add_argument("--seed", type=int, default=233170, help="Seed for new repair sources")
    parser.add_argument("--extra-visible", action="store_true", help="Add a public assertion to each trainer check while retaining the independent suite")
    parser.add_argument("--line-offset", type=int, default=0, help="Insert leading lines without changing the behavior under test")
    parser.add_argument("--explicit-first-check", action="store_true",
                        help="Use an exact initial reproduction command and name the target function in the request")
    parser.add_argument("--full-source", action="store_true",
                        help="Edit a complete repository module in the fixture and test its isolated trainer function")
    parser.add_argument("--regression-gate", action="store_true",
                        help="Require a separate regression command after the public check passes")
    args = parser.parse_args()
    if (args.output.exists() or args.timeout < 1 or min(args.unseen, args.line_offset, args.unseen_offset) < 0
            or args.unseen and (args.case or args.extra_visible) or args.unseen_offset and not args.unseen
            or args.explicit_first_check and args.decoy_paths or args.full_source and args.unseen
            or args.regression_gate and (args.unseen or args.extra_visible or not args.explicit_first_check)):
        parser.error("Use a new output path and a positive timeout. Choose trainer options or unseen repairs.")
    version = codex_version()
    if args.unseen:
        from python_repair_examples import generated_patch_examples

        generated = generated_patch_examples(args.unseen_offset + args.unseen, args.seed, unseen_families=True)
        cases = [(case, (replace_line(broken, line, replacement), broken),
                  {"family": family, "fixture_seed": args.seed, "fixture_index": index})
                 for index, (family, case, broken, line, replacement) in
                 enumerate(islice(generated, args.unseen_offset, None), args.unseen_offset)]
    else:
        cases = [(case, None, {}) for case in repairs() if not args.case or case.function in args.case]
    with args.output.open("x", encoding="utf-8") as handle:
        for case, sources, fixture in cases:
            result = evaluate(case, args, sources)
            print(json.dumps({"codex_version": version, "full_source": args.full_source, **fixture, **result},
                             ensure_ascii=False), file=handle, flush=True)
            print(case.function, result["reproduced_failure"], result["observed_source"], result["passed"], flush=True)


if __name__ == "__main__":
    main()
