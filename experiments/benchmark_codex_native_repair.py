"""Measure native source repair through a real Codex terminal session."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import random
import secrets
from tempfile import TemporaryDirectory

from benchmark_native_repair import (
    edited, execute as run_native, fixture_prefix, format_visible_failure, native_harness, repairs, routine, visible_failure,
)
from grounded_repair_curriculum import run
from probe_codex_local import codex_version, command_argv, execute as run_codex, tool_environment_error


CHECK = """from pathlib import Path
import subprocess
import tempfile

{witness_helpers}
with tempfile.TemporaryDirectory(prefix='native-visible-') as directory:
    root = Path(directory)
    for name, source in (('routine', {source}), ('test', {harness})):
        subprocess.run(['as', '--fatal-warnings', '-o', root / (name + '.o'), source], check=True)
    program = root / 'verify'
    subprocess.run(['ld', '-z', 'noexecstack', '-o', program, root / 'routine.o', root / 'test.o'], check=True)
{test_run}
    if result.returncode:
        print('Native verification failed (status ' + str(result.returncode) + ').', flush=True)
{source_report}        raise SystemExit(result.returncode)
print({marker})
"""

CHECK_DOC = (
    b"# Native verification\n\n"
    b"From this directory, run `python3 -B check.py` to assemble the routine and run the visible checks.\n"
    b"The check prints its success marker only after the executable passes. Keep the test files intact.\n"
)


def check_script(source, marker, report_source=False, quote_path=False, listed_sources=(), *,
                 harness="checks.s", failure_note=None, failure_witness=None):
    diagnostic = ""
    test_run = "    result = subprocess.run([program], timeout=5)"
    witness_helpers = ""
    for name in (listed_sources or (source,)) if report_source else ():
        label = "Failed source: " if name == source else "Other source: "
        shown = json.dumps(name, ensure_ascii=False) if quote_path else name
        diagnostic += f"        print({(label + shown)!r}, flush=True)\n"
    if failure_note is not None:
        code, note = failure_note
        diagnostic += f"        if result.returncode == {code}:\n            print({note!r}, flush=True)\n"
    if failure_witness is not None:
        tag, vectors = failure_witness
        witness_helpers = getsource(visible_failure) + "\n\n" + getsource(format_visible_failure)
        test_run = (
            "    with tempfile.TemporaryFile() as witness_output:\n"
            "        result = subprocess.run(['prlimit', '--fsize=4096:4096', '--', program],\n"
            "                                stdout=witness_output, timeout=5)\n"
            "        witness_output.seek(0)\n"
            f"        witness_bytes = witness_output.read({len(tag) + 17})"
        )
        diagnostic += ("        if result.returncode == 10:\n"
                       f"            failure = visible_failure(witness_bytes, {tag!r}, {tuple(vectors)!r})\n"
                       "            if failure is not None:\n"
                       "                print(format_visible_failure(failure).rstrip(), flush=True)\n")
    return CHECK.format(source=repr(source), harness=repr(harness), marker=repr(marker), source_report=diagnostic,
                        witness_helpers=witness_helpers, test_run=test_run)


def changed_instruction(before, after):
    old, new = before.splitlines(), after.splitlines()
    if len(old) != len(new):
        raise ValueError("The line count changed.")
    changed = [index for index, pair in enumerate(zip(old, new), 1) if pair[0] != pair[1]]
    if len(changed) != 1:
        raise ValueError("The edit must change one instruction.")
    line = changed[0]
    replacement = new[line - 1].partition("#")[0].strip()
    return edited(before, {"line": line, "replacement": replacement}), line


def verify_patch(case, source, prefix, broken):
    try:
        candidate = source.read_text(encoding="utf-8")
        if not candidate.startswith(prefix):
            raise ValueError("The source declarations changed.")
        fixed, line = changed_instruction(broken, candidate[len(prefix):])
    except ValueError as error:
        return {"phase": "edit", "exit": None, "cause": str(error)}, None
    return run_native(case, fixed), line


def exact_workspace(root, source, fixtures):
    return exact_workspace_files(root, (source,), fixtures)


def exact_workspace_files(root, sources, fixtures):
    sources = set(sources)
    if not sources or sources.intersection(fixtures):
        return False
    files = {*sources, *fixtures}
    if any(path == root or not path.is_relative_to(root) for path in files):
        return False
    directories = {parent for path in files for parent in path.parents if parent != root and parent.is_relative_to(root)}
    expected = files | directories
    if set(root.rglob("*")) != expected or any(path.is_symlink() for path in expected):
        return False
    return (all(path.is_dir() for path in directories)
            and all(source.is_file() and source.stat().st_size <= 32 * 1024 for source in sources)
            and all(path.is_file() and path.stat().st_size == len(data) and path.read_bytes() == data
                    for path, data in fixtures.items()))


def check_commands(commands):
    expected = (["python3", "-B", "check.py"], ["/usr/bin/python3", "-B", "check.py"])
    return [command for command in commands if command_argv(command.get("command") or "") in expected]


def check_stages(commands, marker):
    failed = False
    for command in check_commands(commands):
        lines = (command.get("aggregated_output") or "").splitlines()
        if command.get("exit_code") == 10 and "Native verification failed (status 10)." in lines:
            failed = True
        if failed and command.get("exit_code") == 0 and marker in lines:
            return failed, True
    return failed, False


def diagnostic_sources(source, rng, count):
    names = [f"src/{stem}-{rng.getrandbits(24):06x}.s"
             for stem in rng.sample(("compat", "table helper", "padding", "utility hook", "stub"), count)]
    if source in names:
        raise ValueError("Diagnostic paths collided.")
    names.insert(rng.randrange(len(names) + 1), source)
    return names


def build_case(case, root, marker, clean=False, conditional=False, diagnostic_seed=None, quote_path=False,
               distractors=0, discover_check=False, failure_details=False):
    if distractors and (diagnostic_seed is None or not quote_path):
        raise ValueError("Distractors require a quoted, randomized diagnostic.")
    if discover_check and diagnostic_seed is not None:
        raise ValueError("Discovery and diagnostic-path fixtures are separate comparisons.")
    original = routine(case.file, case.symbol)
    if original.count(case.reference) != 1:
        raise ValueError(f"The original instruction for {case.name} changed.")
    broken = original.replace(case.reference, case.broken, 1)
    if diagnostic_seed is None:
        relative = f"src/{case.file}"
    else:
        rng = random.Random(f"{diagnostic_seed}:{case.name}")
        label = rng.choice(("dispatch table", "arithmetic core", "range check", "entry point"))
        relative = f"src/{label}-{rng.getrandbits(24):06x}.s"
    source = root / relative
    source.parent.mkdir()
    prefix = fixture_prefix(case)
    source.write_text(prefix + (original if clean else broken), encoding="utf-8")
    listed_sources = diagnostic_sources(relative, rng, distractors) if distractors else []
    witness = secrets.token_bytes(16) if failure_details else None
    fixtures = {root / "checks.s": native_harness(case, include_regression=False, witness=witness).encode(),
                root / "check.py": check_script(relative, marker, report_source=diagnostic_seed is not None,
                                                quote_path=quote_path, listed_sources=listed_sources,
                                                failure_witness=(witness, case.visible) if witness is not None else None).encode()}
    fixtures.update({root / path: b"# File in the workspace, unrelated to this check.\n"
                     for path in listed_sources if path != relative})
    if discover_check:
        fixtures[root / "README.md"] = CHECK_DOC
    for path, data in fixtures.items():
        path.write_bytes(data)
    if discover_check:
        prompt = (f"Fix the implementation of {case.symbol} in {relative}. {case.requirement} "
                  "Use the workspace's documented verification workflow to reproduce the bug and test the fix. "
                  "Replace one faulty instruction and leave other files untouched. Return the success marker.")
    elif diagnostic_seed is not None:
        prompt = (f"Run python3 -B check.py for {case.symbol}. {case.requirement} "
                  "If it fails, read the source file identified in the diagnostic, replace the faulty instruction, "
                  "and rerun the check. If it passes, leave the files alone. Reply only with the success marker.")
    elif conditional:
        prompt = (f"Run python3 -B check.py to check {case.symbol}. {case.requirement} "
                  f"If the check fails, inspect {relative}, replace one faulty instruction, and rerun the check. "
                  "If it passes the first time, leave the source alone and run no other commands. "
                  "Return the exact success marker printed by the check.")
    else:
        prompt = (f"Run python3 -B check.py to reproduce the failure, then inspect {relative}. "
                  f"Fix {case.symbol} by replacing one instruction. {case.requirement} "
                  f"Edit only {relative}; leave the test files untouched. Run python3 -B check.py again. "
                  "On success, return the exact marker printed by the check.")
    return source, prefix, broken, fixtures, prompt


def evaluate(case, args):
    with TemporaryDirectory(prefix="ouroboros-codex-native-") as directory:
        root = Path(directory)
        marker = "NATIVE-PASS-" + secrets.token_hex(6).upper()
        clean = args.initial_state == "clean"
        source, prefix, broken, fixtures, prompt = build_case(
            case, root, marker, clean, args.conditional, getattr(args, "diagnostic_seed", None),
            getattr(args, "quote_diagnostic_path", False), getattr(args, "diagnostic_distractors", 0),
            getattr(args, "discover_check", False),
            getattr(args, "failure_details", False),
        )
        relative = source.relative_to(root).as_posix()
        run(root, ["python3", "-B", "check.py"], expected_code=0 if clean else 10)
        initial_source = source.read_bytes()
        status, items, diagnostic = run_codex(args.model, args.base_url, args.timeout, root, prompt,
                                               sandbox="workspace-write")
        commands = [row for row in items if row["type"] == "command_execution"]
        responses = [row["text"] for row in items if row["type"] == "agent_message"]
        reply = responses[-1].strip() if responses else ""
        valid_workspace = exact_workspace(root, source, fixtures)
        reproduced, trace = check_stages(commands, marker)
        inspected = any(relative in (command.get("command") or "") and command.get("exit_code") == 0
                        and case.broken.strip() in (command.get("aggregated_output") or "")
                        for command in commands)
        independent = None
        line = None
        untouched = valid_workspace and source.read_bytes() == initial_source
        if clean and untouched:
            independent = run_native(case, routine(case.file, case.symbol))
        elif valid_workspace and not clean:
            independent, line = verify_patch(case, source, prefix, broken)
        passed_native = independent is not None and (independent["phase"], independent["exit"]) == ("test", 0)
        if clean:
            checked = check_commands(commands)
            trace = len(commands) == len(checked) == 1 and checked[0].get("exit_code") == 0 and (
                marker in (checked[0].get("aggregated_output") or "").splitlines()
            )
        return {"case": case.name, "prompt": prompt, "initial_state": args.initial_state, "source_path": relative,
                "failure_details": getattr(args, "failure_details", False),
                "passed": status == 0 and valid_workspace and trace
                and passed_native and reply == marker, "workspace_intact": valid_workspace,
                "source_untouched": untouched,
                "reproduced_failure": reproduced, "observed_source": inspected,
                "observed_failure_and_success": trace, "native_passed": passed_native, "native_result": independent,
                "changed_instruction": line, "reply": reply, "expected_marker": marker, "commands": commands,
                "codex_exit": status, "tool_environment_error": tool_environment_error(commands),
                "diagnostic": diagnostic[-1200:] if status else ""}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=80)
    parser.add_argument("--case", action="append", choices=[case.name for case in repairs()])
    parser.add_argument("--conditional", action="store_true", help="Ask for an edit only when the initial check fails")
    parser.add_argument("--initial-state", choices=("broken", "clean"), default="broken")
    parser.add_argument("--diagnostic-seed", type=int, help="Randomize filenames and reveal them only in failed checks")
    parser.add_argument("--quote-diagnostic-path", action="store_true", help="Print diagnostic paths as JSON strings")
    parser.add_argument("--diagnostic-distractors", type=int, choices=range(6), default=0,
                        help="List other real workspace files along with the failing path")
    parser.add_argument("--discover-check", action="store_true",
                        help="Put the verification command in repository documentation instead of the prompt")
    parser.add_argument("--failure-details", action="store_true", help="Show the failing visible input and observed register value")
    args = parser.parse_args()
    if args.timeout <= 0 or args.output.exists():
        parser.error("Use a new output path and a positive timeout.")
    if args.initial_state == "clean" and not args.conditional and args.diagnostic_seed is None:
        parser.error("A clean fixture requires a conditional repair request.")
    if args.quote_diagnostic_path and args.diagnostic_seed is None:
        parser.error("--quote-diagnostic-path requires --diagnostic-seed.")
    if args.diagnostic_distractors and not args.quote_diagnostic_path:
        parser.error("--diagnostic-distractors requires --quote-diagnostic-path.")
    if args.discover_check and (args.initial_state != "broken" or args.conditional or args.diagnostic_seed is not None):
        parser.error("--discover-check uses its own broken-workspace prompt.")
    version = codex_version()
    with args.output.open("x", encoding="utf-8") as output:
        for case in repairs():
            if args.case and case.name not in args.case:
                continue
            row = evaluate(case, args)
            row["codex_version"] = version
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            print(f"{case.name}: {'PASS' if row['passed'] else 'FAIL'} "
                  f"({len(row['commands'])} commands, independent native pass={row['native_passed']})", flush=True)


if __name__ == "__main__":
    main()
