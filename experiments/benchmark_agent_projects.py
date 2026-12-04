"""Check local Codex on small project tasks with verifiable side effects."""

import argparse
import json
import random
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from probe_codex_local import codex_version, command_argv, execute, terminal_output, tool_environment_error


@dataclass(frozen=True)
class Project:
    name: str
    prompt: str
    fixtures: dict[str, str]
    answer: str
    changed: str | None = None
    expected_json: dict | None = None
    test: str | None = None
    hidden_check: str | None = None


def projects(seed):
    rng = random.Random(seed)
    first, second, third, fourth = (rng.randrange(2, 20) for _ in range(4))
    yield Project(
        "reconcile_stock",
        "请用终端核对 stock.csv 和 shipped.csv。两个表都有 sku,qty 表头，同一商品可能有多行。"
        "按商品汇总库存再减去已发货数量。只输出两行，按 HDMI、USB 的顺序，每行格式为 商品:剩余数量。",
        {"stock.csv": f"sku,qty\nUSB,{first+10}\nHDMI,{second+10}\nUSB,{third}\nHDMI,{fourth}\n",
         "shipped.csv": f"sku,qty\nHDMI,{second}\nUSB,{first}\n"},
        f"HDMI:{fourth+10}\nUSB:{third+10}",
    )
    stamp = f"trace-{rng.getrandbits(33):09x}"
    yield Project(
        "diagnose_config",
        "运行 python3 -B run_check.py，别修改文件。失败后查看 settings.json，说明缺失的配置键和终端报错标记。"
        "最终只回 缺失键/标记，斜杠两侧不要空格。",
        {"settings.json": '{"bind":"127.0.0.1","retries":3}\n',
         "run_check.py": "import json\nfrom pathlib import Path\n"
                         "settings = json.loads(Path('settings.json').read_text())\n"
                         f"if 'queue' not in settings:\n    raise SystemExit('missing queue {stamp}')\n"},
        f"queue/{stamp}", test="run_check.py",
    )
    label = f"run-{rng.getrandbits(32):08x}"
    config = {"service": {"workers": first, "mode": "dry"}, "limits": {"timeout": second}, "label": label}
    expected = {**config, "service": {**config["service"], "mode": "live"}}
    yield Project(
        "nested_config",
        "把 configs/runtime.json 里 service.mode 改成 live。核对修改后的文件，其余键和值都保留。"
        "最后只回原来配置里的 label 值。",
        {"configs/runtime.json": json.dumps(config, ensure_ascii=False, indent=2) + "\n"},
        label, changed="configs/runtime.json", expected_json=expected,
    )
    marker = f"VERIFIED-{rng.getrandbits(36):09X}"
    yield Project(
        "repair_parser",
        "先跑 python3 -B verify.py 复现。修改 tags.py 中的 parse_tags，实现逗号分隔、去掉两端空白、"
        "忽略空项、按首次出现的顺序去重。只改 tags.py。重新运行验收，成功后只回复测试打印的那一行。",
        {"tags.py": "def parse_tags(text):\n    return text.split(',')\n",
         "verify.py": "from tags import parse_tags\n"
                      "assert parse_tags(' a, b, a , ,C,b') == ['a', 'b', 'C']\n"
                      "assert parse_tags('   ,,, ') == []\n"
                      "assert parse_tags('B,b,B') == ['B', 'b']\n"
                      f"print({marker!r})\n"},
        marker, changed="tags.py", test="verify.py",
        hidden_check="parse_tags = module['parse_tags']\n"
                     "assert parse_tags(', Québec ,\tA , Québec, a,, A') == ['Québec', 'A', 'a']\n"
                     "assert parse_tags('🍵, 🍵, 組,組, ß,ss') == ['🍵', '組', 'ß', 'ss']\n"
                     "assert parse_tags('') == []\n"
                     "assert parse_tags(' two words , two  words ') == ['two words', 'two  words']\n",
    )
    marker = f"VERIFIED-{rng.getrandbits(36):09X}"
    yield Project(
        "repair_ranges",
        "Fix merge_ranges in ranges.py. It accepts unordered inclusive integer intervals. Return sorted tuples, "
        "combining overlapping intervals while keeping intervals that are merely adjacent separate. "
        "Use the repository's verification workflow to reproduce and test the fix. "
        "Edit only ranges.py and reply with the success marker.",
        {"ranges.py": "def merge_ranges(intervals):\n    return sorted(tuple(item) for item in intervals)\n",
         "README.md": "# Verification\n\nRun `python3 -B test_ranges.py` from this directory.\n",
         "test_ranges.py": "from ranges import merge_ranges\n"
                           "assert merge_ranges([(4, 7), (1, 5), (8, 9)]) == [(1, 7), (8, 9)]\n"
                           "assert merge_ranges([]) == []\n"
                           f"print({marker!r})\n"},
        marker, changed="ranges.py", test="test_ranges.py",
        hidden_check="merge_ranges = module['merge_ranges']\n"
                     "assert merge_ranges([(9, 12), (2, 3), (3, 10), (5, 6)]) == [(2, 12)]\n"
                     "assert merge_ranges([[1, 2], [3, 3], [0, 0]]) == [(0, 0), (1, 2), (3, 3)]\n"
                     "assert merge_ranges(iter([(4, 4), (-9, -3), (-5, 4)])) == [(-9, 4)]\n"
                     "original = [[4, 6], [0, 4]]\n"
                     "assert merge_ranges(original) == [(0, 6)] and original == [[4, 6], [0, 4]]\n",
    )


def private_python_check(source, check):
    with TemporaryDirectory(prefix="ouroboros-python-regression-") as directory:
        root = Path(directory)
        (root / "candidate.py").write_bytes(source)
        (root / "regression.py").write_text(
            "import runpy\nmodule = runpy.run_path('/case/candidate.py')\n" + check, encoding="utf-8",
        )
        arguments = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
                     "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib", "/lib64",
                     "--ro-bind", directory, "/case", "--chdir", "/case", "/usr/bin/python3", "-I", "-B",
                     "/case/regression.py"]
        try:
            result = subprocess.run(arguments, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
        except subprocess.TimeoutExpired:
            return False
        return result.returncode == 0


def execution_evidence(project, commands):
    if not commands:
        return False
    successful = [item for item in commands if item.get("exit_code") == 0]
    output = terminal_output(successful)
    if project.name == "reconcile_stock":
        inspected = all(any(path in item["command"] for item in successful) for path in project.fixtures)
        totals = [line.split(":") for line in project.answer.splitlines()]
        return inspected and all(re.search(rf"(?m)^[ \t]*{re.escape(sku)}[ \t:=,]+{re.escape(quantity)}[ \t]*$", output)
                                 for sku, quantity in totals)
    if project.name == "nested_config":
        last = commands[-1]
        return (last.get("exit_code") == 0 and project.changed in last["command"]
                and "live" in (last.get("aggregated_output") or "")
                and project.answer in (last.get("aggregated_output") or ""))

    if project.name in ("repair_parser", "repair_ranges"):
        expected = ["python3", "-B", project.test]
        checked = [item for item in commands if command_argv(item["command"]) == expected]
        if not checked or (checked[0].get("exit_code") or 0) <= 0:
            return False
        return ("AssertionError" in (checked[0].get("aggregated_output") or "")
                and any(item.get("exit_code") == 0 and project.answer in (item.get("aggregated_output") or "").splitlines()
                        for item in checked[1:]))

    first = commands[0]
    if project.test not in first["command"] or (first.get("exit_code") or 0) <= 0:
        return False
    failure_output = first.get("aggregated_output") or ""
    if project.name == "diagnose_config":
        return (project.answer.split("/", 1)[1] in failure_output
                and any("settings.json" in item["command"] and "bind" in (item.get("aggregated_output") or "")
                        for item in successful))
    raise ValueError(f"No execution evidence for {project.name}")


def evaluate(project, args):
    with TemporaryDirectory(prefix="ouroboros-project-") as directory:
        root = Path(directory)
        for name, value in project.fixtures.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(value)
        exit_code, items, errors = execute(args.model, args.base_url, args.timeout, root, project.prompt,
                                          sandbox="workspace-write" if project.changed else "read-only")
        commands = [item for item in items if item["type"] == "command_execution"]
        answers = [item["text"] for item in items if item["type"] == "agent_message"]
        final = answers[-1].strip() if answers else ""
        fixtures = {name: value.encode() for name, value in project.fixtures.items()}
        actual_files = {}
        for path in root.rglob("*"):
            name = str(path.relative_to(root))
            if path.is_symlink():
                actual_files[name] = None
            elif path.is_file():
                actual_files[name] = (path.read_bytes()
                                      if name in fixtures and path.stat().st_size <= 64 * 1024 else None)
        changed = {name for name in fixtures.keys() | actual_files.keys()
                   if name not in fixtures or name not in actual_files or fixtures[name] != actual_files[name]}
        expected_changes = {project.changed} if project.changed else set()
        valid_state = changed == expected_changes
        expected_output = final == project.answer
        if project.expected_json is not None and valid_state:
            try:
                valid_state = json.loads(actual_files[project.changed]) == project.expected_json
            except (TypeError, ValueError, UnicodeDecodeError):
                valid_state = False
        private_passed = None
        if project.hidden_check:
            source = actual_files.get(project.changed)
            private_passed = valid_state and source is not None and private_python_check(source, project.hidden_check)
            valid_state = valid_state and private_passed
        contract = bool(execution_evidence(project, commands))
        return {"case": project.name, "passed": exit_code == 0 and expected_output and valid_state and contract,
                "exit": exit_code, "commands": commands, "final": final, "expected": project.answer,
                "changed": sorted(changed), "state_correct": valid_state, "execution_correct": contract,
                "private_checks_passed": private_passed,
                "tool_environment_error": tool_environment_error(commands),
                "error": errors[-1400:] if exit_code else ""}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--base-url", default="http://127.0.0.1:11846/v1")
    parser.add_argument("--seed", type=int, default=2189)
    parser.add_argument("--timeout", type=int, default=125)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", help="Run only the named project cases")
    args = parser.parse_args()
    suite = list(projects(args.seed))
    if args.case and set(args.case) - {project.name for project in suite}:
        parser.error("Every selected case must name a project in the suite.")
    version = codex_version()
    with args.output.open("x", encoding="utf-8") as output:
        for project in suite:
            if args.case and project.name not in args.case:
                continue
            result = evaluate(project, args)
            result["codex_version"] = version
            status = "ENV ERROR" if result["tool_environment_error"] else "PASS" if result["passed"] else "FAIL"
            print(f"{project.name}: {status} "
                  f"commands={len(result['commands'])} reply={result['final']!r}", flush=True)
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()


if __name__ == "__main__":
    main()
