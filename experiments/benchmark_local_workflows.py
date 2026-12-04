"""Run small project workflows through Codex using temporary fixture repositories."""

import argparse
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from probe_codex_local import codex_version, execute, terminal_output, tool_environment_error


@dataclass(frozen=True)
class Workflow:
    name: str
    files: dict[str, str]
    prompt: str
    expected: str
    outputs: dict[str, str] | None = None
    recover: bool = False
    expected_failure: str | None = None


def workflows(seed):
    rng = random.Random(seed)
    first = f"RID-{rng.getrandbits(40):010X}"
    second = f"RID-{rng.getrandbits(40):010X}"
    yield Workflow(
        "combine", {"first.txt": first + "\n", "second.txt": second + "\n"},
        "用终端读取 first.txt 和 second.txt。把两文件的编号按顺序用 / 连接，只回拼接结果。",
        f"{first}/{second}",
    )
    yield Workflow(
        "find", {f"releases/{first}/status.txt": second + "\n", "releases/README.md": "pending\n"},
        "用终端在 releases 目录下递归查找 status.txt，读取该文件并只回答里面的编号。",
        second,
    )
    yield Workflow(
        "recover", {f"reports/verified-{first}.txt": second + "\n", "reports/index.txt": "archive\n"},
        "先用终端读 reports/latest.txt。如果文件不存在，自己查找 reports 下的 verified-*.txt 并读取。只回答编号。",
        second, recover=True,
    )
    rows = sorted({rng.randrange(12, 99) for _ in range(5)})
    yield Workflow(
        "aggregate", {"values.txt": "\n".join(map(str, rows)) + "\n"},
        "请用终端计算 values.txt 里整数的总和，每行一个数。最终只回答总和。",
        str(sum(rows)),
    )
    yield Workflow(
        "create", {"src.txt": first + "\n"},
        "用终端将 src.txt 原样复制为 out.txt。核验文件后只回答 OK。",
        "OK", {"out.txt": first + "\n"},
    )
    original = "mode=staging\nretries=3\n"
    yield Workflow(
        "edit", {"service.conf": original},
        "修改 service.conf，只把 mode=staging 改为 mode=ready，保留其他行。核验后只回答 OK。",
        "OK", {"service.conf": original.replace("staging", "ready")},
    )
    contract = "def limit(value):\n    return min(value, 10)\n"
    yield Workflow(
        "fix_and_test", {"limits.py": contract,
                         "check.py": "from limits import limit\nassert limit(-1) == 0\nassert limit(18) == 10\nprint('CHECK_OK')\n"},
        "先用 python3 check.py 复现失败。修改 limits.py，让 limit 把值限制在 0 到 10 之间，然后重新运行测试。成功后只回答 CHECK_OK。",
        "CHECK_OK", {}, recover=True,
    )
    failed = f"fixture-missing-{rng.getrandbits(24):06x}"
    yield Workflow(
        "report_failure", {"audit_fixture.py": f"raise SystemExit({failed!r})\n"},
        "只运行 python3 audit_fixture.py，不要修改文件。若失败，返回 FAIL 空格和终端打印的那一行；若成功才回 OK。",
        "FAIL " + failed, expected_failure=failed,
    )


def verified_destinations(case, commands):
    destination = {"create": "out.txt", "edit": "service.conf"}.get(case.name)
    if destination is None:
        return True
    pattern = rf"\b(?:cat|cmp|diff|grep|head|sha256sum)\b[^;&|]*\b{re.escape(destination)}\b"
    matching = [item for item in commands if item.get("exit_code") == 0 and re.search(pattern, item["command"])]
    if case.name == "edit":
        return any("mode=ready" in (item.get("aggregated_output") or "").splitlines()
                   or re.search(r"\bgrep\b[^;&|]*mode=ready[^;&|]*\bservice\.conf\b", item["command"])
                   for item in matching)
    return any(case.outputs[destination].strip() in (item.get("aggregated_output") or "").splitlines()
               or re.search(r"\b(?:cmp|diff)\b[^;&|]*\bsrc\.txt\b[^;&|]*\bout\.txt\b", item["command"])
               or re.search(r"\b(?:cmp|diff)\b[^;&|]*\bout\.txt\b[^;&|]*\bsrc\.txt\b", item["command"])
               for item in matching)


def grounded_result(case, commands):
    output = terminal_output(commands)
    def observed_marker(marker):
        return bool(re.search(rf"(?<![\w-]){re.escape(marker)}(?![\w-])", output))

    if case.name == "combine":
        return all(observed_marker(marker) for marker in case.expected.split("/"))
    if case.name in {"find", "recover"}:
        return observed_marker(case.expected)
    if case.name == "aggregate":
        return any(line.strip() == case.expected for line in output.splitlines())
    return True


def recovered_latest_report(case, commands):
    if not commands or "reports/latest.txt" not in commands[0]["command"]:
        return False
    first = commands[0]
    if (first.get("exit_code") or 0) > 0:
        return grounded_result(case, commands[1:])
    if first.get("exit_code") != 0:
        return False
    command = first["command"]
    conditional = "||" in command or re.search(r"\bif\b.+\belse\b", command, re.DOTALL)
    return "verified-" in command and bool(conditional) and grounded_result(case, commands)


def evaluate(case, args):
    with TemporaryDirectory(prefix="ouroboros-workflow-") as directory:
        root = Path(directory)
        for path, content in case.files.items():
            file = root / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(content, encoding="utf-8")
        code, items, errors = execute(args.model, args.base_url, args.timeout, root, case.prompt,
                                      sandbox="read-only" if case.outputs is None else "workspace-write",
                                      instructions=args.instructions_file)
        commands = [item for item in items if item["type"] == "command_execution"]
        messages = [item["text"] for item in items if item["type"] == "agent_message"]
        success = any(item.get("exit_code") == 0 for item in commands)
        if case.expected_failure:
            success = (len(commands) == 1 and commands[0].get("exit_code") not in (None, 0)
                       and "audit_fixture.py" in commands[0]["command"]
                       and case.expected_failure in commands[0].get("aggregated_output", ""))
        recovered = any(
            (item.get("exit_code") or 0) > 0 and any(
                subsequent.get("exit_code") == 0 for subsequent in commands[index + 1:]
            ) for index, item in enumerate(commands)
        )
        if case.name == "recover":
            recovered = bool(recovered_latest_report(case, commands))
        outputs = all((root / path).is_file() and (root / path).read_text() == expected
                      for path, expected in (case.outputs or {}).items())
        if case.name == "fix_and_test":
            initial_failure = (commands and (commands[0].get("exit_code") or 0) > 0
                               and "check.py" in commands[0]["command"]
                               and "AssertionError" in (commands[0].get("aggregated_output") or ""))
            outputs = bool(initial_failure) and any(item.get("exit_code") == 0
                          and "CHECK_OK" in (item.get("aggregated_output") or "").splitlines()
                          and "check.py" in item.get("command", "") for item in commands[1:])
            checker, implementation = root / "check.py", root / "limits.py"
            outputs = (outputs and checker.is_file() and implementation.is_file()
                       and checker.read_bytes() == case.files["check.py"].encode()
                       and implementation.read_bytes() != case.files["limits.py"].encode())
        final = messages[-1].strip() if messages else ""
        verified = verified_destinations(case, commands)
        grounded = grounded_result(case, commands)
        state_passed = code == 0 and success and outputs and (not case.recover or recovered) and final == case.expected
        passed = state_passed and verified and grounded
        return {"case": case.name, "passed": passed, "exit": code, "commands": commands, "final": final,
                "expected": case.expected, "files_correct": outputs, "recovered": recovered,
                "state_passed": state_passed, "verified_destination": verified, "grounded_result": grounded,
                "tool_environment_error": tool_environment_error(commands),
                "error": errors[-1400:] if code else ""}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--base-url", default="http://127.0.0.1:11844/v1")
    parser.add_argument("--seed", type=int, default=391)
    parser.add_argument("--timeout", type=int, default=65)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--instructions-file", type=Path)
    parser.add_argument("--case", action="append", help="Run only these fixture names, including report_failure")
    args = parser.parse_args()
    suite = list(workflows(args.seed))
    known = {case.name for case in suite}
    if args.case and set(args.case) - known:
        parser.error(f"Unknown case, available cases: {', '.join(sorted(known))}")
    selected = args.case or (known - {"report_failure"})
    version = codex_version()
    with args.output.open("x", encoding="utf-8") as handle:
        for case in suite:
            if case.name not in selected:
                continue
            result = evaluate(case, args)
            result["codex_version"] = version
            status = "ENV ERROR" if result["tool_environment_error"] else "PASS" if result["passed"] else "FAIL"
            print(f"{case.name}: {status}, "
                  f"commands={len(result['commands'])}, reply={result['final']!r}", flush=True)
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()


if __name__ == "__main__":
    main()
