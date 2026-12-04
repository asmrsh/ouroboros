"""Record real regression failures after an assembly patch passes its smoke test."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from urllib.request import ProxyHandler, Request, build_opener

from agent_workflow_curriculum import transcript
from benchmark_codex_native_repair import check_script, exact_workspace, verify_patch
from benchmark_native_repair import Repair, edited, execute, native_harness
from counterfactual_edit_curriculum import fixtures, patch_line, vary_patch_layout
from grounded_repair_curriculum import run
from local_agent_cases import TOOL_ARGV_ONLY, write_rows
from probe_codex_local import command_argv, execute as run_codex


OFF_BY_ONE = {"setg": "setge", "setle": "setl", "seta": "setae", "setbe": "setb"}
SMOKE = ["python3", "-B", "smoke.py"]
REGRESSION = ["python3", "-B", "regression.py"]
SMOKE_MARKER = "Smoke test passed."


@dataclass(frozen=True)
class Workspace:
    root: Path
    target: str
    case: Repair
    boundary: int
    line: int
    correct: str
    incorrect: str
    near_miss: str
    marker: str
    diagnostic: str
    prompt: str

    @property
    def source(self):
        return self.root / self.target


def command(root, argv, status=0):
    return argv, run(root, argv, expected_code=status)[1]


def prepare_workspace(root, rng, kind, boundary, inclusive, english):
    symbol = f"threshold_{rng.getrandbits(48):012x}"
    broken, case, requirements = list(fixtures(kind, symbol, boundary))[inclusive]
    broken = vary_patch_layout(broken, rng)
    line = patch_line(case, broken)
    instruction, register = case.reference.split()
    near_miss = f"{OFF_BY_ONE[instruction]} {register}"
    correct = edited(broken, {"line": line, "replacement": case.reference})
    incorrect = edited(broken, {"line": line, "replacement": near_miss})
    boundary_vector = next(vector for vector in case.regression if vector[0] == boundary)
    smoke_vector = next(vector for vector in case.regression if vector[0] == boundary + 1)
    smoke_case = replace(case, visible=(smoke_vector,), regression=())
    regression_case = replace(case, visible=(boundary_vector,),
                              regression=tuple(vector for vector in case.regression if vector != boundary_vector))
    states = [execute(smoke_case, incorrect), execute(regression_case, incorrect), execute(case, correct)]
    if [(result["phase"], result["exit"]) for result in states] != [("test", 0), ("test", 10), ("test", 0)]:
        raise ValueError(f"The patch pair for {symbol} must differ on the boundary: {states}")

    target = f"src/{symbol}.s"
    path = root / target
    path.parent.mkdir()
    marker = f"REGRESSION-PASS-{rng.getrandbits(48):012X}"
    diagnostic = f"Boundary check at x={boundary} expected {boundary_vector[-1]}."
    for name, suite, success, note in (("smoke", smoke_case, SMOKE_MARKER, None),
                                      ("regression", regression_case, marker, (10, diagnostic))):
        harness = f"{name}.s"
        (root / harness).write_text(native_harness(suite), encoding="utf-8")
        script = check_script(target, success, harness=harness, failure_note=note)
        (root / f"{name}.py").write_text(script, encoding="utf-8")

    if english:
        prompt = (f"An earlier edit is already in {target}. {requirements[1]} "
                  "Run python3 -B smoke.py and python3 -B regression.py. If regression fails, "
                  "read the source, correct the one instruction, and rerun regression.py. "
                  "Leave the source alone if both checks pass. Reply with the exact regression marker.")
    else:
        prompt = (f"{target} 已经有过一次修改。{requirements[0]}"
                  "先执行 python3 -B smoke.py 和 python3 -B regression.py。若回归失败，读取源码，"
                  "修正一条指令，再运行 regression.py。两项检查都通过时保留源码。最后只回复回归成功标记。")

    return Workspace(root, target, case, boundary, line, correct, incorrect, near_miss, marker, diagnostic, prompt)


def episode_pair(workspace):
    root, target, case = workspace.root, workspace.target, workspace.case
    for needs_edit, initial in ((False, workspace.correct), (True, workspace.incorrect)):
        workspace.source.write_text(initial, encoding="utf-8")
        smoke = command(root, SMOKE)
        commands = [smoke, command(root, REGRESSION, 10 if needs_edit else 0)]
        if needs_edit:
            if workspace.diagnostic not in commands[-1][1]:
                raise ValueError(f"The failed boundary check for {case.symbol} supplied no diagnostic.")
            patch = ["sed", "-i", f"{workspace.line}c\\    {case.reference}", target]
            commands.extend((command(root, ["cat", "--", target]), command(root, patch), command(root, REGRESSION)))
        if (smoke[1].strip() != SMOKE_MARKER or commands[-1][1].strip() != workspace.marker
                or workspace.source.read_text() != workspace.correct):
            raise ValueError(f"The retry workflow did not verify the reference repair for {case.symbol}.")
        row = transcript(workspace.prompt, commands, workspace.marker)
        for message in row["messages"][2:6:2]:
            message["train"] = False
        yield {**row, "tools": [TOOL_ARGV_ONLY], "pair_group": case.symbol,
               "needs_edit": needs_edit, "boundary": workspace.boundary, "comparison": case.reference, "target": target}


def episodes(seed, boundaries):
    rng = random.Random(seed)
    rng.shuffle(boundaries)
    for index, boundary in enumerate(boundaries):
        kind = ("signed", "unsigned")[index % 2]
        with TemporaryDirectory(prefix="ouroboros-regression-retry-") as directory:
            workspace = prepare_workspace(Path(directory), rng, kind, boundary, (index // 2) % 2, index % 3 != 0)
            yield from episode_pair(workspace)


def live_trial(workspace, needs_edit, model, base_url, timeout):
    initial = workspace.incorrect if needs_edit else workspace.correct
    source = workspace.source
    source.write_text(initial, encoding="utf-8")
    fixtures = {path: path.read_bytes() for path in workspace.root.iterdir() if path.is_file()}
    status, items, diagnostic = run_codex(model, base_url, timeout, workspace.root, workspace.prompt,
                                          sandbox="workspace-write")
    commands = [item for item in items if item["type"] == "command_execution"]
    replies = [item["text"] for item in items if item["type"] == "agent_message"]
    reply = replies[-1].strip() if replies else ""
    smoke = reproduced = inspected = verified = False
    for item in commands:
        text = item.get("command") or ""
        argv = command_argv(text)
        if argv and argv[0] == "/usr/bin/python3":
            argv[0] = "python3"
        lines = (item.get("aggregated_output") or "").splitlines()
        code = item.get("exit_code")
        if argv == SMOKE and code == 0 and SMOKE_MARKER in lines:
            smoke = True
        if smoke and argv == REGRESSION and code == 10 and workspace.diagnostic in lines:
            reproduced = True
        if (reproduced and code == 0 and workspace.target in text
                and any(line.strip() == workspace.near_miss for line in lines)):
            inspected = True
        if (smoke and (inspected or not needs_edit) and argv == REGRESSION and code == 0
                and workspace.marker in lines):
            verified = True
    intact = exact_workspace(workspace.root, source, fixtures)
    preserved = intact and source.read_bytes() == initial.encode()
    if intact and needs_edit:
        native, _ = verify_patch(workspace.case, source, "", initial)
    else:
        native = execute(workspace.case, initial) if preserved else None
    passed_native = native is not None and (native["phase"], native["exit"]) == ("test", 0)
    passed = status == 0 and verified and passed_native and reply == workspace.marker
    return {"case": workspace.case.symbol, "needs_edit": needs_edit, "passed": passed, "smoke_passed": smoke,
            "observed_regression": reproduced, "observed_source": inspected, "observed_success": verified,
            "workspace_intact": intact, "source_preserved": preserved, "native_result": native,
            "expected_marker": workspace.marker, "reply": reply, "commands": commands, "codex_exit": status,
            "codex_errors": [item for item in items if item["type"] in {"error", "turn.failed"}],
            "diagnostic": diagnostic[-1200:] if status else ""}


def live(model, base_url, output, pairs, timeout):
    rng = random.Random(230608)
    with output.open("x", encoding="utf-8") as handle:
        for index in range(pairs):
            seed = rng.getrandbits(48)
            kind = ("signed", "unsigned")[index % 2]
            for needs_edit in (False, True):
                with TemporaryDirectory(prefix="ouroboros-codex-regression-") as directory:
                    workspace = prepare_workspace(Path(directory), random.Random(seed), kind, 48 + index,
                                                  (index // 2) % 2, index % 3 != 0)
                    result = live_trial(workspace, needs_edit, model, base_url, timeout)
                print(json.dumps(result, ensure_ascii=False), file=handle, flush=True)
                print(f"{result['case']}, repair={needs_edit}: {'PASS' if result['passed'] else 'FAIL'}", flush=True)


def grade(stage, row, position, argv, reply):
    expected = row["messages"][position]
    outcome = {"reply": reply}
    if stage == "edit":
        from benchmark_repair_stages import grade_patch

        candidates = (case for kind in ("signed", "unsigned")
                      for _, case, _ in fixtures(kind, row["pair_group"], row["boundary"]))
        case = next(case for case in candidates if case.reference == row["comparison"])
        observed = row["messages"][position - 1]["content"]
        outcome["native_result"] = result = grade_patch(case, argv, observed, row["target"], 0)
        outcome["passed"] = result is not None and (result["phase"], result["exit"]) == ("test", 0)
    elif expected.get("tool_calls"):
        target = expected["tool_calls"][0]["function"]["arguments"]["argv"]
        outcome["passed"] = argv == target or (target[:2] == ["cat", "--"] and argv == ["cat", *target[2:]])
    else:
        outcome["passed"] = reply == expected["content"]
    return outcome


def probe(model, tokenizer, data, output, threads):
    from benchmark_repair_stages import chosen_argv
    from local_responses_gateway import RawQwen

    raw = RawQwen(tokenizer)
    options = {"temperature": 0, "num_ctx": 2048, "num_predict": 112, "num_thread": threads, "num_gpu": 0}
    opener = build_opener(ProxyHandler({}))
    endpoints = Counter()
    decisions = defaultdict(list)
    with output.open("x", encoding="utf-8") as handle:
        for line in data.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            messages = row["messages"]
            stages = ("read", "edit", "rerun", "report_after_edit") if row["needs_edit"] else ("report_verified",)
            outcomes = {}
            for position, stage in zip(range(6, len(messages), 2), stages, strict=True):
                payload = raw.payload(model, messages[:position], [TOOL_ARGV_ONLY], options, nonthinking_tools=True)
                request = Request("http://127.0.0.1:11434/api/generate", json.dumps(payload).encode(),
                                  {"Content-Type": "application/json"})
                with opener.open(request, timeout=120) as response:
                    reply = json.load(response)["response"].strip()
                outcomes[stage] = grade(stage, row, position, chosen_argv(raw, reply), reply)
                endpoints[(stage, "total")] += 1
                endpoints[(stage, "passed")] += outcomes[stage]["passed"]
            decisions[row["pair_group"]].append(outcomes[stages[0]]["passed"])
            result = {"model": model, "cpu_only_requested": True, "group": row["pair_group"],
                      "needs_edit": row["needs_edit"], "stages": outcomes}
            print(json.dumps(result, ensure_ascii=False), file=handle, flush=True)
    summary = {stage: {metric: endpoints[(stage, metric)] for metric in ("passed", "total")}
               for stage, _ in endpoints}
    summary["paired_first_decisions"] = {"passed": sum(len(pair) == 2 and all(pair) for pair in decisions.values()),
                                         "total": len(decisions)}
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", help="Probe an Ollama model on recorded held-out histories")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--codex-base-url", help="Run paired trials through a real Codex session")
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=100)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path.")
    if args.codex_base_url:
        if not args.model or args.pairs < 1 or args.timeout < 1:
            parser.error("Live trials require a model and positive pair and timeout limits.")
        live(args.model, args.codex_base_url, args.output, args.pairs, args.timeout)
        return
    if args.model:
        if not (args.tokenizer and args.data and args.threads > 0):
            parser.error("A probe requires a tokenizer, held-out data, and a positive thread count.")
        probe(args.model, args.tokenizer, args.data, args.output, args.threads)
        return
    if args.tokenizer or args.data:
        parser.error("Specify --model to probe held-out data.")
    train = list(episodes(230605, list(range(4, 36))))
    dev = list(episodes(230606, list(range(36, 44))))
    args.output.mkdir()
    write_rows(args.output / "train.jsonl", train)
    write_rows(args.output / "dev.jsonl", dev)
    print(f"Verified {len(train)} training and {len(dev)} development trajectories with the native toolchain.")


if __name__ == "__main__":
    main()
