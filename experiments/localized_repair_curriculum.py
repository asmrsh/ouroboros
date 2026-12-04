"""Teach repair localization with two candidate functions in the same source file."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from urllib.request import ProxyHandler, Request, build_opener

from agent_workflow_curriculum import transcript
from benchmark_codex_native_repair import check_script
from benchmark_native_repair import Repair, STACK_NOTE, edited, execute, native_harness
from benchmark_repair_stages import direct_outcome, direct_patch_prompt
from counterfactual_edit_curriculum import broader_fixtures, fixtures, vary_patch_layout
from grounded_repair_curriculum import run
from local_agent_cases import SYSTEM, TOOL_ARGV_ONLY, write_rows


def routine_pair(kind, group, rng):
    amount = rng.randrange(4, 30)
    routines = []
    cases = []
    for side in (0, 1):
        symbol = f"{group}_{side}"
        if kind in ("signed", "unsigned", "mask"):
            source, case, _ = list(fixtures(kind, symbol, amount))[side]
        else:
            case, source = list(broader_fixtures(kind, symbol, amount))[side]
        label = f".Lsecond_{symbol}"
        source = source.replace(".Lsecond", label).removesuffix(STACK_NOTE)
        case = replace(case, broken=case.broken.replace(".Lsecond", label),
                       reference=case.reference.replace(".Lsecond", label),
                       requirement=f"For {symbol}, the required behavior is: {case.requirement}")
        source = vary_patch_layout(source, rng)
        routines.append(source)
        cases.append(case)
    if rng.randrange(2):
        routines.reverse()
        cases.reverse()
    first_source, second_source = routines
    first, second = cases
    source = first_source + second_source + STACK_NOTE
    patches = []
    offset = 0
    for routine, case in zip(routines, cases, strict=True):
        (line,) = (i for i, text in enumerate(routine.splitlines(), 1) if text.strip() == case.broken)
        patches.append({"line": offset + line, "replacement": case.reference})
        offset += len(routine.splitlines())
    for index, case in enumerate(cases):
        local = execute(case, edited(source, patches[index]))
        remote = execute(case, edited(source, patches[1 - index]))
        if (local["phase"], local["exit"], remote["phase"], remote["exit"]) != ("test", 0, "test", 10):
            raise ValueError(f"The two routines do not distinguish the repair location in {group}.")
    return source, ((first, patches[0]), (second, patches[1]))


def terminal_example(root, case, source, patch, group, rng):
    relative = f"src/repair-{group[-8:]}.s"
    target = root / relative
    target.parent.mkdir(exist_ok=True)
    target.write_text(source, encoding="utf-8")
    marker = f"NATIVE-PASS-{rng.getrandbits(48):012X}"
    (root / "checks.s").write_text(native_harness(case), encoding="utf-8")
    (root / "check.py").write_text(check_script(relative, marker, report_source=True), encoding="utf-8")
    check = ["python3", "-B", "check.py"]
    _, before = run(root, check, expected_code=10)
    view = ["nl", "-ba", "--", relative]
    _, numbered = run(root, view)
    index, line = numbered.splitlines()[patch["line"] - 1].split("\t", 1)
    if int(index) != patch["line"] or line.strip() != case.broken:
        raise ValueError(f"The numbered source does not show the expected fault in {group}.")
    edit = ["sed", "-i", f"{patch['line']}c\\    {patch['replacement']}", relative]
    _, applied = run(root, edit)
    _, verified = run(root, check)
    if target.read_text(encoding="utf-8") != edited(source, patch) or verified.strip() != marker:
        raise ValueError(f"The terminal patch did not verify for {group}.")
    prompt = (f"Run python3 -B check.py, then inspect the numbered source in {relative}. {case.requirement} "
              "Change one instruction in the requested routine and rerun the check. Return the exact success marker.")
    result = transcript(prompt, ((check, before), (view, numbered), (edit, applied), (check, verified)), marker)
    return {**result, "tools": [TOOL_ARGV_ONLY], "group": group, "pair_group": f"terminal-{group}"}


def dataset(seed, count, families):
    rng = random.Random(seed)
    direct = []
    terminal = []
    for index in range(count):
        group = f"jointloc_{rng.getrandbits(48):012x}"
        source, tasks = routine_pair(families[index % len(families)], group, rng)
        with TemporaryDirectory(prefix="ouroboros-localize-") as directory:
            for case, patch in tasks:
                direct.append({"messages": [{"role": "system", "content": SYSTEM},
                                             {"role": "user", "content": direct_patch_prompt(case, source)},
                                             {"role": "assistant", "content": json.dumps(patch, separators=(",", ":"))}],
                               "group": group, "pair_group": f"direct-{group}", "case": asdict(case),
                               "source": source, "expected_line": patch["line"]})
                terminal.append(terminal_example(Path(directory), case, source, patch, group, rng))
    return direct, terminal


def write_preferences(directory, rows):
    directory.mkdir()
    chosen = []
    rejected = []
    evidence = []
    for first, second in zip(rows[::2], rows[1::2], strict=True):
        if first["group"] != second["group"] or first["source"] != second["source"]:
            raise ValueError("Wrong-location comparisons must share the same program.")
        for right, wrong in ((first, second), (second, first)):
            history = right["messages"][:-1]
            case = Repair(**right["case"])
            good = direct_outcome(case, right["source"], right["messages"][-1]["content"])
            bad = direct_outcome(case, right["source"], wrong["messages"][-1]["content"])
            if not good["passed"] or bad["native_result"] != {"phase": "test", "exit": 10, "cause": ""}:
                raise ValueError(f"The wrong-location preference failed to reproduce for {case.symbol}.")
            chosen.append({"messages": right["messages"]})
            rejected.append({"messages": [*history, wrong["messages"][-1]]})
            evidence.append({"case": right["case"]["symbol"], "scope": "fault_location", "group": right["group"],
                             "chosen_line": right["expected_line"], "rejected_line": wrong["expected_line"],
                             "chosen_exit": 0, "rejected_exit": 10})
    for name, records in (("chosen.jsonl", chosen), ("rejected.jsonl", rejected), ("evidence.jsonl", evidence)):
        write_rows(directory / name, records)


def evaluate(model, tokenizer, data, output, threads, pairs, known_line):
    from local_responses_gateway import RawQwen

    raw = RawQwen(tokenizer)
    options = {"temperature": 0, "num_ctx": 4096, "num_predict": 100, "num_thread": threads, "num_gpu": 0}
    opener = build_opener(ProxyHandler({}))
    lines = data.read_text(encoding="utf-8").splitlines()[:2 * pairs]
    with output.open("x", encoding="utf-8") as handle:
        for line in lines:
            row = json.loads(line)
            messages = row["messages"][:2]
            if known_line:
                messages[-1]["content"] += f"\nThe instruction to change is on line {row['expected_line']}."
            payload = raw.payload(model, messages, [TOOL_ARGV_ONLY], options, nonthinking_tools=True)
            request = Request("http://127.0.0.1:11434/api/generate", json.dumps(payload).encode(),
                              {"Content-Type": "application/json"})
            with opener.open(request, timeout=120) as response:
                reply = json.load(response)["response"].strip()
            try:
                patch = json.loads(reply.removeprefix("```json").removesuffix("```").strip())
            except ValueError:
                patch = None
            predicted_line = patch.get("line") if isinstance(patch, dict) else None
            outcome = direct_outcome(Repair(**row["case"]), row["source"], reply)
            item = {"group": row["group"], "target": row["case"]["symbol"], "expected_line": row["expected_line"],
                    "selected_line": predicted_line, "known_line": known_line,
                    "localized": type(predicted_line) is int and predicted_line == row["expected_line"], **outcome}
            print(json.dumps(item, ensure_ascii=False), file=handle, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--known-line", action="store_true", help="Provide the target line for a semantic control")
    args = parser.parse_args()
    if args.output.exists() or min(args.threads, args.pairs) < 1:
        parser.error("Use a new output path and positive limits.")
    if args.model:
        if not args.tokenizer or not args.data:
            parser.error("Evaluation requires a tokenizer and held-out data.")
        evaluate(args.model, args.tokenizer, args.data, args.output, args.threads, args.pairs, args.known_line)
        return
    train = dataset(232601, 24, ("argument", "arithmetic", "branch", "shift", "signed", "mask"))
    dev = dataset(232602, 8, ("unsigned", "shift", "branch", "mask"))
    args.output.mkdir()
    for split, (direct, terminal) in (("train", train), ("dev", dev)):
        write_rows(args.output / f"{split}-direct.jsonl", direct)
        write_rows(args.output / f"{split}-terminal.jsonl", terminal)
        write_preferences(args.output / f"{split}-preferences", direct)
        print(f"{split}: verified {len(direct)} direct patches and {len(terminal)} terminal trajectories", flush=True)


if __name__ == "__main__":
    main()
