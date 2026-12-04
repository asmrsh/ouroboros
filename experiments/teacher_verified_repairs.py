"""Keep local teacher repairs only after independent assembly and regression checks."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from urllib.request import ProxyHandler, build_opener

from benchmark_repair_stages import direct_outcome, direct_patch_prompt
from benchmark_trainer_repair import ask
from counterfactual_edit_curriculum import fixtures, patch_line, vary_patch_layout
from local_agent_cases import SYSTEM, TOOL_ARGV_ONLY
from native_repair_curriculum import codex_workspace_example


def training_groups(seed, count):
    rng = random.Random(seed)
    for index in range(count):
        kind = ("signed", "unsigned", "mask")[index % 3]
        name = f"teacher_{rng.getrandbits(56):014x}"
        boundary = rng.randrange(5, 28)
        yield [(vary_patch_layout(source, random.Random(name)), case, requirements)
               for source, case, requirements in fixtures(kind, name, boundary)]


def feedback(attempt):
    result = attempt["native_result"]
    if result is None:
        return "The previous proposal could not replace a single existing instruction."
    if result["phase"] != "test":
        return "The previous proposal did not assemble and link correctly."
    if result["exit"] == 10:
        return "The previous proposal still fails the input shown above."
    if result["exit"] == 11:
        return "The previous proposal passed the shown input but failed the independent regression suite."
    return "The previous proposal did not complete the tests successfully."


def verified_examples(source, case, requirements, proposal, index):
    line = patch_line(case, source)
    if proposal["line"] != line:
        return None
    fix = replace(case, reference=proposal["replacement"].strip())
    direct = {"messages": [{"role": "system", "content": SYSTEM},
                           {"role": "user", "content": direct_patch_prompt(case, source)},
                           {"role": "assistant", "content": json.dumps(proposal, separators=(",", ":"))}],
              "fixture": case.symbol, "kind": f"teacher_{case.name}"}
    seed = random.Random(f"{case.symbol}:{index}")
    task = (source, fix, requirements)
    with TemporaryDirectory(prefix="ouroboros-teacher-repair-") as directory:
        terminal, _, _ = codex_workspace_example(Path(directory), case.name, seed, bool(index % 2),
                                                  fixture=task, discover_check=index % 3 != 0)
    return direct, {**terminal, "tools": [TOOL_ARGV_ONLY], "fixture": case.symbol, "kind": f"teacher_{case.name}"}


def collect(propose, groups, attempts, audit, direct, terminal):
    seen = accepted = 0
    for index, group in enumerate(groups):
        rows = []
        for side, (source, case, requirements) in enumerate(group):
            original = direct_patch_prompt(case, source)
            prompt = original
            final = None
            records = []
            for attempt in range(attempts):
                answer = propose(prompt)
                outcome = direct_outcome(case, source, answer)
                records.append(outcome)
                if outcome["passed"]:
                    proposal = json.loads(answer.removeprefix("```json").removesuffix("```").strip())
                    final = verified_examples(source, case, requirements, proposal, index * 2 + side)
                    break
                prompt = (f"{original}\n\nPrevious proposal: {answer[:400]}\n{feedback(outcome)}\n"
                          "Revise the single instruction for the stated behavior.")
            seen += 1
            accepted += final is not None
            print(json.dumps({"fixture": case.symbol, "family": case.name, "side": side,
                              "attempts": records, "accepted": final is not None}, ensure_ascii=False),
                  file=audit, flush=True)
            if final is not None:
                rows.append(final)
            print(f"{case.symbol}/{side}: {'verified' if final else 'rejected'} after {len(records)} attempt(s)", flush=True)
        for direct_row, terminal_row in rows:
            if len(rows) == 2:
                direct_row["pair_group"] = f"teacher-direct-{direct_row['fixture']}"
                terminal_row["pair_group"] = f"teacher-terminal-{terminal_row['fixture']}"
            print(json.dumps(direct_row, ensure_ascii=False), file=direct, flush=True)
            print(json.dumps(terminal_row, ensure_ascii=False), file=terminal, flush=True)
    return {"accepted": accepted, "tested": seen}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--attempts", type=int, default=2)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=231137)
    args = parser.parse_args()
    if args.output.exists() or min(args.groups, args.attempts, args.threads) < 1:
        parser.error("Use a new output directory and positive limits.")
    args.output.mkdir()
    opener = build_opener(ProxyHandler({}))
    with ((args.output / "audit.jsonl").open("x", encoding="utf-8") as audit,
          (args.output / "direct.jsonl").open("x", encoding="utf-8") as direct,
          (args.output / "terminal.jsonl").open("x", encoding="utf-8") as terminal):
        report = collect(lambda text: ask(opener, None, args.model, text, args.threads),
                         training_groups(args.seed, args.groups), args.attempts, audit, direct, terminal)
    with (args.output / "summary.json").open("x", encoding="utf-8") as summary:
        json.dump({"model": args.model, "seed": args.seed, "cpu_only_requested": True, **report}, summary)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
