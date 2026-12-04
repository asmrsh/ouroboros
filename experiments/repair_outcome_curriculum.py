"""Train repair decisions on both outcomes of an identical verification request."""

import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_workflow_curriculum import transcript
from local_agent_cases import TOOL_ARGV_ONLY, write_rows
from native_repair_curriculum import codex_workspace_example


def episodes(split, seed, count):
    rng = random.Random(seed)
    kinds = ("affine", "negate", "invert") if split == "train" else ("signed_threshold",)
    for index in range(count):
        with TemporaryDirectory(prefix="ouroboros-repair-outcome-") as directory:
            broken, _, fix = codex_workspace_example(
                Path(directory), kinds[index % len(kinds)], rng, english=index % 2 == 0, conditional=True,
            )
        prompt = broken["messages"][1]["content"]
        check = broken["messages"][2]["tool_calls"][0]["function"]["arguments"]["argv"]
        marker = broken["messages"][-1]["content"]
        accepted = broken["messages"][-2]["content"]
        clean = transcript(prompt, ((check, accepted),), marker)
        source = broken["messages"][4]["tool_calls"][0]["function"]["arguments"]["argv"][-1]
        for row, repair_needed in ((clean, False), (broken, True)):
            row["messages"][2]["train"] = False
            yield {**row, "group": fix.symbol, "repair_needed": repair_needed, "source": source}


def evaluate(model_path, data, threads):
    from benchmark_repair_stages import chosen_argv
    from local_hf_generation import LocalHF
    from local_responses_gateway import RawQwen

    raw = RawQwen(model_path)
    model = LocalHF("candidate", model_path, raw.tokenizer, threads)
    options = {"temperature": 0, "num_ctx": 1536, "num_predict": 104}
    rows = []
    for line in data.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        request = raw.payload(model.name, row["messages"][:4], [TOOL_ARGV_ONLY], options, nonthinking_tools=True)
        reply = model.request("/api/generate", request)["response"].strip()
        argv = chosen_argv(raw, reply)
        needs_repair = row["repair_needed"]
        if needs_repair:
            correct = argv in (["cat", "--", row["source"]], ["cat", row["source"]])
        else:
            correct = reply == row["messages"][-1]["content"]
        rows.append({"group": row["group"], "repair_needed": needs_repair, "first": reply, "correct": correct,
                     "repeated_check": argv == ["python3", "-B", "check.py"]})
    groups = {}
    for row in rows:
        groups.setdefault(row["group"], []).append(row["correct"])
    return {"model": str(model_path), "pairs": len(groups), "both_correct": sum(map(all, groups.values())),
            "correct_clean": sum(row["correct"] and not row["repair_needed"] for row in rows),
            "correct_broken": sum(row["correct"] and row["repair_needed"] for row in rows),
            "repeated_checks": sum(row["repeated_check"] for row in rows), "details": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    build = modes.add_parser("data")
    build.add_argument("output", type=Path)
    probe = modes.add_parser("evaluate")
    probe.add_argument("model", type=Path)
    probe.add_argument("data", type=Path)
    probe.add_argument("output", type=Path)
    probe.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path.")
    if args.mode == "data":
        args.output.mkdir()
        write_rows(args.output / "train.jsonl", episodes("train", 208244, 80))
        write_rows(args.output / "dev.jsonl", episodes("dev", 208245, 12))
    else:
        report = evaluate(args.model, args.data, args.threads)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
        print(json.dumps({key: value for key, value in report.items() if key != "details"}))


if __name__ == "__main__":
    main()
