"""Train the model to take a failing source path from compiler output."""

import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from local_agent_cases import TOOL_ARGV_ONLY, write_rows
from native_repair_curriculum import codex_workspace_example


def episodes(split, seed, count):
    rng = random.Random(seed)
    kinds = ("affine", "negate", "invert") if split == "train" else ("signed_threshold",)
    stems = (("queue state", "dispatch", "line-map", "encoder", "source bit", "override")
             if split == "train" else ("boundary check", "helper map", "entry units", "signed limits"))
    for index in range(count):
        kind = kinds[index % len(kinds)]
        fixture_seed = rng.getrandbits(48)
        names = rng.sample(stems, 2)
        for stem in names:
            path = f"src/{stem}-{rng.getrandbits(24):06x}.s"
            with TemporaryDirectory(prefix="ouroboros-repair-path-") as directory:
                row, _, fix = codex_workspace_example(
                    Path(directory), kind, random.Random(fixture_seed), english=index % 2 == 0,
                    report_source=True, source_path=path,
                )
            prompt = row["messages"][1]["content"]
            diagnostic = row["messages"][3]["content"]
            if path in prompt or f"Failed source: {path}" not in diagnostic.splitlines():
                raise ValueError("The repair path must come from the actual failing check.")
            row["messages"][2]["train"] = False
            if index % 3 != 0:
                # Vary the file path without concentrating the entire round on one edit workflow.
                del row["messages"][5:]
            yield {**row, "group": fix.symbol, "source_path": path}


def evaluate(model_path, data, threads, copy_head=None, quote_diagnostic_path=False):
    from benchmark_repair_stages import chosen_argv
    from local_hf_generation import LocalHF
    from local_responses_gateway import RawQwen

    raw = RawQwen(model_path)
    model = LocalHF("candidate", model_path, raw.tokenizer, threads, copy_head=copy_head)
    options = {"temperature": 0, "num_ctx": 1536, "num_predict": 96}
    rows = []
    for line in data.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        source = row["source_path"]
        if quote_diagnostic_path:
            content = row["messages"][3]["content"]
            old = f"Failed source: {source}\n"
            if content.count(old) != 1:
                raise ValueError("Expected one diagnostic path in the tool response.")
            row["messages"][3]["content"] = content.replace(old, f"Failed source: {json.dumps(source)}\n", 1)
        request = raw.payload(model.name, row["messages"][:4], [TOOL_ARGV_ONLY], options, nonthinking_tools=True)
        reply = model.request("/api/generate", request)["response"].strip()
        argv = chosen_argv(raw, reply)
        rows.append({"group": row["group"], "expected_path": source, "argv": argv, "reply": reply,
                     "read_action": argv[:1] == ["cat"],
                     "correct": argv in (["cat", "--", source], ["cat", source])})
    pairs = {}
    for row in rows:
        pairs.setdefault(row["group"], []).append(row["correct"])
    return {"model": str(model_path), "turns": len(rows), "pairs": len(pairs),
            "read_actions": sum(row["read_action"] for row in rows), "correct_paths": sum(row["correct"] for row in rows),
            "both_paths_correct": sum(map(all, pairs.values())), "details": rows}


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
    probe.add_argument("--copy-head", type=Path)
    probe.add_argument("--quote-diagnostic-path", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path.")
    if args.mode == "data":
        args.output.mkdir()
        write_rows(args.output / "train.jsonl", episodes("train", 208250, 96))
        write_rows(args.output / "dev.jsonl", episodes("dev", 208251, 16))
    else:
        report = evaluate(args.model, args.data, args.threads, args.copy_head, args.quote_diagnostic_path)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
        print(json.dumps({key: value for key, value in report.items() if key != "details"}))


if __name__ == "__main__":
    main()
