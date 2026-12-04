"""Learn to select a whole path from a diagnostic containing competing paths."""

import argparse
from copy import deepcopy
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from context_path_references import annotate, reference_paths, resolve
from local_agent_cases import TOOL_ARGV_ONLY, write_rows
from native_repair_curriculum import codex_workspace_example


def training_row(row):
    messages = deepcopy(row["messages"][:5])
    first = messages[2]
    first["train"] = False
    output = messages[3]["content"]
    paths = reference_paths(output)
    messages[3]["content"] = annotate(output, paths)
    argv = messages[4]["tool_calls"][0]["function"]["arguments"]["argv"]
    target = argv[-1]
    matches = [key for key, path in paths.items() if path == target]
    if len(matches) != 1 or argv[:2] != ["cat", "--"] or len(paths) < 3:
        raise ValueError("A reference example requires one selected source and multiple distractors.")
    argv[-1] = matches[0]
    return {**row, "messages": messages, "target_path": target, "references": paths, "expected_reference": matches[0]}


def episodes(split, seed, count, include_continuations=False):
    rng = random.Random(seed)
    kinds = ("affine", "negate", "invert") if split == "train" else ("signed_threshold",)
    for index in range(count):
        with TemporaryDirectory(prefix="ouroboros-path-reference-") as directory:
            row, _, fix = codex_workspace_example(Path(directory), kinds[index % len(kinds)], rng,
                                                  english=index % 2 == 0, report_source=True,
                                                  distractors=rng.randrange(2, 5))
        routed = training_row(row)
        yield dict(routed, case=fix.symbol, stage="reference")
        if include_continuations:
            # Codex records the resolved argv in its history after a successful read.
            for position in (2, 4):
                row["messages"][position]["train"] = False
            yield dict(row, case=fix.symbol, stage="after_read", target_path=routed["target_path"])


def evaluate(model_path, data, threads):
    from benchmark_repair_stages import chosen_argv
    from local_hf_generation import LocalHF
    from local_responses_gateway import RawQwen

    raw = RawQwen(model_path)
    model = LocalHF("candidate", model_path, raw.tokenizer, threads)
    options = {"temperature": 0, "num_ctx": 1536, "num_predict": 96}
    rows = []
    for line in data.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("stage") == "after_read":
            continue
        messages = row["messages"]
        result_index = next(index for index, message in enumerate(messages) if message["role"] == "tool")
        first_request = raw.payload(model.name, messages[:result_index - 1], [TOOL_ARGV_ONLY], options,
                                    nonthinking_tools=True)
        first = model.request("/api/generate", first_request)["response"].strip()
        first_argv = chosen_argv(raw, first)
        request = raw.payload(model.name, messages[:result_index + 1], [TOOL_ARGV_ONLY], options,
                              nonthinking_tools=True)
        reply = model.request("/api/generate", request)["response"].strip()
        argv = chosen_argv(raw, reply)
        expanded = []
        if all(isinstance(part, str) for part in argv):
            try:
                expanded = resolve(argv, row["references"])
            except ValueError:
                pass
        path = row["target_path"]
        chosen_reference = argv == ["cat", "--", row["expected_reference"]]
        rows.append({"case": row["case"], "expected_path": path, "expected_reference": row["expected_reference"],
                     "first_argv": first_argv, "correct_initial_check": first_argv == ["python3", "-B", "check.py"],
                     "argv": argv, "expanded_argv": expanded, "reply": reply, "correct_reference": chosen_reference,
                     "correct_path": expanded in (["cat", "--", path], ["cat", path])})
    return {"model": str(model_path), "cases": len(rows),
            "correct_initial_check": sum(row["correct_initial_check"] for row in rows),
            "correct_path": sum(row["correct_path"] for row in rows),
            "correct_reference": sum(row["correct_reference"] for row in rows), "details": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    build = modes.add_parser("data")
    build.add_argument("output", type=Path)
    build.add_argument("--include-continuations", action="store_true",
                       help="Include verified edit and recheck examples after the resolved file read")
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
        train_seed, dev_seed = (208264, 208265) if args.include_continuations else (208255, 208256)
        write_rows(args.output / "train.jsonl", episodes("train", train_seed, 144, args.include_continuations))
        write_rows(args.output / "dev.jsonl", episodes("dev", dev_seed, 32, args.include_continuations))
    else:
        report = evaluate(args.model, args.data, args.threads)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
        print(json.dumps({key: value for key, value in report.items() if key != "details"}))


if __name__ == "__main__":
    main()
