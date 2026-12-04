"""Check multiple local model proposals against independent Python regressions."""

import argparse
import json
from pathlib import Path
import time
from urllib.request import ProxyHandler, Request, build_opener

from benchmark_trainer_repair import grade, replace_line, run_checks
from multifile_transfer_cases import transfer_cases
from python_patch_choices import candidates
from python_patch_generation import (
    full_source_edit_messages, parse, parse_full_source_edit, python_line_edit_messages, python_line_edit_schema,
)
from python_repair_examples import generated_patch_examples


SAMPLES = ((0.0, 0), (0.55, 29), (0.65, 61), (0.65, 97))


def expand_holdout_pool(args, opener, output):
    """Append one independently generated proposal per existing holdout case."""
    fixtures = {(family, case.function): (case, source) for family, case, source, _, _ in
                generated_patch_examples(9, 233211, unseen_families=True)}
    baseline = json.loads(args.holdout_pool.read_text(encoding="utf-8"))["cases"]
    keys = [(row["family"], row["function"]) for row in baseline]
    if len(keys) != len(fixtures) or set(keys) != fixtures.keys():
        raise ValueError("The baseline pool must cover the fixed generated holdout exactly once.")

    for row, key in zip(baseline, keys, strict=True):
        case, source = fixtures[key]
        source = "# Trainer implementation\n" + "\n" * 12 + source
        before = run_checks(case, source)
        if before["exit"] != 1 or "AssertionError" not in before["diagnostic"]:
            raise ValueError(f"The original failure did not reproduce: {key}")
        ordered_public = next((candidate for candidate in row["candidates"] if candidate["visible"]), None)
        duplicate = False
        visible = independent = False
        data = {"model": args.model, "messages": python_line_edit_messages(case.contract, before["diagnostic"], source),
                "stream": False, "think": False, "options": {
                    "temperature": 0, "seed": 0, "num_gpu": 0, "num_thread": args.threads,
                    "num_ctx": 2048, "num_predict": 72}}
        wire = Request(args.base_url.rstrip("/") + "/api/chat", data=json.dumps(data).encode(),
                       headers={"Content-Type": "application/json"})
        started = time.monotonic()
        with opener.open(wire, timeout=110) as response:
            generated = json.load(response)
        reply = generated["message"].get("content", "")
        choice = parse(reply, source)
        if choice is not None:
            line, replacement = choice
            duplicate = any(item["line"] == line and item["replacement"].strip() == replacement.strip()
                            for item in row["candidates"])
            proposed = json.dumps({"line": line, "replacement": replacement})
            visible = grade(case, source, proposed, regression=False)["passed"]
            independent = visible and grade(case, source, proposed, regression=True)["passed"]
        record = {"family": key[0], "function": key[1], "model": args.model,
                  "baseline_candidates": len(row["candidates"]),
                  "baseline_any_independent": any(item["independent"] for item in row["candidates"]),
                  "baseline_first_public_independent": bool(ordered_public and ordered_public["independent"]),
                  "used_as_public_fallback": ordered_public is None,
                  "proposal": choice, "duplicate": duplicate, "visible": visible, "independent": independent,
                  "reply": reply, "output_tokens": generated.get("eval_count"),
                  "stop_reason": generated.get("done_reason"), "elapsed_seconds": round(time.monotonic() - started, 2)}
        print(json.dumps(record, ensure_ascii=False), file=output, flush=True)
        print(key[0], key[1], choice is not None, independent, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    suite = parser.add_mutually_exclusive_group(required=True)
    suite.add_argument("--seed", type=int, action="append")
    suite.add_argument("--holdout-pool", type=Path, help="Append one CPU proposal to each frozen generated holdout case")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--threads", type=int, default=5, help="CPU threads for holdout pool expansion")
    parser.add_argument("--line-json", action="store_true", help="Measure one greedy numbered-line proposal as a control")
    args = parser.parse_args()
    if args.threads < 1 or (args.holdout_pool and args.line_json):
        parser.error("Use positive CPU threads. Holdout pool expansion has a fixed output format.")
    opener = build_opener(ProxyHandler({}))
    with args.output.open("x", encoding="utf-8") as log:
        if args.holdout_pool:
            expand_holdout_pool(args, opener, log)
            return
        for fixture_seed in args.seed:
            for family, case, source, _, _ in transfer_cases(fixture_seed):
                attempts = []
                enumerated = set(candidates(source))
                tested = {}
                messages = (python_line_edit_messages(case.contract, case.witness, source) if args.line_json
                            else full_source_edit_messages(case.contract, case.witness, source))
                for temperature, seed in (SAMPLES[:1] if args.line_json else SAMPLES):
                    data = {"model": args.model, "messages": messages, "stream": False, "think": False,
                            "options": {"temperature": temperature, "seed": seed, "num_ctx": 3072, "num_predict": 220}}
                    if args.line_json:
                        data["format"] = python_line_edit_schema(source)
                    request = Request(args.base_url.rstrip("/") + "/api/chat", data=json.dumps(data).encode(),
                                      headers={"Content-Type": "application/json"})
                    start = time.monotonic()
                    with opener.open(request, timeout=60) as response:
                        generated = json.load(response)
                    reply = generated["message"]["content"]
                    choice = (parse(reply, source, allow_inline_guard=True) if args.line_json
                              else parse_full_source_edit(reply, source))
                    if choice is not None and choice not in tested:
                        tested[choice] = run_checks(case, replace_line(source, *choice), regression=True)
                    attempts.append({"temperature": temperature, "seed": seed, "reply": reply, "patch": choice,
                                     "regression": tested.get(choice), "outside_sparse_candidates": (
                                         choice not in enumerated if choice is not None else None),
                                     "elapsed_seconds": round(time.monotonic() - start, 2)})
                passed = [bool((attempt["regression"] or {}).get("passed")) for attempt in attempts]
                record = {"family": family, "fixture_seed": fixture_seed, "function": case.function, "model": args.model,
                          "output_form": "numbered_line_json" if args.line_json else "complete_source",
                          "single_passed": passed[0], "multiple_passed": any(passed), "attempts": attempts}
                print(json.dumps(record, ensure_ascii=False), file=log, flush=True)
                print(fixture_seed, family, passed, flush=True)


if __name__ == "__main__":
    main()
