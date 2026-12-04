"""Build repair preferences from teacher proposals that compile and fail a behavioral test."""

import argparse
import json
from pathlib import Path

from benchmark_repair_stages import direct_outcome, direct_patch_prompt
from counterfactual_edit_curriculum import patch_line
from local_agent_cases import SYSTEM, write_rows
from prepare_verified_joint_training import read_rows
from teacher_verified_repairs import training_groups


def canonical(reply):
    proposal = json.loads(reply.removeprefix("```json").removesuffix("```").strip())
    return json.dumps({"line": proposal["line"], "replacement": proposal["replacement"].strip()}, separators=(",", ":"))


def pairs(teacher):
    summary = json.loads((teacher / "summary.json").read_text(encoding="utf-8"))
    reports = read_rows(teacher / "audit.jsonl")
    if len(reports) != summary["tested"] or len(reports) % 2:
        raise ValueError("The teacher collection did not complete all pairs.")
    fixtures = [(side, source, case) for group in training_groups(summary["seed"], len(reports) // 2)
                for side, (source, case, _) in enumerate(group)]
    for (side, source, case), row in zip(fixtures, reports, strict=True):
        if (case.symbol, case.name, side) != (row["fixture"], row["family"], row["side"]):
            raise ValueError("Teacher audit rows do not align with the training fixtures.")
        attempts = row["attempts"]
        failures = [attempt for attempt in attempts if attempt["native_result"] is not None
                    and (attempt["native_result"]["phase"], attempt["native_result"]["exit"]) in
                    (("test", 10), ("test", 11))]
        if not failures:
            continue
        # Prefer a plausible repair that fooled the visible check.
        wrong = min(failures, key=lambda outcome: outcome["native_result"]["exit"] != 11)
        if row["accepted"]:
            right = canonical(attempts[-1]["reply"])
        else:
            right = canonical(json.dumps({"line": patch_line(case, source), "replacement": case.reference}))
        rejected = canonical(wrong["reply"])
        positive = direct_outcome(case, source, right)
        negative = direct_outcome(case, source, rejected)
        if not positive["passed"] or negative["native_result"] != wrong["native_result"] or negative["passed"]:
            raise ValueError(f"The verified preference changed for {case.symbol}/{side}.")
        prompt = [{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": direct_patch_prompt(case, source)}]
        chosen = {"messages": [*prompt, {"role": "assistant", "content": right}]}
        bad = {"messages": [*prompt, {"role": "assistant", "content": rejected}]}
        evidence = {"case": f"{case.symbol}/{side}", "scope": "repair_semantics", "family": case.name,
                    "chosen_origin": "teacher" if row["accepted"] else "reference",
                    "chosen_result": positive["native_result"], "rejected_result": negative["native_result"]}
        yield chosen, bad, evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory.")
    matched = list(pairs(args.teacher))
    args.output.mkdir()
    for index, name in enumerate(("chosen.jsonl", "rejected.jsonl", "evidence.jsonl")):
        write_rows(args.output / name, (pair[index] for pair in matched))
    print(f"Verified {len(matched)} matched behavioral preferences.", flush=True)


if __name__ == "__main__":
    main()
