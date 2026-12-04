"""Test whether a failed repair can be recovered by changing its line or instruction."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from benchmark_native_repair import Repair
from benchmark_repair_stages import direct_outcome


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def proposal(text):
    try:
        value = json.loads(text.removeprefix("```json").removesuffix("```").strip())
    except ValueError:
        return None
    if (isinstance(value, dict) and type(value.get("line")) is int
            and isinstance(value.get("replacement"), str)):
        return value
    return None


def analyze(cases, progress):
    fixtures = rows(cases)
    sampled = rows(progress)
    if len(sampled) > len(fixtures):
        raise ValueError("The rollout log contains more cases than the supplied fixtures.")
    details = []
    for case_row, trace in zip(fixtures[:len(sampled)], sampled, strict=True):
        case = Repair(**case_row["case"])
        source = case_row["source"]
        if (case_row["group"], case.name) != (trace["group"], trace["case"]):
            raise ValueError("The rollout log does not match this fixture order.")
        reference = proposal(case_row["messages"][-1]["content"])
        if reference is None or not direct_outcome(case, source, json.dumps(reference))["passed"]:
            raise ValueError(f"The reference repair did not pass for {case.symbol}.")
        cache = {}
        for draw in trace["stages"]["direct_edit"]["draws"]:
            emitted = proposal(draw["reply"])
            if draw["passed"]:
                category = "already_passed"
            elif emitted is None:
                category = "invalid_proposal"
            else:
                key = emitted["line"], emitted["replacement"]
                if key not in cache:
                    moved = {**emitted, "line": reference["line"]}
                    replaced = {**emitted, "replacement": reference["replacement"]}
                    cache[key] = (direct_outcome(case, source, json.dumps(moved))["passed"],
                                  direct_outcome(case, source, json.dumps(replaced))["passed"])
                line, instruction = cache[key]
                category = {(True, False): "corrected_line_passed",
                            (False, True): "corrected_instruction_passed",
                            (True, True): "either_correction_passed",
                            (False, False): "neither_correction_passed"}[line, instruction]
            details.append({"group": trace["group"], "family": case.name, "seed": draw["seed"],
                            "category": category, "proposal": emitted, "reference": reference})
    counts = Counter(row["category"] for row in details)
    by_family = defaultdict(Counter)
    for row in details:
        by_family[row["family"]][row["category"]] += 1
    return {"observed_cases": len(sampled), "planned_cases": len(fixtures), "proposals": len(details),
            "categories": counts, "by_family": dict(by_family), "details": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("progress", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = analyze(args.cases, args.progress)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "details"}))


if __name__ == "__main__":
    main()
