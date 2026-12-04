"""Fit the sparse Python edit ranker on fixes checked by execution."""

import argparse
import json
from math import exp
from pathlib import Path
from random import Random

from benchmark_trainer_repair import grade
from python_edit_ranker import PythonEditRanker, features
from python_patch_choices import candidates
from python_repair_examples import generated_patch_examples, pipeline_patch_examples, verified_mutation
from trainer_repair_curriculum import verified_patch_examples


def check(case, source, choice, regression=True):
    number, replacement = choice
    return grade(case, source, json.dumps({"line": number, "replacement": replacement}), regression=regression)["passed"]


def training_groups(rng, hard_negatives):
    yield from verified_patch_examples()
    yield from (row[1:] for row in pipeline_patch_examples(96, 233801))
    yield from (row[1:] for row in generated_patch_examples(80, 233802))
    if hard_negatives:
        for index in range(36):
            target = rng.choice((2, 3, 4, 5))
            original = f"len(entries) != {target}"
            mutant = f"len(entries) {rng.choice(('<', '>', '<=', '>='))} {target}"
            name = f"validate_{index}"
            correct = (f"def {name}(entries):\n    if {original}:\n        return None\n"
                       "    return sorted(entries)\n")
            contract = (f"Return a sorted copy only when the input contains exactly {target} entries. "
                        "Reject any other length by returning None.")
            choices = [tuple(rng.randrange(30) for _ in range(size)) for size in range(10)]
            yield verified_mutation("fixed-cardinality", name, correct, original, mutant, contract, choices, rng)[1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hard-negatives", action="store_true",
                        help="Include edits that pass a visible check but fail the independent checks")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    rng = Random(233803)
    groups = []
    training_executions = 0
    witness_only_negatives = 0
    for index, (case, source, number, replacement) in enumerate(training_groups(rng, args.hard_negatives), 1):
        lines = source.splitlines()
        proposed = candidates(source)
        correct = (number, lines[number - 1][:len(lines[number - 1]) - len(lines[number - 1].lstrip())]
                   + replacement.strip())
        if correct not in proposed:
            continue
        same = [choice for choice in proposed if choice[0] == number and choice != correct]
        elsewhere = [choice for choice in proposed if choice[0] != number]
        witness_only = []
        if args.hard_negatives:
            for candidate in same:
                training_executions += 1
                if check(case, source, candidate, regression=False):
                    witness_only.append(candidate)
            same = [candidate for candidate in same if candidate not in witness_only]
        options = [correct, *witness_only, *rng.sample(same, min(5, len(same))),
                   *rng.sample(elsewhere, min(5, len(elsewhere)))]
        labels = [check(case, source, option) for option in options]
        training_executions += len(options)
        witness_only_negatives += sum(not passed for passed in labels[1:len(witness_only) + 1])
        if any(labels) and not all(labels):
            groups.append(([features(case.contract, case.witness, lines, *option) for option in options], labels))
        if index % 24 == 0:
            print(f"Checked {index} repair problems, retained {len(groups)} comparison groups", flush=True)
    if not groups:
        raise ValueError("No comparable regression-labelled edits.")
    weights = {}
    for epoch in range(20):
        rate = 0.125 / (1 + epoch / 9)
        order = rng.sample(groups, len(groups))
        for rows, labels in order:
            scores = [sum(weights.get(key, 0.0) for key in row) for row in rows]
            peak = max(scores)
            mass = [exp(score - peak) for score in scores]
            total, good = sum(mass), sum(labels)
            for row, positive, probability in zip(rows, labels, mass, strict=True):
                step = rate * (positive / good - probability / total)
                for key in row:
                    weights[key] = weights.get(key, 0.0) * 0.99998 + step
    model_file = args.output / "ranker.json"
    model_file.write_text(json.dumps({"weights": weights}, sort_keys=True) + "\n")
    model = PythonEditRanker(model_file)
    heldout = []
    for name, case, source, *_ in generated_patch_examples(20, 233812, unseen_families=True):
        proposed = candidates(source)
        order = model.ordered(case.contract, case.witness, source, proposed)
        rank = next((i for i, option in enumerate(order[:8], 1) if check(case, source, option)), None)
        heldout.append({"family": name, "candidates": len(proposed), "first_verified_rank": rank})
    report = {"training_groups": len(groups), "executed_training_candidates": training_executions,
              "witness_only_negatives": witness_only_negatives,
              "heldout": len(heldout), "heldout_top_one": sum(item["first_verified_rank"] == 1 for item in heldout),
              "heldout_top_eight": sum(item["first_verified_rank"] is not None for item in heldout), "results": heldout}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print({key: value for key, value in report.items() if key != "results"}, flush=True)


if __name__ == "__main__":
    main()
