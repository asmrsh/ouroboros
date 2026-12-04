"""Compare patch rankings over one execution-tested pool on held-out repairs."""

import argparse
from itertools import islice
import json
from pathlib import Path

from benchmark_trainer_repair import grade, run_checks
from local_hf_generation import LocalHF
from local_responses_gateway import RawQwen
from python_patch_generation import answer
from train_python_patch_location import holdout, request


def evaluate(engine, initial):
    trained = engine.python_pool_head
    for family, case, source, line in holdout():
        source = "# Trainer implementation\n" + "\n" * 12 + source
        task = request(case)
        diagnostic = run_checks(case, source, regression=False)["diagnostic"]
        pool = list(islice(engine.python_patch_candidates(task, diagnostic, source), 9))
        results = {}
        for choice in pool:
            edit = answer(*choice)
            visible = grade(case, source, edit, regression=False)
            independent = grade(case, source, edit) if visible["passed"] else None
            results[choice] = {"line": choice[0], "replacement": choice[1], "visible": visible["passed"],
                               "independent": bool(independent and independent["passed"])}
        orders = {"generation": pool}
        for tag, head in (("initial", initial), ("trained", trained)):
            engine.python_pool_head = head
            orders[tag] = engine.rank_python_patch_pool(task, diagnostic, source, pool)
        winner = {tag: next((results[choice] for choice in order if results[choice]["visible"]), None)
                  for tag, order in orders.items()}
        yield {"family": family, "function": case.function, "reference_line": line + 13,
               "pool": [results[choice] for choice in pool], "winner": winner}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "generator", "location", "initial", "trained", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--aux-generator", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.threads < 1:
        parser.error("Use a new output file and a positive thread count.")
    engine = LocalHF("pool-compare", args.base, RawQwen(args.base).tokenizer, args.threads,
                     python_patch_generator=args.generator, python_location_head=args.location,
                     grounded_python_delta=True, normalize_python_delta=True, python_pool_ranker=args.trained,
                     python_aux_generator=args.aux_generator)
    initial = engine.load_python_patch_head(args.base, args.initial)
    with args.output.open("x", encoding="utf-8") as stream:
        for row in evaluate(engine, initial):
            print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
            print(row["function"], len(row["pool"]), {tag: bool(v and v["independent"]) for tag, v in row["winner"].items()}, flush=True)


if __name__ == "__main__":
    main()
