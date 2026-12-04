"""Create code pretraining documents with observed execution and tested repairs."""

import argparse
import random
from pathlib import Path

from benchmark_native_repair import MASK, edited
from code_execution_curriculum import TRAIN_KINDS, source_and_outputs
from counterfactual_edit_curriculum import fixtures, patch_line, vary_patch_layout, verified_direct_example
from local_agent_cases import write_rows
from native_execution_curriculum import documents as native_documents


def python_documents(seed, count):
    rng = random.Random(seed)
    for index in range(count):
        kind = TRAIN_KINDS[index % len(TRAIN_KINDS)]
        symbol = f"calculate_{rng.getrandbits(48):012x}"
        source, observations = source_and_outputs(kind, rng, symbol)
        checks = "\n".join(f"assert {symbol}({value}) == {observed.strip()}" for value, _, observed in observations)
        yield {"text": f"{source}\n{checks}\n", "kind": f"python_{kind}"}


def repair_documents(seed, groups):
    rng = random.Random(seed)
    for index in range(groups):
        kind = ("signed", "unsigned", "mask")[index % 3]
        symbol = f"repair_{rng.getrandbits(48):012x}"
        for original, case, _ in fixtures(kind, symbol, rng.randrange(3, 30)):
            source = vary_patch_layout(original, random.Random(symbol))
            verified_direct_example(case, source, symbol)
            repaired = edited(source, {"line": patch_line(case, source), "replacement": case.reference})
            shown = case.regression[:3]
            tests = "\n".join(f"# Check {symbol}({value}) == {expected & MASK}" for value, _, _, expected in shown)
            yield {"text": f"# {case.requirement}\n# Failing implementation\n{source}\n"
                           f"# Tested repair\n{repaired}\n{tests}\n", "kind": f"repair_{kind}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--programs-per-language", type=int, default=384)
    parser.add_argument("--repair-groups", type=int, default=128)
    args = parser.parse_args()
    if args.output.exists() or min(args.programs_per_language, args.repair_groups) < 1:
        parser.error("Use a new output file and positive corpus sizes.")
    rows = list(python_documents(232110, args.programs_per_language))
    rows.extend(native_documents("train", 232111, args.programs_per_language))
    rows.extend(repair_documents(232112, args.repair_groups))
    if len({row["text"] for row in rows}) != len(rows):
        raise ValueError("The verified corpus contains duplicate documents.")
    write_rows(args.output, rows)
    print(f"Verified {len(rows)} Python, assembly, and repair documents.", flush=True)


if __name__ == "__main__":
    main()
