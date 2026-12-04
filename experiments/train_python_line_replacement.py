"""Teach a Python model to write a replacement after the caller picks a line."""

import argparse
import json
from pathlib import Path
from random import Random

import torch

from benchmark_trainer_repair import grade, run_checks
from local_hf_generation import LocalHF
from local_responses_gateway import RawQwen
from python_patch_choices import candidates
from python_patch_generation import (answer, delta_answer, focused_delta_prompt, grounded_deltas, line_replacements,
                                     parse, replacement_prompt, source_view)
from python_repair_examples import generated_patch_examples, pipeline_patch_examples, verified_mutation
from train_local_agent import objective
from train_python_patch_generator import encode
from train_python_patch_location import holdout, request
from trainer_repair_curriculum import verified_patch_examples


def semantic_examples(count, seed):
    rng = Random(seed)
    for index in range(count):
        function = f"format_{rng.getrandbits(40):010x}"
        family = index % 4
        if family == 0:
            word = rng.choice(("match", "phrase", "record", "entry"))
            old, new = repr(word[0]), repr(word[-1])
            target = f"return incoming.replace({old}, {new})"
            broken = f"return incoming.replace({old}, {new}, {rng.randint(1, 3)})"
            body = f"    incoming = value.strip()\n    {target}\n"
            contract = f"Trim the input, then replace every {old} character with {new}."
            examples = [f" {word[0] * number}{word} " for number in range(10)]
        elif family == 1:
            target = "if not value:"
            broken = "if value:"
            body = f"    {target}\n        return 'empty'\n    return value.upper()\n"
            contract = "Return the literal string 'empty' for zero-length input. Otherwise return it in uppercase."
            examples = ["", "a", "bb", "ID", "  ", "line", "été", "   x"]
        elif family == 2:
            multiplier = rng.choice((2, 3, 4, 5))
            target = f"acc = acc * {multiplier} + term"
            wrong = f"acc * {multiplier + 1} + term" if index % 8 == 2 else f"acc * {multiplier} - term"
            broken = f"acc = {wrong}"
            body = f"    acc = 0\n    for term in value:\n        {target}\n    return acc\n"
            contract = f"Starting at zero, multiply the accumulator by {multiplier} before adding the current item."
            examples = [tuple(rng.randrange(-6, 9) for _ in range(n)) for n in range(1, 13)]
        else:
            boundary = rng.randint(4, 15)
            amount = rng.randint(1, 5)
            target = f"return value - {amount}"
            broken = f"return value + {amount}"
            body = (f"    if value > {boundary}:\n        return value * 4\n"
                    f"    {target}\n")
            contract = f"Multiply by four above {boundary}; subtract {amount} at or below the boundary."
            examples = list(range(boundary - 9, boundary + 9))
        source = f"def {function}(value):\n{body}"
        yield verified_mutation("replacement-semantics", function, source, target, broken, contract,
                                dict.fromkeys(examples), rng)


def dataset(history, rng, *, fragment=False):
    rows = list(verified_patch_examples())
    rows.extend(tuple(row[1:]) for row in pipeline_patch_examples(120, 233222))
    rows.extend(tuple(row[1:]) for row in generated_patch_examples(90, 233223))
    rows.extend(tuple(row[1:]) for row in semantic_examples(96, 233224))
    for case, source, line, replacement in rows:
        initial = run_checks(case, source, regression=False)
        if initial["exit"] != 1 or initial["passed"]:
            raise ValueError(f"The verified training failure disappeared in {case.function}.")
        failed = initial["diagnostic"]
        initial_source, offset = source_view(source) if fragment else (source, 0)
        render = focused_delta_prompt if fragment else replacement_prompt
        target = delta_answer(initial_source, line - offset, replacement) if fragment else replacement.strip()
        yield render(request(case), failed, initial_source, line - offset), target, "initial"
        choices = [item for item in candidates(source) if item[0] == line and item[1].strip() != replacement.strip()]
        for bad in rng.sample(choices, min(len(choices), 3)):
            check = grade(case, source, answer(*bad), regression=False)
            if not check["passed"] and check["diagnostic"]:
                text = render(request(case), failed, initial_source, line - offset,
                              [(bad[0] - offset, bad[1], check["diagnostic"])])
                yield text, target, "retry"
                break
    if history is not None:
        with history.open(encoding="utf-8") as stream:
            for raw in stream:
                row = json.loads(raw)
                old, new = row["removed"], row["replacement"]
                if (row["before"]["exit"] != 1 or row["after"]["exit"] != 0 or len(old.splitlines()) != 1
                        or len(new.splitlines()) != 1 or not old.startswith(" ") or old.strip() == new.strip()):
                    continue
                source = row["prefix"] + old + row["suffix"]
                line = len(row["prefix"].splitlines()) + 1
                if fragment:
                    source, offset = source_view(source)
                    line -= offset
                render = focused_delta_prompt if fragment else replacement_prompt
                text = render(f"Repair the failing check in {row['path']}.", row["before"]["output"], source, line)
                yield text, delta_answer(source, line, new) if fragment else new.strip(), "git"


def assess(backend, *, delta, focus=False):
    rows = []
    for family, case, source, line in holdout():
        failed = run_checks(case, source, regression=False)["diagnostic"]
        if delta:
            generated = grounded_deltas(backend, request(case), failed, source, beams=3, lines={line}, normalize=True, focus=focus)
        else:
            generated = [answer(line, text) for text in line_replacements(backend, request(case), failed, source, line)]
        choice = next((patch for raw in generated if (patch := parse(raw, source, delta=delta)) is not None), None)
        scored = grade(case, source, answer(*choice)) if choice else {"passed": False}
        rows.append({"family": family, "function": case.function, "line": line, "replies": generated, "patch": choice, **scored})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--fragment", action="store_true", help="Generate only the changed fragment on the selected line")
    args = parser.parse_args()
    if args.output.exists() or min(args.steps, args.threads) < 1:
        parser.error("Use a new output directory and positive CPU budgets.")
    torch.manual_seed(233225)
    rng = Random(233225)
    tokenizer = RawQwen(args.model).tokenizer
    backend = LocalHF("line-replacement", args.model, tokenizer, args.threads)
    baseline = assess(backend, delta=True)
    print(f"Delta decoder on given lines: {sum(row['passed'] for row in baseline)}/{len(baseline)} passed.", flush=True)
    data = {"initial": [], "retry": [], "git": []}
    for text, expected, group in dataset(args.history, rng, fragment=args.fragment):
        example = encode(tokenizer, text, expected)
        if len(example[0]) <= backend.model.config.max_position_embeddings:
            data[group].append(example)
    counts = {group: len(rows) for group, rows in data.items()}
    print(json.dumps(counts), flush=True)
    backend.model.train()
    optimizer = torch.optim.AdamW(backend.model.parameters(), lr=0.00008 if args.fragment else 0.00015)
    losses = []
    for step in range(1, args.steps + 1):
        group = "git" if data["git"] and step % 6 == 0 else "retry"
        batch = rng.sample(data["initial"], 2) + [rng.choice(data[group])]
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for example in batch:
            loss = objective(backend.model, example) / len(batch)
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(backend.model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(total)
        if step == 1 or step % 30 == 0:
            print(f"Update {step}/{args.steps}: loss {total:.4f}", flush=True)
    backend.model.eval()
    results = assess(backend, delta=args.fragment, focus=args.fragment)
    args.output.mkdir(parents=True)
    backend.model.save_pretrained(args.output / "model")
    tokenizer.save_pretrained(args.output / "model")
    descriptor = {"delta": args.fragment, "replacement": not args.fragment, "focus": args.fragment}
    (args.output / "model" / "patch-format.json").write_text(json.dumps(descriptor) + "\n", encoding="utf-8")
    (args.output / "report.json").write_text(json.dumps({"base": str(args.model), "groups": counts, "steps": args.steps,
                                                        "fragment": args.fragment, "losses": losses, "before": baseline, "after": results},
                                                       indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
