"""Supervise free-form Python edits from executed repairs and failed probes."""

import argparse
import json
from pathlib import Path
from random import Random

import torch

from benchmark_trainer_repair import grade, repairs, run_checks
from benchmark_trainer_workflow import validated_sources
from local_hf_generation import LocalHF
from local_responses_gateway import RawQwen
from python_patch_choices import candidates
from python_patch_generation import answer, delta_answer, grounded_deltas, parse, prompt
from python_repair_examples import generated_patch_examples, pipeline_patch_examples
from train_local_agent import objective
from trainer_repair_curriculum import verified_patch_examples


def task(case):
    return f"Fix {case.function} in experiments/{case.file}. {case.contract} Read the source and rerun the failed check."


def encode(tokenizer, text, target):
    prefix = tokenizer.encode(text, add_special_tokens=False)
    suffix = tokenizer.encode(target, add_special_tokens=False) + [tokenizer.eos_token_id]
    return prefix + suffix, [-100] * len(prefix) + suffix, False


def dataset(history, rng, *, delta=False, shift_lines=False):
    source_rows = list(verified_patch_examples())
    source_rows.extend(tuple(row[1:]) for row in pipeline_patch_examples(144, 233182))
    source_rows.extend(tuple(row[1:]) for row in generated_patch_examples(96, 233183))
    for case, source, line, fixed in source_rows:
        if shift_lines and rng.random() < 0.72:
            count = rng.randint(1, 12)
            leading = [rng.choice(("", "# Module implementation", "# Shared training routine", "# Local calculation"))
                       for _ in range(count)]
            source = "\n".join(leading) + "\n" + source
            line += count
        failure = run_checks(case, source, regression=False)
        if failure["passed"] or failure["exit"] != 1:
            raise ValueError(f"The training bug no longer reproduces: {case.function}")
        target = delta_answer(source, line, fixed) if delta else answer(line, fixed)
        yield prompt(task(case), failure["diagnostic"], source, delta=delta), target, "initial"
        distractors = [choice for choice in candidates(source) if choice[0] == line and choice[1].strip() != fixed.strip()]
        for rejected in rng.sample(distractors, min(4, len(distractors))):
            observed = grade(case, source, answer(*rejected), regression=False)
            if not observed["passed"] and observed["diagnostic"]:
                feedback = [(*rejected, observed["diagnostic"])]
                yield prompt(task(case), failure["diagnostic"], source, feedback, delta=delta), target, "retry"
                break
    if history is not None:
        with history.open(encoding="utf-8") as stream:
            for raw in stream:
                row = json.loads(raw)
                if (row["before"]["exit"] != 1 or row["after"]["exit"] != 0 or len(row["removed"].splitlines()) != 1
                        or len(row["replacement"].splitlines()) != 1 or not row["replacement"].startswith(" ")
                        or row["removed"].strip() == row["replacement"].strip()):
                    continue
                source = row["prefix"] + row["removed"] + row["suffix"]
                number = len(row["prefix"].splitlines()) + 1
                target = delta_answer(source, number, row["replacement"]) if delta else answer(number, row["replacement"])
                text = prompt(f"Repair the failing check in {row['path']}.", row["before"]["output"], source, delta=delta)
                yield text, target, "git"


def assess(backend, *, delta=False, grounded=False):
    rows = []
    cases = [(case, validated_sources(case)[1], "trainer") for case in repairs()]
    cases.extend((case, source, family) for family, case, source, _, _ in generated_patch_examples(6, 233187, unseen_families=True))
    for case, source, group in cases:
        visible = run_checks(case, source, regression=False)
        text = prompt(task(case), visible["diagnostic"], source, delta=delta)
        if grounded:
            replies = grounded_deltas(backend, task(case), visible["diagnostic"], source, beams=3)
        else:
            replies = [backend.request("/api/generate", {"model": backend.name, "prompt": text, "raw": True,
                       "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 96}})["response"]]
        proposals = [(text, parse(text, source, delta=delta)) for text in replies]
        raw, patch = next((row for row in proposals if row[1] is not None), (replies[0] if replies else "", None))
        scored = grade(case, source, answer(*patch)) if patch else {"passed": False}
        rows.append({"group": group, "function": case.function, "response": raw, "patch": patch,
                     "alternatives": replies if grounded else [], **scored})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--delta", action="store_true", help="Generate a source fragment and its replacement instead of a complete line")
    parser.add_argument("--shift-lines", action="store_true", help="Vary source line positions by inserting leading comments and blank lines")
    parser.add_argument("--grounded-eval", action="store_true", help="Evaluate before and after with source-constrained decoding")
    args = parser.parse_args()
    if args.output.exists() or min(args.steps, args.threads) <= 0:
        parser.error("Use a new output directory and positive CPU budgets.")
    if args.grounded_eval and not args.delta:
        parser.error("Source-constrained evaluation requires the fragment format.")
    torch.manual_seed(233185)
    rng = Random(233185)
    tokenizer = RawQwen(args.model).tokenizer
    backend = LocalHF("patch-generator", args.model, tokenizer, args.threads)
    baseline = assess(backend, delta=args.delta, grounded=args.grounded_eval)
    print(f"Baseline: {sum(row['passed'] for row in baseline)}/{len(baseline)} passed.", flush=True)
    groups = {"initial": [], "retry": [], "git": []}
    for text, target, kind in dataset(args.history, rng, delta=args.delta, shift_lines=args.shift_lines):
        row = encode(tokenizer, text, target)
        if len(row[0]) <= backend.model.config.max_position_embeddings:
            groups[kind].append(row)
    counts = {k: len(v) for k, v in groups.items()}
    print(json.dumps(counts), flush=True)
    backend.model.train()
    optimizer = torch.optim.AdamW(backend.model.parameters(), lr=0.00015)
    losses = []
    for step in range(1, args.steps + 1):
        batch = rng.sample(groups["initial"], 2) + [rng.choice(groups["retry"])]
        if groups["git"] and step % 5 == 0:
            batch[-1] = rng.choice(groups["git"])
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for row in batch:
            loss = objective(backend.model, row) / len(batch)
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(backend.model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(total)
        if step == 1 or step % 30 == 0:
            print(f"Update {step}/{args.steps}: loss {total:.4f}", flush=True)
    backend.model.eval()
    results = assess(backend, delta=args.delta, grounded=args.grounded_eval)
    args.output.mkdir(parents=True)
    backend.model.save_pretrained(args.output / "model")
    tokenizer.save_pretrained(args.output / "model")
    (args.output / "model" / "patch-format.json").write_text(json.dumps({"delta": args.delta}) + "\n", encoding="utf-8")
    with (args.output / "report.json").open("x") as stream:
        json.dump({"base": str(args.model), "groups": counts, "steps": args.steps, "delta": args.delta,
                   "shift_lines": args.shift_lines, "grounded_eval": args.grounded_eval,
                   "losses": losses, "before": baseline, "after": results},
                  stream, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
