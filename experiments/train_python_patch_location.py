"""Train a line locator with verified source edits and untouched repair tasks."""

import argparse
import json
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from benchmark_trainer_repair import repairs, run_checks
from benchmark_trainer_workflow import patch_target, validated_sources
from local_hf_generation import LocalHF
from local_responses_gateway import RawQwen
from python_patch_location import LineHead, encode_locations, ranked_lines
from python_repair_examples import generated_patch_examples, pipeline_patch_examples
from sft_code_agent import identity
from trainer_repair_curriculum import verified_patch_examples


def request(case):
    return (f"Fix {case.function} in experiments/{case.file}. {case.contract} Run python3 -B check.py to reproduce the bug, "
            f"then read experiments/{case.file} and replace one faulty line in that file. Leave the other files intact. "
            "Rerun python3 -B check.py and reply with its exact success marker.")


def training_rows(history):
    examples = list(verified_patch_examples())
    examples.extend(tuple(row[1:]) for row in pipeline_patch_examples(144, 233205))
    examples.extend(tuple(row[1:]) for row in generated_patch_examples(120, 233206))
    for case, source, line, _ in examples:
        before = run_checks(case, source, regression=False)
        if before["exit"] != 1 or before["passed"]:
            raise ValueError(f"The training error no longer reproduces: {case.function}")
        yield (request(case), before["diagnostic"], source), {line}, "trainer"
    if history is None:
        return
    with history.open(encoding="utf-8") as stream:
        for raw in stream:
            row = json.loads(raw)
            if row["before"]["exit"] != 1 or row["after"]["exit"] != 0 or not row["removed"].strip():
                continue
            before = row["prefix"] + row["removed"] + row["suffix"]
            start = len(row["prefix"].splitlines()) + 1
            labels = set(range(start, start + len(row["removed"].splitlines())))
            yield (f"Repair the failing behavior in {row['path']}.", row["before"]["output"], before), labels, "git"


def holdout():
    for case in repairs():
        good, bad = validated_sources(case)
        line, _ = patch_target(good, bad)
        yield "trainer", case, bad, line
    yield from ((family, case, source, line)
                for family, case, source, line, _ in generated_patch_examples(9, 233211, unseen_families=True))


def evaluate(backend, head):
    rows = []
    for family, case, source, line in holdout():
        failed = run_checks(case, source, regression=False)["diagnostic"]
        layouts = [source, "# Trainer implementation\n" + "\n" * 12 + source]
        results = encode_locations(backend, [(request(case), failed, text) for text in layouts])
        plain, shifted = [ranked_lines(head, result)[:3] for result in results]
        rows.append({"family": family, "function": case.function, "line": line, "top3": plain,
                     "shifted_line": line + 13, "shifted_top3": shifted})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    if args.output.exists() or min(args.epochs, args.threads) < 1:
        parser.error("Use a new output directory and positive training budgets.")
    torch.manual_seed(233208)
    rng = Random(233208)
    tokenizer = RawQwen(args.model).tokenizer
    tokenizer.pad_token = tokenizer.eos_token
    backend = LocalHF("location-training", args.model, tokenizer, args.threads)
    width, rank = backend.model.config.hidden_size, 96
    head = LineHead(width, rank)
    rows = list(training_rows(args.history))
    cache = []
    used = {"trainer": 0, "git": 0}
    for offset in range(0, len(rows), 12):
        batch = rows[offset:offset + 12]
        states = encode_locations(backend, [row[0] for row in batch])
        for (_, labels, group), encoded in zip(batch, states, strict=True):
            if encoded is None:
                continue
            data, lines = encoded
            mask = torch.tensor([line in labels for line in lines])
            if mask.any() and not mask.all():
                cache.append((data, mask))
                used[group] += 1
    if not cache:
        raise ValueError("No located training examples fit the model context.")
    baseline = evaluate(backend, head)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
    for epoch in range(args.epochs):
        order = rng.sample(cache, len(cache))
        total = 0.0
        for offset in range(0, len(order), 16):
            losses = []
            for data, mask in order[offset:offset + 16]:
                logits = F.log_softmax(head(data).flatten(), dim=0)
                losses.append(-torch.logsumexp(logits[mask], dim=0))
            optimizer.zero_grad(set_to_none=True)
            torch.stack(losses).mean().backward()
            optimizer.step()
            total += sum(value.item() for value in losses)
        print(f"Epoch {epoch + 1}: location loss {total / len(cache):.4f}", flush=True)
    after = evaluate(backend, head.eval())
    args.output.mkdir(parents=True)
    torch.save({"base_sha256": identity(args.model / "model.safetensors"), "tokenizer_sha256": identity(args.model / "tokenizer.json"),
                "mode": "location", "width": width, "rank": rank, "weights": head.state_dict()}, args.output / "head.pt")
    (args.output / "report.json").write_text(json.dumps({"training": used, "before": baseline, "after": after}, indent=2),
                                           encoding="utf-8")


if __name__ == "__main__":
    main()
