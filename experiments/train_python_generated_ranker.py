"""Rank generated edits with execution labels from separate repair fixtures."""

import argparse
import json
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from benchmark_trainer_repair import grade, run_checks
from local_hf_generation import LocalHF
from local_responses_gateway import RawQwen
from python_patch_choices import PatchRanker, candidates, encode, inputs
from python_patch_generation import answer, grounded_deltas, parse
from python_repair_examples import generated_patch_examples, pipeline_patch_examples
from sft_code_agent import identity
from train_python_patch_location import request
from trainer_repair_curriculum import verified_patch_examples


def training_groups(backend, rng):
    examples = list(verified_patch_examples())[::3]
    examples.extend(tuple(row[1:]) for row in pipeline_patch_examples(44, 233241))
    examples.extend(tuple(row[1:]) for row in generated_patch_examples(40, 233242))
    for case, source, line, replacement in examples:
        task = request(case)
        failure = run_checks(case, source, regression=False)
        if failure["exit"] != 1 or failure["passed"]:
            raise ValueError(f"The training fixture did not reproduce: {case.function}")
        diagnostic = failure["diagnostic"]
        target = parse(answer(line, replacement), source)
        if target is None:
            raise ValueError(f"Invalid verified patch for {case.function}")
        hypotheses = [target]
        for reply in grounded_deltas(backend, task, diagnostic, source, beams=3, lines={line}, normalize=True):
            choice = parse(reply, source, delta=True)
            if choice is not None:
                hypotheses.append(choice)
        guesses = [choice for choice in candidates(source) if choice != target]
        hypotheses.extend(rng.sample(guesses, min(5, len(guesses))))
        hypotheses = list(dict.fromkeys(hypotheses))
        rng.shuffle(hypotheses)
        visible, verified = [], []
        for choice in hypotheses:
            okay = grade(case, source, answer(*choice), regression=False)["passed"]
            visible.append(okay)
            verified.append(okay and (choice == target or grade(case, source, answer(*choice))["passed"]))
        if not any(verified) or all(verified):
            continue
        yield inputs(task, diagnostic, source, hypotheses), visible, verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("generator", type=Path)
    parser.add_argument("initial", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.output.exists() or min(args.threads, args.epochs) < 1:
        parser.error("Use a new output directory and positive CPU budgets.")
    torch.manual_seed(233243)
    rng = Random(233243)
    base = LocalHF("pool-training", args.base, RawQwen(args.base).tokenizer, args.threads)
    generator = LocalHF("proposal-training", args.generator, RawQwen(args.generator).tokenizer, args.threads)
    initial = base.load_python_patch_head(args.base, args.initial)
    width, rank = base.model.config.hidden_size, initial[0].out_features
    head = PatchRanker(width, rank)
    head.load_state_dict(initial.state_dict())
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.0003)
    cache = []
    false_positives = 0
    for index, (texts, visible, verified) in enumerate(training_groups(generator, rng), 1):
        states = encode(base.model, base.tokenizer, texts)
        if states is not None:
            accepted = torch.tensor(verified)
            deceptive = torch.tensor(visible) & ~accepted
            cache.append((states, accepted, deceptive))
            false_positives += int(deceptive.sum())
        if index % 12 == 0:
            print(f"Verified candidate groups: {index}; public-only passes: {false_positives}", flush=True)
    if not cache:
        raise ValueError("No verified patch choices fit the model context.")
    for epoch in range(args.epochs):
        order = rng.sample(cache, len(cache))
        mean_loss = 0.0
        for offset in range(0, len(order), 12):
            losses = []
            for state, accepted, deceptive in order[offset:offset + 12]:
                scores = head(state).flatten()
                positives = torch.logsumexp(scores[accepted], dim=0)
                loss = torch.logsumexp(scores, dim=0) - positives
                if deceptive.any():
                    loss = loss + 0.5 * F.softplus(scores[deceptive].max() - positives)
                losses.append(loss)
            optimizer.zero_grad(set_to_none=True)
            torch.stack(losses).mean().backward()
            optimizer.step()
            mean_loss += sum(item.item() for item in losses)
        print(f"Epoch {epoch + 1}: test-aware ranking loss {mean_loss / len(cache):.4f}", flush=True)
    args.output.mkdir(parents=True)
    torch.save({"base_sha256": identity(args.base / "model.safetensors"), "tokenizer_sha256": identity(args.base / "tokenizer.json"),
                "width": width, "rank": rank, "mode": "generated", "weights": head.state_dict()}, args.output / "head.pt")
    (args.output / "report.json").write_text(json.dumps({"groups": len(cache), "public_only_passes": false_positives,
                                                        "epochs": args.epochs}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
