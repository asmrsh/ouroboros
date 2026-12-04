"""Teach a local repair model to revise its own patches after observed failures."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from benchmark_git_repairs import audit_split, expand_to_statement, retry_prompt
from benchmark_trainer_infill import git_samples
from local_hf_generation import LocalHF
from local_responses_gateway import RawQwen
from train_python_statement_infill import encode, loss_on, read_rows


def observed_failure(candidate, independent_tests):
    if not candidate["terminated"]:
        return None
    if candidate["visible"]:
        if independent_tests and candidate["independent"] is False:
            return {**candidate, "failure_stage": "regression",
                    "diagnostic": "The reported failure was fixed, but a regression check failed. "
                                  "Preserve the existing behavior outside the reported defect."}
    elif candidate.get("failure_stage") in ("test", "compile"):
        return candidate
    return None


def feedback_examples(repo, rollouts, training, evaluation):
    report = audit_split(training, evaluation)
    if not training or not evaluation or any(report["overlap"].values()):
        raise ValueError(f"Expected disjoint repair data: {report}")
    train = {(row["commit"], row["path"]): row for row in training}
    for rollout in rollouts:
        key = rollout["commit"], rollout["path"]
        if key not in train:
            raise ValueError(f"Training rollout has no matching verified fixture: {key}")
        row = train[key]
        if row["before"]["exit"] != 1 or row["after"]["exit"] != 0 or not row["failed_tests"]:
            raise ValueError(f"Training rollout has no verified reference repair: {key}")
        if rollout["complete_statement_span"]:
            row = expand_to_statement(repo, row)
        if row["start_line"] != rollout["start_line"]:
            raise ValueError(f"Training rollout used a different source span: {key}")
        for candidate in rollout["candidates"]:
            failure = observed_failure(candidate, rollout["independent_tests"])
            if failure is None:
                continue
            yield {"path": row["path"], "commit": row["commit"], "failure_stage": failure["failure_stage"],
                   "failed_replacement": failure["replacement"], "diagnostic": failure["diagnostic"],
                   "prompt": retry_prompt(rollout["prompt"], failure), "target": row["replacement"]}


def sample(prefix, target):
    return prefix + target, [-100] * len(prefix) + target


def execution_pairs(rollouts):
    for row in rollouts:
        candidates = [candidate for candidate in row["candidates"] if candidate["terminated"]]
        winners = [candidate for candidate in candidates if candidate["independent"] is True]
        losers = [candidate for candidate in candidates if candidate.get("failure_stage")
                  or candidate["independent"] is False]
        for winner in winners:
            for loser in losers:
                yield {"commit": row["commit"], "path": row["path"], "prompt": row["prompt"],
                       "preferred": winner["replacement"], "rejected": loser["replacement"],
                       "rejection": loser.get("failure_stage", "independent regression")}


def train(args):
    rollouts = read_rows(args.rollouts)
    rows = list(feedback_examples(args.repo, rollouts, read_rows(args.repairs), read_rows(args.heldout)))
    torch.manual_seed(args.seed)
    rng = Random(args.seed)
    tokenizer = RawQwen(args.model).tokenizer
    backend = LocalHF(str(args.model), args.model, tokenizer, args.threads)
    model = backend.model
    limit = model.config.max_position_embeddings
    feedback, accepted = [], []
    for row in rows:
        prefix = tokenizer.encode(row["prompt"], add_special_tokens=False)
        target = tokenizer.encode(row["target"], add_special_tokens=False) + [backend.eos]
        if len(prefix) + len(target) <= limit:
            feedback.append(sample(prefix, target))
            accepted.append(row)
    if len(feedback) < 2:
        raise ValueError("Need at least two observed repair failures that fit the model context.")
    repairs = [row[:2] for row in git_samples(args.repairs, tokenizer, limit)]
    syntax = [sample(*encode(row, tokenizer)) for row in read_rows(args.syntax)]
    syntax = [row for row in syntax if len(row[0]) <= 768]
    if not syntax:
        raise ValueError("No statement replay examples fit the model context.")
    pair_rows, pairs = [], []
    with torch.inference_mode():
        for row in execution_pairs(rollouts):
            prefix = tokenizer.encode(row["prompt"], add_special_tokens=False)
            good, bad = (sample(prefix, tokenizer.encode(row[key], add_special_tokens=False) + [backend.eos])
                         for key in ("preferred", "rejected"))
            if max(len(good[0]), len(bad[0])) <= limit:
                margin = (loss_on(model, *bad).mean() - loss_on(model, *good).mean()).item()
                pairs.append((good, bad, margin))
                pair_rows.append(row)
    args.output.mkdir(parents=True)
    with (args.output / "feedback-examples.jsonl").open("x", encoding="utf-8") as output:
        for row in accepted:
            print(json.dumps(row, ensure_ascii=False), file=output)
    with (args.output / "execution-preferences.jsonl").open("x", encoding="utf-8") as output:
        for row in pair_rows:
            print(json.dumps(row, ensure_ascii=False), file=output)
    by_stage = dict(Counter(row["failure_stage"] for row in accepted))
    print(f"Training on {len(feedback)} observed repair failures {by_stage} and {len(pairs)} execution preferences", flush=True)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00008)
    report = []
    preference_updates = 0
    for step in range(1, args.steps + 1):
        batch = rng.sample(feedback, 2) + [rng.choice(repairs), rng.choice(syntax)]
        optimizer.zero_grad(set_to_none=True)
        loss_total = 0.0
        for tokens, labels in batch:
            losses = loss_on(model, tokens, labels)
            loss = (0.85 * losses.mean() + 0.15 * losses[-1]) / len(batch)
            loss.backward()
            loss_total += loss.item()
        if pairs and step % 3 == 0:
            good, bad, initial_margin = rng.choice(pairs)
            margin = loss_on(model, *bad).mean() - loss_on(model, *good).mean()
            preference_loss = 0.2 * F.softplus(-2 * (margin - initial_margin))
            preference_loss.backward()
            loss_total += preference_loss.item()
            preference_updates += 1
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        report.append(loss_total)
        if step % 12 == 0 or step == args.steps:
            print(f"Repair retry update {step}/{args.steps}: loss {loss_total:.4f}", flush=True)
    model.save_pretrained(args.output / "model")
    tokenizer.save_pretrained(args.output / "model")
    metadata = {"base": str(args.model), "feedback_by_stage": by_stage, "feedback_examples": len(feedback),
                "repair_replay_examples": len(repairs), "statement_replay_examples": len(syntax),
                "training_files": len({row["path"] for row in accepted}), "execution_pairs": len(pairs),
                "preference_updates": preference_updates, "losses": report}
    (args.output / "report.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "model", "rollouts", "repairs", "heldout", "syntax", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--seed", type=int, default=233104)
    args = parser.parse_args()
    if min(args.steps, args.threads) < 1 or args.output.exists():
        parser.error("Use a new output path and positive training budgets.")
    train(args)


if __name__ == "__main__":
    main()
