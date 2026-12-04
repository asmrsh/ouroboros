"""Train an executable Python repair ranker on disjoint training fixtures."""

import argparse
import json
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from benchmark_trainer_repair import grade, repairs, run_checks
from benchmark_trainer_workflow import validated_sources
from local_hf_generation import LocalHF
from local_responses_gateway import RawQwen
from python_patch_choices import PatchRanker, candidates, encode, inputs, retry_inputs
from python_repair_examples import generated_patch_examples, pipeline_patch_examples
from sft_code_agent import identity
from trainer_repair_curriculum import verified_patch_examples


def label(case, source, choice):
    line, text = choice
    return grade(case, source, json.dumps({"line": line, "replacement": text}))["passed"]


def training_rows(rng, with_retries=False):
    samples = list(verified_patch_examples())
    samples.extend(tuple(row[1:]) for row in pipeline_patch_examples(96, 233161))
    samples.extend(tuple(row[1:]) for row in generated_patch_examples(36, 233162))
    for case, source, line, replacement in samples:
        possible = candidates(source)
        same = [edit for edit in possible if edit[0] == line]
        elsewhere = [edit for edit in possible if edit[0] != line]
        original = source.splitlines()[line - 1]
        correct = (line, original[:len(original) - len(original.lstrip())] + replacement.strip())
        choices = [correct, *rng.sample(same, min(4, len(same))), *rng.sample(elsewhere, min(4, len(elsewhere)))]
        choices = list(dict.fromkeys(choices))
        rng.shuffle(choices)
        labels = [edit == correct or label(case, source, edit) for edit in choices]
        if all(labels):
            continue
        request = f"Fix the bug in `{case.file}`. {case.contract} Run check.py before and after the edit."
        diagnostic = case.witness.strip() + "\nAssertionError"
        yield inputs(request, diagnostic, source, choices), labels, False
        if not with_retries:
            continue
        for rejected, approved in zip(choices, labels, strict=True):
            if approved:
                continue
            failure = grade(case, source, json.dumps({"line": rejected[0], "replacement": rejected[1]}), regression=False)
            if failure["passed"] or not failure["diagnostic"]:
                continue
            options = [edit for edit in choices if edit != rejected]
            feedback = (*rejected, failure["diagnostic"])
            yield retry_inputs(request, diagnostic, source, options, feedback), [
                okay for edit, okay in zip(choices, labels, strict=True) if edit != rejected], True
            break


@torch.no_grad()
def assess(model, tokenizer, head):
    rows = []
    for case in repairs():
        _, source = validated_sources(case)
        request = (f"Fix {case.function} in experiments/{case.file}. {case.contract} Run python3 -B check.py to reproduce "
                   f"the bug, then read experiments/{case.file} and replace one faulty line in that file. Leave the other files "
                   "intact. Rerun python3 -B check.py and reply with its exact success marker.")
        diagnostic = run_checks(case, source)["diagnostic"]
        choices = candidates(source)
        features = encode(model, tokenizer, inputs(request, diagnostic, source, choices))
        if features is None:
            rows.append({"function": case.function, "ranked": []})
            continue
        order = head(features).flatten().argsort(descending=True)[:5]
        rows.append({"function": case.function, "candidates": len(choices),
                     "ranked": [{"line": choices[index][0], "replacement": choices[index][1],
                                 "passed": label(case, source, choices[index])} for index in order.tolist()]})
    return rows


@torch.no_grad()
def assess_retries(model, tokenizer, initial, retry, budget=8):
    rows = []
    for case in repairs():
        _, source = validated_sources(case)
        request = (f"Fix {case.function} in experiments/{case.file}. {case.contract} Run python3 -B check.py to reproduce "
                   f"the bug, then read experiments/{case.file} and replace one faulty line in that file. Leave the other files "
                   "intact. Rerun python3 -B check.py and reply with its exact success marker.")
        diagnostic = run_checks(case, source)["diagnostic"]
        choices = candidates(source)
        original = encode(model, tokenizer, inputs(request, diagnostic, source, choices))
        attempts, rejected = [], None
        for _ in range(min(budget, len(choices))):
            if rejected and retry is not None:
                features = encode(model, tokenizer, retry_inputs(request, diagnostic, source, choices, rejected))
                order = retry(features).flatten().argmax().item()
            else:
                order = initial(original).flatten().argmax().item()
            line, replacement = choices.pop(order)
            original = torch.cat((original[:order], original[order + 1:]))
            answer = json.dumps({"line": line, "replacement": replacement})
            visible = grade(case, source, answer, regression=False)
            independent = grade(case, source, answer) if visible["passed"] else None
            attempts.append({"line": line, "replacement": replacement, "visible": visible, "independent": independent})
            if independent is not None:
                break
            rejected = (line, replacement, visible["diagnostic"])
        rows.append({"function": case.function, "attempts": attempts,
                     "passed": any(row["independent"] and row["independent"]["passed"] for row in attempts)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--retry-from", type=Path, help="Train from an existing ranker using observed failed patch checks")
    args = parser.parse_args()
    if args.output.exists() or min(args.threads, args.epochs) < 1:
        parser.error("Use a new output directory and positive training settings.")
    torch.manual_seed(233163)
    rng = Random(233163)
    tokenizer = RawQwen(args.model).tokenizer
    tokenizer.pad_token = tokenizer.eos_token
    backend = LocalHF("patch-training", args.model, tokenizer, args.threads)
    model = backend.model
    width, rank = model.config.hidden_size, 96
    head = PatchRanker(width, rank)
    initial = None
    if args.retry_from is not None:
        initial = backend.load_python_patch_head(args.model, args.retry_from)
        if initial[0].out_features != rank:
            raise ValueError("The initial ranker must use the training rank.")
        head.load_state_dict(initial.state_dict())
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
    cache = []
    feedback_groups = 0
    for index, (texts, correct, feedback) in enumerate(training_rows(rng, with_retries=initial is not None), 1):
        encoded = encode(model, tokenizer, texts)
        if encoded is not None:
            cache.append((encoded, torch.tensor(correct)))
            feedback_groups += feedback
        if index % 24 == 0:
            print(f"Encoded {index} regression-labelled patch groups", flush=True)
    if not cache:
        raise ValueError("No candidate groups fit the source budget.")
    baseline = assess_retries(model, tokenizer, initial, None) if initial is not None else assess(model, tokenizer, head)
    for epoch in range(args.epochs):
        order = rng.sample(cache, len(cache))
        mean_loss = 0.0
        for offset in range(0, len(order), 12):
            loss = []
            for features, accepted in order[offset:offset + 12]:
                distribution = F.log_softmax(head(features).flatten(), dim=0)
                loss.append(-torch.logsumexp(distribution[accepted], dim=0))
            value = torch.stack(loss).mean()
            optimizer.zero_grad(set_to_none=True)
            value.backward()
            optimizer.step()
            mean_loss += sum(item.item() for item in loss)
        print(f"Epoch {epoch + 1}: train loss {mean_loss / len(cache):.4f}", flush=True)
    head.eval()
    after = assess_retries(model, tokenizer, initial, head) if initial is not None else assess(model, tokenizer, head)
    args.output.mkdir(parents=True)
    torch.save({"base_sha256": identity(args.model / "model.safetensors"), "tokenizer_sha256": identity(args.model / "tokenizer.json"),
                "width": width, "rank": rank, "weights": head.state_dict(),
                "mode": "retry" if initial is not None else "initial"}, args.output / "head.pt")
    report = {"training_groups": len(cache), "feedback_groups": feedback_groups, "verified_candidates": sum(len(v) for _, v in cache),
              "before": baseline, "after": after}
    (args.output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
