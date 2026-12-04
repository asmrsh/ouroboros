"""Train prefix copying on a frozen, exported local language model."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from context_copy import ContextCopy
from sft_code_agent import identity, unique_samples


def loss(model, head, sample):
    tokens = torch.tensor(sample[0], dtype=torch.long)
    labels = torch.tensor(sample[1], dtype=torch.long)
    supervised = labels >= 0
    positions = torch.arange(len(tokens))
    preceding = torch.nn.functional.pad(supervised[:-1], (1, 0), value=False)
    starts = positions.masked_fill(~(supervised & ~preceding), 0).cummax(dim=0).values
    targets = positions[supervised]
    prediction = targets - 1
    with torch.no_grad():
        hidden = model.model(input_ids=tokens.unsqueeze(0), use_cache=False).last_hidden_state[0]
        logits = model.lm_head(hidden[prediction])
    weights = torch.tensor(sample[3], dtype=torch.float32)[supervised] if len(sample) == 4 else None
    return head.loss(hidden.float(), logits, tokens, labels[supervised], prediction, starts[supervised], weights)


@torch.no_grad()
def mean_loss(model, head, samples):
    return sum(loss(model, head, row).item() for row in samples) / len(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train", type=Path, action="append", required=True)
    parser.add_argument("--dev", type=Path, action="append", required=True)
    parser.add_argument("--steps", type=int, default=144)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--seed", type=int, default=208254)
    parser.add_argument("--focus-weight", type=float, default=1.0,
                        help="Weight annotated tokens such as an exact filename more heavily")
    args = parser.parse_args()
    if args.output.exists() or min(args.steps, args.batch, args.threads, args.rank) < 1:
        parser.error("Use a new output directory and positive training parameters.")
    if not math.isfinite(args.focus_weight) or args.focus_weight < 1:
        parser.error("The focus weight must be finite and at least one.")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.base, local_files_only=True).eval().requires_grad_(False)
    head = ContextCopy(model.config.hidden_size, args.rank, tokenizer.all_special_ids)
    train = unique_samples(args.train, tokenizer, argv_only=True, prefer_direct_argv=True, focus_weight=args.focus_weight)
    dev = unique_samples(args.dev, tokenizer, argv_only=True, prefer_direct_argv=True)
    train = [row for key, row in train.items() if key not in dev]
    dev = list(dev.values())
    if not train or not dev:
        raise ValueError("Both disjoint splits require examples.")
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
    report = {"base": str(args.base), "steps": args.steps, "rank": args.rank,
              "focus_weight": args.focus_weight,
              "head_parameters": sum(p.numel() for p in head.parameters()),
              "train_examples": len(train), "dev_examples": len(dev),
              "initial_mixture_loss": mean_loss(model, head, dev)}
    print(json.dumps(report), flush=True)
    order = []
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        batch_loss = 0.0
        for _ in range(args.batch):
            if not order:
                order = rng.sample(range(len(train)), len(train))
            value = loss(model, head, train[order.pop()])
            if not torch.isfinite(value):
                raise RuntimeError(f"Copy loss is not finite at step {step}.")
            (value / args.batch).backward()
            batch_loss += value.item()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 40 == 0 or step == args.steps:
            print(f"Update {step}/{args.steps}: copy loss {batch_loss / args.batch:.4f}", flush=True)
    report["final_mixture_loss"] = mean_loss(model, head, dev)
    args.output.mkdir()
    torch.save({"weights": head.state_dict(), "rank": args.rank, "base_sha256": identity(args.base / "model.safetensors"),
                "tokenizer_sha256": identity(args.base / "tokenizer.json"),
                "template_sha256": sha256(tokenizer.chat_template.encode("utf-8")).hexdigest()}, args.output / "head.pt")
    with (args.output / "report.json").open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
