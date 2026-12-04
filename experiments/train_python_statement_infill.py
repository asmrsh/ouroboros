"""Train span boundaries and Python statement completion on real source files."""

import argparse
import ast
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from random import Random
from statistics import mean

import torch
from torch.nn import functional as F

from benchmark_trainer_infill import git_samples
from local_hf_generation import LocalHF
from local_responses_gateway import RawQwen
from pretrain_code import INFILL_MARKERS, library_documents


def statement_spans(source):
    lines = source.splitlines(keepends=True)
    tree = ast.parse(source)
    seen = set()
    for scope in ast.walk(tree):
        if not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(scope):
            if (not isinstance(node, ast.stmt) or isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                    or isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
                continue
            start, end = node.lineno - 1, node.end_lineno
            if (start, end) in seen or not 1 <= end - start <= 4 or not lines[start][:node.col_offset].isspace():
                continue
            replacement = "".join(lines[start:end])
            if len(replacement.encode()) > 260 or not replacement.endswith("\n") or not end < len(lines):
                continue
            raw_line = lines[end - 1].encode()
            trailing = raw_line[node.end_col_offset:].strip()
            if trailing and not trailing.startswith(b"#"):
                continue
            seen.add((start, end))
            yield {"start": start, "end": end, "replacement": replacement,
                   "prefix": "".join(lines[max(0, start - 12):start]),
                   "suffix": "".join(lines[end:end + 12])}


def build(root, train_path, dev_path, max_train, dev_count, seed):
    rng = Random(seed)
    documents = list(library_documents(root))
    rng.shuffle(documents)
    train, dev, digests = [], [], set()
    for path, raw in documents:
        if path.suffix != ".py":
            continue
        digest = sha256(raw).hexdigest()
        if digest in digests:
            continue
        digests.add(digest)
        try:
            text = raw.decode()
            spans = list(statement_spans(text))
            if spans:
                compile(text, str(path), "exec")
        except (SyntaxError, UnicodeDecodeError):
            continue
        if not spans:
            continue
        for span in rng.sample(spans, 1 if len(dev) < dev_count else min(len(spans), 10)):
            row = {"path": path.relative_to(root).as_posix(), "sha256": digest, **span}
            (dev if len(dev) < dev_count else train).append(row)
        if len(train) >= max_train:
            break
    if len(dev) < dev_count or len(train) < max_train:
        raise ValueError("Too few parseable statements for this split.")
    for path, rows in ((train_path, train[:max_train]), (dev_path, dev)):
        with path.open("x", encoding="utf-8") as output:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=output)
    print(f"Built {max_train} train spans and {dev_count} spans from separate development files", flush=True)


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def encode(row, tokenizer):
    prefix, suffix, middle = INFILL_MARKERS
    prompt = (f"{prefix}# Complete Python statements in {row['path']} near line {row['start'] + 1}.\n"
              f"# Source before the span:\n{row['prefix']}{suffix}{row['suffix']}{middle}")
    return (tokenizer.encode(prompt, add_special_tokens=False),
            tokenizer.encode(row["replacement"], add_special_tokens=False) + [tokenizer.eos_token_id])


def loss_on(model, tokens, labels):
    inputs = torch.tensor([tokens], dtype=torch.long)
    targets = torch.tensor(labels[1:], dtype=torch.long)
    mask = targets != -100
    hidden = model.model(input_ids=inputs, use_cache=False).last_hidden_state[0, :-1]
    losses = F.cross_entropy(model.lm_head(hidden[mask]).float(), targets[mask], reduction="none")
    return losses


@torch.inference_mode()
def evaluate(backend, source_root, rows, budget):
    model, tokenizer = backend.model, backend.tokenizer
    results = []
    for row in rows:
        raw = (source_root / row["path"]).read_bytes()
        if sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"Source changed since samples were generated: {row['path']}")
        lines = raw.decode().splitlines(keepends=True)
        start, end = row["start"], row["end"]
        if "".join(lines[start:end]) != row["replacement"]:
            raise ValueError(f"Invalid reference statement in {row['path']}")
        prefix, target = encode(row, tokenizer)
        losses = loss_on(model, prefix + target, [-100] * len(prefix) + target)
        inputs = torch.tensor([prefix])
        generated = model.generate(inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=budget,
                                   do_sample=False, use_cache=True, eos_token_id=backend.eos,
                                   pad_token_id=backend.eos)[0, len(prefix):].tolist()
        complete = bool(generated and generated[-1] == backend.eos)
        replacement = tokenizer.decode(generated[:-1] if complete else generated, skip_special_tokens=False,
                                       clean_up_tokenization_spaces=False)
        whole = "".join(lines[:start]) + replacement + "".join(lines[end:])
        valid, same_tree = False, False
        if replacement.strip():
            try:
                compile(whole, row["path"], "exec")
                valid = True
                same_tree = ast.dump(ast.parse(whole)) == ast.dump(ast.parse(raw.decode()))
            except (ValueError, SyntaxError):
                pass
        results.append({"path": row["path"], "line": start + 1, "terminated": complete,
                        "compiles": valid, "ast_equal": same_tree,
                        "reference_loss": float(losses.mean()), "end_loss": float(losses[-1]),
                        "completion": replacement})
    return results


def train(args):
    torch.manual_seed(args.seed)
    rng = Random(args.seed)
    tokenizer = RawQwen(args.model).tokenizer
    backend = LocalHF(str(args.model), args.model, tokenizer, args.threads)
    model = backend.model
    for tag in INFILL_MARKERS:
        if len(tokenizer.encode(tag, add_special_tokens=False)) != 1:
            raise ValueError("The model tokenizer must have the three atomic FIM markers.")
    train_rows, dev = read_rows(args.train), read_rows(args.dev)
    if {row["sha256"] for row in train_rows} & {row["sha256"] for row in dev}:
        raise ValueError("Development files overlap training files.")
    samples = []
    for row in train_rows:
        prefix, target = encode(row, tokenizer)
        if len(prefix) + len(target) <= 768 and len(target) <= args.max_new_tokens:
            samples.append((prefix + target, [-100] * len(prefix) + target))
    replay = git_replay(args.git_repairs, tokenizer, model.config.max_position_embeddings,
                        args.git_replay_context, args.max_new_tokens)
    if len(samples) < 3 or not dev:
        raise ValueError("Need statement examples and a development split.")
    args.output.mkdir(parents=True)

    def measure(label):
        model.eval()
        rows = evaluate(backend, args.source, dev, args.max_new_tokens)
        summary = {"stage": label, "cases": len(rows), "terminated": sum(row["terminated"] for row in rows),
                   "compiles": sum(row["compiles"] for row in rows), "ast_equal": sum(row["ast_equal"] for row in rows),
                   "complete_and_compiles": sum(row["terminated"] and row["compiles"] for row in rows),
                   "mean_reference_loss": mean(row["reference_loss"] for row in rows),
                   "mean_end_loss": mean(row["end_loss"] for row in rows)}
        with (args.output / "statement-dev.jsonl").open("a", encoding="utf-8") as output:
            print(json.dumps({**summary, "rows": rows}, ensure_ascii=False), file=output)
        print(json.dumps(summary), flush=True)

    measure("before")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    order, replay_order = [], []
    steps = []
    for step in range(1, args.steps + 1):
        if len(order) < 3:
            order = rng.sample(samples, len(samples))
        if not replay_order:
            replay_order = rng.sample(replay, len(replay))
        batch = [order.pop() for _ in range(3)] + [replay_order.pop()[:2]]
        optimizer.zero_grad(set_to_none=True)
        value = 0.0
        for tokens, targets in batch:
            losses = loss_on(model, tokens, targets)
            loss = (0.75 * losses.mean() + 0.25 * losses[-1]) / len(batch)
            loss.backward()
            value += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        steps.append(value)
        if step % 12 == 0 or step == args.steps:
            print(f"Statement update {step}/{args.steps}: loss {value:.4f}", flush=True)
    model.save_pretrained(args.output / "model")
    tokenizer.save_pretrained(args.output / "model")
    measure("after")
    (args.output / "report.json").write_text(json.dumps({"base": str(args.model), "train_statements": len(samples),
                                                        "git_replay_examples": len(replay), "seed": args.seed,
                                                        "git_replay_context": args.git_replay_context,
                                                        "learning_rate": args.learning_rate, "losses": steps},
                                                       indent=2) + "\n", encoding="utf-8")


def git_replay(path, tokenizer, model_limit, replay_limit, completion_budget):
    if replay_limit is None:
        return git_samples(path, tokenizer, model_limit)
    if replay_limit > model_limit:
        raise ValueError("The Git replay context exceeds the model context.")
    return git_samples(path, tokenizer, replay_limit, completion_budget=completion_budget)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    collect = modes.add_parser("build")
    collect.add_argument("source", type=Path)
    collect.add_argument("train", type=Path)
    collect.add_argument("dev", type=Path)
    collect.add_argument("--examples", type=int, default=2048)
    collect.add_argument("--dev-examples", type=int, default=16)
    run = modes.add_parser("train")
    for name in ("source", "model", "train", "dev", "git_repairs", "output"):
        run.add_argument(name, type=Path)
    run.add_argument("--steps", type=int, default=144)
    run.add_argument("--threads", type=int, default=5)
    run.add_argument("--learning-rate", type=float, default=0.00012)
    run.add_argument("--max-new-tokens", type=int, default=80)
    run.add_argument("--git-replay-context", type=int, help="Use compact Git repair prompts within this token budget")
    audit = modes.add_parser("audit-replay")
    audit.add_argument("model", type=Path)
    audit.add_argument("git_repairs", type=Path)
    audit.add_argument("--git-replay-context", required=True, type=int)
    audit.add_argument("--max-new-tokens", type=int, default=80)
    for mode in (collect, run):
        mode.add_argument("--seed", type=int, default=233103)
    args = parser.parse_args()
    if args.mode == "build":
        if min(args.examples, args.dev_examples) < 1 or args.train.exists() or args.dev.exists() or args.train == args.dev:
            parser.error("Use distinct new corpus paths and positive example counts.")
        build(args.source.resolve(), args.train, args.dev, args.examples, args.dev_examples, args.seed)
    elif args.mode == "audit-replay":
        tokenizer = RawQwen(args.model).tokenizer
        config = json.loads((args.model / "config.json").read_text(encoding="utf-8"))
        limit = config["max_position_embeddings"]
        full = git_samples(args.git_repairs, tokenizer, limit)
        replay = git_replay(args.git_repairs, tokenizer, limit, args.git_replay_context, args.max_new_tokens)
        lengths = [len(tokens) for tokens, _, _ in replay]
        print(json.dumps({"full_examples": len(full), "compact_examples": len(replay),
                          "full_examples_within_budget": sum(len(tokens) <= args.git_replay_context for tokens, _, _ in full),
                          "context_budget": args.git_replay_context, "completion_budget": args.max_new_tokens,
                          "min_sequence_tokens": min(lengths), "max_sequence_tokens": max(lengths)}, indent=2))
    else:
        if (min(args.steps, args.threads, args.max_new_tokens) < 1 or args.output.exists()
                or not isfinite(args.learning_rate) or args.learning_rate <= 0):
            parser.error("Use a new training output and positive budgets.")
        train(args)


if __name__ == "__main__":
    main()
