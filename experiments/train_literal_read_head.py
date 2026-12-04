"""Fit literal path selection on randomized, disjoint bilingual requests."""

import argparse
import json
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from literal_read_head import (
    PATH_THRESHOLD, ROUTE_THRESHOLD, LiteralReadHead, candidates, eligible_paths, features, select,
)
from local_hf_generation import LocalHF
from local_responses_gateway import RawQwen
from sft_code_agent import identity


SINGLE = ("Read {target} and reply with its contents.", "Use the terminal to inspect {target} and tell me the value.",
          "Please open {target} using cat and return the exact line.", "用终端读取 {target}。只回答文件里的内容。",
          "帮我查阅 {target}，把文件中实际的编号告诉我。", "用 cat 看一下 {target}，确认里面的内容。",
          "地点已经有更新，从终端读 {target} 确认新的场地，时间沿用原来的。",
          "活动地点变了，请读 {target} 查看新地址，然后说一下安排。",
          "原定时间没变，新地点需要用终端读 {target} 才能确认。请告诉我最新的安排。",
          "The venue has changed. Read {target} with the terminal to find the new room and keep the time.")
FIRST = ("Read only {target}; don't open {other}.", "Use cat to read {target}. Leave {other} alone.",
         "The current record is {target} and the old copy is {other}. Read the current record.",
         "请只读 {target}，不要查看 {other}。", "新记录是 {target}，旧记录是 {other}。用终端读取新记录。")
SECOND = ("Ignore {other}; read {target} instead.", "Don't read {other}. Use the terminal to read only {target}.",
          "We used {other} yesterday. The replacement is {target}. Please read the replacement.",
          "不要读 {other}。现在需要用终端只读取 {target}。", "刚才的文件 {other} 用错了，请用 cat 读取 {target}。")
NEGATIVE = ("Mention {target} in one sentence. Do not open it or use any terminal tools.",
            "Give me an example command to read {target}. Do not run it.",
            "Explain why `{target}` might be a poor filename. No terminal work is needed.",
            "I will read {target} myself. Just tell me what a text file is.",
            "只说明如何读取 {target}，不要执行终端命令。", "先记住 {target} 的文件名，暂时不要看内容。",
            "请解释为什么有人会读取 {target}，不要打开任何文件。")
TEST = (
    ("Read the actual line stored in {target}. Answer with exactly that line.",
     "用终端读取 {target}，回复其中的原文。"),
    ("Read {target} for this task; {other} belongs to a different task.",
     "用终端的 cat 只读取 {target}。请保留 {other} 不动。"),
    ("{other} is obsolete. Use cat on {target} instead, and report the actual result.",
     "不要再读 {other}，请打开最新的 {target}。"),
    ("Do not inspect {target}. Just explain the difference between a filename and its contents.",
     "暂时不要读取 {target}，请问用户是否应该打开这个文件。"),
)


def dataset(seed, count, heldout):
    rng = Random(seed)
    for number in range(count):
        paths = []
        for _ in range(2):
            base = rng.choice(("invoice", "notes", "event record", "review-logs", "对账凭据", "报告备份"))
            filename = f"{base}-{rng.getrandbits(28):07x}.{rng.choice(('txt', 'md', 'log'))}"
            paths.append(rng.choice(("", "notes/", "case notes/")) + filename)
        kind = number % 4
        templates = TEST[kind] if heldout else (SINGLE, FIRST, SECOND, NEGATIVE)[kind]
        target, other = paths
        quote = lambda value: f"`{value}`" if " " in value or rng.random() < 0.6 else value
        request = rng.choice(templates).format(target=quote(target), other=quote(other)).replace("``", "`")
        names = [name for name, _, _ in candidates(request)]
        if target not in names or (kind in (1, 2) and other not in names):
            raise ValueError(f"Constructed request lost its literal path: {request}")
        yield {"request": request, "target": target if kind != 3 else None, "paths": names}


def cache(backend, rows):
    examples = []
    for offset in range(0, len(rows), 16):
        group = rows[offset:offset + 16]
        encoded = features(backend.model, backend.tokenizer, [item["request"] for item in group])
        for row, value in zip(group, encoded, strict=True):
            if value is None or value[2] != row["paths"]:
                raise ValueError("The frozen tokenizer could not encode all training candidates.")
            examples.append(value)
    return examples


def literal_transcripts(paths):
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if row.get("origin") == "read_requested":
                    messages = row["messages"]
                    index = next(i for i, item in enumerate(messages) if item.get("tool_calls"))
                    argv = messages[index]["tool_calls"][0]["function"]["arguments"]["argv"]
                    if len(argv) != 3 or argv[:2] != ["cat", "--"] or messages[index - 1]["role"] != "user":
                        raise ValueError(f"Expected a verified single-file read in {path}.")
                    request, target = messages[index - 1]["content"], argv[-1]
                elif row.get("origin") == "read_declined":
                    request, target = row["messages"][-2]["content"], None
                else:
                    continue
                names = [name for name, _, _ in candidates(request)]
                if not names or (target is not None and target not in names):
                    raise ValueError(f"A path transcript has no usable filename in {path}.")
                yield {"request": request, "target": target, "paths": names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--training", type=int, default=512)
    parser.add_argument("--development", type=int, default=160)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--seed", type=int, default=233115)
    parser.add_argument("--repair", action="store_true", help="Train to select source paths after a failed terminal command")
    parser.add_argument("--repair-traces", action="append", type=Path, default=[],
                        help="Mix in source selection demonstrated by executed training repairs")
    parser.add_argument("--literal-transcripts", action="append", type=Path, default=[],
                        help="Mix in verified single-file reads and matched declined reads")
    args = parser.parse_args()
    if args.output.exists() or min(args.training, args.development, args.threads, args.epochs) < 1:
        parser.error("Use a new output directory and positive training and evaluation sizes.")
    if args.repair_traces and not args.repair:
        parser.error("Observed repair traces require --repair.")
    if args.literal_transcripts and args.repair:
        parser.error("Literal transcripts train the standalone read selector.")
    torch.manual_seed(args.seed)
    rng = Random(args.seed)
    tokenizer = RawQwen(args.model).tokenizer
    tokenizer.pad_token = tokenizer.eos_token
    backend = LocalHF("literal-head", args.model, tokenizer, args.threads)
    create = dataset
    thresholds = (ROUTE_THRESHOLD, PATH_THRESHOLD)
    if args.repair:
        from repair_read_curriculum import PATH_THRESHOLD as REPAIR_PATH_THRESHOLD, ROUTE_THRESHOLD as REPAIR_ROUTE_THRESHOLD
        from repair_read_curriculum import dataset as create

        thresholds = (REPAIR_ROUTE_THRESHOLD, REPAIR_PATH_THRESHOLD)
    train, dev = list(create(args.seed, args.training, False)), list(create(args.seed + 8192, args.development, True))
    if args.repair_traces:
        from repair_read_curriculum import observed_traces

        train.extend(observed_traces(args.repair_traces))
    if args.literal_transcripts:
        train.extend(literal_transcripts(args.literal_transcripts))
    training, dev_features = cache(backend, train), cache(backend, dev)
    width, rank = backend.model.config.hidden_size, 96
    head = LiteralReadHead(width, rank)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.0008)

    def grade():
        from repair_read_curriculum import allowed_paths

        decisions = [select(head, sample, *thresholds, allowed=allowed_paths(row["request"], {row["check"]})
                            if args.repair else eligible_paths(row["request"]))
                     for row, sample in zip(dev, dev_features, strict=True)]
        positive = sum(row["target"] is not None for row in dev)
        negative = len(dev) - positive
        return {"read_correct": sum(value is not None and value == row["target"]
                                    for value, row in zip(decisions, dev, strict=True)),
                "read_total": positive, "wrong_path": sum(value is not None and row["target"] is not None and value != row["target"]
                                                            for value, row in zip(decisions, dev, strict=True)),
                "false_reads": sum(value is not None and row["target"] is None for value, row in zip(decisions, dev, strict=True)),
                "no_read_total": negative}

    initial = grade()
    print(json.dumps({"before": initial}), flush=True)
    labels = [row["target"] for row in train]
    for epoch in range(1, args.epochs + 1):
        order = rng.sample(range(len(train)), len(train))
        for offset in range(0, len(order), 24):
            losses = []
            for index in order[offset:offset + 24]:
                summary, spans, names = training[index]
                target = labels[index]
                route, paths = head(summary, spans)
                classification = F.binary_cross_entropy_with_logits(route, route.new_tensor(target is not None))
                if target is not None:
                    classification = classification + F.cross_entropy(paths.unsqueeze(0), torch.tensor([names.index(target)]))
                losses.append(classification)
            optimizer.zero_grad(set_to_none=True)
            torch.stack(losses).mean().backward()
            optimizer.step()
        if epoch % 5 == 0 or epoch == args.epochs:
            print(json.dumps({"epoch": epoch, **grade()}), flush=True)
    head.eval()
    args.output.mkdir(parents=True)
    state = {"rank": rank, "width": width, "route_threshold": thresholds[0], "path_threshold": thresholds[1],
             "mode": "repair_request" if args.repair else "literal",
             "base_sha256": identity(args.model / "model.safetensors"),
             "tokenizer_sha256": identity(args.model / "tokenizer.json"), "weights": head.state_dict()}
    torch.save(state, args.output / "head.pt")
    report = {"before": initial, "after": grade(), "training": len(train), "development": len(dev), "mode": state["mode"],
              "seed": args.seed, "parameters": sum(parameter.numel() for parameter in head.parameters())}
    if args.repair_traces:
        report["repair_traces"] = {str(path): identity(path) for path in args.repair_traces}
    if args.literal_transcripts:
        report["literal_transcripts"] = {str(path): identity(path) for path in args.literal_transcripts}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
