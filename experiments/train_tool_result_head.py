"""Train and validate a frozen-model pointer for verbatim terminal answers."""

import argparse
import json
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from literal_read_head import LiteralReadHead, select
from local_hf_generation import LocalHF
from local_responses_gateway import RawQwen
from sft_code_agent import identity
from tool_result_head import ROUTE_THRESHOLD, SPAN_THRESHOLD, answer_features, select_answer


def examples(seed, count, heldout):
    rng = Random(seed)
    for index in range(count):
        name = f"note-{rng.getrandbits(24):06x}.txt"
        code = f"{rng.choice(('DOC', 'READ', 'STAMP', 'ID', 'LOCAL-CODEX-PROOF', '落款'))}-{rng.getrandbits(40):010X}"
        other = f"{rng.choice(('REF', 'OLD', 'CHECK', '副本'))}-{rng.getrandbits(40):010X}"
        kind = index % 5
        zh = bool(index % 2)
        if kind == 0:
            text, target = code + "\n", code
            if heldout:
                prompt = (f"用终端读取 {name}。只回答实际读到的那一行。" if zh else
                          f"Use the terminal to read {name}. Reply with its exact contents.")
            else:
                other_file = f"archive-{rng.getrandbits(20):05x}.log"
                wording = ((f"看一下 {name}，只回复其中的原文。",
                            f"刚才文件名指错了，请用 cat 只读 `{name}`，不要读 `{other_file}`。只回这一行。",
                            f"打开 {name} 并原样返回它唯一的一行。",
                            f"用 cat 读取 {name}，只输出文件里的确认编号。") if zh else
                           (f"Read {name} and give me just the value in it.",
                            f"Use cat to read only `{name}`. Leave `{other_file}` alone. Reply with its exact line.",
                            f"Read {name} and send the line back verbatim.",
                            f"Open {name} to verify the code, and return only the code."))
                prompt = rng.choice(wording)
        elif kind == 1:
            values = [code, other, f"{rng.randrange(9, 19)}:{rng.randrange(60):02d}"]
            rng.shuffle(values)
            target = "\n".join(values)
            text = target + "\n"
            prompt = ((f"读取 {name}。只输出全文，不要漏行。" if heldout else
                       f"读取 {name} 后请原样给出所有内容。") if zh else
                      (f"Read {name}. Copy the complete text verbatim, including all lines." if heldout else
                       f"Open {name} and give the entire file as-is."))
        elif kind == 2:
            label, distractor = (rng.sample(("审批号", "工单号", "校验码", "收据号"), 2) if zh else
                                 rng.sample(("revision code", "ticket code", "access label", "receipt number"), 2))
            lines = [f"{label}: {code}", f"{distractor}: {other}"]
            rng.shuffle(lines)
            text, target = "\n".join(lines) + "\n", code
            prompt = ((f"请读 {name}。只返回字段「{label}」的原值。" if heldout else
                       f"读取 {name}，只给我{label}的原始内容。") if zh else
                      (f"Read {name}. Answer with only the exact value under '{label}'." if heldout else
                       f"Read {name}, then reply with just the value of '{label}'."))
        elif kind == 3:
            text, target = f"{other}\n{code}\n", code
            prompt = ((f"读取 {name}。只复述第二行，保持原样。" if heldout else
                       f"读一下 {name}，只回答第二行的原文。") if zh else
                      (f"Read {name}; answer with exactly the second line." if heldout else
                       f"Open {name} and return just line two verbatim."))
        else:
            text, target = f"Renamed {rng.randrange(30, 190)} items\nStatus: {code}\nPrevious: {other}\n", None
            choices = (("翻译终端结果。", "结合上一轮的信息，用一句话解释。", "概括结果，别只复述编号。") if zh else
                       ("Summarize it in a sentence.", "Translate the output and explain the status.",
                        "Combine this value with the previous one using a slash."))
            prefix = f"读一下 {name}。" if zh else f"Read {name}. "
            prompt = prefix + rng.choice(choices)
        yield {"request": prompt, "stdout": text, "target": target, "kind": kind}


def cache(backend, rows):
    result = []
    for offset in range(0, len(rows), 16):
        group = rows[offset:offset + 16]
        batch = answer_features(backend.model, backend.tokenizer, [(row["request"], row["stdout"]) for row in group])
        for row, item in zip(group, batch, strict=True):
            if item is None or (row["target"] is not None and row["target"] not in item[2]):
                raise ValueError("A fixture target is outside its exact evidence candidates.")
            result.append(item)
    return result


def grade(head, rows, samples):
    positive = sum(row["target"] is not None for row in rows)
    report = {"exact": 0, "wrong_span": 0, "false_copy": 0, "copy_expected": positive,
              "free_answer_expected": len(rows) - positive, "raw_false_copy": 0}
    for row, sample in zip(rows, samples, strict=True):
        chosen = select_answer(head, sample, row["request"], row["stdout"])
        if row["target"] is None:
            report["false_copy"] += int(chosen is not None)
            report["raw_false_copy"] += int(select(head, sample, ROUTE_THRESHOLD, SPAN_THRESHOLD) is not None)
        elif chosen:
            report["exact" if chosen == row["target"] else "wrong_span"] += 1
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train", type=int, default=600)
    parser.add_argument("--dev", type=int, default=180)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--seed", type=int, default=233119)
    args = parser.parse_args()
    if args.output.exists() or min(args.train, args.dev, args.epochs, args.threads) < 1:
        parser.error("Use a new output directory and positive evaluation and training sizes.")
    torch.manual_seed(args.seed)
    rng = Random(args.seed)
    tokenizer = RawQwen(args.model).tokenizer
    tokenizer.pad_token = tokenizer.eos_token
    backend = LocalHF("tool-result-training", args.model, tokenizer, args.threads)
    train, dev = list(examples(args.seed, args.train, False)), list(examples(args.seed + 2051, args.dev, True))
    training, evaluation = cache(backend, train), cache(backend, dev)
    width, rank = backend.model.config.hidden_size, 96
    head = LiteralReadHead(width, rank)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.0006)
    before = grade(head, dev, evaluation)
    print(json.dumps({"before": before}), flush=True)
    for epoch in range(1, args.epochs + 1):
        order = rng.sample(range(len(training)), len(training))
        for offset in range(0, len(order), 25):
            losses = []
            for index in order[offset:offset + 25]:
                summary, spans, values = training[index]
                target = train[index]["target"]
                route, scores = head(summary, spans)
                loss = F.binary_cross_entropy_with_logits(route, route.new_tensor(target is not None))
                if target is not None:
                    loss = loss + F.cross_entropy(scores.unsqueeze(0), torch.tensor([values.index(target)]))
                losses.append(loss)
            optimizer.zero_grad(set_to_none=True)
            torch.stack(losses).mean().backward()
            optimizer.step()
        if epoch % 6 == 0 or epoch == args.epochs:
            print(json.dumps({"epoch": epoch, **grade(head, dev, evaluation)}), flush=True)
    args.output.mkdir(parents=True)
    torch.save({"width": width, "rank": rank, "weights": head.state_dict(),
                "route_threshold": ROUTE_THRESHOLD, "span_threshold": SPAN_THRESHOLD,
                "base_sha256": identity(args.model / "model.safetensors"),
                "tokenizer_sha256": identity(args.model / "tokenizer.json")}, args.output / "head.pt")
    report = {"before": before, "after": grade(head, dev, evaluation), "training": len(train),
              "development": len(dev), "seed": args.seed, "parameters": sum(p.numel() for p in head.parameters())}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
