"""Test whether code completions respond to changes in program behavior."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import random
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def paired_cases(seed, repetitions):
    rng = random.Random(seed)
    for repeat in range(repetitions):
        first, second, third = rng.sample(range(1, 10), 3)
        cutoff = rng.randint(2, 7)
        low = rng.randrange(cutoff)
        high = rng.randrange(cutoff + 1, 10)
        offset = rng.randrange(1, 4)
        operand = rng.randrange(0, 5)
        mask, bit = ((1, 1), (3, 2), (7, 4))[rng.randrange(3)]
        off = rng.randrange(0, mask + 1) & ~bit
        on = off | bit
        cases = (
            ("branch", f"if x < {cutoff}:\n        return {first}\n    return {second}",
             ((low, first), (high, second))),
            ("index", f"return [{third}, {first}, {second}][x]", ((1, first), (2, second))),
            ("offset", f"return x + {offset}", ((operand, operand + offset), (operand + 1, operand + offset + 1))),
            ("mask", f"return x & {mask}", ((off + mask + 1, off), (on + mask + 1, on))),
            ("remainder", f"return x % {cutoff}", ((cutoff - 1, cutoff - 1), (cutoff, 0))),
        )
        for name, body, ((left, left_answer), (right, right_answer)) in cases:
            for input_value, answer, alternative in ((left, left_answer, right_answer),
                                                       (right, right_answer, left_answer)):
                prompt = f"def transform(x):\n    {body}\n\nassert transform({input_value}) =="
                yield {"kind": name, "pair": f"{name}-{repeat}", "prompt": prompt,
                       "expected": str(answer), "alternative": str(alternative)}


def native_cases(seed, repetitions):
    from benchmark_native_repair import Repair, execute

    rng = random.Random(seed)
    symbol = "transform"
    for repeat in range(repetitions):
        delta = rng.randrange(1, 6)
        a, b = rng.sample(range(2, 10), 2)
        threshold = rng.randrange(2, 8)
        mask = rng.choice((1, 3, 7, 15))
        bit = 1 << rng.randrange(mask.bit_length())
        operand = rng.randrange(mask + 1) | bit
        options = (
            ("add", f"    leaq {delta}(%rdi), %rax", ((a, a + delta), (b, b + delta))),
            ("subtract", f"    leaq -{delta}(%rdi), %rax", ((a + delta, a), (b + delta, b))),
            ("mask", f"    movq %rdi, %rax\n    andq ${mask}, %rax",
             ((operand, operand), ((operand ^ bit) + mask + 1, operand ^ bit))),
            ("toggle", f"    movq %rdi, %rax\n    xorq ${bit}, %rax",
             ((operand, operand ^ bit), (operand ^ bit, operand))),
            ("inclusive_unsigned", f"    xorl %eax, %eax\n    cmpq ${threshold}, %rdi\n    setae %al",
             ((threshold - 1, 0), (threshold, 1))),
            ("strict_signed", f"    xorl %eax, %eax\n    cmpq ${-threshold}, %rdi\n    setl %al",
             ((-threshold - 1, 1), (-threshold, 0))),
        )
        for name, body, ((left, left_answer), (right, right_answer)) in options:
            vectors = ((left, 0, 0, left_answer), (right, 0, 0, right_answer))
            source = f"{symbol}:\n{body}\n    ret\n"
            fixture = Repair(name, symbol, "", "", "", "", vectors, ())
            result = execute(fixture, source)
            if (result["phase"], result["exit"]) != ("test", 0):
                raise ValueError(f"{name}-{repeat} has an incorrect native reference: {result}")
            for value, expected, alternative in ((left, left_answer, right_answer), (right, right_answer, left_answer)):
                yield {"kind": name, "pair": f"{name}-{repeat}", "prompt": f".text\n{source}\n# assert {symbol}({value}) ==",
                       "expected": str(expected), "alternative": str(alternative)}


def normalize_completion(text):
    return text.split("\n", 1)[0].strip()


@torch.inference_mode()
def evaluate(args, model, tokenizer):
    records = []
    if args.domain == "native_composed":
        from native_execution_curriculum import completion_cases
        cases = completion_cases
    else:
        cases = native_cases if args.domain == "native" else paired_cases
    for row in cases(args.seed, args.repetitions):
        context = tokenizer.encode(row["prompt"], add_special_tokens=False)
        scores = {}
        for answer in (row["expected"], row["alternative"]):
            continuation = tokenizer.encode(f" {answer}\n", add_special_tokens=False)
            tokens = torch.tensor([context + continuation])
            logits = model(tokens, use_cache=False).logits[0, len(context) - 1:-1]
            scores[answer] = float(logits.log_softmax(-1)[torch.arange(len(continuation)), continuation].mean())
        inputs = torch.tensor([context])
        generated = model.generate(inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=5,
                                   do_sample=False, pad_token_id=tokenizer.eos_token_id)
        text = tokenizer.decode(generated[0, len(context):], skip_special_tokens=True)
        first_line = normalize_completion(text)
        matched = re.fullmatch(r"\d+", first_line)
        records.append({**row, "scores": scores, "completion": text,
                        "preference_correct": scores[row["expected"]] > scores[row["alternative"]],
                        "completion_correct": matched is not None and first_line == row["expected"]})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--state", type=Path, help="Evaluate the weights in a trainer checkpoint")
    parser.add_argument("--seed", type=int, default=229451)
    parser.add_argument("--repetitions", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--domain", choices=("python", "native", "native_composed"), default="python")
    args = parser.parse_args()
    if args.output.exists() or min(args.repetitions, args.threads) < 1:
        parser.error("Use a new output path and positive repetition and thread counts.")
    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True).eval()
    step = None
    if args.state:
        state = torch.load(args.state, weights_only=True, map_location="cpu")
        initializer = state["signature"].get("initial_model_sha256")
        if initializer:
            with (args.model / "model.safetensors").open("rb") as weights:
                if file_digest(weights, "sha256").hexdigest() != initializer:
                    raise ValueError("This checkpoint was initialized from a different model.")
        model.load_state_dict(state["weights"], strict=True)
        step = state["step"]
        del state
    rows = evaluate(args, model, tokenizer)
    pairs = {}
    for row in rows:
        pairs.setdefault(row["pair"], []).append(row)
    count = {metric: sum(row[metric] for row in rows)
             for metric in ("preference_correct", "completion_correct")}
    conditional_hits = sum(sum(row["scores"][row["expected"]] - row["scores"][row["alternative"]]
                               for row in pair) > 0 for pair in pairs.values())
    correct_completions = Counter(normalize_completion(row["completion"]) for row in rows if row["completion_correct"])
    summary = {"model": str(args.model), "checkpoint_step": step, "seed": args.seed, "cases": len(rows),
               **count, "pairs": len(pairs), "both_ranked_correctly": sum(
                   all(row["preference_correct"] for row in pair) for pair in pairs.values()),
               "conditional_preference_pairs": conditional_hits, "correct_completion_values": dict(correct_completions)}
    if args.domain != "python":
        summary["domain"] = args.domain
    with args.output.open("x", encoding="utf-8") as output:
        json.dump({"summary": summary, "rows": rows}, output, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
