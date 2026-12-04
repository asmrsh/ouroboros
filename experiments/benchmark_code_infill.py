"""Measure whether a model can replace a missing native instruction."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark_native_repair import edited, execute, repairs, routine
from pretrain_code import INFILL_MARKERS


@torch.inference_mode()
def evaluate(model, tokenizer, width):
    prefix_marker, suffix_marker, middle_marker = INFILL_MARKERS
    rows = []
    for case in repairs():
        source = routine(case.file, case.symbol)
        lines = source.splitlines(keepends=True)
        matches = [index for index, line in enumerate(lines) if case.reference in line]
        if len(matches) != 1:
            raise ValueError(f"The reference instruction for {case.name} changed.")
        position = matches[0]
        before = f"# {case.requirement}\n" + "".join(lines[:position])
        after = "".join(lines[position + 1:])
        prompt = prefix_marker + before + suffix_marker + after + middle_marker
        context = tokenizer.encode(prompt, add_special_tokens=False)
        middle = tokenizer.encode("    " + case.reference + "\n", add_special_tokens=False)
        inputs = torch.tensor([context + middle])
        logits = model(inputs, use_cache=False).logits[0]
        nll = F.cross_entropy(logits[len(context) - 1:-1], torch.tensor(middle)).item()
        generation = torch.tensor([context])
        ids = model.generate(generation, attention_mask=torch.ones_like(generation), max_new_tokens=width,
                             do_sample=False, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id,
                             use_cache=True)[0, len(context):]
        terminated = bool(len(ids) and ids[-1] == tokenizer.eos_token_id)
        supplied = tokenizer.decode(ids[:-1] if terminated else ids, skip_special_tokens=False).strip()
        try:
            patched = edited(source, {"line": position + 1, "replacement": supplied})
        except ValueError as error:
            result = {"phase": "edit", "exit": None, "cause": str(error)}
        else:
            result = execute(case, patched)
        rows.append({"case": case.name, "loss": nll, "completion": supplied,
                     "terminated": terminated,
                     "result": result, "passed": result["phase"] == "test" and result["exit"] == 0})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    if args.output.exists() or min(args.max_new_tokens, args.threads) < 1:
        parser.error("Use a new output file and positive inference parameters.")
    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if any(len(tokenizer.encode(marker, add_special_tokens=False)) != 1 for marker in INFILL_MARKERS):
        raise ValueError("This model needs the three code infill tokens.")
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True).eval()
    rows = evaluate(model, tokenizer, args.max_new_tokens)
    summary = {"model": str(args.model), "cases": len(rows), "passed": sum(row["passed"] for row in rows),
               "terminated": sum(row["terminated"] for row in rows),
               "mean_instruction_loss": sum(row["loss"] for row in rows) / len(rows)}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump({"summary": summary, "rows": rows}, output, ensure_ascii=False, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
