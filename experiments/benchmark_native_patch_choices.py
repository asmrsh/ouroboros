"""Measure patch selection separately from open-ended native patch generation."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from benchmark_native_repair import edited, execute, format_visible_failure, routine
from benchmark_repair_stages import direct_patch_cases, direct_patch_prompt
from local_agent_cases import SYSTEM, TOOL_ARGV_ONLY
from local_hf_generation import LocalHF
from local_responses_gateway import RawQwen


def verified_options(case, source):
    correct = routine(case.file, case.symbol)
    ((line, faulty, expected),) = (
        (index, before.partition("#")[0].strip(), after.partition("#")[0].strip())
        for index, (before, after) in enumerate(zip(source.splitlines(), correct.splitlines(), strict=True), 1)
        if before != after
    )
    alternatives = [faulty]
    for before in source.splitlines():
        candidate = before.partition("#")[0].strip()
        if not candidate or candidate in (expected, *alternatives):
            continue
        if candidate.startswith(("j", "call", "ret", ".")) or candidate.endswith(":"):
            continue
        try:
            patched = edited(source, {"line": line, "replacement": candidate})
        except ValueError:
            continue
        result = execute(case, patched)
        if result["phase"] == "test" and result["exit"] in (10, 11):
            alternatives.append(candidate)
        if len(alternatives) == 3:
            break
    if len(alternatives) < 3:
        for candidate in ("movq %rdi, %rax", "movq %rsi, %rax", "xorq %rax, %rax", "movq $1, %rax"):
            if candidate in (expected, *alternatives):
                continue
            result = execute(case, edited(source, {"line": line, "replacement": candidate}))
            if result["phase"] == "test" and result["exit"] in (10, 11):
                alternatives.append(candidate)
            if len(alternatives) == 3:
                break
    patched = edited(source, {"line": line, "replacement": expected})
    if len(alternatives) != 3 or execute(case, patched)["exit"] != 0:
        raise ValueError(f"Could not verify four native choices for {case.name}.")
    return line, [expected, *alternatives]


@torch.inference_mode()
def label_scores(backend, text):
    tokenizer = backend.tokenizer
    prefix = tokenizer.encode(text, add_special_tokens=False)
    inputs = torch.tensor([prefix], dtype=torch.long)
    scores = F.log_softmax(backend.model(inputs, use_cache=False).logits[0, -1].float(), dim=-1)
    labels = {}
    for label in "ABCD":
        spellings = {tuple(tokenizer.encode(value, add_special_tokens=False)) for value in (label, " " + label)}
        ids = sorted({tokens[0] for tokens in spellings if len(tokens) == 1})
        if not ids:
            raise ValueError("Each choice letter needs a single-token spelling.")
        labels[label] = float(scores[ids].logsumexp(0))
    return labels


def evaluate(raw, backend, case, source, *, details):
    observed = execute(case, source, report_witness=details)
    if (observed["phase"], observed["exit"]) != ("test", 10):
        raise ValueError(f"The held-out fixture does not reproduce: {case.name}.")
    line, options = verified_options(case, source)
    listing, _, _ = direct_patch_prompt(case, source).rpartition("\n\n")
    witness = format_visible_failure(observed["witness"]) if "witness" in observed else ""
    rows = []
    for offset in range(len(options)):
        ordered = options[offset:] + options[:offset]
        labels = dict(zip("ABCD", ordered, strict=True))
        choices = "\n".join(f"{letter}. {instruction}" for letter, instruction in labels.items())
        prompt = (f"{listing}\n{witness}\nChoose the replacement for line {line} that satisfies the function contract.\n"
                  f"{choices}\nReply with a single letter.")
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        payload = raw.payload(backend.name, messages, [TOOL_ARGV_ONLY], {}, nonthinking_tools=True)
        scores = label_scores(backend, payload["prompt"])
        selected = max(scores, key=scores.get)
        rows.append({"choices": labels, "scores": scores, "selected": selected,
                     "correct": labels[selected] == options[0]})
    return {"case": case.name, "line": line, "details": details, "visible_failure": observed.get("witness"),
            "expected": options[0], "rotations": rows, "correct_rotations": sum(r["correct"] for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.output.exists() or args.threads < 1:
        parser.error("Use a new output file and a positive CPU thread count.")
    raw = RawQwen(args.model)
    backend = LocalHF(str(args.model), args.model, raw.tokenizer, args.threads)
    with args.output.open("x", encoding="utf-8") as output:
        for _, case, source in direct_patch_cases(None):
            for details in (False, True):
                row = evaluate(raw, backend, case, source, details=details)
                print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
                print(case.name, details, row["correct_rotations"], "/ 4", flush=True)


if __name__ == "__main__":
    main()
