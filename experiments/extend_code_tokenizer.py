"""Add Chinese tokens to a code checkpoint while retaining its existing token IDs."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from tokenizers import AddedToken
import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

from sft_code_agent import identity


HAN_RUN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")


def vocabulary_counts(transcripts, documents):
    counts = Counter()

    def count(text):
        for run in HAN_RUN.findall(text):
            for width in range(1, 4):
                counts.update(run[start:start + width] for start in range(len(run) - width + 1))

    for path in transcripts:
        for line in path.read_text(encoding="utf-8").splitlines():
            for message in json.loads(line)["messages"]:
                if message.get("role") in ("user", "assistant"):
                    count(message.get("content") or "")
    for path in documents:
        count(path.read_text(encoding="utf-8"))
    return counts


def select_tokens(tokenizer, counts, limit):
    ranked = {1: [], 2: [], 3: []}
    for text, count in counts.items():
        if count < (2 if len(text) == 1 else 4):
            continue
        previous = tokenizer.encode(text, add_special_tokens=False)
        if len(previous) > 1:
            ranked[len(text)].append((count * (len(previous) - 1), text, previous))
    for group in ranked.values():
        group.sort(key=lambda item: (-item[0], item[1]))
    characters = ranked[1][:limit * 3 // 4]
    phrases = sorted(ranked[2] + ranked[3], key=lambda item: (-item[0], item[1]))
    chosen = characters + phrases[:limit - len(characters)]
    remaining = limit - len(chosen)
    chosen.extend(ranked[1][len(characters):len(characters) + remaining])
    return [(text, pieces) for _, text, pieces in chosen]


def audit(reference, expanded, texts):
    measurements = {}
    for name, group in texts.items():
        original, new = 0, 0
        for text in group:
            old_ids = reference.encode(text, add_special_tokens=False)
            new_ids = expanded.encode(text, add_special_tokens=False)
            if expanded.decode(new_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:
                raise ValueError(f"The expanded tokenizer cannot round-trip a {name} example.")
            if text.isascii() and old_ids != new_ids:
                raise ValueError("A new vocabulary entry changed ASCII token IDs.")
            original += len(old_ids)
            new += len(new_ids)
        measurements[name] = {"samples": len(group), "old_tokens": original, "new_tokens": new}
    return measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--transcript", type=Path, action="append", default=[])
    parser.add_argument("--document", type=Path, action="append", default=[])
    parser.add_argument("--eval-texts", type=Path, required=True, help="Held-out JSON mapping groups to lists of text")
    parser.add_argument("--max-new", type=int, default=512)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.output.exists() or min(args.max_new, args.threads) < 1 or not (args.transcript or args.document):
        parser.error("Use a new output path, positive settings, and at least one source.")
    torch.set_num_threads(args.threads)
    original = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    expanded = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    candidates = select_tokens(original, vocabulary_counts(args.transcript, args.document), args.max_new)
    if not candidates:
        raise ValueError("No suitable Chinese tokens were found.")
    new_count = expanded.add_tokens([AddedToken(text, normalized=False) for text, _ in candidates])
    prior_vocabulary, new_vocabulary = original.get_vocab(), expanded.get_vocab()
    if new_count != len(candidates) or any(new_vocabulary[text] != index for text, index in prior_vocabulary.items()):
        raise ValueError("The vocabulary would change existing IDs.")
    texts = json.loads(args.eval_texts.read_text(encoding="utf-8"))
    measurements = audit(original, expanded, texts)
    model = Qwen3ForCausalLM.from_pretrained(args.base, local_files_only=True, dtype=torch.float32)
    if model.config.vocab_size != len(original) or model.config.eos_token_id != original.eos_token_id:
        raise ValueError("The existing model and tokenizer must match.")
    original_rows = model.get_input_embeddings().weight.detach().clone()
    model.resize_token_embeddings(len(expanded), mean_resizing=False)
    with torch.no_grad():
        embeddings = model.get_input_embeddings().weight
        for text, pieces in candidates:
            embeddings[expanded.convert_tokens_to_ids(text)] = original_rows[pieces].mean(0)
    if not torch.equal(original_rows, embeddings[:len(original)]):
        raise ValueError("Resizing changed an existing model embedding.")
    model.tie_weights()
    args.output.mkdir(parents=True)
    model.save_pretrained(args.output / "model")
    expanded.save_pretrained(args.output / "model")
    report = {"base_sha256": identity(args.base / "model.safetensors"), "old_vocab": len(original),
              "new_vocab": len(expanded), "measurements": measurements,
              "sources": {str(path): identity(path) for path in (*args.transcript, *args.document)},
              "eval_sha256": identity(args.eval_texts)}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
