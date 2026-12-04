"""Extract distinct reviewed Chinese and English dialogue paths from OASST1."""

import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from local_agent_cases import SYSTEM, TOOL_ARGV_ONLY
from sft_code_agent import MARKERS, TEMPLATE


SOURCE = "https://huggingface.co/datasets/OpenAssistant/oasst1"
LANGUAGES = {"en", "zh"}
COLUMNS = ("message_id", "parent_id", "message_tree_id", "text", "role", "lang", "review_result",
           "deleted", "synthetic", "rank", "labels")
REJECTED_LABELS = {"spam", "lang_mismatch", "pii", "not_appropriate", "hate_speech", "sexual_content", "violence"}
HIGH_RISK = re.compile(r"\b(exploit|ransomware|malware|phishing|keylogger|botnet|rce|weapon|bomb|bioweapon|"
                       r"detonator|poison|cyanide|suicide|skimmer|doxx)\w*\b|攻击脚本|木马|炸弹|制毒|仿制枪|自杀", re.I)


def accepted(row):
    if row["lang"] not in LANGUAGES or row["deleted"] or row["synthetic"] or row["review_result"] is not True:
        return False
    text = row["text"].strip()
    if not text or len(text) > 4000 or any(marker in text for marker in MARKERS) or HIGH_RISK.search(text):
        return False
    labels = row["labels"] or {}
    ratings = dict(zip(labels.get("name") or [], labels.get("value") or []))
    return not any((ratings.get(key) or 0) > 0.2 for key in REJECTED_LABELS)


def dialogue_path(leaf, messages):
    result = [leaf]
    parent = leaf["parent_id"]
    while parent is not None:
        row = messages.get(parent)
        if (row is None or row["message_tree_id"] != leaf["message_tree_id"] or row["lang"] != leaf["lang"]
                or row["role"] == result[-1]["role"] or len(result) == 6):
            return []
        result.append(row)
        parent = row["parent_id"]
    if len(result) < 4 or result[-1]["role"] != "prompter":
        return []
    return result[::-1]


def read_split(path, tokenizer, limit, max_tokens):
    source = pq.ParquetFile(path)
    by_id = {}
    trees = set()
    for batch in source.iter_batches(columns=list(COLUMNS), batch_size=2048):
        for row in batch.to_pylist():
            trees.add(row["message_tree_id"])
            if accepted(row):
                by_id[row["message_id"]] = row
    preferred = {}
    for leaf in by_id.values():
        if leaf["role"] != "assistant":
            continue
        chain = dialogue_path(leaf, by_id)
        if not chain:
            continue
        score = (-len(chain), sum(row["rank"] or 0 for row in chain), leaf["message_id"])
        key = leaf["message_tree_id"]
        if key in preferred and preferred[key][0] <= score:
            continue
        messages = [{"role": "system", "content": SYSTEM}]
        messages += [{"role": "user" if row["role"] == "prompter" else "assistant", "content": row["text"].strip()}
                     for row in chain]
        rendered = tokenizer.apply_chat_template(messages, tools=[TOOL_ARGV_ONLY], tokenize=False,
                                                 add_generation_prompt=False, enable_thinking=False)
        length = len(tokenizer.encode(rendered, add_special_tokens=False, truncation=True, max_length=max_tokens + 1))
        if length <= max_tokens:
            preferred[key] = (score, {"tree_id": key, "language": leaf["lang"], "messages": messages, "tokens": length})
    rows = sorted((entry[1] for entry in preferred.values()), key=lambda row: sha256(row["tree_id"].encode()).digest())
    selected = []
    for language in sorted(LANGUAGES):
        matching = [row for row in rows if row["language"] == language]
        selected.extend(matching[:limit])
    return selected, trees


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--train-per-language", type=int, default=400)
    parser.add_argument("--dev-per-language", type=int, default=60)
    parser.add_argument("--max-tokens", type=int, default=1050)
    args = parser.parse_args()
    if args.output.exists() or min(args.train_per_language, args.dev_per_language, args.max_tokens) < 1:
        parser.error("Use a new output directory and positive split limits.")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    tokenizer.chat_template = TEMPLATE.read_text(encoding="utf-8")
    tokenizer.add_special_tokens({"additional_special_tokens": list(MARKERS)})
    train, train_trees = read_split(args.train, tokenizer, args.train_per_language, args.max_tokens)
    dev, dev_trees = read_split(args.validation, tokenizer, args.dev_per_language, args.max_tokens)
    if train_trees & dev_trees or not train or not dev:
        raise ValueError("Training and validation must contain disjoint conversation trees.")
    dev_prompts = {row["messages"][1]["content"].casefold() for row in dev}
    train = [row for row in train if row["messages"][1]["content"].casefold() not in dev_prompts]
    args.output.mkdir(parents=True)
    report = {"source": SOURCE, "license": "Apache-2.0", "pipeline": "reviewed human, English or Chinese, 4–6 turns",
              "token_limit": args.max_tokens, "splits": {}}
    for name, path, rows in (("train", args.train, train), ("dev", args.validation, dev)):
        with (args.output / f"{name}.jsonl").open("x", encoding="utf-8") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        with path.open("rb") as source:
            digest = file_digest(source, "sha256").hexdigest()
        report["splits"][name] = {"source_sha256": digest, "rows": len(rows),
                                   "languages": dict(Counter(row["language"] for row in rows)),
                                   "assistant_turns": sum((len(row["messages"]) - 1) // 2 for row in rows)}
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
