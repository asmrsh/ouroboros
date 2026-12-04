"""Sample Tatoeba Mandarin and English text with separate attribution records."""

import argparse
import bz2
from collections import Counter
from hashlib import file_digest, sha256
import heapq
import json
from pathlib import Path
import re
import unicodedata


DOWNLOAD = "https://downloads.tatoeba.org/exports/per_language"
ATTRIBUTION_LICENSE = "https://creativecommons.org/licenses/by/2.0/fr/"
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
LATIN = re.compile(r"[A-Za-z]")


def eligible(text, language):
    if not 5 <= len(text) <= 160 or not text.endswith((".", "?", "!", "。", "？", "！")):
        return False
    if "http" in text.casefold() or any(character in text for character in "<>`\t\n\r"):
        return False
    if language == "cmn":
        return len(HAN.findall(text)) >= 0.5 * len(text)
    return len(LATIN.findall(text)) >= 0.6 * len(text) and not HAN.search(text)


def select(path, language, train_count, dev_count):
    limits = {"train": train_count, "dev": dev_count}
    samples = {split: [] for split in limits}
    chosen = set()
    accepted = Counter()
    with bz2.open(path, "rt", encoding="utf-8", newline="") as source:
        for raw in source:
            fields = raw.rstrip("\r\n").split("\t")
            if len(fields) != 6 or fields[1] != language or not fields[0].isdigit():
                raise ValueError(f"Unexpected detailed TSV record for {language} in {path}")
            identifier, _, text, author, _, _ = fields
            text = unicodedata.normalize("NFC", text.strip())
            if not eligible(text, language):
                continue
            key = sha256(text.encode("utf-8")).digest()
            split = "dev" if key[0] < 26 else "train"
            accepted[split] += 1
            if key in chosen:
                continue
            # Retain the lowest hashes from each disjoint partition without retaining the source corpus.
            rank = -int.from_bytes(key, "big")
            pool = samples[split]
            row = (rank, key, identifier, author, text)
            if len(pool) < limits[split]:
                heapq.heappush(pool, row)
            elif rank > pool[0][0]:
                chosen.remove(heapq.heapreplace(pool, row)[1])
            else:
                continue
            chosen.add(key)
    if any(len(samples[split]) != limits[split] for split in samples):
        raise ValueError(f"The {language} corpus has too few eligible records for the requested split.")
    return {split: sorted(rows, reverse=True) for split, rows in samples.items()}, accepted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cmn", type=Path, required=True)
    parser.add_argument("--eng", type=Path, required=True)
    parser.add_argument("--train-per-language", type=int, default=24000)
    parser.add_argument("--dev-per-language", type=int, default=1200)
    args = parser.parse_args()
    if args.output.exists() or min(args.train_per_language, args.dev_per_language) < 1:
        parser.error("Use a new output directory and positive split sizes.")

    datasets, manifest = {}, {}
    for language, source in (("cmn", args.cmn), ("eng", args.eng)):
        datasets[language], accepted = select(source, language, args.train_per_language, args.dev_per_language)
        with source.open("rb") as data:
            digest = file_digest(data, "sha256").hexdigest()
        manifest[language] = {"source": f"{DOWNLOAD}/{language}/{language}_sentences_detailed.tsv.bz2",
                              "sha256": digest, "eligible_source_rows": dict(accepted)}
    args.output.mkdir(parents=True)
    for split in ("train", "dev"):
        with (args.output / f"{split}.jsonl").open("x", encoding="utf-8") as output:
            for language in datasets:
                for _, _, identifier, author, text in datasets[language][split]:
                    row = {"text": text, "language": language, "id": identifier,
                           "author": None if author == "\\N" else author}
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
    details = {"source": "Tatoeba", "license": ATTRIBUTION_LICENSE, "sentence_url_template":
               "https://tatoeba.org/en/sentences/show/{id}", "sources": manifest,
               "train_rows": args.train_per_language * len(datasets), "dev_rows": args.dev_per_language * len(datasets),
               "transformation": "NFC normalization, filtering, and per-language content-hash selection"}
    (args.output / "manifest.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(details), flush=True)


if __name__ == "__main__":
    main()
