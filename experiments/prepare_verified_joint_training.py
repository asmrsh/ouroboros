"""Mix checked teacher edits, routing, and prior workflow samples for one model."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from local_agent_cases import write_rows


def read_rows(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def grouped(rows, key="pair_group"):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    if any(len(group) != 2 for group in groups.values()):
        raise ValueError("Each pair must contain exactly two trajectories.")
    return list(groups.values())


def sample_pairs(rows, count, rng):
    return [row for pair in rng.sample(grouped(rows), count) for row in pair]


def teacher_rows(directory):
    audit = read_rows(directory / "audit.jsonl")
    accepted = [row for row in audit if row["accepted"]]
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if (summary["accepted"], summary["tested"]) != (len(accepted), len(audit)):
        raise ValueError("The teacher collection is incomplete.")
    proposals = Counter()
    verified_edits = Counter()
    for row in accepted:
        result = row["attempts"][-1]
        if not result["passed"] or (result["native_result"]["phase"], result["native_result"]["exit"]) != ("test", 0):
            raise ValueError("Accepted teacher proposal did not pass the independent verifier.")
        proposal = json.loads(result["reply"].removeprefix("```json").removesuffix("```").strip())
        proposals[(row["fixture"], json.dumps(proposal, sort_keys=True))] += 1
        verified_edits[(row["fixture"], proposal["line"], proposal["replacement"].strip())] += 1
    direct = read_rows(directory / "direct.jsonl")
    terminal = read_rows(directory / "terminal.jsonl")
    direct_proposals = Counter((row["fixture"], json.dumps(json.loads(row["messages"][-1]["content"]), sort_keys=True))
                               for row in direct)
    if direct_proposals != proposals:
        raise ValueError("Teacher trajectory contents do not match the verification audit.")
    terminal_edits = Counter()
    for row in terminal:
        marker = row["messages"][-1]["content"]
        if not marker.startswith("NATIVE-PASS-") or row["messages"][-2]["content"].strip() != marker:
            raise ValueError("Teacher terminal trajectory is missing the verified success output.")
        (patch,) = (argv[2] for message in row["messages"] for call in message.get("tool_calls", [])
                    if (argv := call["function"]["arguments"]["argv"])[:2] == ["sed", "-i"])
        line, replacement = patch.split("c\\", 1)
        terminal_edits[(row["fixture"], int(line), replacement.strip())] += 1
    if terminal_edits != verified_edits:
        raise ValueError("Teacher terminal edits do not match the verification audit.")
    return direct, terminal


def assemble(build, teacher, output):
    preamble = build / "code-agent-preamble-routing-cases-v2"
    mixed = build / "code-agent-mixed-native-cases-v1"
    retry = build / "code-agent-regression-retry-cases-v1"
    rng = random.Random(232009)
    routing = read_rows(preamble / "train.jsonl")
    historical = read_rows(mixed / "mixed-train.jsonl")
    direct, terminal = teacher_rows(teacher)
    patch_pairs = defaultdict(list)
    for row in historical:
        if "source" in row and "pair_group" in row:
            patch_pairs[row["kind"]].append(row)
    parts = {
        "workspace_routing": routing,
        "teacher_direct": direct,
        "teacher_terminal": terminal,
        "regression_retry": sample_pairs(read_rows(retry / "train.jsonl"), 8, rng),
        "patch_replay": [row for family in sorted(patch_pairs)
                         for row in sample_pairs(patch_pairs[family], 3, rng)],
        "mixed_conversations": rng.sample(read_rows(mixed / "train.jsonl"), 16),
        "conversation_replay": rng.sample([row for row in historical if not row.get("tools") and "source" not in row
                                           and "pair_group" not in row], 16),
        "tool_order_replay": sample_pairs([row for row in historical
                                           if row.get("pair_group", "").startswith("tool-order-")], 8, rng),
    }
    train = [row for rows in parts.values() for row in rows]
    dev = (read_rows(preamble / "dev.jsonl") + read_rows(retry / "dev.jsonl") + read_rows(mixed / "dev.jsonl"))
    rng.shuffle(train)
    pairs = grouped([row for row in train if "pair_group" in row])
    if {row.get("pair_group") for row in train if "pair_group" in row} & {
            row.get("pair_group") for row in dev if "pair_group" in row}:
        raise ValueError("Training and development pair groups overlap.")
    output.mkdir()
    write_rows(output / "train.jsonl", train)
    write_rows(output / "dev.jsonl", dev)
    report = {"records_by_source": {name: len(rows) for name, rows in parts.items()}, "train": len(train),
              "dev": len(dev), "optimizer_units": len(train) - len(pairs), "paired_units": len(pairs)}
    with (output / "composition.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--build", type=Path, default=Path("build"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory.")
    print(json.dumps(assemble(args.build, args.teacher, args.output)), flush=True)


if __name__ == "__main__":
    main()
