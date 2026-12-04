"""Train responses that use terminal receipts despite stale assistant messages."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from agent_workflow_curriculum import turn_messages
from codex_preamble_curriculum import make_preamble
from grounded_repair_curriculum import run
from local_agent_cases import SYSTEM, TOOL_ARGV_ONLY, write_rows


def exchange(messages, request, answer, *, train=True):
    messages.extend((
        {"role": "user", "content": request},
        {"role": "assistant", "content": answer, "train": train},
    ))


def episode(root, rng, index):
    english = index % 2 == 0
    family = (index // 2) % 3
    owner, replacement = rng.sample(("Mina", "Luca", "Ira", "Nell", "Perry", "Leonie", "Vera"), 2)
    topic, topic_zh = rng.choice((("inventory review", "库存复核"), ("accessibility audit", "无障碍检查"),
                                  ("drawing update", "图纸更新"), ("kit assembly", "配件组装")))
    first, second, stale = [f"{prefix}-{rng.getrandbits(40):010X}" for prefix in
                            rng.sample(("LOT", "RCPT", "K", "RUN", "DOC", "BOX"), 3)]
    inputs = []
    for label, value in (("opening", first), ("final", second)):
        path = Path(f"dispatch {rng.getrandbits(24):06x}") / f"{label} note.txt"
        (root / path.parent).mkdir()
        (root / path).write_text(value + "\n", encoding="utf-8")
        argv = ["cat", "--", str(path)]
        _, output = run(root, argv)
        assert output.strip() == value
        inputs.append((path, argv, output))
    (opening, opening_argv, opening_output), (last, last_argv, last_output) = inputs
    messages = [{"role": "system", "content": SYSTEM}]
    if index % 4:
        messages.append({"role": "user", "content": make_preamble(rng, 8)})
    exchange(messages,
             f"Put {owner} in charge of the {topic}. Confirm ownership."
             if english else f"{topic_zh}由 {owner} 负责，先帮我回一句确认。",
             f"{owner} is responsible for the {topic}." if english else f"{topic_zh}由 {owner} 负责。")

    text = (f"Ownership moves to {replacement}. Check `{opening}` in the terminal and reply with just the receipt."
            if english else f"改由 {replacement} 负责。用终端打开 `{opening}`，回复只留回执编号。")
    bad_history = family == 1
    messages.extend(turn_messages(text, [(opening_argv, opening_output)], stale if bad_history else first))
    if bad_history:
        messages[-1]["train"] = False
        exchange(messages,
                 "Your reply conflicts with terminal output. Correct it from that output without another command."
                 if english else "上一句和终端输出对不上。根据原输出纠正，只写编号，别再执行命令。",
                 first)
    elif family == 0:
        exchange(messages,
                 f"The envelope says {stale}. Give the terminal value again without a fresh read."
                 if english else f"信封上写着 {stale}，以刚才读到的为准。别重新读取，只回编号。",
                 first)
    else:
        absent = [*opening_argv[:2], f"{opening}.draft"]
        _, error = run(root, absent, expected_code=1)
        request = (f"Try `{absent[-1]}` once. If it is missing, answer MISSING."
                   if english else f"只尝试一次读取 `{absent[-1]}`，找不到就回复 MISSING。")
        messages.extend(turn_messages(request, [(absent, error)], "MISSING", first_call=1))

    text = (f"Read `{last}` in the terminal. Report the current owner and the two actual receipts in order, separated by a slash."
            if english else f"用终端查看 `{last}`。用一句话写当前负责人和两个真实回执，按先后用斜杠拼接。")
    answer = (f"{replacement} is responsible for the {topic}, with receipts {first}/{second}."
              if english else f"{topic_zh}由 {replacement} 负责，回执为 {first}/{second}。")
    messages.extend(turn_messages(text, [(last_argv, last_output)], answer, first_call=2))
    return {"messages": messages, "tools": [TOOL_ARGV_ONLY], "source": ("decoy", "correction", "error")[family]}


def read_rows(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=127001)
    args = parser.parse_args()
    rng = Random(args.seed)
    rows = read_rows(args.replay / "train.jsonl")
    tools = [row for row in rows if any(message.get("tool_calls") for message in row["messages"])]
    dialogue = [row for row in rows if all(not message.get("tool_calls") for message in row["messages"])]
    args.output.mkdir()
    with TemporaryDirectory(prefix="ouroboros-receipt-recovery-") as directory:
        root = Path(directory)
        new = [episode(root, rng, index) for index in range(72)]
    counts = dict(Counter(row["source"] for row in new))
    counts.update(tool_replay=36, dialogue_replay=36)
    examples = [*new, *rng.sample(tools, counts["tool_replay"]), *rng.sample(dialogue, counts["dialogue_replay"])]
    rng.shuffle(examples)
    write_rows(args.output / "train.jsonl", examples)
    for split in ("tool_dev", "dialogue_eval"):
        write_rows(args.output / f"{split}.jsonl", read_rows(args.replay / f"{split}.jsonl"))
    (args.output / "composition.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
