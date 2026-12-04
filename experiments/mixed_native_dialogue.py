"""Build conversations that combine planning, lookup, and verified native repairs."""

import argparse
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from benchmark_native_repair import execute
from counterfactual_edit_curriculum import broader_fixtures, vary_patch_layout
from grounded_lookup_curriculum import LOOKUP_TOOL, TOOL_LOOKUP
from local_agent_cases import SYSTEM, TOOL_ARGV_ONLY, write_rows
from native_repair_curriculum import codex_workspace_example


def session_turns(repair_prompt, marker, seed, *, paraphrase_followup=False):
    rng = random.Random(seed)
    english = seed % 2 == 1
    label = f"Review-{rng.getrandbits(20):05x}"
    first, second = rng.sample(("Sage", "Nora", "Eli", "Rui", "Mira", "Noor"), 2)
    key, decoy = rng.sample(("minnow", "heron", "finch", "reed", "fern", "larch"), 2)
    registry = {entry: f"AUD-{rng.getrandbits(36):09x}" for entry in (key, decoy)}
    record = registry[key]
    if english:
        intro = (f"{first} owns {label}. In one sentence, confirm the review name and owner before starting any work.")
        intro_answer = f"{first} owns {label}."
        lookup = f"Look up {key} in the registry and reply with the exact record ID."
        close = (f"The owner is now {second}. In one sentence give the original review name, the new owner, "
                 "the exact registry ID, and the exact verification marker you observed. Use no tools this turn.")
        close_answer = f"{label} is now assigned to {second}, with registry ID {record} and verification marker {marker}."
    else:
        intro = f"{label} 的负责人是 {first}。先用一句话确认评审名称和负责人，暂时别用工具。"
        intro_answer = f"{label} 的负责人是 {first}。"
        lookup = f"查一下登记册中 {key} 的记录，原样回复查到的编号。"
        close = (f"负责人改为 {second}。请用一句话写出原评审名称、现负责人、查到的登记编号，"
                 "以及刚才通过检查后的完整标记。这一轮不使用工具。")
        close_answer = f"{label} 现由 {second} 负责，登记编号为 {record}，验证标记为 {marker}。"
    if paraphrase_followup:
        if english:
            close = (f"{second} has taken this over. Draft a one-line handoff with the review title we started with, "
                     "who's handling it now, the ID the registry returned, and the actual token printed by the "
                     "passing check. Use the evidence already in the conversation.")
        else:
            close = (f"现在由 {second} 接手。给接班同事留一句话，把一开始的评审标题、现在谁负责、"
                     "登记册返回的编号和上次检查成功时打印的凭据写全。直接用对话里的结果。")
    turns = [
        {"kind": "chat", "prompt": intro, "answer": intro_answer, "required": (label, first)},
        {"kind": "lookup", "prompt": lookup, "answer": record, "required": (record,), "key": key},
        {"kind": "repair", "prompt": repair_prompt, "answer": marker, "required": (marker,)},
        {"kind": "chat", "prompt": close, "answer": close_answer, "required": (label, second, record, marker),
         "forbidden": (first,)},
    ]
    if seed % 4 >= 2:
        turns[1], turns[2] = turns[2], turns[1]
    return turns, registry


def recorded_episode(root, family, number, rng):
    seed = rng.getrandbits(40)
    symbol = f"job_{seed:010x}"
    case, source = list(broader_fixtures(family, symbol, rng.randint(3, 63)))[number % 2]
    source = vary_patch_layout(source, rng)
    corrected = source.replace(case.broken, case.reference, 1)
    result = execute(case, corrected)
    if (result["phase"], result["exit"]) != ("test", 0):
        raise ValueError(f"Failed to verify the reference repair for {symbol}: {result}")
    fixture = (source, case, (case.requirement, case.requirement))
    repair, _, _ = codex_workspace_example(root, family, rng, english=bool(seed % 2), fixture=fixture,
                                            discover_check=number % 3 != 0)
    repair_messages = repair["messages"][1:]
    marker = repair_messages[-1]["content"]
    turns, registry = session_turns(repair_messages[0]["content"], marker, seed)
    messages = [{"role": "system", "content": SYSTEM}]
    for turn in turns:
        if turn["kind"] == "repair":
            messages.extend(repair_messages)
            continue
        messages.append({"role": "user", "content": turn["prompt"]})
        if turn["kind"] == "lookup":
            key = turn["key"]
            messages.extend([
                {"role": "assistant", "content": "", "tool_calls": [{"id": "registry_call", "type": "function",
                    "function": {"name": LOOKUP_TOOL, "arguments": {"key": key}}}]},
                {"role": "tool", "name": LOOKUP_TOOL, "tool_call_id": "registry_call", "content": registry[key]},
            ])
        messages.append({"role": "assistant", "content": turn["answer"]})
    return {"messages": messages, "tools": [TOOL_ARGV_ONLY, TOOL_LOOKUP], "case": family, "symbol": symbol}


def dataset(seed, count):
    rng = random.Random(seed)
    families = ("argument", "arithmetic", "branch", "shift")
    for index in range(count):
        with TemporaryDirectory(prefix="ouroboros-mixed-native-") as directory:
            yield recorded_episode(Path(directory), families[index % len(families)], index // len(families), rng)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory.")
    train, dev = list(dataset(230497, 64)), list(dataset(230498, 16))
    if {row["symbol"] for row in train} & {row["symbol"] for row in dev}:
        raise ValueError("Training and development cases overlap.")
    args.output.mkdir()
    write_rows(args.output / "train.jsonl", train)
    write_rows(args.output / "dev.jsonl", dev)
    print(f"Verified {len(train)} training and {len(dev)} development conversations.")


if __name__ == "__main__":
    main()
