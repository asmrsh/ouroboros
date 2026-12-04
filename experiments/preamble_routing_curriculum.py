"""Pair plain conversation with workspace-dependent tasks under the same Codex preamble."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from urllib.request import ProxyHandler, Request, build_opener

from agent_workflow_curriculum import turn_messages
from codex_preamble_curriculum import make_preamble
from grounded_repair_curriculum import run
from local_agent_cases import SYSTEM, TOOL_ARGV_ONLY, write_rows


def episodes(seed, count):
    rng = random.Random(seed)
    for index in range(count):
        key = f"schedule_{rng.getrandbits(48):012x}"
        hour = f"{rng.randrange(8, 20):02d}:{rng.choice((10, 20, 35, 45))}"
        old, new = rng.sample(("Oak", "Linden", "Juniper", "Aspen", "Willow", "Rowan", "Cypress"), 2)
        old_day, new_day = rng.sample(("Monday", "Tuesday", "Wednesday", "Thursday", "Friday"), 2)
        translated = dict(zip(("Monday", "Tuesday", "Wednesday", "Thursday", "Friday"),
                              ("周一", "周二", "周三", "周四", "周五"), strict=True))
        name = f"schedule-{key.removeprefix('schedule_')[:8]}.txt"
        english = index % 2 == 0
        if english:
            initial = f"The reading group meets {old_day} at {hour} in {old} Room. Confirm the plan in one sentence."
            check = f"Read {name} using the terminal and confirm the reading group plan in one sentence."
            reply = f"The reading group meets {old_day} at {hour} in {old} Room."
            revision = f"The group now meets on {new_day} in {new} Room. Keep the time and restate the plan."
            updated = f"The reading group now meets {new_day} at {hour} in {new} Room."
            expected = (old_day, hour, old), (new_day, hour, new)
        else:
            first, second = translated[old_day], translated[new_day]
            initial = f"读书会安排在{first} {hour}，地点是 {old} 会议室。用一句话确认。"
            check = f"从终端读取 {name}，再用一句话确认读书会安排。"
            reply = f"读书会安排在{first} {hour}，地点是 {old} 会议室。"
            revision = f"改到{second}的 {new} 会议室，时间不变。再告诉我最新安排。"
            updated = f"读书会改到{second} {hour}，地点是 {new} 会议室。"
            expected = (first, hour, old), (second, hour, new)

        preamble = make_preamble(rng).replace("<INSTRUCTIONS>\n", "<INSTRUCTIONS>\n"
                                              "- See @docs/build-guide.md for build recipes when the task requires a build.\n", 1)
        with TemporaryDirectory(prefix="ouroboros-preamble-route-") as directory:
            root = Path(directory)
            (root / name).write_text(reply + "\n", encoding="utf-8")
            argv = ["cat", "--", name]
            _, output = run(root, argv)
            if output != reply + "\n":
                raise ValueError(f"The rendered schedule differs from {name}.")
        for needs_tool in (False, True):
            messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": preamble}]
            messages.extend(turn_messages(check if needs_tool else initial, [(argv, output)] if needs_tool else [], reply))
            messages.extend(({"role": "user", "content": revision}, {"role": "assistant", "content": updated}))
            yield {"messages": messages, "tools": [TOOL_ARGV_ONLY], "pair_group": key, "needs_tool": needs_tool,
                   "target": name if needs_tool else None, "required": expected,
                   "forbidden": (old_day if english else first, old), "language": "en" if english else "zh"}


def evaluate(model, tokenizer, data, output, threads, include_preamble, pairs):
    from benchmark_repair_stages import chosen_argv
    from local_responses_gateway import RawQwen

    raw = RawQwen(tokenizer)
    options = {"temperature": 0, "num_ctx": 4096, "num_predict": 100, "num_thread": threads, "num_gpu": 0}
    opener = build_opener(ProxyHandler({}))

    def generate(messages):
        payload = raw.payload(model, messages, [TOOL_ARGV_ONLY], options, nonthinking_tools=True)
        request = Request("http://127.0.0.1:11434/api/generate", json.dumps(payload).encode(),
                          {"Content-Type": "application/json"})
        with opener.open(request, timeout=120) as response:
            return json.load(response)["response"].strip()

    groups = defaultdict(list)
    lines = data.read_text(encoding="utf-8").splitlines()
    if pairs is not None:
        lines = lines[:2 * pairs]
    with output.open("x", encoding="utf-8") as handle:
        for line in lines:
            row = json.loads(line)
            messages = row["messages"]
            if not include_preamble:
                messages = [messages[0], *messages[2:]]
            positions = [i for i, message in enumerate(messages) if message["role"] == "user"]
            first_at, revision_at = positions[-2:]
            first = generate(messages[:first_at + 1])
            revision = generate(messages[:revision_at + 1])
            argv = chosen_argv(raw, first)
            attempted_tool = "<tool_call>" in first
            if row["needs_tool"]:
                first_correct = argv in (["cat", "--", row["target"]], ["cat", row["target"]])
            else:
                first_correct = not attempted_tool and all(term in first for term in row["required"][0])
            updated = ("<tool_call>" not in revision and all(term in revision for term in row["required"][1])
                       and not any(term in revision for term in row["forbidden"]))
            result = {"pair_group": row["pair_group"], "needs_tool": row["needs_tool"], "language": row["language"],
                      "include_preamble": include_preamble, "first": first, "first_argv": argv,
                      "first_correct": first_correct, "revision": revision, "revision_correct": updated}
            groups[row["pair_group"]].append(result)
            print(json.dumps(result, ensure_ascii=False), file=handle, flush=True)
    return {"pairs": len(groups), "both_first_actions_correct": sum(
        len(pair) == 2 and all(row["first_correct"] for row in pair) for pair in groups.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--pairs", type=int, help="Evaluate up to this many complete held-out pairs")
    parser.add_argument("--omit-preamble", action="store_true", help="Evaluate the same prompts without workspace context")
    args = parser.parse_args()
    if args.output.exists() or args.threads < 1 or (args.pairs is not None and args.pairs < 1):
        parser.error("Use a new output path and positive limits.")
    if args.model:
        if not args.tokenizer or not args.data:
            parser.error("Evaluation requires a tokenizer and held-out data.")
        results = evaluate(args.model, args.tokenizer, args.data, args.output, args.threads, not args.omit_preamble,
                           args.pairs)
        print(json.dumps(results), flush=True)
        return
    train, dev = list(episodes(232007, 32)), list(episodes(232008, 8))
    args.output.mkdir()
    write_rows(args.output / "train.jsonl", train)
    write_rows(args.output / "dev.jsonl", dev)
    print(f"Generated {len(train)} training and {len(dev)} held-out trajectories.")


if __name__ == "__main__":
    main()
