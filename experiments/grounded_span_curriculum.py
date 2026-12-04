"""Annotate confirmed dialogue facts and verified terminal arguments for focused training."""

import argparse
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from agent_workflow_curriculum import transcript
from codex_preamble_curriculum import make_preamble
from grounded_repair_curriculum import run
from local_agent_cases import command_as_argv, write_rows
from schedule_dialogue_curriculum import examples as schedules


def examples(seed, groups):
    for row in schedules(seed, groups):
        facts = iter(row["facts"])
        for message in row["messages"]:
            if message["role"] != "assistant":
                continue
            if message.get("tool_calls"):
                function = message["tool_calls"][0]["function"]
                argv = function["arguments"].get("argv") or command_as_argv(function["arguments"]["cmd"], True)
                if argv[:2] != ["cat", "--"] or len(argv) != 3:
                    raise ValueError("A schedule lookup must be a single literal read.")
                function["arguments"] = {"argv": argv}
                message["focus"] = [argv[-1]]
            else:
                current = next(facts)
                message["focus"] = [current[key] for key in ("event", "time", "room")]
        yield row

    rng = Random(seed + 8)
    with TemporaryDirectory(prefix="ouroboros-span-fixtures-") as directory:
        root = Path(directory)
        for index in range(groups):
            base = rng.choice(("handoff-note", "evidence_log", "current status", "badge-list", "confirmation"))
            filename = f"{base}-{rng.getrandbits(24):06x}.txt"
            other = f"{base}-previous.txt"
            marker = f"CHECK-{rng.getrandbits(40):010X}"
            (root / filename).write_text(marker + "\n", encoding="utf-8")
            (root / other).write_text(f"OLD-{rng.getrandbits(40):010X}\n", encoding="utf-8")
            argv = ["cat", "--", filename]
            _, observed = run(root, argv)
            if observed.strip() != marker:
                raise ValueError(f"Terminal output did not match {filename}")
            prompts = (f"Read {filename} using the terminal. Reply with the exact code from the file.",
                       f"旧编号在 {other}。请用终端读取 {filename}，只回复新文件中的编号。",
                       f"The current record is {filename}, the obsolete one is {other}. Read the current file in the terminal and give only its code.",
                       f"用终端读取 {filename}。只回文件里的编号，不要添加说明。")
            row = transcript(prompts[index % len(prompts)], [(argv, observed)], marker)
            row["messages"][2]["focus"] = [filename]
            row["messages"][-1]["focus"] = [marker]
            if index % 3:
                row["messages"].insert(1, {"role": "user", "content": make_preamble(rng, 12)})
            yield row
            (root / filename).unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--groups", type=int, default=64)
    parser.add_argument("--seed", type=int, default=233114)
    args = parser.parse_args()
    if args.output.exists() or args.groups < 1:
        parser.error("Use a new output directory and a positive group count.")
    training = list(examples(args.seed, args.groups))
    development = list(examples(args.seed + 4096, 12))
    args.output.mkdir(parents=True)
    write_rows(args.output / "train.jsonl", training)
    write_rows(args.output / "dev.jsonl", development)
    print(f"Wrote {len(training)} training and {len(development)} held-out grounded transcripts", flush=True)


if __name__ == "__main__":
    main()
