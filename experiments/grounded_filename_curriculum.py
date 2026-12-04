"""Teach exact file arguments by contrasting paths with the same identifier."""

import argparse
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from agent_workflow_curriculum import transcript, turn_messages
from grounded_repair_curriculum import run
from local_agent_cases import write_rows


TRAIN_NAMES = ("audit stamp", "intake", "delivery note", "record", "batch proof", "work summary", "stamp",
               "ledger entry", "station report", "sample", "handoff", "build flag", "采集", "运行摘要")
DEV_NAMES = ("proof of receipt", "closing checklist", "stock ledger", "parcel card", "工位复核", "项目日期")


def pair(root, rng, stems, group):
    suffix = f"{rng.getrandbits(28):07x}"
    names = rng.sample(stems, 2)
    extension = rng.choice(("txt", "dat", "log", "id"))
    base = root / f"section-{group}" if group % 3 == 0 else root
    base.mkdir(exist_ok=True)
    paths = [str((base / f"{name}-{suffix}.{extension}").relative_to(root)) for name in names]
    values = [f"CHECK-{rng.getrandbits(44):011X}" for _ in paths]
    for path, value in zip(paths, values):
        (root / path).write_text(value + "\n", encoding="utf-8")
    steps = []
    for target, value in zip(paths, values):
        argv = ["cat", "--", target]
        result = run(root, argv)[1]
        if result != value + "\n":
            raise ValueError(f"Unexpected file result for {target}")
        steps.append((argv, result))
    return paths, values, steps


def demonstrations(root, rng, stems, group):
    paths, values, steps = pair(root, rng, stems, group)
    for index, target in enumerate(paths):
        other = paths[1-index]
        if group % 2:
            prompt = (f"目录里同时有 `{other}` 和 `{target}`。用终端读取后者，只回文件内容原文。"
                      if index == 0 else f"用终端读取 `{target}`。忽略同一编号的 `{other}`。只回目标文件里的原文。")
        else:
            prompt = (f"Both `{target}` and `{other}` have the same record ID. Read the first file using the "
                      "terminal and reply with its exact contents." if index == 0 else
                      f"Read `{target}` with the terminal. Leave `{other}` alone. Return the selected file's exact contents.")
        yield transcript(prompt, (steps[index],), values[index])
    if group % 2 == 0:
        first = f"Use the terminal to read `{paths[0]}`. Reply with the exact value from the file."
        second = f"Correction: I meant `{paths[1]}` instead. Use the terminal and return this file's exact value."
    else:
        first = f"请用终端读取 `{paths[0]}`。只回文件原文。"
        second = f"刚才文件名说错了，请改读 `{paths[1]}`。用终端确认并只回它的原文。"
    followup = transcript(first, (steps[0],), values[0])
    followup["messages"].extend(turn_messages(second, (steps[1],), values[1], first_call=1))
    yield followup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("train", "dev"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--groups", type=int, default=80)
    args = parser.parse_args()
    if args.output.exists() or args.groups < 1:
        parser.error("Use a new output file and at least one group.")
    rng = random.Random(args.seed)
    stems = TRAIN_NAMES if args.split == "train" else DEV_NAMES
    rows = []
    for group in range(args.groups):
        with TemporaryDirectory(prefix="ouroboros-grounded-filename-") as scratch:
            rows.extend(demonstrations(Path(scratch), rng, stems, group))
    rng.shuffle(rows)
    write_rows(args.output, rows)
    print(f"Verified {len(rows)} examples with actual shell reads and distinct same-ID filenames.")


if __name__ == "__main__":
    main()
