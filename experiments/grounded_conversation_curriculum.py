"""Create supervised dialogue and reconciliation examples from real shell output."""

import argparse
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_workflow_curriculum import transcript, turn_messages
from grounded_repair_curriculum import run
from local_agent_cases import write_rows


def conversation(root, rng, index):
    locations = (("南门", "the south gate"), ("西门", "the west gate"), ("前台", "the front desk"),
                 ("侧厅", "the side hall"), ("展厅", "the exhibition hall"), ("仓库", "the storeroom"))
    (location, _), (new_location, english_location) = rng.sample(locations, 2)
    event = rng.choice(("义卖", "讲座", "摄影展", "读书会"))
    initial_ref, closing_ref = (f"log_{rng.getrandbits(28):07x}" for _ in range(2))
    initial_file, closing_file = f"opened-{index}.log", f"closed-{index}.log"
    (root / initial_file).write_text(initial_ref + "\n")
    (root / closing_file).write_text(closing_ref + "\n")
    first = run(root, ["cat", "--", initial_file])
    second = run(root, ["cat", "--", closing_file])
    intro = transcript(f"{event}的物料登记点在{location}，时间是明天上午。确认收到。", (),
                       f"收到，{event}的物料明天上午在{location}登记。")
    corrected = turn_messages(f"登记点移到{new_location}，时间照旧。用终端读 {initial_file}，回报登记点和记录编号。",
                              (first,), f"登记点改为{new_location}，记录编号是 {first[1].strip()}。")
    closing = turn_messages(f"Read {closing_file} using the terminal. In English, give the current registration point "
                            "and both log references in chronological order.", (second,),
                            f"Registration is at {english_location}, and the opening and closing log references "
                            f"are {first[1].strip()} and {second[1].strip()}, respectively.", first_call=1)
    intro["messages"].extend(corrected + closing)
    return intro


def reconciliation(root, rng):
    labels = rng.sample(("paint", "glue", "paper", "tape", "ink", "chalk"), 3)
    rows = [(item, rng.randrange(10, 80), rng.randrange(10, 80), rng.randrange(1, 8)) for item in labels]
    arrivals = [(item, amount) for item, first, repeat, _ in rows for amount in (first, repeat)]
    returns = [(item, returned) for item, _, _, returned in rows]
    rng.shuffle(arrivals)
    rng.shuffle(returns)
    for name, entries in (("receipts.csv", arrivals), ("returns.csv", returns)):
        (root / name).write_text("material,count\n" + "".join(f"{item},{count}\n" for item, count in entries))
    program = ("import csv\nfrom collections import Counter\nn=Counter()\n"
               "for name, sign in [('receipts.csv',1),('returns.csv',-1)]:\n"
               "    with open(name) as f:\n"
               "        for r in csv.DictReader(f): n[r['material']]+=sign*int(r['count'])\n"
               "for k in sorted(n): print(f'{k}={n[k]}')")
    command = run(root, ["python3", "-c", program])
    expected = "\n".join(sorted(f"{item}={first+repeat-returned}" for item, first, repeat, returned in rows))
    assert command[1].strip() == expected
    return transcript("从 receipts.csv 减去 returns.csv 的退货，按 material 合并重复行。"
                      "用终端计算，按材料名排序，每行只写 material=数量。", (command,), expected)


def episodes(seed, groups):
    rng = random.Random(seed)
    with TemporaryDirectory(prefix="ouroboros-grounded-conversation-") as directory:
        for index in range(groups):
            root = Path(directory, str(index))
            root.mkdir()
            yield conversation(root, rng, index)
            yield reconciliation(root, rng)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--groups", type=int, default=5)
    args = parser.parse_args()
    if args.groups < 1:
        parser.error("--groups must be positive.")
    rows = list(episodes(args.seed, args.groups))
    write_rows(args.output, rows)
    print(f"{len(rows)} demonstrations verified through actual shell commands.")


if __name__ == "__main__":
    main()
