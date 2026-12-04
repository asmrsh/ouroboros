"""Generate full terminal demonstrations whose answers come from executed commands."""

import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_workflow_curriculum import transcript
from grounded_repair_curriculum import repair, run
from local_agent_cases import write_rows


def episodes(seed, groups):
    rng = random.Random(seed)
    with TemporaryDirectory(prefix="ouroboros-grounded-files-") as directory:
        for index in range(groups):
            root = Path(directory, str(index))
            root.mkdir()
            one, two = f"INV-A{rng.getrandbits(32):08X}", f"lot_z-{rng.getrandbits(32):08x}"
            left, right = f"part alpha {index}.txt", f"part beta {index}.txt"
            (root / left).write_text(one + "\n")
            (root / right).write_text(two + "\n")
            read = run(root, ["cat", "--", left, right])
            delimiter = ("/", " | ", " + ", "/", " / ")[index % 5]
            assert read[1].splitlines() == [one, two]
            yield transcript(f"请用终端读 {left} 和 {right} 里面的标识。"
                             f"保留每份文件中的原文，按顺序用「{delimiter}」连接，只回这一行。",
                             (read,), one + delimiter + two)

            archive = root / "old batches" / f"section {index}"
            archive.mkdir(parents=True)
            (archive / "verified.dat").write_text(two + "\n")
            found = run(root, ["find", "old batches", "-type", "f", "-name", "verified.dat"])
            path = found[1].strip()
            retrieved = run(root, ["cat", "--", path])
            assert retrieved[1].strip() == two
            yield transcript("请递归查找 old batches 里的 verified.dat，再打开找到的文件。"
                             "最后回文件中的原始编号。",
                             (found, retrieved), two)
            missing = f"old batches/section {index}/current.dat"
            failure = run(root, ["cat", "--", missing], expected_code=1)
            fallback = run(root, ["find", "old batches", "-type", "f", "-name", "verified.dat", "-exec", "cat", "{}", "+"])
            assert fallback[1].strip() == two
            yield transcript(f"先尝试读取 {missing}。若失败，读取同一资料目录里找到的 verified.dat。"
                             "只回实际读到的编号。",
                             (failure, fallback), two)

            original = {"dispatch": {"enabled": False,"slot": rng.randrange(1, 100)},
                        "tracking": {"handle": one,"sequence": index}}
            name = f"dispatch-{index}.json"
            (root / name).write_text(json.dumps(original) + "\n")
            prompt = (f"修改 {name}，把 dispatch.enabled 设为 true，保留其他键值。"
                      "改完核对该文件，最后只回 tracking.handle 的原文。")
            prelude = f"import json\nfrom pathlib import Path\np=Path({name!r})\nd=json.loads(p.read_text())\n"
            edit = run(root, ["python3", "-B", "-c", prelude
                               + "d['dispatch']['enabled']=True\np.write_text(json.dumps(d)+'\\n')"])
            verify = run(root, ["python3", "-B", "-c", prelude
                                 + "assert d['dispatch']['enabled'] is True\nprint(d['tracking']['handle'])"])
            assert json.loads((root / name).read_text()) == {
                **original, "dispatch": {**original["dispatch"], "enabled": True}}
            assert verify[1].strip() == one
            yield transcript(prompt, (edit, verify), one)

            topic = f"control_{rng.getrandbits(24):06x}"
            initial = f"def {topic}(data, fallback):\n    return data[0]\n"
            corrected = f"def {topic}(data, fallback):\n    return data[0] if data else fallback\n"
            tests = f"from rules import {topic}\nassert {topic}((), 9) == 9\nassert {topic}([3, 6], 9) == 3"
            yield repair(root, initial, corrected, tests,
                         f"{topic} 遇到空序列时返回传入的 fallback，非空时返回首项")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=6731)
    parser.add_argument("--groups", type=int, default=5)
    args = parser.parse_args()
    if args.groups < 1:
        parser.error("--groups must be positive.")
    rows = list(episodes(args.seed, args.groups))
    write_rows(args.output, rows)
    print(f"{len(rows)} trajectories verified through actual shell commands.")


if __name__ == "__main__":
    main()
