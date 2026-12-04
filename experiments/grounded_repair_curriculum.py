"""Capture trusted reference workflows with real command exit statuses and file contents."""

import argparse
import random
import shlex
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_workflow_curriculum import dialogue, transcript
from local_agent_cases import write_rows


def run(root, arguments, expected_code=0):
    result = subprocess.run(arguments, cwd=root, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=10)
    if result.returncode != expected_code:
        raise RuntimeError(f"{arguments}: expected exit {expected_code}, got {result.returncode}")
    output = result.stdout.replace(str(root) + "/", "")
    if result.returncode:
        output = f"[exit code {result.returncode}]\n" + output
    return shlex.join(arguments), output


def repair(root, initial, corrected, tests, description):
    implementation = root / "rules.py"
    implementation.write_text(initial)
    (root / "verify.py").write_text(tests + "\nprint('TEST_OK')\n")
    before = run(root, ["python3", "-B", "verify.py"], expected_code=1)
    patch = f"from pathlib import Path\nPath('rules.py').write_text({corrected!r})"
    change = run(root, ["python3", "-c", patch])
    after = run(root, ["python3", "-B", "verify.py"])
    return transcript(f"用 python3 -B verify.py 先确认问题，再修 rules.py：{description}。重新运行检查，"
                      "只有检查成功才回复 TEST_OK，其余情况说明失败原因。", (before, change, after), "TEST_OK")


def shell_examples(seed, iterations):
    rng = random.Random(seed)
    with TemporaryDirectory(prefix="ouroboros-curriculum-") as directory:
        parent = Path(directory)
        for number in range(iterations):
            root = parent / str(number)
            root.mkdir()
            value = f"REV-{rng.getrandbits(32):08X}"
            sample_name = "N_" + value.removeprefix("REV-")
            limit = rng.randrange(4, 16)
            yield repair(
                root,
                "def enough(n):\n    return n > " + str(limit) + "\n",
                "def enough(n):\n    return n >= " + str(limit) + "\n",
                f"from rules import enough\nassert not enough({limit-1})\nassert enough({limit})",
                f"示例 {sample_name} 的 enough 对等于 {limit} 的情况也应返回 True",
            )
            yield repair(
                root,
                "def clean(name):\n    return name.lower()\n",
                "def clean(name):\n    return name.strip().lower()\n",
                f"from rules import clean\nassert clean('  {sample_name} ') == '{sample_name.lower()}'"
                "\nassert clean(' Bob ') == 'bob'",
                "clean 应先去掉名字两端的空白，再统一小写",
            )
            (root / "verify.py").write_text(f"raise SystemExit('missing fixture: {value}')\n")
            failed = run(root, ["python3", "-B", "verify.py"], expected_code=1)
            yield transcript("只运行检查，不改文件。如果成功回复 TEST_OK，失败则告诉我原因。",
                             (failed,), f"检查失败了，程序报告缺少测试样本 {value}。")

            report = root / "incoming" / f"month-{limit}" / "record.dat"
            report.parent.mkdir(parents=True)
            report.write_text(value + "\n")
            locate = run(root, ["find", "incoming", "-type", "f", "-name", "record.dat"])
            read = run(root, ["cat", str(report.relative_to(root))])
            yield transcript("incoming 下面有一份 record.dat，位置不确定。先查路径，再读取并回传内容原文。",
                             (locate, read), value)

            original, delivery = f"original-{sample_name}.txt", f"delivery-{sample_name}.txt"
            (root / original).write_text(value + "\n")
            copied = run(root, ["cp", "--", original, delivery])
            verified = run(root, ["cmp", "-s", original, delivery])
            yield transcript(f"把 {original} 原样交付为 {delivery}。对比新旧文件确认完全一致，只回 DONE。",
                             (copied, verified), "DONE")

            missing = f"summary-{value.removeprefix('REV-').lower()}.txt"
            absent = run(root, ["cat", missing], expected_code=1)
            locate = run(root, ["find", ".", "-name", missing, "-type", "f"])
            yield transcript(f"尝试读取 {missing}。找不到就搜索一次，仍找不到请说明，别编里面的内容。",
                             (absent, locate), f"当前目录下没有找到 {missing}，无法确认文件内容。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    args = parser.parse_args()
    replay = list(dialogue())
    write_rows(args.train, (*shell_examples(415, 3), replay[0], replay[5], replay[10], replay[16]))
    write_rows(args.dev, (*shell_examples(729, 1), replay[19], replay[-1]))


if __name__ == "__main__":
    main()
