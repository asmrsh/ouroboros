"""Supply synthetic Codex workspace preambles for training, never live user text."""

import argparse
import json
from pathlib import Path
import random

from local_agent_cases import write_rows


RULES = (
    ("Read the relevant source before changing it. Use the project's check command to validate any edit.",
     "修改前先确认对应源码。改动之后，运行仓库已有的检查命令。"),
    ("Keep commands focused on the current request and use the workspace indicated below.",
     "命令只处理当前任务要求的内容，默认在下面给出的工作目录中运行。"),
    ("Use the user's language. When they request an exact value, return it without an explanation.",
     "按用户当前使用的语言回复。用户要求只给出精确结果时，不添加说明。"),
    ("Existing test files are part of the acceptance criteria. Preserve their content while fixing the implementation.",
     "仓库已有的测试是验收依据。修复实现时保留测试内容。"),
    ("Only claim a successful check after seeing its successful exit status and output.",
     "只有实际看到检查成功结束及其输出，才汇报检查通过。"),
    ("When a command reports a problem, use its diagnostic to decide which file to inspect next.",
     "命令报告问题时，先根据诊断定位应该查看的文件，再决定怎么处理。"),
    ("Preserve unrelated changes. Prefer a small and readable edit that fixes the requested behavior.",
     "保留与当前任务无关的改动。修改尽量小、可读，并满足要求的行为。"),
    ("Use an explicit argument boundary for filenames when a command supports one. Paths may contain spaces.",
     "文件名可以含空格。命令支持明确的参数边界时，使用该边界传入路径。"),
    ("A passing workspace does not need a repair. Report the result and leave working source files unchanged.",
     "如果检查已经通过，汇报结果并保留现有源码。"),
    ("Validate the final result independently when the request includes a behavioral acceptance check.",
     "任务规定了行为验收条件时，最后按该条件验证实际结果。"),
    ("Use an ordinary terminal invocation for test scripts. Avoid building a shell pipeline when one command is enough.",
     "运行测试脚本时用普通终端调用，一条命令能完成的事不要拼成长管道。"),
    ("If workspace information changes during the task, use the newest observed result.",
     "工作区信息发生变化时，以最近一次实际观察的结果为准。"),
    ("For a read-only request, keep the workspace intact. For a repair request, limit changes to the target implementation.",
     "只读任务不改变工作区。需要修复时，将修改限制在目标实现内。"),
    ("Commands are run in the active working directory unless the task supplies a different relative location.",
     "除非任务明确给出其他相对位置，命令默认在当前工作目录执行。"),
)


def make_preamble(rng, rule_count=12):
    root = f"/tmp/coding-workspace-{rng.getrandbits(32):08x}"
    shell = rng.choice(("bash", "bash", "zsh"))
    headings = rng.sample(("检查与验收", "Workspace constraints", "命令与文件", "Local development", "工作约定"), 2)
    rules = [rng.choice(pair) for pair in rng.sample(RULES, rule_count)]
    half = rule_count // 2
    sections = [f"## {title}\n\n" + "\n".join(f"- {rule}" for rule in rules[offset:offset + half])
                for title, offset in zip(headings, (0, half), strict=True)]
    return (f"# AGENTS.md instructions for {root}\n\n<INSTRUCTIONS>\n" + "\n\n".join(sections)
            + "\n</INSTRUCTIONS>\n<environment_context>\n"
            f"  <cwd>{root}</cwd>\n  <shell>{shell}</shell>\n"
            "  <filesystem><workspace_roots>"
            f"<root>{root}</root></workspace_roots></filesystem>\n</environment_context>")


def rows(source, seed, rule_count=12):
    rng = random.Random(seed)
    paired = {}
    for line in source.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = row.get("case")
        if isinstance(key, str) and key in paired:
            preamble = paired.pop(key)
        else:
            preamble = make_preamble(rng, rule_count)
            if row.get("stage") == "reference" and isinstance(key, str):
                paired[key] = preamble
        row["messages"].insert(1, {"role": "user", "content": preamble})
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rule-count", type=int, choices=range(2, len(RULES) + 1, 2), default=12)
    args = parser.parse_args()
    write_rows(args.output, rows(args.source, args.seed, args.rule_count))


if __name__ == "__main__":
    main()
