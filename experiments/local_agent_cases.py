"""Generate reproducible bilingual conversation and local terminal training cases."""

import argparse
import json
import random
import shlex
from dataclasses import dataclass
from pathlib import Path
from unicodedata import normalize


TOOL = {
    "type": "function",
    "function": {
        "name": "exec_command",
        "description": "Run a shell command in the current workspace and return its output.",
        "parameters": {
            "type": "object",
            "properties": {"cmd": {"type": "string"}},
            "required": ["cmd"],
            "additionalProperties": False,
        },
    },
}
TOOL_WITH_ARGV = {"type": "function", "function": {
    "name": "exec_command",
    "description": "Run argv with exact arguments, or cmd as shell text.",
    "parameters": {
        "type": "object",
        "properties": {"cmd": {"type": "string"},
                       "argv": {"type": "array", "items": {"type": "string"}}},
        "additionalProperties": False,
    },
}}
TOOL_ARGV_ONLY = {"type": "function", "function": {
    "name": "exec_command",
    "description": "Run a program with exact argv entries. For shell syntax, use bash with -c and the script.",
    "parameters": {
        "type": "object",
        "properties": {"argv": {"type": "array", "items": {"type": "string"}, "minItems": 1}},
        "required": ["argv"], "additionalProperties": False,
    },
}}


def command_as_argv(command, prefer_direct=False):
    if prefer_direct:
        try:
            argv = shlex.split(command)
        except ValueError:
            argv = []
        # Only canonical literal arguments for audited external programs can bypass the shell.
        if argv and argv[0] in {"cat", "grep", "wc", "ls", "find", "cmp", "cp", "head", "tail", "sort", "uniq"}:
            if shlex.join(argv) == command.strip():
                return argv
    return ["bash", "-c", command]
SYSTEM = Path(__file__).with_name("local_agent_instructions.md").read_text(encoding="utf-8").strip()
QWEN_ASSISTANT_START = "<|im_start|>assistant\n"
COMPACT_EMPTY_THOUGHT = "<think>\n\n</think>"
QWEN_EMPTY_THOUGHT = COMPACT_EMPTY_THOUGHT + "\n\n"
LABELS = ("纸鸢", "松塔", "月港", "云桥", "白露", "星河", "北窗", "青石")
EVAL_LABELS = ("雁回", "秋水", "桃溪", "竹影")
DAYS = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")


def prefill_tool_turns(rendered):
    return rendered.replace(QWEN_ASSISTANT_START + "<tool_call>",
                            QWEN_ASSISTANT_START + QWEN_EMPTY_THOUGHT + "<tool_call>")


@dataclass(frozen=True)
class Task:
    filename: str
    content: str
    prompt: str
    command: str
    expected: str

    def messages(self, identifier):
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": self.prompt},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": identifier, "type": "function", "function": {
                    "name": "exec_command", "arguments": json.dumps({"cmd": self.command}),
                },
            }]},
            {"role": "tool", "tool_call_id": identifier, "name": "exec_command", "content": self.expected + "\n"},
            {"role": "assistant", "content": self.expected},
        ]


def terminal_cases(seed, count):
    rng = random.Random(seed)
    for index in range(count):
        identifier = f"{rng.randrange(1 << 32):08x}"
        filename = f"fixture_{identifier}.txt"
        token = f"ID-{identifier.upper()}"
        if index % 3 == 0:
            prompt = rng.choice((
                f"请用终端读一下 {filename}，只回答它里面的编号。",
                f"Read {filename} using the shell. Reply with its exact contents.",
                f"确认文件 {filename} 的内容，最终只回文件中的一行。",
            ))
            yield Task(filename, token + "\n", prompt, f"cat {filename}", token)
        elif index % 3 == 1:
            lines = rng.randrange(2, 10)
            prompt = rng.choice((
                f"用命令统计 {filename} 有多少行，只回数字。",
                f"Use the terminal to count the lines in {filename}. Reply with the number only.",
            ))
            text = "".join(f"{token}-{line}\n" for line in range(lines))
            yield Task(filename, text, prompt, f"wc -l < {filename}", str(lines))
        else:
            prompt = rng.choice((
                f"请打开 {filename}，只输出以 release= 开头的那一行。",
                f"Use the terminal to find the line beginning with release= in {filename}. Reply with that line.",
            ))
            match = f"release={token}"
            text = f"project=demo\n{match}\nchannel=local\n"
            yield Task(filename, text, prompt, f"grep '^release=' {filename}", match)


def conversation_cases(seed, count, labels=LABELS):
    rng = random.Random(seed)
    for index in range(count):
        name = rng.choice(labels)
        first = rng.choice(DAYS)
        next_day = rng.choice([day for day in DAYS if day != first])
        if index % 2 == 0:
            messages = [
                {"role": "user", "content": f"我们把项目叫{name}，预定{first}交付。请确认一下。"},
                {"role": "assistant", "content": f"收到，项目叫{name}，计划{first}交付。"},
                {"role": "user", "content": f"交付改到{next_day}。帮我写一句简短提醒。"},
                {"role": "assistant", "content": f"提醒一下，{name}项目已改为{next_day}交付，请按新日期安排。"},
            ]
        else:
            drafts = rng.randrange(2, 12)
            messages = [
                {"role": "user", "content": f"I named my project {name} and have {drafts} draft notes."},
                {"role": "assistant", "content": f"Got it. Project {name} has {drafts} draft notes."},
                {"role": "user", "content": "I finished one. Remind me which project this is and how many drafts remain."},
                {"role": "assistant", "content": f"Project {name} has {drafts - 1} drafts remaining."},
            ]
        yield {"messages": [{"role": "system", "content": SYSTEM}, *messages]}


def user_history(row):
    return tuple(" ".join(normalize("NFKC", message["content"]).casefold().split())
                 for message in row["messages"] if message["role"] == "user")


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    train = ({"messages": task.messages(f"call_train_{index}"), "tools": [TOOL]}
             for index, task in enumerate(terminal_cases(72, 144)))
    dialogue = conversation_cases(73, 96)
    write_rows(args.output / "train.jsonl", (*train, *dialogue))
    write_rows(args.output / "terminal_eval.jsonl", (vars(task) for task in terminal_cases(319, 36)))
    write_rows(args.output / "dialogue_eval.jsonl", conversation_cases(419, 24, EVAL_LABELS))


if __name__ == "__main__":
    main()
