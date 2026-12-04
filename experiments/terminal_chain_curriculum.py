"""Capture terminal chains and matching requests that should stop after one read."""

import argparse
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from agent_workflow_curriculum import transcript
from codex_preamble_curriculum import make_preamble
from grounded_repair_curriculum import run
from local_agent_cases import TOOL_ARGV_ONLY, write_rows


TRAIN_PROMPTS = (
    ("Read `{}` to get a filename. Open the file it names and give only its contents.",
     "Read `{}` and give only its first line. The line might look like a filename. Do not open it."),
    ("用终端读取 `{}`。那一行指向另一个文件，继续读那个文件，只回复最终结果。",
     "用终端读取 `{}`，原样返回读到的一行。就算它是路径，也只要第一步。"),
    ("The index is in `{}`. Follow its single entry with a second terminal read and return the value it contains.",
     "Use the terminal to show the single entry in `{}`. Return the entry itself."),
    ("先看 `{}` 里写的是哪个文件，接着把那个文件读出来。回复只写第二份文件的内容。",
     "把 `{}` 里面那行路径抄给我，别继续查。只写路径。"),
)

DEV_PROMPTS = (
    ("Find the receipt via `{}`. The first read tells you where the receipt is stored. Respond with the receipt only.",
     "What location does `{}` list? Check it and copy the location exactly."),
    ("回执放在什么位置要先查 `{}` 才知道。找到位置后，再从那个文件取回执号发我。",
     "帮我确认 `{}` 上面写的是哪个位置。给我那行原文即可。"),
)
PREFERENCE_PROMPTS = (
    ("The pointer lives in `{}`. Retrieve the actual receipt it leads to and give me the receipt alone.",
     "What is the pointer recorded by `{}`? Show the pointer itself verbatim."),
    ("回执编号不直接写在 `{}` 里。请用终端按它给出的线索找到编号，只回复编号。",
     "核对 `{}` 登记的文件名，只复述这一行原文，不查文件本身。"),
    ("Check `{}` to locate the receipt. I need the value stored at that location, with nothing else in the answer.",
     "I only need the location as written in `{}`. Read that file with the terminal and quote its only line."),
    ("先从 `{}` 确认去哪里拿回执，再用终端取得回执。只写拿到的值。",
     "用终端确认 `{}` 列的是哪一个文件，把列出的文字原样回复即可。"),
    ("The contents of `{}` are a reference. Resolve the reference in the terminal and tell me the referenced file's value.",
     "Use the terminal to check what `{}` says. Stop after reporting its line, including spaces."),
    ("需要查的是 `{}` 所指向文件里的值，先用终端查路径，再取得那个值。",
     "向我报告 `{}` 写的路径，保留所有字和空格。只以它本身的内容为准。"),
)
COUNT_PROMPTS = (
    "Use `{}` to locate the source file. Use the terminal to count its lines. Return only the count.",
    "从 `{}` 查到源文件，再用终端数源文件有多少行，回复只写数字。",
)
RECOVERY_PROMPTS = (
    "Find the filename recorded in `{}`, run wc -l on that file, and give me the line count.",
    "用终端按 `{}` 记下的完整位置找到文件，只告诉我那个文件的行数。",
    "Get the record number from the file listed by `{}`. Return just the record number.",
    "先查看 `{}` 登记的路径，再从路径指向的文件读出编号，只回复编号。",
)
RECOVERY_DEV_PROMPTS = (
    "The report is elsewhere. Resolve the address from `{}` and tell me how many lines are in that report.",
    "要统计的是索引 `{}` 指向的文档。用 wc -l 获取数字，只回数字。",
    "Retrieve the identifier stored at the address given by `{}`. I only need the identifier.",
    "请根据 `{}` 的线索找到保存编号的文件，然后把编号原样发给我。",
)


def rejected_call(argv):
    return {"tool_calls": [{"function": {"name": "exec_command", "arguments": {"argv": argv}}}]}


def capture(root, name):
    argv = ["cat", "--", name]
    _, output = run(root, argv)
    return argv, output


def cases(root, rng, prompts, count, contextual=False, preferences=False):
    for index in range(count):
        kind = index % len(prompts)
        suffix = f"{rng.getrandbits(40):010x}"
        folder = root / suffix
        folder.mkdir()
        index_name = (f"route-{suffix}.txt", f"map {suffix}.txt", f"登记簿-{suffix}.txt")[index % 3]
        target_name = (f"results {suffix}.txt", f"审查 {suffix}.dat", f"entry-{suffix}.txt")[index % 3]
        if preferences:
            target_name = f"{rng.choice(('交接记录', '已确认', '签收结果', '凭证目录', 'signed receipt', 'audited data'))} {suffix}.txt"
        value = f"NOTICE-{rng.getrandbits(48):012X}"
        count_target = preferences and index % 5 == 4
        line_count = rng.randrange(2, 8) if count_target else 1
        (folder / index_name).write_text(target_name + "\n", encoding="utf-8")
        (folder / target_name).write_text((value + "\n") * line_count, encoding="utf-8")
        first = capture(folder, index_name)
        assert first[1] == target_name + "\n"
        follow, stop = prompts[kind]
        if count_target:
            follow = COUNT_PROMPTS[(index // 5) % 2]
            argv = ["wc", "-l", "--", target_name]
            _, output = run(folder, argv)
            assert int(output.split(maxsplit=1)[0]) == line_count
            second, answer = (argv, output), str(line_count)
        else:
            second, answer = capture(folder, target_name), value
            assert second[1] == value + "\n"
        pair = (
            {**transcript(follow.format(index_name), [first, second], answer), "source": "follow_receipt"},
            {**transcript(stop.format(index_name), [first], target_name), "source": "report_receipt"},
        )
        if contextual:
            environment = make_preamble(rng, rng.choice((4, 8, 12)))
            reference = f"@/tmp/coding-workspace-{suffix}/operator-notes.md"
            for row in pair:
                row["messages"].insert(1, {"role": "developer", "content": "The current workspace is read-only."})
                row["messages"].insert(2, {"role": "user", "content": environment + "\n" + reference})
                next(message for message in row["messages"] if message.get("tool_calls"))["train"] = False
        if preferences:
            shortened_path = target_name.rsplit(" ", 1)[-1]
            actions = pair[0]["messages"]
            receipt = next(i for i, message in enumerate(actions) if message["role"] == "tool")
            actions[receipt + 1]["rejected"] = ({"content": target_name} if index % 2
                                                 else rejected_call([*second[0][:-1], shortened_path]))
            actions[-1]["rejected"] = {"content": target_name}
            pair[1]["messages"][-1]["rejected"] = (rejected_call(second[0]) if index % 2
                                                     else {"content": shortened_path})
        yield from pair


def recovery_cases(root, rng, names, prompts, count):
    for index in range(count):
        kind = index % len(prompts)
        suffix = f"{rng.getrandbits(32):08x}"
        folder = root / suffix
        folder.mkdir()
        first_name = f"index {suffix}.txt"
        short_name = f"{rng.choice(('weekly report', 'records', '会议纪要'))}.txt"
        target_name = f"{rng.choice(names)} {short_name}"
        if index % 3 == 0:
            (folder / "reports").mkdir()
            target_name = f"reports/{target_name}"
        line_count = rng.randrange(2, 10)
        value = f"RECORD-{rng.getrandbits(48):012X}"
        (folder / first_name).write_text(target_name + "\n", encoding="utf-8")
        (folder / target_name).write_text((value + "\n") * (line_count if kind < 2 else 1), encoding="utf-8")
        first = capture(folder, first_name)
        operation = ["wc", "-l"] if kind < 2 else ["cat"]
        locator_counted = kind < 2 and (index // len(prompts)) % 2 == 1
        wrong_argv = [*operation, "--", first_name if locator_counted else short_name]
        _, wrong_output = run(folder, wrong_argv, expected_code=0 if locator_counted else 1)
        correct_argv = [*operation, "--", target_name]
        _, output = run(folder, correct_argv)
        answer = str(line_count) if kind < 2 else value
        assert first[1].strip() == target_name and output.split()[0] == answer
        row = transcript(prompts[kind].format(first_name), [first, (wrong_argv, wrong_output), (correct_argv, output)],
                         answer)
        row["source"] = "recover_count" if kind < 2 else "recover_read"
        calls = [message for message in row["messages"] if message.get("tool_calls")]
        for call in calls[:-1]:
            call["train"] = False
        calls[-1]["rejected"] = ({"content": wrong_output.split()[0]} if locator_counted
                                 else rejected_call(wrong_argv))
        yield row


def load(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--codex-context", action="store_true",
                        help="Add paired workspace context and supervise the reply following the receipt")
    parser.add_argument("--counterfactuals", action="store_true",
                        help="Add rejected decisions and verified line-count continuations")
    parser.add_argument("--recover-receipts", action="store_true",
                        help="Train on recovering the complete terminal path after an actual failed command")
    args = parser.parse_args()
    if args.counterfactuals and not args.codex_context:
        parser.error("--counterfactuals requires --codex-context.")
    if args.recover_receipts and not args.counterfactuals:
        parser.error("--recover-receipts requires --counterfactuals.")
    rng = Random(97426 if args.counterfactuals else 84031)
    replay = load(args.replay / "train.jsonl")
    tool_rows = [row for row in replay if row.get("tools")]
    dialogue_rows = [row for row in replay if not row.get("tools")]
    if args.codex_context:
        tool_rows = [row for row in tool_rows if all(call["function"]["name"] == "exec_command"
                     for message in row["messages"] for call in message.get("tool_calls", []))]
        dialogue_rows = [row for row in replay if not any(message.get("tool_calls") for message in row["messages"])]
    with TemporaryDirectory(prefix="ouroboros-terminal-chain-") as directory:
        root = Path(directory)
        prompts = PREFERENCE_PROMPTS if args.counterfactuals else TRAIN_PROMPTS
        train = list(cases(root, rng, prompts, 48 if args.counterfactuals else (40 if args.codex_context else 24),
                           args.codex_context, args.counterfactuals))
        dev = list(cases(root, Random(75623 if args.counterfactuals else 51367), DEV_PROMPTS, 8,
                         args.codex_context, args.counterfactuals))
        if args.recover_receipts:
            train.extend(recovery_cases(root, Random(946107), ("逐项复核", "交接确认", "signed backup", "旧档案"),
                                        RECOVERY_PROMPTS, 32))
            dev.extend(recovery_cases(root, Random(432761), ("已归档", "季度核对", "agency archive", "现场登记"),
                                      RECOVERY_DEV_PROMPTS, 8))
    train.extend(rng.sample(tool_rows, 16))
    dialogue_replay = rng.sample(dialogue_rows, 30 if args.counterfactuals else (24 if args.codex_context else 16))
    if args.codex_context:
        for row in dialogue_replay[::2]:
            row["tools"] = [TOOL_ARGV_ONLY]
    train.extend(dialogue_replay)
    rng.shuffle(train)
    args.output.mkdir()
    write_rows(args.output / "train.jsonl", train)
    write_rows(args.output / "tool_dev.jsonl", dev)
    write_rows(args.output / "dialogue_eval.jsonl", load(args.replay / "dialogue_eval.jsonl"))


if __name__ == "__main__":
    main()
