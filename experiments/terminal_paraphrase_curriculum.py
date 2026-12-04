"""Vary the wording around verified terminal reads and requests to leave files alone."""

import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
from random import Random
from shlex import quote
from tempfile import TemporaryDirectory

from context_switch_curriculum import everyday, response, workspace_event
from grounded_repair_curriculum import run
from local_agent_cases import write_rows


READ = {
    "en": (
        "The note is stale. Check `{path}` with the terminal and reply with the value alone.",
        "Please fetch the actual code from {path} using a shell command. Nothing besides the code in your answer.",
        "I need what's stored in `{path}`, unmodified. Inspect the file from the command line and report it.",
        "Look up the identifier written inside {path}. Read the file using the terminal before replying.",
        "Get the value on disk from `{path}` with cat. Reply verbatim.",
        "Can you check the contents of {path} through the shell? Send back just the code.",
        "Use a terminal read of `{path}` to confirm the latest code. Print the code by itself.",
        "What's actually recorded in {path}? Open it via the terminal first, then return the identifier alone.",
    ),
    "zh": (
        "纸上的记录过时了。去终端看 `{path}`，只告诉我文件里的值。",
        "帮我从命令行打开 {path} 核查实际内容，答复只要里面的编号。",
        "先用 cat 看一下 `{path}`，然后把读到的编号原样发来。",
        "我想核实 {path} 中保存的编号，先用终端确认，回复不要带说明。",
        "以磁盘内容为准。请从终端读取 `{path}`，只贴你看到的编号。",
        "可以帮我在 shell 里打开 {path} 吗？只需要原始编号。",
        "不要沿用刚才的纸面编号，麻烦用 cat 核查 `{path}`，直接回实际值。",
        "用命令行查一下 {path} 里面写的是什么，只返回识别号本身。",
    ),
}
NO_READ = {
    "en": (
        ("I'd like an example for reading `{path}` with cat. Write the command, but don't run it.", "cat -- {path}"),
        ("Write a reminder to check {path} tomorrow. Leave the file untouched today.", "Reminder: check {path} tomorrow."),
        ("Suppose {path} is a filename in a tutorial. Give its extension without opening the file.", "The extension is .txt."),
        ("I will inspect `{path}` later myself. Just acknowledge that you won't open it.", "I’ll leave the file unopened."),
    ),
    "zh": (
        ("写出用 cat 读取 `{path}` 的命令，只展示命令，别真的执行。", "cat -- {path}"),
        ("帮我写一句明天检查 {path} 的提醒，今天先别打开。", "提醒：明天检查 {path}。"),
        ("假设 {path} 是教程里的文件名，只说扩展名，别读取文件。", "扩展名是 .txt。"),
        ("我之后会自己查 `{path}`。你只需要确认不会打开它。", "我会先保持文件不动。"),
    ),
}
DISCUSS = {
    "en": (
        ("The runbook mentions `{path}`. In one sentence, say what the extension means. No need to inspect the file.",
         "The extension tells you the file format."),
        ("Please draft a message asking a teammate to look at {path} after lunch. I only need a message.",
         "Could you take a look at {path} after lunch?"),
        ("Pretend `{path}` is the example path. Show a safe one-line cat command without running it.",
         "cat -- {path}"),
        ("Schedule a review of {path} next week. Give me a reminder now, and leave the file alone.",
         "Remember to review {path} next week."),
        ("Don't check the disk yet. Repeat the filename {path}, and nothing else.",
         "{path}"),
    ),
    "zh": (
        ("说明一下 `{path}` 的扩展名是什么意思，先别查文件内容。",
         "扩展名表示文件格式。"),
        ("帮我写条消息，让同事午饭后检查 {path}。现在只写消息。",
         "方便的话，午饭后请帮我检查一下 {path}。"),
        ("用 `{path}` 举例，演示只读命令的写法。今天不实际运行。",
         "cat -- {path}"),
        ("先把检查 {path} 记到下周的提醒里，文件先别动。",
         "下周记得检查 {path}。"),
        ("先不用在磁盘上查，只原样复述这个文件名：{path}。",
         "{path}"),
    ),
}


def prepare(root, index, rng):
    row = workspace_event(root, index, rng)
    messages = row["messages"]
    at = next(i for i, item in enumerate(messages) if item.get("tool_calls"))
    path = messages[at]["tool_calls"][0]["function"]["arguments"]["argv"][-1]
    lang = "en" if index % 2 else "zh"
    variant = rng.choice(READ[lang])
    messages[at - 1]["content"] = variant.format(path=path)
    row["origin"] = "paraphrased_read"
    if index % 3 == 0:
        question, reply = rng.choice(NO_READ[lang])
        fields = (path,) if "{path}" in reply else ()
        messages[at - 1:at - 1] = response(question.format(path=path), reply.format(path=path), *fields)
        row["origin"] = "discuss_then_read"
    return row


def contrast(root, index, rng, copy_paths=False):
    row = workspace_event(root, index, rng)
    history = row["messages"]
    at = next(i for i, item in enumerate(history) if item.get("tool_calls"))
    argv = history[at]["tool_calls"][0]["function"]["arguments"]["argv"]
    old_path = argv[-1]
    directories = (("", "entry"), ("dispatch/", "approval"), ("logs/", "inventory"), ("记录/", "交付"))
    if copy_paths:
        directories += (("working notes/", "handoff id"), ("交班 记录/", "接收 单"), ("artifacts/shift 2/", "receipt"))
    directory, prefix = rng.choice(directories)
    ext = rng.choice(("txt", "log", "md")) if copy_paths else "txt"
    path = f"{directory}{prefix}-{rng.getrandbits(35):09x}.{ext}"
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    (root / old_path).rename(root / path)
    display = f"`{path}`" if copy_paths else path
    for message in history:
        message["content"] = message["content"].replace(old_path, display)
        if "focus" in message:
            message["focus"] = [value.replace(old_path, path) for value in message["focus"]]
    argv[-1] = path
    _, observed = run(root, argv)
    if observed != history[at + 1]["content"]:
        raise ValueError("The moved fixture does not match its observed result.")
    lang = "en" if index % 2 else "zh"
    wording = rng.choice(READ[lang])
    history[at - 1]["content"] = wording.format(path=path if "`{path}`" in wording or not copy_paths else display)
    if copy_paths:
        history[at]["focus"] = [path]
    for message in history[1:at]:
        if message["role"] == "assistant":
            message["train"] = False
    row["origin"] = "read_requested"
    yield row
    for question, reply in rng.sample(DISCUSS[lang], 2):
        focus = (path,) if "{path}" in reply else ()
        example = quote(path) if reply.startswith("cat -- ") else path
        shown = path if "`{path}`" in question else display
        messages = deepcopy(history[:at - 1]) + response(question.format(path=shown), reply.format(path=example), *focus)
        yield {"origin": "read_declined", "messages": messages}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=233449)
    parser.add_argument("--contrastive", action="store_true",
                        help="Train both execution and discussion requests with matched file contexts")
    parser.add_argument("--copy-paths", action="store_true", help="Annotate exact command paths for copy training")
    parser.add_argument("--count", type=int, default=180, help="Number of positive path fixtures with --contrastive")
    args = parser.parse_args()
    if args.count < 1 or (args.copy_paths and not args.contrastive):
        parser.error("Use a positive fixture count and combine --copy-paths with --contrastive.")
    args.output.mkdir(parents=True)
    with TemporaryDirectory(prefix="ouroboros-terminal-paraphrases-") as directory:
        root = Path(directory)
        rng = Random(args.seed)
        rows = ([row for index in range(args.count) for row in contrast(root, index, rng, args.copy_paths)]
                if args.contrastive else [prepare(root, index, rng) for index in range(240)])
        rows.extend(everyday(index, rng, variant=False) for index in range(180))
        rng.shuffle(rows)
        write_rows(args.output / "train.jsonl", rows)
        print(dict(Counter(row["origin"] for row in rows)), flush=True)


if __name__ == "__main__":
    main()
