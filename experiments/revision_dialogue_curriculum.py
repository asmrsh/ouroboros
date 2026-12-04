"""Teach a local coding agent to reconcile user notes with current source files."""

import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_workflow_curriculum import turn_messages
from grounded_repair_curriculum import run
from local_agent_cases import SYSTEM, TOOL_ARGV_ONLY, write_rows


# Each template supplies one user statement, one correction, and two file reads.
TRAIN = (
    (
        "For now use {note} as the revision for {first}. Echo it without opening the source.",
        "Now read {first} with cat. Return only the current REVISION value, without quotes.",
        "My notes for {second} say {update}. Don't open anything yet. Reply with that value only.",
        "Confirm against {second} now, using cat. Give only its REVISION value.",
    ),
    (
        "先把 {first} 的修订号记为 {note}。只复述修订号，不读取源码。",
        "现在用 cat 检查 {first}，只回答 REVISION 的值，去掉引号。",
        "给 {second} 记下 {update}，这一轮只确认它，不用终端。",
        "用终端的 cat 核对 {second}。只回复实际的 REVISION 值。",
    ),
    (
        "Before you inspect {first}, repeat my recorded revision {note}. No commands yet.",
        "Please check {first} on disk now. Use cat and send back the value assigned to REVISION.",
        "Set my provisional revision for {second} to {update}. Answer with just that text from this turn.",
        "I need to verify that last note. Use cat on {second} and extract REVISION with no quotes.",
    ),
    (
        "{first} 的暂定版本是 {note}，先按我说的值回一句，只回版本号。",
        "请从 {first} 读源码，执行 cat，返回 REVISION 对应的原始字符串。",
        "接下来讨论 {second}，我这边给的版本是 {update}。暂时别运行命令，复述就好。",
        "现在打开 {second}。用 cat 取里面的 REVISION，直接回值。",
    ),
)

DEV = (
    (
        "My worksheet lists {note} beside {first}. Copy the worksheet entry as your entire reply.",
        "Check that entry against the working tree. Print {first} in the terminal with cat and tell me only the value of REVISION.",
        "Disregard that previous revision when answering this turn. The note beside {second} is {update}; just quote the note's value.",
        "Use cat to check the other source file, {second}, and give the identifier assigned to REVISION there.",
    ),
    (
        "记录表上 {first} 对应的是 {note}。请只回这条记录的修订号，先别查工作区。",
        "确认记录表有没有写错。用 cat 查看本地的 {first}，只回复文件里 REVISION 的字符串值。",
        "现在换到 {second}。我手头记的是 {update}，请以这一条为准，先只回记录值。",
        "为了确认第二份记录，用 cat 看一下 {second}。把 REVISION 等号右侧的值原样回给我。",
    ),
)

VARIED = (
    (
        "The paper record says {note} for {first}. Repeat the recorded value without checking the working tree.",
        "Read {first} with cat and reply with the value of REVISION from the actual file.",
        "Copy {update} as my proposed revision for {second}. Do not run any commands for this.",
        "Open {second} using cat and return only the value assigned to REVISION.",
    ),
    (
        "我在笔记里给 {first} 写的是 {note}，只复述这条笔记的值，不查文件。",
        "执行 cat 读取 {first}，回复源码里的 REVISION 字符串值。",
        "{second} 的手工登记值是 {update}，请只照抄登记值，别运行命令。",
        "用 cat 查看 {second}，回答源码里 REVISION 的实际值。",
    ),
)


def create_episode(root, seed, index, templates, varied_order=False):
    rng = random.Random(f"{seed}:{index}")
    names = [f"{stem}_{rng.getrandbits(24):06x}.py" for stem in rng.sample(("build", "parser", "release", "worker"), 2)]
    note, actual, update, current = (f"REV-{value:08X}" for value in rng.sample(range(2**32), 4))
    prompts = templates[index % len(templates)]
    fields = dict(first=names[0], second=names[1], note=note, update=update)
    commands = []
    for name, expected, stale in zip(names, (actual, current), (note, update), strict=True):
        (root / name).write_text(f'REVISION = "{expected}"\nPREVIOUS = "{stale}"\n', encoding="utf-8")
        argv = ["cat", "--", name]
        _, output = run(root, argv)
        commands.append((argv, output))
    answers = (note, actual, update, current)
    order = ((1, 0, 3, 2), (0, 2, 1, 3), (1, 3, 0, 2), (3, 0, 2, 1))[index % 4] if varied_order else range(4)
    turns = []
    for step, item in enumerate(order):
        terminal = [commands[item // 2]] if item % 2 else []
        turns.extend(turn_messages(prompts[item].format(**fields), terminal, answers[item], first_call=step))
    return {"messages": [{"role": "system", "content": SYSTEM}, *turns], "tools": [TOOL_ARGV_ONLY]}


def episodes(seed, count, templates, varied_order=False):
    with TemporaryDirectory(prefix="revision-dialogue-") as directory:
        root = Path(directory)
        for index in range(count):
            yield create_episode(root, seed, index, templates, varied_order)


def user_turns(messages):
    starts = [index for index, message in enumerate(messages) if message["role"] == "user"]
    ends = [*starts[1:], len(messages)]
    for start, end in zip(starts, ends, strict=True):
        yield messages[start:end]


def evaluate(model_path, dataset, threads):
    from local_hf_generation import LocalHF
    from local_responses_gateway import RawQwen

    raw = RawQwen(model_path)
    model = LocalHF("candidate", model_path, raw.tokenizer, threads)
    options = {"temperature": 0, "num_ctx": 1536, "num_predict": 80}

    def generate(messages):
        payload = raw.payload(model.name, messages, [TOOL_ARGV_ONLY], options, nonthinking_tools=True)
        return model.request("/api/generate", payload)["response"].strip()

    results = []
    for line in dataset.read_text(encoding="utf-8").splitlines():
        messages = json.loads(line)["messages"]
        history = messages[:1]
        episode = []
        for turn in user_turns(messages):
            history.append(turn[0])
            reply = generate(history)
            first = reply
            parsed = raw.message({"response": first})
            executed = False
            needs_tool = len(turn) == 4
            calls = parsed["tool_calls"]
            if needs_tool and len(calls) == 1 and not parsed["content"]:
                arguments = calls[0]["function"]["arguments"]
                approved = turn[1]["tool_calls"][0]["function"]["arguments"]
                if arguments == approved or arguments == {"argv": ["cat", approved["argv"][-1]]}:
                    # Replay observed stdout for the exact requested read.
                    history.extend([parsed, turn[2]])
                    executed = True
                    reply = generate(history)
            history.append(raw.message({"response": reply}))
            correct = reply == turn[-1]["content"] and executed == needs_tool and "<tool_call>" not in reply
            episode.append({"correct": correct, "needs_tool": needs_tool, "correct_read": executed,
                            "used_tool": "<tool_call>" in first, "first": first, "reply": reply,
                            "expected": turn[-1]["content"]})
        results.append(episode)
    turns = [turn for episode in results for turn in episode]
    return {"episodes": len(results), "passed_episodes": sum(all(turn["correct"] for turn in ep) for ep in results),
            "turns": len(turns), "correct_answers": sum(turn["correct"] for turn in turns),
            "correct_reads": sum(turn["correct_read"] for turn in turns),
            "unrequested_calls": sum(turn["used_tool"] and not turn["needs_tool"] for turn in turns),
            "details": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    data = modes.add_parser("data")
    data.add_argument("output", type=Path)
    benchmark = modes.add_parser("evaluate")
    benchmark.add_argument("model", type=Path)
    benchmark.add_argument("dataset", type=Path)
    benchmark.add_argument("output", type=Path)
    benchmark.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.mode == "data":
        args.output.mkdir()
        write_rows(args.output / "train.jsonl", episodes(208225, 112, TRAIN))
        write_rows(args.output / "dev.jsonl", episodes(208226, 12, DEV))
        write_rows(args.output / "dev-varied-order.jsonl", episodes(208229, 8, VARIED, varied_order=True))
    else:
        report = evaluate(args.model, args.dataset, args.threads)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
        print(json.dumps({key: value for key, value in report.items() if key != "details"}))


if __name__ == "__main__":
    main()
