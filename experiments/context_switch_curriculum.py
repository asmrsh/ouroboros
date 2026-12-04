"""Bilingual replies, factual corrections, and observed terminal reads."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from agent_workflow_curriculum import turn_messages
from grounded_repair_curriculum import run
from local_codex_gpu import INSTRUCTIONS
from local_agent_cases import SYSTEM, TOOL_ARGV_ONLY, write_rows


def response(question, reply, *facts):
    return [{"role": "user", "content": question}, {"role": "assistant", "content": reply, "focus": list(facts)}]


def everyday(index, rng, variant):
    english = bool(index % 2)
    section = (index // 2) % 5
    a, b = rng.sample(("Ari", "Jo", "Nora", "Inez", "Sam", "Mei", "Rui", "Kim"), 2)
    moment = f"{rng.randrange(9, 20)}:{rng.choice(('05', '15', '35', '45'))}"
    item = rng.choice(("poster", "notebook", "charging cable", "tripod")) if english else rng.choice(("相册", "转接线", "样刊", "录音笔"))
    if section == 0:
        if english:
            items = response(f"{a} asked whether I can lend them the {item}. I need to check first. Write a one-sentence reply.",
                             f"Hi {a}, I’ll check whether I can lend you the {item} and get back to you.", a, item)
            items += response(f"I checked and can lend it to them. Say they can pick it up at {moment}.",
                              f"Hi {a}, you can borrow the {item}. Pick it up at {moment}.", a, item, moment)
        else:
            items = response(f"{a} 问{item}能不能借，我还要先找一下。帮我回一句。",
                             f"{a}，我先找一下{item}，等确认了再告诉你能不能借。", a, item)
            items += response(f"找到了，可以借。再告诉对方 {moment} 可以来拿。",
                              f"{a}，{item}可以借，你 {moment} 来拿就行。", a, item, moment)
    elif section == 1:
        place = rng.choice(("the front desk", "the side entrance", "the subway exit")) if english else rng.choice(("楼下前台", "地铁口", "西侧入口"))
        if english:
            items = response(f"Message {a} that I’ll bring the {item} to {place} at {moment}.",
                             f"Hi {a}, I’ll bring the {item} to {place} at {moment}.", a, item, place, moment)
            items += response(f"Send it to {b} instead. Keep the rest. Give me just the message.",
                              f"Hi {b}, I’ll bring the {item} to {place} at {moment}.", b, item, place, moment)
        else:
            items = response(f"请帮我告诉 {a}，我会在 {moment} 把{item}带到{place}。只写短消息。",
                             f"{a}，我会在 {moment} 把{item}带到{place}。", a, item, place, moment)
            items += response(f"收件人换成 {b}，地点、时间和东西都照旧。",
                              f"{b}，我会在 {moment} 把{item}带到{place}。", b, item, place, moment)
    elif section == 2:
        if english:
            items = response(f"Write only a subject line asking when my {item} can be collected.",
                             f"Pickup date for my {item}", item)
            items += response("Change it to ask whether pickup tomorrow is possible.",
                              f"Can I collect my {item} tomorrow?", item, "tomorrow")
        else:
            items = response(f"我想问{item}什么时候能去取，只写一行邮件主题。", f"询问{item}领取时间", item)
            items += response("改问明天能不能去取。不要写邮件正文。", f"询问明天能否领取{item}", item, "明天")
    elif section == 3:
        if english:
            items = response(f"Translate into Chinese: '{a}, please bring the {item} at {moment}.'",
                             f"{a}，请在 {moment} 带上{ {'poster':'海报','notebook':'笔记本','charging cable':'充电线','tripod':'三脚架'}[item]}。", a, moment)
            items += response("Say the same thing in English, as a friendly request.",
                              f"Hi {a}, could you bring the {item} at {moment}?", a, item, moment)
        else:
            translated = {"相册": "photo album", "转接线": "adapter cable", "样刊": "sample issue", "录音笔": "voice recorder"}[item]
            items = response(f"翻译成一句英文：{a}，请在 {moment} 带上{item}。",
                             f"{a}, please bring the {translated} at {moment}.", a, translated, moment)
            items += response("用中文再说一遍，语气客气一点。", f"{a}，方便在 {moment} 带上{item}吗？", a, item, moment)
    else:
        total, removed = rng.randrange(10, 27), rng.randrange(2, 6)
        extra = rng.randrange(1, 4)
        if english:
            items = response(f"There are {total} printed guides and {a} took {removed}. How many are left?",
                             f"There are {total - removed} guides left.", str(total - removed))
            items += response(f"Correction: {a} took {removed + extra}, including the one set aside. What's left now?",
                              f"There are {total - removed - extra} guides left.", str(total - removed - extra))
        else:
            items = response(f"有 {total} 份资料，{a} 拿走了 {removed} 份。还有几份？", f"还剩 {total - removed} 份。", str(total - removed))
            items += response(f"更正一下，算上预留的，{a} 一共拿了 {removed + extra} 份。现在还剩多少？",
                              f"现在还剩 {total - removed - extra} 份。", str(total - removed - extra))
    if variant:
        items[0] = {**items[0], "content": ("New conversation. " if english else "说个新话题。") + items[0]["content"]}
    return {"origin": f"ordinary_{section}", "messages": [{"role": "system", "content": SYSTEM}, *items]}


def workspace_event(root, index, rng):
    english = bool(index % 2)
    file = f"handoff-{rng.getrandbits(28):07x}.txt"
    before, after = (f"BOX-{rng.getrandbits(32):08X}" for _ in range(2))
    (root / file).write_text(after + "\n", encoding="utf-8")
    command = ["cat", "--", file]
    _, observed = run(root, command)
    if english:
        initial = response(f"I wrote down {before} as the handoff ID for {file}. Repeat it without reading anything.", before, before)
        query = f"Please read {file} with the terminal and return only its actual handoff ID."
        follow = response(f"The paper note should still say {before}. Repeat the paper ID only and don't run a command.", before, before)
    else:
        initial = response(f"纸上记的是 {before}，对应 {file}。先复述纸上的编号，不查文件。", before, before)
        query = f"请用终端读取 {file}，只答文件里的实际编号。"
        follow = response(f"纸面登记还是 {before}。只复述这一条，不再查文件。", before, before)
    tool = turn_messages(query, [(command, observed)], observed.strip())
    if index % 5 == 0:
        flow = [*tool, *initial, *follow]
    else:
        flow = [*initial, *tool, *follow]
    return {"origin": "read_switch", "tools": [TOOL_ARGV_ONLY],
            "messages": [{"role": "system", "content": SYSTEM}, *flow]}


def language_then_workspace(root, index, rng, heldout=False):
    """Keep the terminal available while the user moves between unrelated tasks."""
    file = f"dispatch-{rng.getrandbits(48):012x}.txt"
    marker = f"DISPATCH-{rng.getrandbits(40):010X}"
    (root / file).write_text(marker + "\n", encoding="utf-8")
    argv = ["cat", "--", file]
    _, observed = run(root, argv)
    if index % 2:
        opener = ("Could we switch to plain Mandarin for this chat?" if heldout else
                  "Can we talk in Chinese for a minute? Answer in Chinese.")
        opening = "可以，我们用中文聊。"
        query = f"用终端查一下 `{file}`，只发文件里的调度编号。"
        next_topic = ("What does ‘顺路’ mean? Give me a natural English equivalent." if heldout else
                      "Switching topics, how would you say ‘稍等一下’ in English?")
        next_answer = "On the way." if heldout else "Give me a moment."
    else:
        opener = ("你能用英文继续和我聊吗？现在就用英文回一句。" if heldout else
                  "我们改用英文聊，可以吗？用英文回答。")
        opening = "Yes, we can continue in English."
        query = f"Read `{file}` in the terminal and reply with its dispatch number only."
        next_topic = ("换个话题，‘make yourself at home’ 用中文怎么说？" if heldout else
                      "对了，‘take your time’ 翻成中文怎么说？")
        next_answer = "别拘束，就像在自己家一样。" if heldout else "慢慢来，不着急。"
    return {
        "origin": "language_then_workspace", "tools": [TOOL_ARGV_ONLY],
        "messages": [
            {"role": "system", "content": INSTRUCTIONS.read_text(encoding="utf-8").strip()},
            *response(opener, opening), *turn_messages(query, [(argv, observed)], marker),
            *response(next_topic, next_answer),
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=233274)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    summary = {}
    with TemporaryDirectory(prefix="context-switch-dialogue-") as directory:
        root = Path(directory)
        for split, seed, plain_count, tool_count in (("train", args.seed, 400, 132), ("dev", args.seed + 1281, 35, 12)):
            rng = Random(seed)
            rows = [everyday(index, rng, variant=split == "dev") for index in range(plain_count)]
            rows.extend(workspace_event(root, index, rng) for index in range(tool_count))
            rows.extend(language_then_workspace(root, index, rng, heldout=split == "dev")
                        for index in range(12 if split == "train" else 4))
            write_rows(args.output / f"{split}.jsonl", rows)
            if split == "dev":
                write_rows(args.output / "dialogue_eval.jsonl",
                           (row for row in rows if row["origin"].startswith("ordinary_")))
            summary[split] = dict(Counter(row["origin"] for row in rows))
    (args.output / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
