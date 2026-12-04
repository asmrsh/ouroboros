"""Blend reviewed human dialogue with factual, bilingual conversation exercises."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random

from agent_workflow_curriculum import dialogue
from everyday_dialogue_preferences import examples as everyday
from local_agent_cases import SYSTEM, user_history, write_rows


def row(prompt, answer, origin):
    return {"origin": origin, "messages": [{"role": "system", "content": SYSTEM},
                                          {"role": "user", "content": prompt},
                                          {"role": "assistant", "content": answer}]}


def short_dialogue(seed, count):
    rng = Random(seed)
    names = ("Hazel", "Edwin", "Lin", "Rosa", "Leo", "Tao", "Anya", "Mina")
    for index in range(count):
        english = bool(index % 2)
        before, after = rng.sample(names, 2)
        family = index // 2 % 6
        hour = f"{rng.randrange(9, 20)}:{rng.choice(('05', '15', '25', '40', '55'))}"
        if family == 0:
            noun = rng.choice(("keys", "headphones", "membership card", "sample notes")) if english else rng.choice(("钥匙", "耳机", "会员卡", "样稿"))
            if english:
                first = row(f"Write a conversational note to {before}: I'll bring the {noun} to the cafe at {hour}.",
                            f"Hey {before}, I’ll bring the {noun} to the cafe at {hour}.", "handoff_revision")
                follow, answer = (f"Reply to {after} instead. Move the handoff to the reception desk, same time. Only the message.",
                                  f"Hi {after}, I’ll bring the {noun} to the reception desk at {hour}.")
            else:
                first = row(f"帮我给{before}写条可以直接发的消息。我会在 {hour} 把{noun}带到咖啡馆。",
                            f"{before}，我会在 {hour} 把{noun}带到咖啡馆。", "handoff_revision")
                follow, answer = (f"收件人换成{after}，交接地点改成接待台，时间不变。只写正文。",
                                  f"{after}，我会在 {hour} 把{noun}带到接待台。")
            first["messages"].extend(({"role": "user", "content": follow}, {"role": "assistant", "content": answer}))
            yield first
        elif family == 1:
            if english:
                prompt = f"{before} wants to know whether the room is available. I haven't called. Give me a brief reply without guessing."
                answer = f"Hi {before}, I haven’t called yet, so I don’t know if the room is available."
            else:
                prompt = f"{before}想知道申请是否已处理，我还没收到通知。写条礼貌的简短回复，不要猜结果。"
                answer = f"{before}，我还没有收到处理结果，暂时不能确认进度。"
            yield row(prompt, answer, "uncertainty")
        elif family == 2:
            count_a, count_b, count_c = rng.randrange(10, 21), rng.randrange(2, 5), rng.randrange(2, 5)
            remaining = count_a - count_b - count_c
            if english:
                initial = row(f"We counted {count_a} spare folders. I gave {count_b} to {before}. Note that in one sentence.",
                              f"We started with {count_a} folders and gave {count_b} to {before}.", "inventory_followup")
                follow = f"{after} will take another {count_c} tomorrow. How many will be left then? Just the result."
                answer = f"We’ll have {remaining} folders left after tomorrow."
            else:
                initial = row(f"库存有 {count_a} 个文件夹，已经给了 {before} {count_b} 个，先记一下。",
                              f"原来有 {count_a} 个文件夹，已给 {before} {count_b} 个。", "inventory_followup")
                follow = f"明天 {after} 再领 {count_c} 个，领完以后还剩多少？直接告诉我结果。"
                answer = f"明天领完后，还剩 {remaining} 个文件夹。"
            initial["messages"].extend(({"role": "user", "content": follow}, {"role": "assistant", "content": answer}))
            yield initial
        elif family == 3:
            stem, suffix, label = rng.choice((("draft", "md", "Markdown"), ("budget", "csv", "spreadsheet"),
                                             ("sketch", "png", "image"), ("outline", "txt", "text")))
            if english:
                prompt = f"For a beginner, explain what .{suffix} at the end of {stem}.{suffix} tells us. No tools."
                answer = f"The .{suffix} is the file extension. It suggests that {stem}.{suffix} is a {label} file."
            else:
                category = {"Markdown": "Markdown 文档", "spreadsheet": "表格数据", "image": "图片", "text": "纯文本"}[label]
                prompt = f"简单解释一下 {stem}.{suffix} 里面的 .{suffix} 是什么，不用查文件。"
                answer = f".{suffix} 是扩展名，通常表示 {stem}.{suffix} 里面存的是{category}。"
            yield row(prompt, answer, "beginner_explanation")
        elif family == 4:
            if english:
                prompt = f"Rewrite in one friendly sentence: {before}, check the booking by {hour}."
                answer = f"Hi {before}, could you check the booking by {hour} when you have a moment?"
            else:
                prompt = f"把“{before}，在 {hour} 前确认预约”改成一句客气的询问。"
                answer = f"{before}，方便在 {hour} 前帮我确认一下预约吗？"
            yield row(prompt, answer, "tone_revision")
        else:
            if english:
                prompt = f"Write just an email subject to {before} asking whether the book order has been shipped."
                answer = "Shipping status of the book order"
            else:
                prompt = f"我想问{before}刚买的演出门票什么时候能取。请只写中文邮件主题。"
                answer = "询问演出门票领取时间"
            yield row(prompt, answer, "subject_only")


def reviewed(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        if item["tokens"] <= 745:
            yield {**item, "origin": "reviewed_human"}


def prepare(rows, withheld_roots=frozenset()):
    seen = set()
    for row in rows:
        prompts = user_history(row)
        if prompts and prompts[0] not in withheld_roots and prompts not in seen:
            seen.add(prompts)
            yield row


def build_split(human_root, split, seed, count, preferences):
    human = list(reviewed(human_root / f"{split}.jsonl"))
    synthetic = list(short_dialogue(seed, count))
    synthetic.extend({**chosen, "origin": "context_exercise"} for chosen, _, _ in everyday(seed + 7, preferences))
    if split == "train":
        synthetic.extend({**item, "origin": "dialogue_demonstration"} for item in dialogue())
    return list(prepare(human + synthetic))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("human", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=233128)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new corpus output directory.")
    dev = build_split(args.human, "dev", args.seed + 2053, 30, 24)
    dev_roots = {user_history(item)[0] for item in dev}
    train_candidates = build_split(args.human, "train", args.seed, 270, 180)
    train = list(prepare(train_candidates, withheld_roots=dev_roots))
    if not train or not dev:
        raise ValueError("Both conversation splits must contain at least one independent history.")

    args.output.mkdir(parents=True)
    summary = {}
    for split, rows in (("train", train), ("dev", dev)):
        write_rows(args.output / f"{split}.jsonl", rows)
        summary[split] = dict(Counter(item["origin"] for item in rows))
    summary["split_deduplication"] = {"key": "normalized initial user prompt",
                                      "train_rows_excluded": len(train_candidates) - len(train)}
    (args.output / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
