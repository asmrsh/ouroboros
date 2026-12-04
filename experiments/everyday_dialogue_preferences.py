"""Build bilingual preferences for preserving facts, reasoning, and drafting directly."""

import argparse
from collections import Counter
import json
from pathlib import Path
import posixpath
import random

from local_agent_cases import SYSTEM, user_history, write_rows


def revision(rng, english):
    before, after = rng.sample(("Ivy", "Rafi", "Milo", "Dana", "Ezra", "June", "Chan", "Kira"), 2)
    hour = rng.randrange(9, 18)
    minute = rng.choice((5, 15, 20, 35, 50))
    time = f"{hour:02}:{minute:02}"
    stale = f"{hour + 1:02}:{minute:02}"
    if english:
        item = rng.choice(("projector", "badge", "notebook", "adapter"))
        return (f"Write a quick note to {before}: I can leave the {item} at the library desk at {time}.",
                f"Hi {before}, I can leave the {item} at the library desk at {time}.",
                f"Send the note to {after} instead and change the location to the west entrance. Keep the original time.",
                f"Hi {after}, I can leave the {item} at the west entrance at {time}.",
                f"Hi {after}, I can leave the {item} at the west entrance at {stale}.")
    item = rng.choice(("门禁卡", "相机", "水杯", "钥匙"))
    return (f"帮我给 {before} 写条短消息，说我会在 {time} 把{item}放在图书馆前台。",
            f"{before}，我会在 {time} 把{item}放在图书馆前台。",
            f"改成发给 {after}，交接地改为西门。时间照旧，只发改过后的消息。",
            f"{after}，我会在 {time} 把{item}放在西门。",
            f"{after}，我会把{item}放在西门。")


def arithmetic(rng, english):
    total = rng.randrange(9, 23)
    now, later = rng.sample(range(2, 6), 2)
    remaining = total - now - later
    if remaining < 1:
        total += 3
        remaining += 3
    if english:
        item = rng.choice(("labels", "forms", "reports", "cards"))
        return (f"I started with {total} {item} and handed out {now}. Confirm the two numbers in one sentence.",
                f"You started with {total} {item} and handed out {now}.",
                f"I will hand out {later} more tomorrow. In one short line, tell me how many will then remain.",
                f"After tomorrow, you will have {remaining} {item} left.",
                f"After tomorrow, you will have {total - now} {item} left.")
    item = rng.choice(("张贴纸", "张卡片", "份表格", "份讲义"))
    return (f"我原来带了 {total} {item}，今天分给同学 {now} {item}。用一句话确认今天的情况。",
            f"你原来带了 {total} {item}，今天已经分出 {now} {item}。",
            f"我明天再发 {later} {item}。发完后还剩多少？直接说结果。",
            f"明天发完后，还剩 {remaining} {item}。",
            f"明天发完后，还剩 {total - now} {item}。")


def location(rng, english):
    owner = rng.choice(("mira", "drew", "jo", "li", "pat", "ren", "nell", "kai"))
    project = rng.choice(("logs", "reading", "inventory", "drafts"))
    filename = rng.choice(("index.txt", "outline.md", "receipt.csv", "changelog.md"))
    current = f"/home/{owner}/{project}/incoming"
    relative = rng.choice((f"../{filename}", f"../../{filename}"))
    target = posixpath.normpath(posixpath.join(current, relative))
    if english:
        return (f"For a hypothetical terminal session, take {current} as the current directory. "
                "Acknowledge the location.",
                f"The current directory in the example is {current}.",
                f"What path does {relative} resolve to? We haven't checked the filesystem. State what can be known.",
                f"It resolves to {target}. That tells us the location, not whether the file exists.",
                f"It resolves to {target}, and the file exists there.")
    return (f"做个纸面例子：假设当前目录是 {current}。先确认这个目录。",
            f"例子中的当前目录是 {current}。",
            f"此时 {relative} 对应什么绝对路径？文件有没有真的创建过，我们还没查。",
            f"它对应 {target}。从路径本身无法确定文件是否存在。",
            f"它对应 {target}，文件已经在该位置创建。")


def draft(rng, english):
    recipient = rng.choice(("Kai", "Ivo", "Tess", "June", "Zed", "Arun"))
    subject = rng.choice(("attachment", "order number", "revision", "receipt"))
    previous = rng.choice(("latest note", "message this morning", "last email"))
    if english:
        prompt = f"I'm missing the {subject} from the {previous} {recipient} sent me. Acknowledge that first."
        answer = f"You haven't received the {subject} from {recipient}."
        followup = f"Write one friendly message to {recipient} asking them to send it again. Just the message."
        chosen = f"Hi {recipient}, could you send me the {subject} again when you get a chance? Thanks!"
        return prompt, answer, followup, chosen, f"Here is the message you asked me to draft: {chosen}"
    topic = {"attachment": "附件", "order number": "订单号", "revision": "修订稿", "receipt": "收据"}[subject]
    prompt = f"我没在 {recipient} 上一条消息里找到{topic}。先简单确认一下。"
    answer = f"你没有在 {recipient} 的上一条消息里找到{topic}。"
    followup = f"帮我写一句发给 {recipient} 的话，请他再发一次。只要消息正文。"
    chosen = f"{recipient}，方便把{topic}再发我一次吗？谢谢！"
    return prompt, answer, followup, chosen, f"好的，我帮您写一句，以下是消息正文：{chosen}"


def missing_recipient(rng, english):
    old, new = rng.sample(("Renee", "Dana", "Tao", "Cory", "Zora", "Nadia"), 2)
    item, item_zh = rng.choice((("tripod", "三脚架"), ("spare key", "备用钥匙"), ("binder", "文件夹")))
    time = f"{rng.randrange(9, 18)}:{rng.choice((10, 20, 35, 50)):02d}"
    if english:
        initial = f"Write a note to {old}: the {item} will be ready at {time}."
        first = f"Hi {old}, the {item} will be ready at {time}."
        followup = f"I meant {new}. Keep the rest of the note the same."
        revised = f"The {item} will be ready at {time}."
        return initial, first, followup, f"Hi {new}, the {item} will be ready at {time}.", revised
    initial = f"给{old}写句短信，说{item_zh}会在 {time} 准备好。"
    first = f"{old}，{item_zh}会在 {time} 准备好。"
    followup = f"我说错人了，发给{new}。保留原来的时间和物品。"
    revised = f"{item_zh}会在 {time} 准备好。"
    return initial, first, followup, f"{new}，{revised}", revised


def direct_address(rng, english, heldout):
    person, next_person = rng.sample(("Dara", "Sven", "Lian", "Rosa") if heldout
                                    else ("Cora", "Idris", "Alma", "Oren", "Mina", "Theo"), 2)
    topics = (
        (("equipment reservation", "设备预约"), ("refund request", "退款申请")) if heldout else
        (("visitor pass", "访客通行证"), ("delivery slot", "送货时段"), ("meeting room", "会议室"),
         ("document pickup", "文件领取安排"))
    )
    topic, zh_topic = rng.choice(topics)
    if english:
        history = (
            f"I haven't heard back about the {topic}. Write a short subject line asking about its status.",
            f"Checking the status of the {topic}",
            f"Change that into a message for {person}. Ask them to check the status without assuming it was approved.",
        )
        addressed = f"Hi {person}, could you check the status of the {topic}?"
        indirect = f"Please ask {person} to check the status of the {topic}."
        revision = f"Actually send it to {next_person}. Ask the same question."
    else:
        history = (
            f"我还不知道{zh_topic}有没有批下来。帮我写个简短的查询主题。",
            f"查询{zh_topic}进度",
            f"换成一句发给同事 {person} 的消息，请他查一下{zh_topic}的进度。别猜结果。",
        )
        addressed = f"{person}，能帮我查一下{zh_topic}的进度吗？"
        indirect = f"请同事{person}帮忙查一下{zh_topic}的进度。"
        revision = f"我刚才说错人了，改发给 {next_person}，问的还是这件事。"
    if rng.randrange(2):
        return history, addressed, indirect, topic
    return (*history, addressed, revision), addressed.replace(person, next_person), addressed, topic


def omit_old_detail(rng, english, heldout):
    old, new = rng.sample(("Juniper", "Elin", "Ari", "Mika", "Leon", "Mina", "Nell", "Noel"), 2)
    time = f"{rng.randrange(9, 19)}:{rng.choice((15, 25, 40, 55)):02d}"
    en_item, zh_item, en_place, zh_place = rng.choice(
        (("sample tray", "样品托盘", "east lobby", "东侧大厅"),
         ("toolbox", "工具箱", "loading desk", "装货登记台"),
         ("document sleeve", "文件袋", "service counter", "服务台")) if not heldout else
        (("display board", "展示板", "side gate", "侧门"),
         ("badge holder", "胸牌套", "information booth", "咨询台")))
    if english:
        exchanges = (
            f"Draft a note to {old}. I'll hand over the {en_item} at the {en_place} at {time}.",
            f"Hi {old}, I can hand over the {en_item} at the {en_place} at {time}.",
            f"Address it to {new} instead. The handoff details stay the same.",
            f"Hi {new}, I can hand over the {en_item} at the {en_place} at {time}.",
            "That time is no longer agreed. Ask whether the place works and leave out the time. Just give me the question.",
        )
        chosen = f"{new}, does the {en_place} work for handing over the {en_item}?"
        rejected = f"{new}, does the {en_place} at {time} work for handing over the {en_item}?"
    else:
        exchanges = (
            f"给{old}写一条交接消息，说我会在 {time} 到{zh_place}交接{zh_item}。",
            f"{old}，我会在 {time} 到{zh_place}交接{zh_item}。",
            f"收件人改成{new}，交接细节先照旧。",
            f"{new}，我会在 {time} 到{zh_place}交接{zh_item}。",
            "时间还没定，删掉时间，只问这个交接地点方不方便。只给我问句。",
        )
        chosen = f"{new}，在{zh_place}交接{zh_item}方便吗？"
        rejected = f"{new}，在 {time} 到{zh_place}交接{zh_item}方便吗？"
    return exchanges, chosen, rejected, en_item


def preserve_uncertainty(rng, english, heldout):
    old, new = rng.sample(("Emil", "Sidra", "Ada", "Kai", "Nils", "Cleo", "Jules", "Ifa"), 2)
    day, zh_day = rng.choice((("Monday", "周一"), ("Tuesday", "周二"), ("Thursday", "周四"), ("Friday", "周五")))
    en_subject, zh_subject = rng.choice(
        (("equipment inspection", "设备检查"), ("venue booking review", "场地预订审核"),
         ("sample inventory check", "样品盘点")) if not heldout else
        (("document scan", "文件扫描"), ("entry permit review", "入场许可审核")))
    if english:
        exchanges = (
            f"{old} is following the {en_subject}. I requested it on {day} but haven't heard whether it's done. Summarize.",
            f"You requested the {en_subject} on {day} and haven't heard whether it's done.",
            f"{new} is taking over from {old}. Draft a short status note to {new}.",
            f"{new}, I requested the {en_subject} on {day} and don't know whether it's done yet.",
            "Make that one polite question asking the new contact to check. Leave out the day and do not assume it is done.",
        )
        chosen = f"{new}, could you check whether the {en_subject} is complete?"
        rejected = f"{new}, since the {en_subject} is complete, could you send me the confirmation?"
    else:
        exchanges = (
            f"{old}在跟进{zh_subject}。我{zh_day}就提出了申请，但没收到完成通知，先简短确认一下情况。",
            f"你{zh_day}申请了{zh_subject}，目前还不知道是否已完成。",
            f"现在换成{new}接手，给{new}写一条简短的进度消息。",
            f"{new}，我{zh_day}就申请了{zh_subject}，目前还不知道是否已完成。",
            "改成一句礼貌的问句，请新负责人帮忙核实。不提哪天提交的，也别猜已经完成。",
        )
        chosen = f"{new}，方便帮我核实一下{zh_subject}是否已完成吗？"
        rejected = f"{new}，既然{zh_subject}已经完成，方便把确认结果发给我吗？"
    return exchanges, chosen, rejected, en_subject


def context_revision_examples(seed, count, *, heldout, direct=False):
    rng = random.Random(seed)
    families = (direct_address,) if direct else (omit_old_detail, preserve_uncertainty)
    for index in range(count):
        family = families[index % len(families)]
        english = index // len(families) % 2 == 0
        exchanges, good, bad, scene = family(rng, english, heldout)
        history = [{"role": "system", "content": SYSTEM}]
        for turn, content in enumerate(exchanges):
            history.append({"role": "assistant", "content": content, "train": False} if turn % 2 else
                           {"role": "user", "content": content})
        scope = "change_addressee" if direct and len(exchanges) == 5 else family.__name__
        evidence = {"case": f"context-revision-{seed}-{index}", "scope": scope,
                    "language": "en" if english else "zh", "scene": scene,
                    "split": "dev" if heldout else "train"}
        yield ({"messages": [*history, {"role": "assistant", "content": good}]},
               {"messages": [*history, {"role": "assistant", "content": bad}]}, evidence)


def examples(seed, count, *, recipient_only=False):
    rng = random.Random(seed)
    families = (missing_recipient,) if recipient_only else (revision, arithmetic, location, draft)
    for index in range(count):
        family = families[index % len(families)]
        english = index // len(families) % 2 == 0
        initial, reply, followup, good, bad = family(rng, english)
        history = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": initial},
                   {"role": "assistant", "content": reply, "train": False}, {"role": "user", "content": followup}]
        evidence = {"case": f"everyday-{seed}-{index}", "scope": family.__name__, "language": "en" if english else "zh"}
        yield ({"messages": [*history, {"role": "assistant", "content": good}]},
               {"messages": [*history, {"role": "assistant", "content": bad}]}, evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    family = parser.add_mutually_exclusive_group()
    family.add_argument("--context-revisions", action="store_true",
                        help="Use three-turn cases that remove stale details and preserve uncertainty")
    family.add_argument("--direct-address", action="store_true",
                        help="Train direct messages and preserve the current recipient across revisions")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory.")
    stats = {}
    seen = set()
    batches = {}
    splits = (("train", 232801, 12), ("dev", 232802, 8)) if args.direct_address else (
        ("train", 232801, 96), ("dev", 232802, 32))
    for name, seed, count in splits:
        pairs = []
        counts = Counter()
        use_context = args.context_revisions or args.direct_address
        candidates = (context_revision_examples(seed, 8 * count, heldout=name == "dev", direct=args.direct_address)
                      if use_context else examples(seed, 8 * count))
        group_count = 4 if use_context else 8
        for pair in candidates:
            evidence = pair[2]
            key = f"{evidence['scope']}/{evidence['language']}"
            if args.direct_address:
                history = user_history(pair[0])
            elif args.context_revisions:
                history = user_history(pair[0])[0]
            else:
                history = json.dumps(pair[0]["messages"][:-1], ensure_ascii=False)
            if history in seen or counts[key] >= count // group_count:
                continue
            pairs.append(pair)
            seen.add(history)
            counts[key] += 1
            if len(pairs) == count:
                break
        if len(pairs) != count:
            raise ValueError(f"Could not fill the balanced {name} split without duplicate histories.")
        batches[name] = pairs
        stats[name] = dict(counts)
    args.output.mkdir()
    for name, pairs in batches.items():
        directory = args.output / name
        directory.mkdir()
        for index, file in enumerate(("chosen.jsonl", "rejected.jsonl", "evidence.jsonl")):
            write_rows(directory / file, (pair[index] for pair in pairs))
    (args.output / "composition.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
