"""Create factual multi-turn dialogue, including follow-ups on successful reads."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from agent_workflow_curriculum import turn_messages
from context_switch_curriculum import response
from grounded_repair_curriculum import run
from local_agent_cases import SYSTEM, TOOL_ARGV_ONLY, write_rows


ITEMS = (("label printer", "标签机"), ("desk calendar", "台历"), ("glass sample", "玻璃样品"),
         ("audio mixer", "调音台"), ("parcel scale", "包裹秤"), ("spare monitor", "备用显示器"),
         ("trip report", "出差报告"), ("portable lamp", "便携台灯"), ("copper fitting", "铜接头"))
PEOPLE = (("Tess", "周妍"), ("Mira", "李谷"), ("Dane", "江岚"), ("Hugo", "彭洛"),
          ("Leah", "章玫"), ("Isla", "郑欣"), ("Dara", "钟文"), ("Nell", "杜沫"))
PLACES = (("the registration desk", "登记处"), ("the library lobby", "图书馆大厅"),
          ("the east entrance", "东门入口"), ("the foyer", "门厅"), ("the loading bay", "装卸区"))
CONCEPTS = (
    ("a checkpoint", "训练检查点",
     "A checkpoint saves the training state so an interrupted run can resume.",
     "检查点保存训练状态，让中断后的训练可以接着跑。",
     "Save a checkpoint after step 50, then resume from that state when training restarts.",
     "比如训练到第 50 步保存一次，重启时从这一步接着跑。"),
    ("a cache", "缓存",
     "A cache keeps a copy of data that is likely to be needed again soon.",
     "缓存保留接下来可能还会用到的数据副本。",
     "A browser cache can reuse a saved image when you return to the same page.",
     "比如再次打开同一页时，浏览器可以直接使用缓存里的图片。"),
    ("version history", "版本历史",
     "Version history stores earlier states so you can see what changed and recover an earlier copy.",
     "版本历史保存了之前的状态，可以查看改动并恢复之前的版本。",
     "If you remove a paragraph by mistake, version history can show the version that still has it.",
     "比如误删一段文字，可以从版本历史里找到还保留那段文字的版本。"),
    ("a file digest", "文件摘要",
     "A file digest is a short value calculated from the file's bytes, used to check for changes.",
     "文件摘要是按文件内容算出的短值，可以用来检查内容有没有变化。",
     "If a copied file has the same digest as the original, you have a useful check on the transfer.",
     "比如复制文件后，可以对比原件和副本的摘要，检查传输是否出错。"),
    ("a queue", "队列",
     "A queue holds work so it can be processed in an orderly sequence.",
     "队列把待处理的事情排在一起，让它们可以按顺序处理。",
     "A print queue can remember your document while the printer finishes the previous job.",
     "比如打印机还在忙时，打印队列能先保留你的文档。"),
)


def exact_recall(root, rng, english):
    path = f"handoff note/inspection {rng.getrandbits(32):08x}.txt"
    marker, paper = (f"TRACK-{rng.getrandbits(40):010X}" for _ in range(2))
    file = root / path
    file.parent.mkdir(exist_ok=True)
    file.write_text(marker + "\n", encoding="utf-8")
    command = ["cat", "--", path]
    _, observed = run(root, command)
    if observed.strip() != marker:
        raise ValueError("Terminal result disagrees with the fixture.")
    if english:
        initial = response(f"The handwritten tracking number is {paper}. Record it as unverified.", f"I've noted {paper} as unverified.", paper)
        read = f"Use the terminal to read `{path}`. Return only the actual tracking number."
        recall = response("What number did the previous terminal read actually show? Repeat it without another command.",
                          marker, marker)
        follow = response("Now repeat the handwritten number only. Leave the terminal alone.", paper, paper)
    else:
        initial = response(f"手写的单号是 {paper}，请先记为未核对。", f"已记录未核对单号 {paper}。", paper)
        read = f"用终端读取 `{path}`。只返回文件里的实际单号。"
        recall = response("上一轮终端实际读到了哪个单号？只复述它，不要再执行命令。", marker, marker)
        follow = response("现在只复述手写的那个单号，先别再查文件。", paper, paper)
    recorded = turn_messages(read, [(command, observed)], marker)
    for message in recorded:
        if message["role"] == "assistant":
            message["train"] = False
    return [*initial, *recorded, *recall, *follow]


def dialogue(root, index, rng, locale=None):
    english = index % 2 == 1 if locale is None else locale == "en"
    topic = (index // 2) % 8
    item_en, item_zh = rng.choice(ITEMS)
    a, b = rng.sample(PEOPLE, 2)
    place = rng.choice(PLACES)
    early = f"{rng.randrange(9, 17)}:{rng.choice(('10', '15', '35', '45'))}"
    late = f"{int(early.split(':')[0]) + 1}:{early.split(':')[1]}"
    if topic == 0:
        if english:
            messages = response(f"Note that {a[0]} will collect the {item_en} at {early} from {place[0]}. Confirm in one sentence.",
                                f"{a[0]} will collect the {item_en} at {early} from {place[0]}.", a[0], item_en, early, place[0])
            messages += response(f"Only the person changes to {b[0]}. Give me the revised note in English.",
                                 f"{b[0]} will collect the {item_en} at {early} from {place[0]}.", b[0], item_en, early, place[0])
        else:
            messages = response(f"登记一下，{a[1]}在 {early} 去{place[1]}取{item_zh}。先用一句话确认。",
                                f"{a[1]}会在 {early} 去{place[1]}取{item_zh}。", a[1], item_zh, early, place[1])
            messages += response(f"取东西的人还是原来的，时间改到 {late}。给我一句可以直接转发的安排。",
                                 f"{a[1]}会在 {late} 去{place[1]}取{item_zh}。", a[1], item_zh, late, place[1])
    elif topic == 1:
        if english:
            messages = response(f"A colleague said, 'Send me the {item_en} today.' Can you make it sound courteous?",
                                f"Could you please send me the {item_en} today?", item_en)
            messages += response(f"I don't need it today after all. Ask whether {early} tomorrow is possible.",
                                 f"Would you be able to send me the {item_en} tomorrow at {early}?", item_en, early)
        else:
            messages = response(f"把“今天把{item_zh}拿过来”写成发给同事的一句客气话。",
                                f"方便的话，可以今天把{item_zh}拿过来吗？", item_zh)
            messages += response(f"改为问明天 {early} 方不方便。东西照旧。",
                                 f"请问明天 {early} 方便拿一下{item_zh}吗？", item_zh, early)
    elif topic == 2:
        if english:
            messages = response(f"The {item_en} has been sent for inspection but there is no report. Is it faulty?",
                                f"The inspection result isn't available yet, so I can't tell whether the {item_en} is faulty.", item_en)
            messages += response("The report is back and says it passed. Update the answer in one sentence.",
                                 f"The report confirms that the {item_en} passed inspection.", item_en)
        else:
            messages = response(f"目前只知道{item_zh}送检了，报告还没回来。有人问是不是坏了，我该怎么说？",
                                f"{item_zh}的检测报告还没出来，目前不能确定有没有故障。", item_zh)
            messages += response("最新报告说检测合格。现在帮我回对方一句。",
                                 f"报告已经回来了，{item_zh}检测合格。", item_zh)
    elif topic == 3:
        if english:
            messages = response(f"Write a one-line subject asking when the {item_en} can be delivered.",
                                f"Delivery date for the {item_en}", item_en)
            messages += response("Make it ask whether Friday is available. Keep it as a subject line.",
                                 f"Is Friday delivery available for the {item_en}?", item_en, "Friday")
        else:
            messages = response(f"写一个只问{item_zh}到货时间的邮件主题。",
                                f"询问{item_zh}的到货时间", item_zh)
            messages += response("改成问周五能不能送到，只写邮件标题。",
                                 f"询问{item_zh}能否在周五送到", item_zh, "周五")
    elif topic == 4:
        if english:
            messages = response(f"Translate into Chinese: '{a[0]}, the {item_en} is available at {early}.'",
                                f"{a[0]}，{item_zh}在 {early} 可以领取。", a[0], item_zh, early)
            messages += response(f"Now write the note in English and change the time to {late}.",
                                 f"{a[0]}, the {item_en} is available for pickup at {late}.", a[0], item_en, late)
        else:
            messages = response(f"翻成一句英文：{a[0]}可以在 {early} 领取{item_zh}。",
                                f"{a[0]} can collect the {item_en} at {early}.", a[0], item_en, early)
            messages += response(f"换成中文通知，取件人改为 {b[0]}，时间不动。",
                                 f"{b[0]}可以在 {early} 领取{item_zh}。", b[0], item_zh, early)
    elif topic == 5:
        en, zh, about_en, about_zh, example_en, example_zh = rng.choice(CONCEPTS)
        if english:
            messages = response(f"What is {en}? Explain it in one short sentence.", about_en)
            messages += response("Can you give one practical example?", example_en)
        else:
            messages = response(f"用一句话解释什么是{zh}。", about_zh)
            messages += response("给一个具体、能想象出来的例子。", example_zh)
    elif topic == 6:
        messages = exact_recall(root, rng, english)
    else:
        initial, returned = rng.randrange(8, 20), rng.randrange(2, 6)
        more = rng.randrange(1, 3)
        if english:
            messages = response(f"We set aside {initial} sample cards. {returned} were used. How many remain?",
                                f"There are {initial - returned} sample cards left.", str(initial - returned))
            messages += response(f"We used {more} more. Give only the number left.",
                                 str(initial - returned - more), str(initial - returned - more))
        else:
            messages = response(f"留了 {initial} 张样品卡，用掉 {returned} 张。还剩几张？",
                                f"还剩 {initial - returned} 张样品卡。", str(initial - returned))
            messages += response(f"后来又用掉 {more} 张。只回答还剩多少张。",
                                 str(initial - returned - more), str(initial - returned - more))
    header = [{"role": "system", "content": SYSTEM}]
    if index % 3 == 1:
        header.append({"role": "user", "content": "<environment_context>\n"
                       f"  <cwd>/tmp/workspace-{rng.getrandbits(20):05x}</cwd>\n"
                       "  <shell>bash</shell>\n</environment_context>"})
    return {"origin": f"dialogue_{topic}", "tools": [TOOL_ARGV_ONLY] if topic == 6 else [],
            "messages": [*header, *messages]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=544)
    parser.add_argument("--seed", type=int, default=233560)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("Use a positive fixture count.")
    args.output.mkdir(parents=True)
    with TemporaryDirectory(prefix="ouroboros-dialogue-transfer-") as directory:
        root = Path(directory)
        for name, seed, count in (("train", args.seed, args.count), ("dev", args.seed + 19, 48)):
            rng = Random(seed)
            rows = [dialogue(root, index, rng) for index in range(count)]
            rng.shuffle(rows)
            write_rows(args.output / f"{name}.jsonl", rows)
            print(name, dict(sorted(Counter(row["origin"] for row in rows).items())), flush=True)


if __name__ == "__main__":
    main()
