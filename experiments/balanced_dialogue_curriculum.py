"""Mix verified terminal decisions with contrastive bilingual dialogue."""

import argparse
import re
from pathlib import Path
from random import Random

from dialogue_replay_curriculum import chat_rows, record
from local_agent_cases import SYSTEM, TOOL_ARGV_ONLY, write_rows
from terminal_chain_curriculum import load


TRAIN_ASSIGNMENTS = (
    ("draft minutes", "起草会议纪要", "book the room", "预订会议室"),
    ("label the samples", "给样品贴标签", "check the supplies", "检查耗材"),
    ("print the agenda", "打印议程", "update the roster", "更新名单"),
    ("check the measurements", "核对测量值", "send the schedule", "发送日程"),
    ("pack the equipment", "打包设备", "log the readings", "记录读数"),
    ("upload the receipts", "上传收据", "order the cables", "订购线缆"),
)
DEV_ASSIGNMENTS = (
    ("review the photographs", "检查照片", "rename the folders", "重命名文件夹"),
    ("collect the forms", "收集表格", "reserve the laboratory", "预约实验室"),
)

ZH_FIRST = r"(?<!帮)(?<!替)(?<!协助)我(?:来|负责|会|去|处理|先|这边|把|帮忙|准备|要)*"
ZH_SECOND = r"(?:请你|你|(?:麻烦|烦请)(?:你|协助我)?|方便(?:帮我|替我)|能(?:不能|否)?(?:帮我|替我))"
EN_FIRST = r"\bI(?:['’]ll| will| can| am going to)?\b"
EN_SECOND = r"\byou\b"
CLAUSE = r"[^。！？；，.!?;]{0,22}"
DEV_ZH_ACTIONS = {
    "检查照片": r"(?:检查|审核|审阅|查看|核对)(?:一下)?(?:这些|那些)?照片",
    "重命名文件夹": r"(?:重命名(?:一下)?文件夹|(?:给|把)文件夹(?:改名|重命名))",
    "收集表格": r"收(?:集|取)?(?:这些|那些)?表(?:格|单)",
    "预约实验室": r"(?:预订|预约|订好)(?:一下)?实验室",
}
DEV_EN_ACTIONS = {
    "review the photographs": r"(?:review|check|inspect) (?:the )?(?:photos|photographs)",
    "rename the folders": r"rename (?:the )?folders?",
    "collect the forms": r"(?:collect|gather|pick up) (?:the )?forms",
    "reserve the laboratory": r"(?:reserve|book) (?:the )?lab(?:oratory)?",
}


def turn_row(name, turns, rejected=None):
    row = record(SYSTEM, name, name.split("_")[0], turns)
    if rejected is not None:
        row["messages"][-1]["rejected"] = {"content": rejected}
    return row


def example(name, turns, required, forbidden="", rejected=None, maximum=120):
    row = turn_row(name, turns, rejected)
    checks = {"name": name, "prompts": [prompt for prompt, _ in turns],
              "checks": required, "forbidden": forbidden, "maximum": maximum}
    return row, checks


def assignments(split, terms):
    for index, (first_en, first_zh, second_en, second_zh) in enumerate(terms):
        for reverse in range(2):
            if reverse:
                first_en, second_en = second_en, first_en
                first_zh, second_zh = second_zh, first_zh
            name = f"assignment_{split}_{index}_{reverse}"
            if split == "train":
                english = f"I’ll {first_en}. Can you {second_en}?"
                chinese = f"我来{first_zh}，你能{second_zh}吗？"
                to_zh = f"翻成同事之间的自然中文，保留两个人的分工：{english}"
                to_en = f"Translate this colleague's message into natural English: {chinese}"
            else:
                english = f"I can {first_en}; would you mind helping me {second_en}?"
                chinese = f"{first_zh}我来做；{second_zh}能请你负责吗？"
                to_zh = f"把这句英文转成中文发给同事，谁负责哪件事照原文：{english}"
                to_en = f"Give a natural English version of this message with the same division of work: {chinese}"
            zh_first = DEV_ZH_ACTIONS.get(first_zh, re.escape(first_zh))
            zh_second = DEV_ZH_ACTIONS.get(second_zh, re.escape(second_zh))
            en_first = DEV_EN_ACTIONS.get(first_en, re.escape(first_en))
            en_second = DEV_EN_ACTIONS.get(second_en, re.escape(second_en))
            zh_checks = [
                rf"(?:{ZH_FIRST}{CLAUSE}{zh_first}|{zh_first}{CLAUSE}{ZH_FIRST})",
                rf"(?:{ZH_SECOND}{CLAUSE}{zh_second}|{zh_second}{CLAUSE}{ZH_SECOND})",
            ]
            zh_wrong = rf"{ZH_FIRST}{CLAUSE}{zh_second}|{ZH_SECOND}{CLAUSE}{zh_first}"
            en_checks = [rf"{EN_FIRST}{CLAUSE}{en_first}", rf"{EN_SECOND}{CLAUSE}{en_second}"]
            en_wrong = rf"(?i){EN_FIRST}{CLAUSE}{en_second}|{EN_SECOND}{CLAUSE}{en_first}"
            yield example(name + "_zh", [(to_zh, f"我来{first_zh}，能请你{second_zh}吗？")], zh_checks,
                          zh_wrong, f"我来{second_zh}，能请你{first_zh}吗？")
            yield example(name + "_en", [(to_en, f"I’ll {first_en}. Could you {second_en}?")], en_checks,
                          en_wrong, f"I’ll {second_en}. Could you {first_en}?", maximum=155)


def counts(split, seed, vocabulary, count):
    rng = Random(seed)
    for index, (item, classifier, total) in enumerate(vocabulary * count):
        first, second = rng.sample(range(2, total - 2), 2)
        if first + second >= total:
            second = 1
        result, stale = total - first - second, total - first
        name = f"remaining_{split}_{index}"
        intro = (f"手头原有{total}{classifier}{item}，今天领走了{first}{classifier}。先确认收到。"
                 if split == "train" else f"登记一下：最开始是{total}{classifier}{item}，目前已拿走{first}{classifier}。")
        prompt = (f"明天再领走{second}{classifier}。帮我用一句话说明明天领完后还剩多少。"
                  if split == "train" else f"新一批还要拿走{second}{classifier}，处理完那批之后余量是多少？")
        reply = f"明天领完后，还剩{result}{classifier}{item}。"
        wrong = f"明天领完后，还剩{stale}{classifier}{item}。"
        acknowledgement = ("收到，已记下。" if index % 2 else
                           f"记下了，原有{total}{classifier}，已经领走{first}{classifier}。")
        result_forms = number_forms(result)
        calculation = r"(?:(?:\d+\s*[-−]\s*)+\d+\s*=\s*)?"
        check = (rf"(?:剩(?:下|余)?(?:的)?|余量|还(?:有|留))\s*(?:会|将)?(?:是|为)?\s*"
                 rf"{calculation}(?:{result_forms})\s*{classifier}")
        # Reject an incorrect intermediate amount if the reply claims a current balance.
        current = r"(?:目前|现在)\s*(?:只|已)?\s*(?:有|剩(?:下|余)?|还留)\s*"
        bad_balance = rf"{current}(?!(?:{number_forms(stale)})\s*{classifier})[\d一二两三四五六七八九十]+\s*{classifier}"
        row, rubric = example(name, [(intro, acknowledgement), (prompt, reply)], [check], bad_balance, wrong)
        rubric["check_subtraction"] = True
        yield row, rubric


def number_forms(value):
    forms = [str(value)]
    if value <= 10:
        forms.append("零一二三四五六七八九十"[value])
    if value == 2:
        forms.append("两")
    return "|".join(forms)


def practical(split):
    cases = (
        (
            "证书申请已交；查验结果还没通知。负责人想知道审核过没过，给我一句可以直接发的回复。",
            "证书申请已经提交，还没有收到查验结果，暂时不能确定审核是否通过。",
            "证书申请已经提交，审核已经通过。",
            r"还没|没有|未收到|不能确定|还不清楚",
            r"审核(?:已经|已)通过|审核失败",
        ),
        (
            "设备归还申请已经提交，刚收到系统回执，审批通过。帮我告诉借用人现在的状态。",
            "设备归还申请已审批通过。",
            "设备归还申请已经提交，暂时不知道有没有通过。",
            r"审批(?:已|已经)?通过|已获批准",
            r"不知道|尚不清楚|还没|未确认",
        ),
        (
            "同事问下班后要不要吃饭。我还没确定，七点前能答复。写成一条能直接发的消息。",
            "我还没确定，七点前给你答复。",
            "下班后有空一起吃饭吗？七点前回复我。",
            r"不确定|还没确定|还没决定|还在考虑",
            r"一起吃饭吗|回复我|答复我",
        ),
        (
            "我还没决定周日要不要去徒步，明晚前答复朋友。写一句可以直接发给朋友的话。",
            "我还没决定周日去不去，明晚前给你答复。",
            "周日去徒步吗？请明晚前给我答复。",
            r"还没决定|不确定|还没确定|还在考虑",
            r"给我答复|回复我|答复我|一起去吗",
        ),
    ) if split == "train" else (
        (
            "据知报名材料系统已经收到了，但通知里没写是否录取。别人问录取了吗，请代我如实回一句。",
            "报名材料已经收到了，目前还不知道是否录取。",
            "材料已经收到，确认录取。",
            r"不知道|不清楚|还没|尚未|没写|未说明",
            r"已被录取|确认录取|没有录取",
        ),
        (
            "妹妹问端午能不能一起回去，我暂时没法确定，下午五点前给她答复。请帮我写成一句消息。",
            "我暂时还不确定，下午五点前给你答复。",
            "端午要不要一起回去？五点前回复我。",
            r"不确定|没法确定|还没确定|还没决定|说不准",
            r"回复我|答复我|确认能回去",
        ),
    )
    for index, (prompt, answer, rejected, required, forbidden) in enumerate(cases):
        yield example(f"practical_{split}_{index}", [(prompt, answer)], [required], forbidden, rejected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wire", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory.")
    new_train = [*assignments("train", TRAIN_ASSIGNMENTS),
                 *counts("train", 3924, (("画册", "册", 11), ("地图", "张", 12), ("卡片", "张", 9),
                                        ("纸袋", "个", 8)), 5), *practical("train")]
    new_dev = [*assignments("dev", DEV_ASSIGNMENTS),
               *counts("dev", 92467, (("票根", "张", 10), ("手套", "副", 13),
                                     ("徽章", "枚", 12), ("木条", "根", 9)), 1), *practical("dev")]
    previous = load(args.wire / "train.jsonl")
    dialogue = [row for row in previous if not any(m.get("tool_calls") for m in row["messages"])]
    terminal = [row for row in previous if any(m.get("tool_calls") for m in row["messages"])]
    extra = [*chat_rows(SYSTEM, "train"), *chat_rows(SYSTEM, "train_alt")]
    for row in [*extra, *(row for row, _ in new_train)]:
        row["tools"] = [TOOL_ARGV_ONLY]
    train = [*(row for row, _ in new_train), *extra, *dialogue, *terminal]
    Random(298493).shuffle(train)
    args.output.mkdir()
    write_rows(args.output / "train.jsonl", train)
    write_rows(args.output / "tool_dev.jsonl", load(args.wire / "wire_dev.jsonl"))
    write_rows(args.output / "dialogue_eval.jsonl", [row for row, _ in new_dev])
    write_rows(args.output / "dialogue_cases.jsonl", [case for _, case in new_dev])
    print(f"Train: {len(dialogue) + len(extra) + len(new_train)} dialogue transcripts and {len(terminal)} terminal transcripts. "
          f"Independent dialogue cases: {len(new_dev)}.", flush=True)


if __name__ == "__main__":
    main()
