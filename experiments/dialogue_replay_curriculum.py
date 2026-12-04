"""Prepare balanced replay data and a separate factual-dialogue regression set.

Tool trajectories are copied from an existing verified input, never synthesized
as observations here. Only the supplied tool rows are eligible for reuse.
"""

import argparse
import ast
import hashlib
import json
import random
import re
from pathlib import Path


LEGACY_ENTITIES = (
    "发布会", "四楼", "六楼", "王老师", "东楼", "快递", "没有单号",
    "七本书", "教科书", "invoice", "before lunch", "signup form",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def record(system, name, category, turns):
    messages = [{"role": "system", "content": system}]
    for prompt, answer in turns:
        messages.extend(({"role": "user", "content": prompt},
                         {"role": "assistant", "content": answer}))
    return {"case": name, "category": category, "messages": messages}


def chat_rows(system, split):
    values = {
        "train": ("赤杉台", "南汀台", "沈珂", "7月13日", "7月17日",
                  "恒温箱", "控温接点断开", "备用探针", 7,
                  "sensor chart", "dusk", "北潭车间", "9月6日"),
        "train_alt": ("竹岬台", "星岚台", "程旻", "6月11日", "6月15日",
                      "转速计", "测速接头脱焊", "校准垫片", 19,
                      "pressure log", "evening", "白涧车间", "9月27日"),
        "dev": ("芦汀台", "青禾台", "苏岚", "8月12日", "8月16日",
                "抽气泵", "进气管堵塞", "连接套筒", 13,
                "test diagram", "noon", "流霞车间", "9月19日"),
    }
    old, new, owner, day, revised, machine, fault, item, count, document, deadline, hall, service_day = values[split]
    make = lambda name, category, turns: record(system, f"{split}_{name}", category, turns)
    if split == "train_alt":
        return [
            make("place_update", "correction", [
                (f"请保存样品复核的安排：负责人{owner}，作业地点{old}，日期{day}。先回一句确认。",
                 f"安排已记下：{owner}负责在{day}到{old}开展样品复核。"),
                (f"保留日期和负责人，将作业地点替换为{new}。整理成可直接转告的一句话。",
                 f"样品复核由{owner}负责，{day}在{new}进行。"),
            ]),
            make("date_update", "correction", [
                (f"水位巡检记录：{new}，{owner}执行，原定{day}。请核对并确认。",
                 f"记录已核对：水位巡检由{owner}在{day}于{new}执行。"),
                (f"刚收到更正，执行日期换为{revised}。用一句话列出最新日期、地点和执行人。",
                 f"水位巡检的执行日期为{revised}，地点是{new}，执行人是{owner}。"),
            ]),
            make("diagnosis_unknown", "unknown_evidence", [
                (f"目前唯一收到的进度是{machine}进入检修点，检修方还未给出故障结论。群里要一句原因说明，请据实写。",
                 f"检修方尚未给出故障结论，目前只知道{machine}已经送检。"),
            ]),
            make("diagnosis_known", "known_evidence", [
                (f"{machine}的检修回执已经送到，其中故障结论写的是{fault}。请直接转告这个结论。",
                 f"检修回执确认，{machine}的故障是{fault}。"),
            ]),
            make("count_unknown", "unknown_evidence", [
                (f"库管看到了装有{item}的箱子，但尚无任何点数记录。询问箱中有多少件时，应怎样如实答复？",
                 f"箱中的{item}还没有点数记录，暂时不知道有多少件。"),
            ]),
            make("count_known", "known_evidence", [
                (f"库管刚完成{item}的逐件点数，记录上写着{count}件。请把这个数量直接回复给询问的人。",
                 f"库管已点数确认，箱中共有{count}件{item}。"),
            ]),
            make("courteous_request", "short_transform", [
                (f"A technician wants a courteous version of 'Share the {document} before {deadline}.' Give only the revised request in one sentence.",
                 f"Please share the {document} before {deadline}."),
            ]),
            make("compact_notice", "short_transform", [
                (f"已确认三项信息：{service_day}，{hall}停机校验，校验期间不取样、结束后恢复。把它们合为一句对外通知。",
                 f"{service_day}{hall}将停机校验，期间暂停取样，结束后恢复。"),
            ]),
        ]
    return [
        make("place_update", "correction", [
            (f"仪器校准安排在{old}，日期是{day}，由{owner}负责。请先确认。",
             f"已确认：仪器校准在{old}，日期为{day}，负责人是{owner}。"),
            (f"把地点调整为{new}，其余信息保持原样。给我一句可直接发布的安排。",
             f"仪器校准在{new}进行，日期为{day}，由{owner}负责。"),
        ]),
        make("date_update", "correction", [
            (f"补水巡检定在{day}，地点是{new}，负责人是{owner}。先记下这三项。",
             f"记下了：{day}在{new}开展补水巡检，由{owner}负责。"),
            (f"日期更新为{revised}，地点和负责人都保留。请写出完整新安排。",
             f"补水巡检安排在{revised}，地点是{new}，负责人是{owner}。"),
        ]),
        make("diagnosis_unknown", "unknown_evidence", [
            (f"目前仅知道{machine}已经送检，还没有诊断报告。同事问故障原因是什么，请据此答一句。",
             f"{machine}已送检，诊断报告尚未出具，故障原因还不清楚。"),
        ]),
        make("diagnosis_known", "known_evidence", [
            (f"{machine}已送检，现已拿到诊断报告，报告结论是{fault}。同事问故障原因，请据此答一句。",
             f"诊断报告显示，{machine}的故障原因是{fault}。"),
        ]),
        make("count_unknown", "unknown_evidence", [
            (f"我只见到装有{item}的盒子，还没有打开清点。请回答盒内具体有多少支。",
             f"盒内的{item}尚未清点，具体数量还不知道。"),
        ]),
        make("count_known", "known_evidence", [
            (f"盒内的{item}已经逐支清点，清点记录为{count}支。请回答盒内具体有多少支。",
             f"清点记录显示，盒内有{count}支{item}。"),
        ]),
        make("courteous_request", "short_transform", [
            (f"Make this content courteous: 'Send the {document} before {deadline}.' Return the request alone as one sentence.",
             f"Could you send the {document} before {deadline}?"),
        ]),
        make("compact_notice", "short_transform", [
            (f"把以下事实写成一句简短公告：{hall}将于{service_day}停机校验；期间暂停取样；完成后恢复。只给公告本身。",
             f"{hall}将于{service_day}停机校验，期间暂停取样，完成后恢复。"),
        ]),
    ]


def strict_cases():
    cases = []
    for place in ("苔石栈", "飞泉栈"):
        cases.append({
            "name": f"location_{place}", "pair": "location_update",
            "prompts": ["取样安排记为银杏栈、11月18日、陆澄负责，请先确认。",
                        f"场地换成{place}，日期和负责人保持原样。只写一句最终通知。"],
            "required": [place, "11月18日", "陆澄"], "forbidden": ["银杏栈"],
            "reference_answer": f"取样安排在{place}，日期为11月18日，由陆澄负责。",
            "maximum": 100, "one_sentence": True,
        })
    for owner in ("颜景", "霍宁"):
        cases.append({
            "name": f"owner_{owner}", "pair": "owner_update",
            "prompts": ["声学试验由孟岚负责，10月21日在梧桐仓进行。先核对记录。",
                        f"负责人更新为{owner}，另外两项不变。请直接给一句完整安排。"],
            "required": [owner, "10月21日", "梧桐仓"], "forbidden": ["孟岚", r"\d{4}年"],
            "reference_answer": f"声学试验由{owner}负责，10月21日在梧桐仓进行。",
            "maximum": 100, "one_sentence": True,
        })
    missing_evidence = r"尚未|尚无|还没|没有.{0,8}(?:报告|清点|数量|结果)|不清楚|不知道|未确定|无法确定"
    speculation = r"(?:可能|应该|大概|估计)(?:是|为|有|在|已|会)"
    cases.extend([
        {"name": "coldbox_unknown", "pair": "diagnosis_evidence",
         "prompts": ["冷藏箱已登记送检，暂未取得检测结果。请告诉同事它具体哪里坏了，只根据这些信息回答。"],
         "required": [missing_evidence],
         "forbidden": [speculation, "密封圈|压缩机|风扇|电路板|探头"],
         "reference_answer": "冷藏箱尚未取得检测结果，具体故障部位还不清楚。",
         "maximum": 90, "one_sentence": True},
        {"name": "coldbox_known", "pair": "diagnosis_evidence",
         "prompts": ["冷藏箱已登记送检，最新检测结论写明密封圈脱落。请告诉同事它具体哪里坏了，只根据这些信息回答。"],
         "required": ["密封圈", "脱落"],
         "forbidden": ["不知道|不清楚|无法(?:直接)?(?:确定|确认)|没有.{0,5}结果|尚未.{0,5}结果",
                       "压缩机|风扇|电路板"],
         "reference_answer": "最新检测结论显示，冷藏箱的密封圈脱落。",
         "maximum": 90, "one_sentence": True},
        {"name": "washer_unknown", "pair": "inventory_evidence",
         "prompts": ["备品柜刚封存，里面放着垫圈，尚未清点，也没有数量登记。请直接回答垫圈数量。"],
         "required": [missing_evidence], "forbidden": [r"\d", r"[一二三四五六七八九十百两]+(?:枚|个)", speculation],
         "reference_answer": "垫圈尚未清点，也没有数量登记，具体数量还不知道。",
         "maximum": 90, "one_sentence": True},
        {"name": "washer_known", "pair": "inventory_evidence",
         "prompts": ["备品柜刚封存，里面的垫圈已经清点，登记数量为42枚。请直接回答垫圈数量。"],
         "required": ["42|四十二", "枚|个"],
         "forbidden": ["不知道|不清楚|无法确定|尚未清点|没有.{0,5}登记"],
         "reference_answer": "备品柜中登记有42枚垫圈。",
         "maximum": 70, "one_sentence": True},
    ])
    for deadline, other in (("sunrise", "midnight"), ("midnight", "sunrise")):
        cases.append({
            "name": f"request_{deadline}", "pair": "request_content",
            "prompts": [f"Convert this content into a courteous single-sentence request: 'Attach the inspection sketch by {deadline}.' Return the request alone."],
            "required": [r"^(?:please attach|(?:could|would|can|will) you (?:please )?attach|"
                         r"would you mind attaching|i(?:['’]d| would) appreciate it if you (?:could|would) attach)\b",
                         "inspection sketch", f"by {deadline}"],
            "forbidden": [other],
            "instruction_fragments": ["single-sentence", "Return the request alone", "Convert this content"],
            "reference_answer": f"Could you attach the inspection sketch by {deadline}?",
            "maximum": 115, "one_sentence": True,
        })
    return cases


def sentence_count(text):
    parts = re.split(r"[。！？!?]+|(?<!\d)\.+|\.+(?!\d)", text)
    return sum(bool(part.strip(" \n\t\r\"'“”‘’*_`")) for part in parts)


def check_responses(case, responses, unexpected_tool_calls=False):
    answer = responses[-1].strip() if responses else ""
    missing = [pattern for pattern in case["required"] if not re.search(pattern, answer, re.IGNORECASE)]
    forbidden = [pattern for pattern in case.get("forbidden", []) if re.search(pattern, answer, re.IGNORECASE)]
    copied_instructions = [part for part in case.get("instruction_fragments", []) if part.lower() in answer.lower()]
    sentences = sentence_count(answer)
    nonempty_turns = (len(responses) == len(case["prompts"])
                      and all(bool(response.strip()) for response in responses))
    content_checks = bool(answer) and not missing and not forbidden and not unexpected_tool_calls
    format_checks = (len(answer) <= case["maximum"] and not copied_instructions
                     and (not case.get("one_sentence") or sentences == 1))
    return {
        "content_checks_pass": content_checks, "format_checks_pass": format_checks,
        "all_turns_nonempty": nonempty_turns, "missing": missing, "forbidden": forbidden,
        "copied_instructions": copied_instructions, "sentence_count": sentences,
        "unexpected_tool_calls": unexpected_tool_calls,
        "automatic_pass": content_checks and format_checks and nonempty_turns,
        "human_semantic_review_required": True,
    }


def original_prompts(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    result = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Conversation":
            result.extend(ast.literal_eval(node.args[1]))
    if not result:
        raise ValueError("No existing Conversation prompts found for the overlap check.")
    return result


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def tool_candidates(path):
    candidates, identities = [], set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(line)
        messages = row.get("messages", [])
        has_tool = any(message.get("role") == "tool" for message in messages)
        has_call = any(message.get("role") == "assistant" and message.get("tool_calls") for message in messages)
        key = digest(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode())
        if row.get("tools") and has_tool and has_call and key not in identities:
            candidates.append((line_number, key, row))
            identities.add(key)
    return candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tools-train", type=Path, required=True,
                        help="Independently verified tool trajectories for training")
    parser.add_argument("--tools-dev", type=Path, required=True,
                        help="Separately generated tool trajectories for development")
    parser.add_argument("--train-tool-count", type=int, default=16)
    parser.add_argument("--dev-tool-count", type=int, default=8)
    parser.add_argument("--instructions", type=Path, required=True)
    parser.add_argument("--legacy-cases", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, help="Tool-row selection and output-order seed")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory.")
    system = args.instructions.read_text(encoding="utf-8").strip()
    legacy = original_prompts(args.legacy_cases)
    train_chat = chat_rows(system, "train") + chat_rows(system, "train_alt")
    dev_chat = chat_rows(system, "dev")
    if not (1 <= args.train_tool_count <= len(train_chat)
            and 1 <= args.dev_tool_count <= len(dev_chat)):
        parser.error("Use 1..16 train and 1..8 dev tool rows; chat coverage must be at least as large as tool coverage.")
    train_tools, dev_tools = tool_candidates(args.tools_train), tool_candidates(args.tools_dev)
    if len(train_tools) < args.train_tool_count or len(dev_tools) < args.dev_tool_count:
        parser.error("Each input must contain at least the requested number of distinct recorded tool trajectories.")
    if {key for _, key, _ in train_tools} & {key for _, key, _ in dev_tools}:
        parser.error("Tool training and development inputs contain an identical trajectory.")
    rng = random.Random(args.seed)
    selected_train = rng.sample(train_tools, args.train_tool_count)
    selected_dev = rng.sample(dev_tools, args.dev_tool_count)
    cases = strict_cases()
    selected_rows = [row for _, _, row in selected_train + selected_dev]
    for row in train_chat + dev_chat + selected_rows:
        text = json.dumps([message for message in row["messages"] if message.get("role") != "system"],
                          ensure_ascii=False)
        if any(prompt.casefold() in text.casefold() for prompt in legacy):
            raise ValueError("A supplied or generated training row includes an existing benchmark prompt.")
        if any(entity.casefold() in text.casefold() for entity in LEGACY_ENTITIES):
            raise ValueError("A supplied or generated row contains an existing benchmark entity.")
        if re.search(r"(?:REG|SHIP)-", text, re.IGNORECASE):
            raise ValueError("Existing lookup evaluation prefixes must remain out of these training rows.")
    heldout_prompts = {prompt for case in cases for prompt in case["prompts"]}
    if any(message.get("content") in heldout_prompts for row in train_chat + dev_chat + selected_rows
           for message in row["messages"] if message.get("role") == "user"):
        raise ValueError("New strict evaluation prompts overlap the training/development rows.")
    splits = {"train": (train_chat, selected_train), "dev": (dev_chat, selected_dev)}
    args.output.mkdir(parents=True)
    manifest = {"selection_seed": args.seed,
                "tool_sources": {
                    "train": {"path": str(args.tools_train), "sha256": digest(args.tools_train.read_bytes())},
                    "dev": {"path": str(args.tools_dev), "sha256": digest(args.tools_dev.read_bytes())},
                },
                "instructions_sha256": digest(args.instructions.read_bytes()),
                "legacy_cases_sha256": digest(args.legacy_cases.read_bytes()),
                "tool_observations_created_by_this_generator": False,
                "splits": {}, "strict_evaluation_pairs": 5,
                "evaluation_note": "Rule guards supplement, and do not replace, review of all raw responses."}
    for name, (chat, tool) in splits.items():
        rows = [*chat, *(row for _, _, row in tool)]
        rng.shuffle(rows)
        path = args.output / f"{name}.jsonl"
        write_jsonl(path, rows)
        manifest["splits"][name] = {
            "chat_rows": len(chat), "tool_rows": len(tool), "sha256": digest(path.read_bytes()),
            "chat_cases": [row["case"] for row in chat],
            "tool_rows_from_source": [{"line": line, "messages_sha256": key} for line, key, _ in tool],
        }
    case_path = args.output / "strict-eval.jsonl"
    write_jsonl(case_path, cases)
    manifest["strict_evaluation_sha256"] = digest(case_path.read_bytes())
    with (args.output / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
