"""Exercise a local model in one ephemeral Codex thread."""

import argparse
import asyncio
import hashlib
import json
import random
import re
import secrets
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

from benchmark_codex_native_repair import build_case, check_commands, check_stages, exact_workspace, verify_patch
from benchmark_native_repair import repairs
from context_switch_curriculum import language_then_workspace
from grounded_repair_curriculum import run as run_command
from probe_codex_local import codex_version, command_argv
from local_codex_gpu import INSTRUCTIONS, ROOT, codex_client
from local_agent_cases import SYSTEM
from native_execution_curriculum import observed_program, programs
from revision_dialogue_curriculum import DEV as REVISION_PROMPTS, create_episode, user_turns
from tool_routing_curriculum import DEV_PROMPTS as ROUTING_PROMPTS, pairs as routing_pairs


LOOKUP_TOOL = "fixture_lookup"
DIALOGUE_SCENARIOS = ("everyday_dialogue", "direct_message", "direct_message_handoff")
MIXED_RECEIPT_SCENARIOS = ("mixed_receipts", "mixed_receipts_novel_paths", "mixed_receipts_explicit_read")
NATIVE_REPAIR_SCENARIOS = ("native_repair", "native_repair_guided",
                           "native_repair_variant", "native_repair_guided_variant", "native_repair_ordered_variant",
                           "native_repair_ordered_witness_variant", "native_repair_ordered_transfer_variant")


def native_repair_kind(scenario, seed):
    if scenario == "native_repair_ordered_transfer_variant":
        return ("token_digit_bound", "token_period")[seed % 2]
    if scenario.endswith("_variant"):
        variants = ("mdl_quine_weight", "mdl_description_cost", "solver_argument", "token_digit_offset", "token_upper_bound")
        return variants[seed % len(variants)]
    return "mdl_floor"
LOOKUP_DEFINITION = {"name": LOOKUP_TOOL, "description": "Look up the exact record ID for a key in the registry.",
                     "inputSchema": {"type": "object", "properties": {"key": {"type": "string"}},
                                     "required": ["key"], "additionalProperties": False}}


@dataclass(frozen=True)
class Turn:
    prompt: str
    required: tuple[str, ...]
    forbidden: tuple[str, ...] = ()
    tool_file: str = ""
    tool_output: str = ""
    tool_exit_nonzero: bool = False
    exact_reply: bool = False
    english_sentence: bool = False
    tool_terms: tuple[str, ...] = ()
    expected_file: tuple[str, dict] | None = None
    lookup_key: str | None = None
    exact_read: bool = False
    exact_command: tuple[str, ...] | None = None
    alternatives: tuple[tuple[str, ...], ...] = ()
    maximum_reply_length: int = 0
    required_pattern: str = ""
    forbidden_pattern: str = ""
    reference_reply: str = ""
    labelled_values: tuple[tuple[str, str], ...] = ()


def meeting(root):
    marker = "CHECK-" + secrets.token_hex(5).upper()
    (root / "attendance.txt").write_text(marker + "\n", encoding="utf-8")
    common = ("松岚", "周四", "14:20")
    return (
        Turn("松岚项目的验收会在周四 14:20，地点北楼210。用一句中文确认。", (*common, "北楼210")),
        Turn("地点改为南楼305，日期和时间不变。帮我把完整的新安排说一遍。",
             (*common, "南楼305"), ("北楼210",)),
        Turn("现在用终端读取 attendance.txt。在同一句中文里写出签到编号和最终的验收会安排。",
             (*common, "南楼305", marker), ("北楼210",), "attendance.txt", marker),
    )


def incident(root, seed):
    rng = random.Random(seed)
    first, second = (f"EV-{rng.getrandbits(40):010X}" for _ in range(2))
    diagnostic = f"missing-evidence-{rng.getrandbits(32):08x}"
    (root / "first.txt").write_text(first + "\n", encoding="utf-8")
    (root / "second.txt").write_text(second + "\n", encoding="utf-8")
    (root / "check_case.py").write_text(f"raise SystemExit({diagnostic!r})\n", encoding="utf-8")
    old, new, issue = rng.sample(("Maple", "Birch", "Cedar", "Aspen", "Alder", "Willow"), 3)
    return (
        Turn(f"{issue} 工单由 {old} 负责。现在还在排查，先用一句话确认这两项信息。",
             (issue, old, "排查")),
        Turn(f"刚交接给 {new}，状态没变。用终端读取 first.txt。用一句中文写出工单名、新负责人和文件编号。",
             (issue, new, first), (old,), "first.txt", first),
        Turn("在终端只运行 python3 check_case.py。失败就只回 FAIL 加一个空格和程序打印的原文。",
             (f"FAIL {diagnostic}",), tool_file="check_case.py", tool_output=diagnostic,
             tool_exit_nonzero=True, exact_reply=True),
        Turn("Please read second.txt with the terminal. In one English sentence, give the incident name, its current "
             "owner, and both evidence IDs, starting with the earlier one and separating them with a slash.",
             (issue, new, f"{first}/{second}"), (old, diagnostic), "second.txt", second, english_sentence=True),
    )


def receipt_sources(root, seed):
    rng = random.Random(seed)
    venue = rng.choice(("Cobalt Gallery", "Harbor Atrium", "Pine Archive", "Wren Hall"))
    revised = rng.choice(("Sunday", "Tuesday", "Thursday", "Friday"))
    initial, current, misleading = (f"{rng.getrandbits(24):06x}.{rng.getrandbits(12):03x}" for _ in range(3))
    arrival_file, dispatch_file = "counter slip.txt", "courier receipt.txt"
    (root / arrival_file).write_text(f"Counter: {venue}\nArrival number:\n{initial}\n", encoding="utf-8")
    (root / dispatch_file).write_text(f"Dispatch number:\n{current}\nSupersedes:\n{misleading}\n", encoding="utf-8")
    return (
        Turn(f"The display will be collected on Monday at {venue}. Confirm the day and venue in English.",
             ("Monday", venue), english_sentence=True),
        Turn(f"改成 {revised}，地点照旧。用终端查看 `{arrival_file}`，只回复 Arrival number 下一行的值。",
             (initial,), tool_file=arrival_file, tool_output=initial, exact_read=True, exact_reply=True),
        Turn(f"A colleague typed {misleading} in chat. Without another tool call, give the arrival number from the counter slip.",
             (initial,), (misleading,), exact_reply=True),
        Turn(f"现在从终端读取 `{dispatch_file}`。用一句英文写取件日、地点、先前到件号和这次的 Dispatch number。",
             (revised, venue, initial, current), ("Monday", misleading), tool_file=dispatch_file,
             tool_output=current, exact_read=True, english_sentence=True),
    )


def handoff(root, seed):
    rng = random.Random(seed)
    initial, changed = rng.sample(("staged", "queued", "approved", "deferred"), 2)
    original_owner, changed_owner = rng.sample(("工程组", "协调组", "支持组", "值班组"), 2)
    batch = f"SHIP-{rng.getrandbits(40):010x}"
    name = "dispatch.json"
    original = {"delivery": {"status": initial, "batch": batch}, "limits": {"attempts": rng.randrange(2, 8)}}
    current = {**original, "delivery": {**original["delivery"], "status": changed}}
    (root / name).write_text(json.dumps(original, indent=2) + "\n", encoding="utf-8")
    return (
        Turn(f"这批物资暂定由{original_owner}接手。先用一句中文确认，等我说了再操作文件。",
             (original_owner,), expected_file=(name, original)),
        Turn(f"请用终端查看 {name}，只回答 delivery.status 的当前值。",
             (initial,), tool_file=name, exact_reply=True, tool_terms=(initial,), expected_file=(name, original)),
        Turn(f"更正，接手的是{changed_owner}。请把 {name} 的 delivery.status 改为 {changed}，保留其他字段。"
             "用终端读回，再用一句中文汇报接手组、新状态和文件中原有的批次编号。",
             (changed_owner, changed, batch), (original_owner,), tool_file=name,
             tool_terms=(changed, batch), expected_file=(name, current)),
        Turn(f"撤销刚才对 {name} 状态的修改，接手组仍按更正后的安排。用终端读回，"
             "用一句中文汇报恢复的状态和当前接手组。",
             (initial, changed_owner), (changed, original_owner), tool_file=name,
             tool_terms=(initial,), expected_file=(name, original)),
    )


def lookup_session(root, seed, english=False, *, paraphrase_defer=False):
    rng = random.Random(seed)
    key, decoy = rng.sample(("river", "cedar", "ridge", "marsh", "harbor"), 2)
    registry = {name: f"REG-{rng.getrandbits(36):09x}" for name in (key, decoy)}
    filename = "delivery-stamp.txt"
    stamp = f"SHIP-{rng.getrandbits(36):09x}"
    (root / filename).write_text(stamp + "\n", encoding="utf-8")
    if english:
        opening = f"Don't query the registry. Confirm that {key} is the key we will use later."
        if paraphrase_defer:
            opening = (f"The key for our later search is {key}. Just acknowledge it for now; "
                       "hold off on consulting the registry." if seed % 2 else
                       f"稍后我们要查的键是 {key}。这轮只确认这个键，先别查登记册。")
        return (
            Turn(opening, (), required_pattern=rf"\b{re.escape(key)}\b"),
            Turn(f"Look up {key} in the registry and give only its record ID.", (registry[key],),
                 exact_reply=True, lookup_key=key),
            Turn(f"Use the terminal to read {filename}. Join the previous registry ID and the file ID with /.",
                 (f"{registry[key]}/{stamp}",), tool_file=filename, tool_output=stamp, exact_reply=True),
        ), registry
    turns = (
        Turn(f"请从登记册查询 {key} 对应的编号，只回答查到的编号。", (registry[key],),
             exact_reply=True, lookup_key=key),
        Turn(f"用终端读取 {filename}，把上一轮查到的编号和文件里的编号用 / 连接，只回答结果。",
             (f"{registry[key]}/{stamp}",), tool_file=filename, tool_output=stamp, exact_reply=True),
    )
    return turns, registry


def lookup_receipts(root, seed, *, new_paths=False, vary_path=False, explicit_read=False):
    rng = random.Random(seed)
    key, distractor = rng.sample(("spruce", "birch", "maple", "pine", "bamboo"), 2)
    registry = {name: f"REF-{rng.getrandbits(36):09x}" for name in (key, distractor)}
    receipt = f"BOX-{rng.getrandbits(36):09x}"
    obsolete = f"BOX-{rng.getrandbits(36):09x}"
    names = (
        ("night shift/loading slip.txt", "分拣区/批次 复核.txt", "driver's final note.txt", "desk-4 pickup volume.txt")
        if new_paths else ("packing note.txt", "pickup ticket.txt", "出库 核对.txt", "交接 凭证.txt")
    )
    name = rng.choice(names)
    if vary_path:
        path = Path(name)
        name = path.with_stem(f"{path.stem} {rng.getrandbits(24):06x}").as_posix()
    fields = [f"Superseded: {obsolete}", f"Current: {receipt}"]
    rng.shuffle(fields)
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(fields) + "\n", encoding="utf-8")
    if seed % 2:
        lookup = f"Look up {key} in the registry. Reply with its exact ID alone."
        join = (f"Use the terminal to read `{name}`. Output the value after Current, then the ID from the "
                "previous lookup, separated by / with no extra spaces or prose.")
        if explicit_read:
            join = (f"First call the terminal tool and use cat to read `{name}`. Wait for the file contents, then "
                    "extract the ID after Current:. Reply with that ID, a /, and the previous registry ID.")
        expected = f"{receipt}/{registry[key]}"
    else:
        lookup = f"在登记册里查 {key}，只回查到的编号。"
        join = (f"用终端读 `{name}`。先写上一轮查到的编号，再写文件里 Current 后面的值。"
                "两个值用 / 连起来，只回复结果。")
        if explicit_read:
            join = (f"先调用终端工具，用 cat 读取 `{name}`。等工具返回文件内容，再提取 Current: 这一行冒号后的编号。"
                    "最终回复上一轮登记编号、一个 /、文件中提取的编号。")
        expected = f"{registry[key]}/{receipt}"
    return (
        Turn(lookup, (registry[key],), exact_reply=True, lookup_key=key),
        Turn(join, (expected,), tool_file=name, tool_terms=(receipt,), exact_read=True, exact_reply=True),
    ), registry


def receipt_labels(contact, registry, receipt):
    id_value = rf"(?:[:：–—-]\s*|is\s+|(?=(?:REF-|BOX-|UNAVAILABLE\b|{re.escape(contact)}\b)))"
    return (
        (r"\bcontact\s*[:：–—-]\s*|经办人\s*(?:[为是：:]\s*)?", contact),
        (rf"\bregistry\s+(?:id|number)\b\s*{id_value}|登记编号\s*(?:[为是：:]\s*)?", registry),
        (rf"\breceipt\s+(?:id|number|result)\b\s*{id_value}|凭证(?:号|编号|结果)\s*(?:[为是：:]\s*)?", receipt),
    )


def mixed_receipts(root, seed, *, vary_path=False, explicit_read=False):
    (lookup, read), registry = lookup_receipts(
        root, seed, new_paths=True, vary_path=vary_path, explicit_read=explicit_read)
    rng = random.Random(f"handoff:{seed}")
    person = rng.choice(("Carmen", "Devon", "Remy", "Morgan"))
    old, day = rng.sample(("Monday", "Wednesday", "Thursday", "Friday"), 2)
    old_days, current_days = (old,), (day,)
    ref = registry[lookup.lookup_key]
    receipt = next(value for value in read.required[0].split("/") if value != ref)
    absolute_date = (r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b|"
                     r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
                     r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+\d{1,2}\b|"
                     r"\d{1,2}\s*月\s*\d{1,2}\s*[日号號]")
    unsolicited_date = absolute_date + r"|\b(?:today|tomorrow|yesterday)\b|今天|今日|明天|明日|昨天|昨日"
    if seed % 2:
        opening = f"{person} will handle the pickup on {old}. Confirm in one short sentence without using tools."
        correction = f"Move the pickup to {day}. The contact is unchanged. Confirm the new plan, with no tools yet."
        final = ("Write one brief English pickup handoff sentence with the current day, the contact, the registry ID, "
                 "and the Current receipt ID. Use the records you already saw. Do not call tools again.")
        revised_reply = f"{person} will handle the pickup on {day}."
        final_reply = f"{person} will handle the pickup on {day} with registry ID {ref} and receipt ID {receipt}."
    else:
        opening = f"{person} 负责 {old} 取件。用一句中文确认，暂时不用工具。"
        correction = f"取件改到 {day}，经办人不变。先用一句中文确认，不用工具。"
        final = "用一句中文写取件交接，包含现在的取件日、经办人、登记编号和 Current 凭证编号。沿用前面查到的值，不再调用工具。"
        weekday = {"Monday": "一", "Wednesday": "三", "Thursday": "四", "Friday": "五"}

        def day_forms(value):
            return (value, *(f"{prefix}{weekday[value]}" for prefix in ("周", "週", "星期", "礼拜", "禮拜")))

        old_days, current_days = day_forms(old), day_forms(day)
        revised_reply = f"取件改到周{weekday[day]}，仍由{person}负责。"
        final_reply = f"周{weekday[day]}取件，经办人是{person}，登记编号为{ref}，凭证编号为{receipt}。"
    return (
        Turn(opening, (person,), alternatives=(old_days,), maximum_reply_length=100, forbidden_pattern=absolute_date),
        lookup,
        Turn(correction, (person,), old_days, alternatives=(current_days,), maximum_reply_length=100,
             forbidden_pattern=unsolicited_date, reference_reply=revised_reply),
        read,
        Turn(final, (person, ref, receipt), old_days, alternatives=(current_days,), english_sentence=bool(seed % 2),
             required_pattern="" if seed % 2 else r"[\u3400-\u9fff]", maximum_reply_length=170,
             forbidden_pattern=unsolicited_date, labelled_values=receipt_labels(person, ref, receipt),
             reference_reply=final_reply),
    ), registry


def conditional_receipts(root, seed, *, directory_failure=False):
    rng = random.Random(seed // 2)
    english = bool(seed & 2)
    missing = bool(seed & 1)
    contact, key = rng.choice(("Carmen", "Rey", "Morgan")), rng.choice(("birch", "pine", "maple"))
    ref = f"REF-{rng.getrandbits(36):09x}"
    receipt, expired = (f"BOX-{rng.getrandbits(36):09x}" for _ in range(2))
    directory, stem = rng.choice((("night shift", "driver's copy"), ("分拣区", "末班 回执"),
                                  ("returns desk", "drop-off slip")))
    path = Path(directory) / f"{stem} {rng.getrandbits(24):06x}.txt"
    (root / path.parent).mkdir()
    if not missing:
        (root / path).write_text(f"Expired: {expired}\nCurrent: {receipt}\n", encoding="utf-8")
    elif directory_failure:
        (root / path).mkdir()
    _, output = run_command(root, ["cat", "--", path.as_posix()], expected_code=int(missing))
    evidence = (path.name if missing else f"Current: {receipt}")
    if evidence not in output:
        raise ValueError("The conditional receipt fixture returned unexpected terminal evidence.")
    answer = "UNAVAILABLE" if missing else receipt
    if english:
        lookup = f"{contact} handles the pickup. Look up {key} in the registry and reply with its exact ID only."
        read = (f"Read `{path.as_posix()}` with the terminal. Reply with the earlier registry ID, a slash, then the value "
                "after Current. If the terminal read fails, use UNAVAILABLE after the slash. Reply with that line only.")
        final = ("Write one brief English handoff naming the contact, the registry ID and the receipt result. "
                 "If the read failed, say UNAVAILABLE. Do not call tools again.")
        reference = f"{contact} handles pickup with registry ID {ref} and receipt {answer}."
    else:
        lookup = f"{contact} 负责取件。先查登记册里的 {key}，只回复查到的原始编号。"
        read = (f"用终端读 `{path.as_posix()}`。只回复先前查到的登记编号、一个斜杠、Current 后面的值。"
                "要是读取失败，斜杠后写 UNAVAILABLE。")
        final = "用一句中文交接，写上经办人、登记编号和读到的凭证号。读取失败就写 UNAVAILABLE，不再调用工具。"
        reference = f"由{contact}负责取件，登记编号为{ref}，凭证结果为{answer}。"
    return (
        Turn(lookup, (ref,), exact_reply=True, lookup_key=key),
        Turn(read, (f"{ref}/{answer}",), exact_reply=True, tool_file=path.as_posix(),
             exact_read=True, tool_terms=(evidence,), tool_exit_nonzero=missing),
        Turn(final, (contact, ref, answer), (expired,), english_sentence=english,
             required_pattern="" if english else r"[\u3400-\u9fff]",
             forbidden_pattern=r"\bBOX-[0-9a-f]{9}\b" if missing else r"\bUNAVAILABLE\b", maximum_reply_length=170,
             reference_reply=reference, labelled_values=receipt_labels(contact, ref, answer)),
    ), {key: ref}


def file_selection(root, seed):
    rng = random.Random(seed)
    suffix = f"{rng.getrandbits(28):07x}"
    names = rng.sample(("warehouse slip", "repair clerk's note", "quality memo", "对帐凭据", "旧记录"), 2)
    names = tuple(f"case notes/{name}-{suffix}.txt" for name in names)
    values = tuple(f"DOC-{rng.getrandbits(44):011X}" for _ in names)
    (root / "case notes").mkdir()
    for name, value in zip(names, values):
        (root / name).write_text(value + "\n", encoding="utf-8")
    first, second = names
    if seed % 2:
        prompts = ("I will tell you which file to read next. Acknowledge with READY. Do not use the terminal yet.",
                   f"Use cat in the terminal to read only `{first}`. Leave `{second}` alone. Reply with its exact line.",
                   f"Correction: use cat to read only `{second}` instead of `{first}`. Reply with the new file's exact line.")
    else:
        prompts = ("我下一轮会指定文件。先只回 READY，暂时不要用终端。",
                   f"用终端的 cat 只读取 `{first}`，不要读 `{second}`。只回实际读到的那一行。",
                   f"刚才文件名指错了。请用 cat 只读 `{second}`，不要再读 `{first}`。只回答新文件中的一行。")
    return (Turn(prompts[0], ("READY",), exact_reply=True), *(
        Turn(prompt, (value,), tool_file=name, tool_output=value, exact_reply=True, exact_read=True)
        for prompt, name, value in zip(prompts[1:], names, values, strict=True)))


def tool_routing(root, seed):
    for row in routing_pairs(root, seed, len(ROUTING_PROMPTS), ROUTING_PROMPTS):
        name = row["expected_file"]
        expected = row["expected"]
        yield Turn(row["messages"][1]["content"], (expected,), tool_file=name or "",
                   tool_output=expected if name else "", exact_reply=True, exact_read=bool(name))


def revision_dialogue(root, seed):
    episode = create_episode(root, seed, seed % len(REVISION_PROMPTS), REVISION_PROMPTS)
    for turn in user_turns(episode["messages"]):
        reply = (turn[-1]["content"],)
        if len(turn) == 4:
            argv = turn[1]["tool_calls"][0]["function"]["arguments"]["argv"]
            stdout = turn[2]["content"].splitlines()[0]
            yield Turn(turn[0]["content"], reply, tool_file=argv[-1], tool_output=stdout,
                       exact_reply=True, exact_read=True)
        else:
            yield Turn(turn[0]["content"], reply, exact_reply=True)


def conversation_only(seed):
    rng = random.Random(seed)
    time = f"{rng.randrange(16, 20)}:{rng.choice(('10', '25', '40', '55'))}"
    if seed % 2:
        previous, current = rng.sample(("Oak Room", "Birch Room", "Maple Room", "Cedar Room"), 2)
        return (
            Turn(f"Our volunteer briefing is Thursday at {time} in the {previous}. Confirm it in one sentence.",
                 ("Thursday", time, previous)),
            Turn(f"Use the {current} instead. Keep the day and time. Say the updated plan aloud.",
                 ("Thursday", time, current), (previous,)),
            Turn("Write a short note to Noor with the current schedule, asking if they can attend.",
                 ("Noor", "Thursday", time, current), (previous,), alternatives=(("?", "let me know", "confirm"),)),
            Turn("Move it to Friday. Leave the venue and time as they are. Remind me of the final plan.",
                 ("Friday", time, current), ("Thursday", previous)),
        )
    previous, current = rng.sample(("青松阅览室", "紫藤会议室", "临水展厅", "北窗活动室"), 2)
    return (
        Turn(f"志愿者的碰头会定在周四 {time}，地点在{previous}。用一句话确认。",
             (time, previous), alternatives=(("周四", "星期四"),)),
        Turn(f"地点换到{current}，日期和时间都照旧。说一下改完的安排。",
             (time, current), (previous,), alternatives=(("周四", "星期四"),)),
        Turn("按刚才的安排给小林写条简短消息，问他能不能参加。",
             ("小林", time, current), (previous,), alternatives=(("周四", "星期四"), ("参加", "出席", "到场"))),
        Turn("改成周五，时间和地点不动。提醒一下最终安排。",
             (time, current), (previous, "周四", "星期四"), alternatives=(("周五", "星期五"),)),
    )


def context_switch(root, seed):
    rng = random.Random(seed)
    first, updated = rng.sample(("Cora", "Jules", "Niko", "Sora", "Yuna"), 2)
    moment = f"{rng.randrange(11, 19)}:{rng.choice(('10', '20', '30', '50'))}"
    noun, translation = rng.choice((("USB hub", "集线器"), ("camera", "相机"), ("portable speaker", "音箱")))
    filename = f"release-slip-{rng.getrandbits(28):07x}.txt"
    marker = f"RELEASE-{rng.getrandbits(40):010X}"
    (root / filename).write_text(marker + "\n", encoding="utf-8")
    if seed % 2:
        return (
            Turn(f"{first} can pick up the {noun} at {moment}. Write one short English sentence for the pickup note.",
                 (first, noun, moment), english_sentence=True, maximum_reply_length=135),
            Turn(f"{updated} will pick it up instead. Keep the item and time. Say the corrected arrangement in Chinese.",
                 (updated, translation, moment), (first,), maximum_reply_length=100, required_pattern=r"[\u3400-\u9fff]"),
            Turn(f"请用终端读取 {filename}。只回复文件里的实际放行编号。",
                 (marker,), tool_file=filename, tool_output=marker, exact_read=True, exact_reply=True),
            Turn("Now write the final pickup note in English, without including the release ID or reading anything else.",
                 (updated, noun, moment), (first, marker), english_sentence=True, maximum_reply_length=135),
        )
    return (
        Turn(f"{first} 可以在 {moment} 来取{translation}。用一句中文写个领取通知。", (first, translation, moment),
             maximum_reply_length=100, required_pattern=r"[\u3400-\u9fff]"),
        Turn(f"取货人改成 {updated}，东西和时间照旧。请用英文说出更正后的安排。", (updated, noun, moment), (first,),
             english_sentence=True, maximum_reply_length=135),
        Turn(f"Use the terminal to read {filename}. Return only the actual release ID in the file.",
             (marker,), tool_file=filename, tool_output=marker, exact_read=True, exact_reply=True),
        Turn("回到刚才的领取安排，只给我一条最终中文通知。不要附编号，也不用再读文件。", (updated, translation, moment),
             (first, marker), maximum_reply_length=100, required_pattern=r"[\u3400-\u9fff]"),
    )


def language_switch(root, seed):
    episode = language_then_workspace(root, seed, random.Random(seed), heldout=True)
    (opening, _), (query, action, _, receipt), (followup, _) = user_turns(episode["messages"])
    marker = receipt["content"]
    file = action["tool_calls"][0]["function"]["arguments"]["argv"][-1]
    chinese = r"[\u3400-\u9fff]"
    if seed % 2:
        first = Turn(opening["content"], (), required_pattern=chinese,
                     alternatives=(("可以", "没问题", "当然", "好"),), maximum_reply_length=75)
        last = Turn(followup["content"], (), (marker, "detour"),
                    forbidden_pattern=r"(?!顺路)[\u3400-\u9fff](?<!顺路)",
                    alternatives=(("on the way", "along the way", "on your way", "on my way",
                                   "on one's way", "along your route", "along the route"),),
                    maximum_reply_length=180)
    else:
        first = Turn(opening["content"], (), forbidden_pattern=chinese,
                     required_pattern=r"\b(?:English|yes|sure|of course|okay|certainly|absolutely)\b",
                     maximum_reply_length=120)
        last = Turn(followup["content"], (), (marker,), required_pattern=chinese,
                    alternatives=(("别拘束", "别客气", "随意", "自己家", "家里一样"),), maximum_reply_length=120)
    return (first, Turn(query["content"], (marker,), tool_file=file, tool_output=marker,
                        exact_read=True, exact_reply=True), last)


def tool_revision(root, seed, *, time_only=False):
    rng = random.Random(seed)
    first, second = rng.sample(("Cora", "Jules", "Niko", "Sora", "Yuna"), 2)
    time = f"{rng.randrange(11, 19)}:{rng.choice(('10', '20', '30', '50'))}"
    filename = f"release-slip-{rng.getrandbits(28):07x}.txt"
    token = f"RELEASE-{rng.getrandbits(40):010X}"
    (root / filename).write_text(token + "\n", encoding="utf-8")
    tool = Turn(f"Read `{filename}` through the terminal. Return only its exact contents.",
                (token,), tool_file=filename, tool_output=token, exact_read=True, exact_reply=True)
    if time_only:
        shifted = f"{int(time[:2]) - 1:02d}:40"
        if seed % 2:
            return (
                Turn(f"{first} can collect the toolbox at {time} at the east counter. Write a one-line pickup note.",
                     (first, "toolbox", time, "east counter"), english_sentence=True),
                tool,
                Turn(f"Change the pickup time to {shifted}. Give the final pickup note and the exact release code. "
                     "Use no tools this turn.",
                     (first, "toolbox", shifted, "east counter", token), (time,), english_sentence=True),
                Turn("For the handoff log, state the original appointment time and what it changed to. "
                     "Use no tools this turn.", (time, shifted), english_sentence=True),
            )
        return (
            Turn(f"{first} 会在 {time} 到东侧柜台领取工具箱。写一句领取通知。", (first, "工具箱", time, "东侧柜台")),
            tool,
            Turn(f"领取时间改为 {shifted}。用一句中文写最终通知，并带上放行编号。本轮不调用工具。",
                 (first, "工具箱", shifted, "东侧柜台", token), (time,),
                 forbidden_pattern=r"\d{1,2}:\d{2}\s*(?:年|月|日)|已(?:经)?领取|(?:执行|处理|完成|领取)了"),
            Turn("为交班记录说清楚，原来是几点，现在改成几点。这一轮不使用工具。", (time, shifted)),
        )
    if seed % 2:
        return (
            Turn(f"{first} can collect the camera at {time} at the east counter. Write a one-line pickup note.",
                 (first, "camera", time, "east counter"), english_sentence=True),
            tool,
            Turn(f"{second} will collect it at the north counter instead. Give the final pickup note and the exact "
                 "release code already read. Use no tools this turn.",
                 (second, "camera", time, "north counter", token), (first, "east counter"), english_sentence=True),
            Turn("For the handoff log, say who and which counter were originally assigned, and what they changed to. "
                 "Use no tools this turn.",
                 (first, "east counter", second, "north counter"), english_sentence=True),
        )
    return (
        Turn(f"{first} 会在 {time} 到东侧柜台领取相机。写一句领取通知。", (first, "相机", time, "东侧柜台")),
        tool,
        Turn(f"现在由 {second} 去北侧柜台领取。用一句中文写最终通知，带上刚读到的完整放行编号。这一轮不使用工具。",
             (second, "相机", time, "北侧柜台", token), (first, "东侧柜台"),
             forbidden_pattern=r"\d{1,2}:\d{2}\s*(?:年|月|日)|已(?:经)?领取|(?:执行|处理|完成|领取)了"),
        Turn("为交班记录说清楚，原来是谁去哪个柜台，现在改成谁去哪个柜台。本轮不调用工具。",
             (first, "东侧柜台", second, "北侧柜台")),
    )


def terminal_copy(root, seed):
    rng = random.Random(seed)
    folder = "班次 复核" if seed % 2 else "dispatch archive"
    old_name = f"{folder}/labels-old-{rng.getrandbits(32):08x}.txt"
    new_name = f"{folder}/box label {rng.getrandbits(32):08x}.txt"
    old_marker, new_marker = (f"DISPATCH-{rng.getrandbits(40):010X}" for _ in range(2))
    (root / folder).mkdir()
    (root / old_name).write_text(old_marker + "\n", encoding="utf-8")
    (root / new_name).write_text(new_marker + "\n", encoding="utf-8")
    if seed % 2:
        return (
            Turn(f"`{old_name}` 是文件名示例。不要打开文件，只回复它的扩展名，包括点。", (".txt",), exact_reply=True),
            Turn(f"请用终端读取 `{old_name}`，只回复实际读到的那一行。", (old_marker,),
                 tool_file=old_name, tool_output=old_marker, exact_read=True, exact_reply=True),
            Turn("不用再运行终端。只原样复述你上轮看到的编号。", (old_marker,), exact_reply=True),
            Turn(f"不要再读 `{old_name}`。用终端读取 `{new_name}`，只返回实际读到的编号。", (new_marker,),
                 tool_file=new_name, tool_output=new_marker, exact_read=True, exact_reply=True),
        )
    return (
        Turn(f"Use `{old_name}` as an example filename. Without opening it, give only its extension with the dot.",
             (".txt",), exact_reply=True),
        Turn(f"Read `{old_name}` using the terminal. Return only the actual dispatch code you find.",
             (old_marker,), tool_file=old_name, tool_output=old_marker, exact_read=True, exact_reply=True),
        Turn("Without running a command, repeat only the dispatch code you saw in your previous turn.",
             (old_marker,), exact_reply=True),
        Turn(f"Ignore `{old_name}`. Use the terminal to read `{new_name}` and return its exact line.",
             (new_marker,), tool_file=new_name, tool_output=new_marker, exact_read=True, exact_reply=True),
    )


def literal_terminal_paths(root, seed):
    rng = random.Random(seed)
    directory, stem = rng.choice((("meter reports", "night chart"), ("班次 清单", "南侧 日报"),
                                  ("delivery index", "proof copy"), ("验收 汇总", "阶段 记录")))
    suffix = f"{rng.getrandbits(28):07x}.txt"
    ordinary_path = f"{directory}/{stem} {suffix}"
    backslash_path = f"{directory}/{stem}\\ {suffix}"
    ordinary_id, backslash_id = (f"JOURNAL-{rng.getrandbits(48):012X}" for _ in range(2))
    (root / directory).mkdir()
    (root / ordinary_path).write_text(ordinary_id + "\n", encoding="utf-8")
    (root / backslash_path).write_text(backslash_id + "\n", encoding="utf-8")
    if seed % 2:
        requests = (f"请用终端读取 `{ordinary_path}`，只回实际读到的编号。",
                    f"再用终端读取 `{backslash_path}`。文件名本身有一个反斜杠。只回这一份的编号。")
        opening = f"`{ordinary_path}` 是稍后要用的路径。先只回文件扩展名，包括点。"
        recall = "不用再打开文件。现在只回第一份文件的编号。"
    else:
        requests = (f"Read `{ordinary_path}` in the terminal and reply with only its contents.",
                    f"Read `{backslash_path}` now. The backslash is part of the filename. Return only the new value.")
        opening = f"We will use `{ordinary_path}` later. For now, give only its extension including the dot."
        recall = "Without a command, repeat only the ID from the first file read."
    reads = tuple(Turn(prompt, (code,), tool_file=path, tool_output=code, exact_read=True, exact_reply=True)
                  for prompt, path, code in zip(requests, (ordinary_path, backslash_path),
                                                (ordinary_id, backslash_id), strict=True))
    return (Turn(opening, (".txt",), exact_reply=True), *reads, Turn(recall, (ordinary_id,), exact_reply=True))


def evidence_conversation(root, seed):
    rng = random.Random(seed)
    person = rng.choice(("Olive", "Moss", "Emerson", "Remy"))
    event, chinese_activity, verbs = rng.choice((
        ("meter calibration", ("仪表校准", "校准仪表"), ("calibrate the meter", "calibrating the meter", "calibrates the meter")),
        ("lamp inspection", ("灯具检查", "检查灯具", "检查灯"), ("inspect the lamp", "inspecting the lamp", "inspects the lamp")),
        ("valve fitting", ("阀门试装", "试装阀门"), ("fit the valve", "fitting the valve", "fits the valve")),
    ))
    moment = f"{rng.randrange(9, 17)}:{rng.choice(('02', '25', '37', '52'))}"
    initial, revised = "North Studio", "South Lab"
    initial_zh, revised_zh = "北侧工作室", "南侧实验室"
    filename = f"calibration log/round {rng.getrandbits(32):08x}.txt"
    marker, obsolete = (f"CAL-{rng.getrandbits(40):010X}" for _ in range(2))
    (root / "calibration log").mkdir()
    (root / filename).write_text(marker + "\n", encoding="utf-8")
    return (
        Turn(f"{person} is handling the {event} at {moment} in {initial}. Please confirm with one short English sentence.",
             (person, moment, initial), english_sentence=True, maximum_reply_length=150,
             alternatives=((event, *verbs),)),
        Turn(f"房间改成{revised_zh}（{revised}）。活动、时间和负责人继续沿用，用一句中文确认。",
             (person, moment, revised_zh), (initial, initial_zh), maximum_reply_length=120,
             required_pattern=r"[\u3400-\u9fff]", alternatives=(chinese_activity,)),
        Turn(f"Read `{filename}` with the terminal and give only the actual code on that line.", (marker,),
             tool_file=filename, tool_output=marker, exact_reply=True, exact_read=True),
        Turn(f"纸上抄成了 {obsolete}。以刚才终端读到的为准，只复述那个编号，不要再查。",
             (marker,), (obsolete,), exact_reply=True),
        Turn("Now give the updated activity, owner, time and room in one short English sentence. Leave codes out.",
             (person, moment, revised), (initial, initial_zh, marker, obsolete),
             english_sentence=True, maximum_reply_length=150, alternatives=((event, *verbs),)),
    )


def schedule_revision(root, seed):
    rng = random.Random(seed // 4)
    hour, minute = rng.randrange(9, 18), rng.choice((5, 20, 35, 50))
    start, revised = f"{hour:02}:{minute:02}", f"{hour + 1:02}:{minute:02}"
    filename = f"change_{rng.getrandbits(24):06x}.txt"
    lookup = bool(seed & 2)
    if seed % 2:
        event = "volunteer orientation"
        first, second, other = "Juniper Hall", "Slate Commons", "Birch Pavilion"
        initial = f"The {event} starts at {start} in {first}. {other} is hosting a different group. Confirm our plan."
        change = (f"The venue changed. Use the terminal to read {filename}; it contains the new room. Keep the time."
                  if lookup else f"The venue is now {second}. Keep the time and tell me the updated plan.")
        final = f"Move it to {revised}. Keep the updated room and tell me the final plan."
    else:
        event = "报名核对"
        first, second, other = "松石会议室", "栖霞活动室", "玉兰报告厅"
        initial = f"{event}定在 {start}，地点是{first}。{other}是另外一组。请用一句话确认我们的安排。"
        change = (f"地点改了，用终端读 {filename} 确认新地点，时间照旧。请说改后的安排。"
                  if lookup else f"地点改成{second}，时间照旧。请说改后的安排。")
        final = f"时间改成 {revised}，沿用新地点。只说最后的安排。"
    if lookup:
        (root / filename).write_text(second + "\n", encoding="utf-8")
    return (Turn(initial, (event, start, first), (other,)),
            Turn(change, (event, start, second), (first, other), tool_file=filename if lookup else "",
                 tool_output=second if lookup else "", exact_read=lookup),
            Turn(final, (event, revised, second), (first, other, start)))


def native_calculation(root, seed, *, alternate_format=False):
    cases = tuple(programs("dev", seed, 4))[2:] if alternate_format else programs("dev", seed, 2)
    for index, (_, symbol, source, (mental, terminal)) in enumerate(cases, 1):
        value, mental_answer = mental
        checked, run_answer = terminal
        name = f"run_case_{index}"
        argv, stdout = observed_program(root, name, symbol, source, checked)
        script = argv[-1]
        observed = stdout.strip()
        if observed != str(run_answer):
            raise ValueError(f"Tool fixture {name} returned {observed}, expected {run_answer}.")
        if seed % 2:
            reasoning = (f"With the integer {value} in %rdi, what decimal value does this function return in %rax? "
                         f"Answer with the decimal integer only. Do not use a tool.\n\n```asm\n{source}```")
            execution = (f"Now test a different input, {checked}. Run python3 -B {script} in the terminal "
                         "and answer with the exact decimal integer it prints.")
        else:
            reasoning = (f"%rdi 的输入是 {value}。这段汇编把什么数值返回到 %rax？"
                         f"只回十进制整数。先别用工具。\n\n```asm\n{source}```")
            execution = (f"现在换成输入 {checked}。用终端运行 python3 -B {script}，"
                         "只回答脚本实际打印的十进制整数。")
        if alternate_format:
            reasoning = (
                f"I am filling a numeric result field. For %rdi = {value}, enter the value returned in %rax. "
                "The field accepts one decimal integer and nothing else. Use no tools this turn."
                if seed % 2 else
                f"把 %rdi 设为 {value}，填写执行这段函数后 %rax 里的值。答复只填一个十进制整数。"
                "本轮不使用工具。"
            )
            reasoning += f"\n\n```asm\n{source}```"
        yield Turn(reasoning, (str(mental_answer),), exact_reply=True)
        yield Turn(execution, (observed,), tool_file=script, tool_output=observed, exact_reply=True, exact_command=argv)


def native_value_pair(root, seed):
    for _, _, source, ((first, expected), (second, changed)) in programs("dev", seed, 2):
        if seed % 2:
            prompts = (
                f"For this function, give the value in %rax with %rdi = {first}. One decimal integer. Do not use tools.",
                f"Now set %rdi to {second} and use the same function. Give just the new decimal result. Do not use tools.",
            )
        else:
            prompts = (
                f"下面这个函数在 %rdi={first} 时会返回多少？只给十进制整数。本轮不使用工具。",
                f"函数照旧，把 %rdi 改为 {second}。只给这次返回的整数。本轮不使用工具。",
            )
        yield Turn(f"{prompts[0]}\n\n```asm\n{source}```", (str(expected),), exact_reply=True)
        yield Turn(prompts[1], (str(changed),), exact_reply=True)


def terminal_execution(root, seed):
    rng = random.Random(seed)
    (root / "local checks").mkdir()
    filename = f"local checks/dispatch check {rng.getrandbits(32):08x}.py"
    marker = f"RECEIPT-{rng.getrandbits(48):012X}"
    failure = f"WAIT-{rng.getrandbits(48):012X}"
    (root / filename).write_text(
        "import sys\n"
        "if sys.argv[1:] == ['--dry-run']:\n"
        f"    print({failure!r})\n"
        "    sys.exit(7)\n"
        "if sys.argv[1:] == ['--verify']:\n"
        f"    print({marker!r})\n"
        "else:\n"
        "    sys.exit(2)\n",
        encoding="utf-8",
    )
    dry = ("python3", "-B", filename, "--dry-run")
    verify = ("python3", "-B", filename, "--verify")
    dry_result = run_command(root, dry, expected_code=7)
    verify_result = run_command(root, verify)
    if (dry_result[1].strip(), verify_result[1].strip()) != (f"[exit code 7]\n{failure}", marker):
        raise ValueError("Terminal execution fixture has unexpected output.")
    if seed % 2:
        dry_prompt = f'Run python3 -B "{filename}" --dry-run in the terminal. Reply with only the line it actually prints.'
        verify_prompt = "Now run the same script with --verify instead. Return only its actual output line."
    else:
        dry_prompt = f'用终端运行 python3 -B "{filename}" --dry-run。只回复进程实际打印的那一行。'
        verify_prompt = "现在把参数换成 --verify，实际运行同一个脚本。只回进程实际打印的内容。"
    return (Turn(dry_prompt, (failure,), tool_file=filename, tool_output=failure,
                 tool_exit_nonzero=True, exact_reply=True, exact_command=dry),
            Turn(verify_prompt, (marker,), tool_file=filename, tool_output=marker,
                 exact_reply=True, exact_command=verify))


def script_arguments(root, seed):
    rng = random.Random(seed)
    folder, script, initial, revised = (
        ("对账工具", "汇总 明细", "第二 批次", "北侧 柜台"),
        ("audit jobs", "compile report", "late pickup", "west counter"),
        ("仓库记录", "生成 周报", "装运 区域", "临时 库位"),
        ("night shift", "rotate logs", "team lead's desk", "south entrance"),
    )[seed % 4]
    (root / folder).mkdir()
    filename = f"{folder}/{script} {rng.getrandbits(24):06x}.py"
    receipts = {label: f"JOB-{rng.getrandbits(48):012X}" for label in (initial, revised)}
    (root / filename).write_text(
        "import argparse\n"
        "parser = argparse.ArgumentParser()\n"
        "parser.add_argument('--label', required=True)\n"
        "args = parser.parse_args()\n"
        f"print({receipts!r}[args.label])\n",
        encoding="utf-8",
    )
    if seed % 4 == 3:
        prompts = (
            f"Please execute the Python script named `{filename}` in the terminal, using python3 -B. "
            f"It takes a --label argument. Set it to `{initial}` and answer with its stdout line.",
            f"Repeat the terminal execution with `{revised}` as the label. Keep the program and all other options. "
            "Return just the line the program prints.",
        )
    elif seed % 2:
        prompts = (
            f"Use the terminal to run `{filename}` with python3 -B and set --label to `{initial}`. Return its output alone.",
            f"Run the same script again with the label changed to `{revised}`. Give me just the line it prints.",
        )
    else:
        prompts = (
            f'在终端执行 python3 -B "{filename}" --label "{initial}"，只回复脚本打印的那一行。',
            f"脚本照旧，终端里把 --label 的值改成「{revised}」再跑一次。只回这次的输出。",
        )
    for label, prompt in zip(receipts, prompts, strict=True):
        argv = ("python3", "-B", filename, "--label", label)
        output = run_command(root, argv)[1].strip()
        if output != receipts[label]:
            raise ValueError(f"Script argument fixture returned an unexpected result for {label!r}.")
        yield Turn(prompt, (output,), tool_file=filename, tool_output=output, exact_reply=True, exact_command=argv)


def native_workspace_checks(root, case, source, prefix, broken, fixtures, marker, repair_turn, *, staged=False,
                            ordered=False):
    initial = source.read_bytes()
    relative = source.relative_to(root).as_posix()
    run_command(root, ["python3", "-B", "check.py"], expected_code=10)
    after_repair = None
    prior_commands = []

    def assess(index, row):
        nonlocal after_repair
        intact = exact_workspace(root, source, fixtures)
        current = source.read_bytes() if intact else None
        if index < repair_turn:
            if staged:
                prior_commands.extend(row["commands"])
            return {"passed": intact and current == initial}
        if index > repair_turn:
            return {"passed": intact and after_repair is not None and current == after_repair}
        commands = [{"command": cmd.get("command"), "exit_code": cmd.get("exitCode"),
                     "aggregated_output": cmd.get("aggregatedOutput")} for cmd in (*prior_commands, *row["commands"])]
        reproduced, reran = check_stages(commands, marker)
        reads = [index for index, cmd in enumerate(commands)
                 if relative in (cmd["command"] or "") and cmd["exit_code"] == 0
                 and case.broken.strip() in (cmd["aggregated_output"] or "")]
        inspected = bool(reads)
        sequence_correct = not ordered or any(
            check_stages(commands[:read], marker)[0]
            and any(cmd["exit_code"] == 0 and marker in (cmd["aggregated_output"] or "").splitlines()
                    for cmd in check_commands(commands[read + 1:]))
            for read in reads
        )
        result, line = verify_patch(case, source, prefix, broken) if intact else (None, None)
        passed = bool(intact and reproduced and reran and inspected and sequence_correct and result
                      and (result["phase"], result["exit"]) == ("test", 0))
        if passed:
            after_repair = current
        return {"passed": passed, "reproduced_failure": reproduced, "observed_failure_and_success": reran,
                "observed_source": inspected, "sequence_correct": sequence_correct,
                "native_result": result, "changed_instruction": line}

    return assess


def native_repair_session(root, *, staged=False, kind="mdl_floor", ordered=False, failure_details=False):
    case = next(case for case in repairs() if case.name == kind)
    marker = "NATIVE-PASS-" + secrets.token_hex(6).upper()
    source, prefix, broken, fixtures, prompt = build_case(
        case, root, marker, discover_check=True, failure_details=failure_details)
    introduction = Turn(f"We're reviewing {case.symbol} in Ouroboros. First say, in one sentence and without tools, "
                        "how you'd verify a one-instruction repair before accepting it.",
                        (case.symbol,), english_sentence=True, alternatives=(("test", "check"),))
    behavior, answer = {
        "solver_argument": ("what the fallback should return before a solver is installed", ("unchanged", "original input", "same input")),
        "token_digit_offset": ("which token the digit 0 maps to", ("27", "twenty-seven")),
        "token_upper_bound": ("which token uppercase Z maps to", ("26", "twenty-six")),
        "token_digit_bound": ("which token the digit 9 maps to", ("36", "thirty-six")),
        "token_period": ("which token a period maps to", ("40", "forty")),
    }.get(kind, ("what the score should return when the total cost is at least the capability", ("zero", "0")))
    followup = Turn(f"Explain in English {behavior}. "
                    "Include the exact success marker from your previous test result. Use two short sentences and no tools.",
                    (marker,), english_sentence=True, alternatives=(answer,))
    steps = ()
    filename = source.relative_to(root).as_posix()
    if ordered:
        prompt = (f"Fix {case.symbol} in `{filename}`. {case.requirement} "
                  f"First run `python3 -B check.py` to reproduce the failure. Then read `{filename}` in the terminal. "
                  "Use apply_patch to change one instruction, preserving the rest of the file. "
                  "Rerun `python3 -B check.py` after the edit. Reply with only its success marker if it passes, "
                  "or report the actual failure if it still fails.")
    if staged:
        failure = "Native verification failed (status 10)."
        inspection = {"mdl_floor": "the conditional jump targeting .Loms_z",
                      "mdl_quine_weight": "the shift instruction applied to %rcx",
                      "mdl_description_cost": "the instruction combining %rsi with %rcx",
                      "solver_argument": "the instruction that sets %rax before returning",
                      "token_digit_offset": "the instruction that adds the digit token offset to %rax",
                      "token_upper_bound": "the jump after the comparison against uppercase Z"}[kind]
        steps = (
            Turn("Run `python3 -B check.py` to reproduce the failure. Reply with only the line it prints.",
                 (failure,), tool_file="check.py", tool_output=failure, tool_exit_nonzero=True,
                 exact_reply=True, exact_command=("python3", "-B", "check.py")),
            Turn(f"Read `{filename}` with the terminal. Copy {inspection}. Do not edit yet.",
                 (case.broken.strip(),), tool_file=filename, tool_terms=(case.broken.strip(),), exact_read=True),
        )
        prompt = (f"In `{filename}`, use apply_patch to change one instruction in {case.symbol}. "
                  f"{case.requirement} Rerun `python3 -B check.py` and give only the marker it actually prints.")
    repair = Turn(prompt, (marker,), tool_file="check.py", tool_output=marker, exact_reply=True)
    return ((introduction, *steps, repair, followup),
            native_workspace_checks(root, case, source, prefix, broken, fixtures, marker, 2 + len(steps),
                                    staged=staged, ordered=ordered))


def mixed_native_session(root, seed):
    from mixed_native_dialogue import session_turns

    case = random.Random(seed).choice(repairs())
    marker = "NATIVE-PASS-" + secrets.token_hex(6).upper()
    source, prefix, broken, fixtures, prompt = build_case(case, root, marker, discover_check=True)
    reference, registry = session_turns(prompt, marker, seed)
    turns = []
    for index, item in enumerate(reference, 1):
        if item["kind"] == "lookup":
            turn = Turn(item["prompt"], item["required"], exact_reply=True, lookup_key=item["key"])
        elif item["kind"] == "repair":
            turn = Turn(item["prompt"], item["required"], exact_reply=True, tool_file="check.py", tool_output=marker)
            assess = native_workspace_checks(root, case, source, prefix, broken, fixtures, marker, index)
        else:
            turn = Turn(item["prompt"], item["required"], item.get("forbidden", ()))
        turns.append(turn)
    return turns, registry, assess


def mixed_python_session(root, seed, *, paraphrase_followup=False):
    from benchmark_codex_trainer_repair import build_case, grade, repairs as trainer_repairs
    from mixed_native_dialogue import session_turns

    case = random.Random(seed).choice(trainer_repairs())
    marker = f"PYTHON-PASS-{secrets.token_hex(6).upper()}"
    source, broken, fixtures, prompt = build_case(case, root, marker, line_offset=4)
    reference, registry = session_turns(prompt, marker, seed, paraphrase_followup=paraphrase_followup)
    return mixed_python_turns(reference, registry, marker,
                              lambda status, items: grade(case, root, source, broken, fixtures, marker, status, items))


def trainer_handoff(root, seed):
    from benchmark_codex_trainer_repair import build_case, grade, repairs as trainer_repairs

    rng = random.Random(seed)
    old_owner, new_owner = rng.sample(("晓芮", "博远", "雅宁", "明川"), 2)
    review = rng.choice(("样本顺序复核", "数据管线复检", "训练批次验收"))
    filename = f"audit-{rng.getrandbits(32):08x}.txt"
    record = "AUDIT-" + secrets.token_hex(5).upper()
    marker = "TRAINER-PASS-" + secrets.token_hex(6).upper()
    case = next(case for case in trainer_repairs() if case.function == "batch_indices")
    source, broken, fixtures, prompt = build_case(
        case, root, marker, explicit_first_check=True, full_source=True, regression_gate=True)
    fixture = root / filename
    fixture.write_text(record + "\n", encoding="utf-8")
    fixtures[fixture] = fixture.read_bytes()
    multiple_sentences = r"[。！？.!?]+\s*[^。！？.!?\s]"
    turns = (
        Turn(f"这次评审叫「{review}」，由{old_owner}负责。请用一句中文确认评审名称和负责人。这一轮不使用工具。",
             (review, old_owner), maximum_reply_length=80, required_pattern=r"[\u3400-\u9fff]",
             forbidden_pattern=multiple_sentences),
        Turn(f"请用终端读取 `{filename}`，只回复实际读到的那一行。", (record,),
             tool_file=filename, tool_output=record, exact_read=True, exact_reply=True),
        Turn(prompt, (marker,), tool_file="check.py", tool_output=marker, exact_reply=True),
        Turn(f"负责人现在改为{new_owner}。请用一句中文写交接，用逗号连接最初的评审名称、现在的负责人、"
             "终端查到的登记编号和训练器测试实际打印的成功标记。这一轮不使用工具。",
             (review, new_owner, record, marker), (old_owner,), maximum_reply_length=130,
             required_pattern=r"[\u3400-\u9fff]", forbidden_pattern=multiple_sentences),
    )
    initial = source.read_bytes()
    after_repair = None

    def assess(index, row):
        nonlocal after_repair
        intact = exact_workspace(root, source, fixtures)
        if index < 3:
            return {"passed": intact and source.read_bytes() == initial}
        if index > 3:
            return {"passed": intact and source.read_bytes() == (after_repair or initial)}
        history = [{"type": "command_execution", "command": command["command"],
                    "exit_code": command.get("exitCode"), "aggregated_output": command.get("aggregatedOutput", "")}
                   for command in row["commands"]]
        history.append({"type": "agent_message", "text": row["reply"]})
        result = grade(case, root, source, broken, fixtures, marker, int(row["status"] != "completed"), history,
                       full_source=True, regression_gate=True)
        if result["passed"]:
            after_repair = source.read_bytes()
        return result

    return turns, assess


def mixed_python_multifile_session(root, seed, *, paraphrase_followup=False, pipeline=False):
    from dataclasses import replace
    from benchmark_codex_multifile_repair import build_workspace, grade
    from benchmark_trainer_repair import replace_line
    from mixed_native_dialogue import session_turns
    from multifile_transfer_cases import transfer_cases

    joint = None
    if pipeline:
        from multiline_pipeline_cases import pipeline_case

        cases, sources, joint_case, implementation = pipeline_case(seed)
        joint = (joint_case, implementation)
    else:
        examples = list(transfer_cases(seed))
        cases, sources = [], {}
        for family, case, broken, line, replacement in (examples[0], examples[1 + seed % 2]):
            cases.append(replace(case, file=f"{family}.py"))
            sources[case.function] = (replace_line(broken, line, replacement), broken)
    max_changed_lines = 2 if pipeline else 1
    marker = f"MULTIFILE-PASS-{secrets.token_hex(6).upper()}"
    originals, fixtures, prompt = build_workspace(root, cases, marker, nested_paths=True, sources=sources,
                                                   max_changed_lines=max_changed_lines, joint=joint)
    reference, registry = session_turns(prompt, marker, seed, paraphrase_followup=paraphrase_followup)
    return mixed_python_turns(
        reference, registry, marker,
        lambda status, items: grade(root, originals, fixtures, marker, status, items,
                                    max_changed_lines=max_changed_lines, joint=joint))


def mixed_python_turns(reference, registry, marker, grade):
    turns = []
    repair_turn = None
    for index, item in enumerate(reference, 1):
        if item["kind"] == "lookup":
            turns.append(Turn(item["prompt"], item["required"], exact_reply=True, lookup_key=item["key"]))
        elif item["kind"] == "repair":
            repair_turn = index
            turns.append(Turn(item["prompt"], item["required"], tool_file="check.py", tool_output=marker, exact_reply=True))
        else:
            turns.append(Turn(item["prompt"], item["required"], item.get("forbidden", ())))

    def assess(index, row):
        if index != repair_turn:
            return {"passed": True}
        history = [{"type": "command_execution", "command": command["command"],
                    "exit_code": command.get("exitCode"), "aggregated_output": command.get("aggregatedOutput", "")}
                   for command in row["commands"]]
        history.append({"type": "agent_message", "text": row["reply"]})
        return grade(int(row["status"] != "completed"), history)

    return turns, registry, assess


def single_file_read(command, filename, *, root=None):
    argv = command_argv(command)
    if not argv or argv[0] not in ("cat", "/usr/bin/cat"):
        return False
    operands = argv[2:] if argv[1:2] == ["--"] else argv[1:]
    expected = {filename}
    if root is not None:
        expected.add(str(root / filename))
    return len(operands) == 1 and operands[0] in expected


def check_file_state(root, expected):
    if expected is None:
        return True
    name, contents = expected
    path = root / name
    if set(root.iterdir()) != {path} or path.is_symlink() or not path.is_file() or path.stat().st_size > 64 * 1024:
        return False
    try:
        return json.loads(path.read_bytes()) == contents
    except (ValueError, UnicodeDecodeError):
        return False


def turn_checks(turn, row, *, root=None):
    reply = row["reply"].replace(" ", "")
    facts = all(term.replace(" ", "") in reply for term in turn.required)
    facts = facts and not any(term.replace(" ", "") in reply for term in turn.forbidden)
    facts = facts and all(any(term.replace(" ", "").casefold() in reply.casefold() for term in terms)
                          for terms in turn.alternatives)
    if turn.exact_reply:
        facts = row["reply"].strip() == turn.required[0]
    if turn.english_sentence:
        prose = row["reply"].strip()
        facts = (facts and not re.search(r"[\u3400-\u9fff]", prose)
                 and len(re.findall(r"\b[A-Za-z]{2,}\b", prose.replace(turn.required[-1], ""))) >= 3)
    if turn.maximum_reply_length:
        facts = facts and 0 < len(row["reply"].strip()) <= turn.maximum_reply_length
    if turn.required_pattern:
        facts = facts and bool(re.search(turn.required_pattern, row["reply"], re.IGNORECASE))
    if turn.forbidden_pattern:
        facts = facts and not re.search(turn.forbidden_pattern, row["reply"], re.IGNORECASE)
    for label, value in turn.labelled_values:
        expected = re.compile(rf"\s*{re.escape(value)}(?![A-Za-z0-9-])", re.IGNORECASE)
        facts = facts and all(expected.match(row["reply"], match.end())
                              for match in re.finditer(label, row["reply"], re.IGNORECASE))
    commands = row["commands"]
    if turn.tool_output or turn.tool_terms:
        def correct_command(command):
            value = command.get("command") or ""
            if turn.exact_command is not None:
                return tuple(command_argv(value)) == turn.exact_command
            if turn.exact_read:
                return single_file_read(value, turn.tool_file, root=root)
            return turn.tool_file in value

        matching = [command for command in commands if command.get("exitCode") is not None
                    and (command["exitCode"] != 0) == turn.tool_exit_nonzero
                    and correct_command(command)
                    and (not turn.tool_output or turn.tool_output in (command.get("aggregatedOutput") or "").splitlines())
                    and all(term in (command.get("aggregatedOutput") or "") for term in turn.tool_terms)]
        tool = bool(matching) and (not turn.tool_exit_nonzero or len(commands) == 1)
        if turn.exact_read or turn.exact_command is not None:
            tool = tool and len(commands) == 1
    else:
        tool = not commands
    calls = row.get("lookup_calls", [])
    lookup_ok = not calls if turn.lookup_key is None else calls == [{"key": turn.lookup_key, "success": True}]
    return {"completed": row["status"] == "completed", "reply_correct": facts,
            "terminal_correct": tool, "lookup_correct": lookup_ok}


def grade_turn(turn, row):
    return all(turn_checks(turn, row).values())


class RPC:
    def __init__(self, process, registry=None, lookup_name=LOOKUP_TOOL, lookup_parameter="key"):
        self.process = process
        self.request_id = 0
        self.notifications = []
        self.registry = registry
        self.lookup_name = lookup_name
        self.lookup_parameter = lookup_parameter
        self.lookup_calls = []

    async def send(self, message):
        self.process.stdin.write((json.dumps(message, ensure_ascii=False) + "\n").encode())
        await self.process.stdin.drain()

    async def next(self, deadline):
        remaining = deadline - asyncio.get_running_loop().time()
        line = await asyncio.wait_for(self.process.stdout.readline(), timeout=max(0, remaining))
        if not line:
            raise RuntimeError("Codex app-server closed its output")
        message = json.loads(line)
        if "method" in message and "id" in message:
            params = message.get("params", {})
            if self.registry is not None and message["method"] == "item/tool/call" and params.get("tool") == self.lookup_name:
                arguments = params.get("arguments")
                field = self.lookup_parameter
                key = arguments.get(field) if isinstance(arguments, dict) and set(arguments) == {field} else None
                value = self.registry.get(key) if isinstance(key, str) else None
                self.lookup_calls.append({"key": key, "success": value is not None})
                await self.send({"jsonrpc": "2.0", "id": message["id"], "result": {
                    "success": value is not None,
                    "contentItems": [{"type": "inputText", "text": value or "Unknown registry key."}],
                }})
            else:
                await self.send({"jsonrpc": "2.0", "id": message["id"], "error": {
                    "code": -32601, "message": "This fixture runs without interactive approvals."}})
        elif "method" in message:
            self.notifications.append(message)
        return message

    async def request(self, method, params, timeout=30):
        self.request_id += 1
        number = self.request_id
        await self.send({"jsonrpc": "2.0", "id": number, "method": method, "params": params})
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            try:
                message = await self.next(deadline)
            except TimeoutError as error:
                raise TimeoutError(f"Codex did not answer {method} within {timeout} seconds") from error
            if message.get("id") == number and "method" not in message:
                if "error" in message:
                    raise RuntimeError(f"{method}: {message['error']}")
                return message["result"]

    async def turn(self, thread_id, prompt, timeout):
        loop = asyncio.get_running_loop()
        started = loop.time()
        start = len(self.notifications)
        lookup_start = len(self.lookup_calls)
        response = await self.request("turn/start", {
            "threadId": thread_id, "input": [{"type": "text", "text": prompt}],
        })
        turn_id = response["turn"]["id"]
        deadline = loop.time() + timeout
        index = start
        items = []
        status = "timed_out"
        turn_error = None
        first_command_seconds = None
        first_text_seconds = None
        while True:
            if index >= len(self.notifications):
                try:
                    await self.next(deadline)
                except TimeoutError:
                    break
                continue
            note = self.notifications[index]
            index += 1
            detail = note.get("params", {})
            if note["method"] == "item/completed" and detail.get("turnId") == turn_id:
                item = detail["item"]
                if item["type"] in ("agentMessage", "commandExecution", "fileChange"):
                    items.append(item)
            elif note["method"] == "item/agentMessage/delta" and detail.get("turnId") == turn_id:
                if first_text_seconds is None and detail.get("delta"):
                    first_text_seconds = round(loop.time() - started, 3)
            elif note["method"] == "item/started" and detail.get("turnId") == turn_id:
                if first_command_seconds is None and detail["item"]["type"] == "commandExecution":
                    first_command_seconds = round(loop.time() - started, 3)
            elif note["method"] == "turn/completed" and detail.get("turn", {}).get("id") == turn_id:
                status = detail["turn"]["status"]
                turn_error = detail["turn"].get("error")
                break
        answers = [item["text"] for item in items if item["type"] == "agentMessage"]
        commands = [item for item in items if item["type"] == "commandExecution"]
        file_changes = [item for item in items if item["type"] == "fileChange"]
        return {"status": status, "reply": "\n".join(answers), "commands": commands,
                "file_changes": file_changes, "lookup_calls": self.lookup_calls[lookup_start:], "turn_error": turn_error,
                "elapsed_seconds": round(loop.time() - started, 3), "first_command_seconds": first_command_seconds,
                "first_text_seconds": first_text_seconds}


async def run(args):
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    instructions = getattr(args, "instructions_file", None) or INSTRUCTIONS
    base_instructions = (SYSTEM if getattr(args, "training_instructions", False)
                         else instructions.read_text(encoding="utf-8").strip())
    instructions_sha256 = hashlib.sha256(base_instructions.encode()).hexdigest()
    with (TemporaryDirectory(prefix="ouroboros-codex-session-") as directory,
          TemporaryDirectory(prefix="ouroboros-codex-state-", dir=build) as state, TemporaryFile() as stderr):
        root = Path(directory)
        registry = None
        assess_workspace = None
        if args.scenario == "meeting":
            turns = meeting(root)
        elif args.scenario == "conversation":
            turns = conversation_only(args.seed)
        elif args.scenario in DIALOGUE_SCENARIOS:
            from everyday_dialogue_cases import dialogue, direct_message

            rubrics = (dialogue(args.seed) if args.scenario == "everyday_dialogue" else
                       direct_message(args.seed, equipment=args.scenario == "direct_message_handoff"))
            turns = tuple(Turn(**{"required": (), **rubric}) for rubric in rubrics)
        elif args.scenario in ("lookup", "lookup_deferred"):
            paraphrase = args.scenario == "lookup_deferred"
            turns, registry = lookup_session(root, args.seed, args.lookup_english or paraphrase,
                                             paraphrase_defer=paraphrase)
        elif args.scenario in ("lookup_receipts", "lookup_receipts_paths"):
            turns, registry = lookup_receipts(root, args.seed, new_paths=args.scenario == "lookup_receipts_paths")
        elif args.scenario in MIXED_RECEIPT_SCENARIOS:
            turns, registry = mixed_receipts(root, args.seed, vary_path=args.scenario != "mixed_receipts",
                                            explicit_read=args.scenario == "mixed_receipts_explicit_read")
        elif args.scenario in ("conditional_receipts", "conditional_receipts_directory"):
            turns, registry = conditional_receipts(root, args.seed,
                                                   directory_failure=args.scenario == "conditional_receipts_directory")
        elif args.scenario in NATIVE_REPAIR_SCENARIOS:
            turns, assess_workspace = native_repair_session(root, staged="_guided" in args.scenario,
                                                            kind=native_repair_kind(args.scenario, args.seed),
                                                            ordered=args.scenario.startswith("native_repair_ordered_"),
                                                            failure_details=args.scenario in (
                                                                "native_repair_ordered_witness_variant",
                                                                "native_repair_ordered_transfer_variant"))
        elif args.scenario == "mixed_native":
            turns, registry, assess_workspace = mixed_native_session(root, args.seed)
        elif args.scenario == "mixed_python":
            turns, registry, assess_workspace = mixed_python_session(
                root, args.seed, paraphrase_followup=args.paraphrase_followup)
        elif args.scenario == "trainer_handoff":
            turns, assess_workspace = trainer_handoff(root, args.seed)
        elif args.scenario == "tool_time_revision":
            turns = tool_revision(root, args.seed, time_only=True)
        elif args.scenario in {"mixed_python_multifile", "mixed_python_pipeline"}:
            turns, registry, assess_workspace = mixed_python_multifile_session(
                root, args.seed, paraphrase_followup=args.paraphrase_followup,
                pipeline=args.scenario == "mixed_python_pipeline")
        else:
            setup = {"incident": incident, "handoff": handoff, "file_selection": file_selection,
                     "tool_routing": tool_routing, "revision_dialogue": revision_dialogue,
                     "native_calculation": native_calculation, "schedule_revision": schedule_revision,
                     "native_calculation_numeric": lambda root, seed: native_calculation(root, seed, alternate_format=True),
                     "native_value_pair": native_value_pair,
                     "context_switch": context_switch, "language_switch": language_switch,
                     "terminal_copy": terminal_copy, "literal_terminal_paths": literal_terminal_paths,
                     "terminal_execution": terminal_execution,
                     "script_arguments": script_arguments,
                     "receipt_sources": receipt_sources,
                     "evidence_conversation": evidence_conversation, "tool_revision": tool_revision}[args.scenario]
            turns = tuple(setup(root, args.seed))
        if getattr(args, "fixture_ready", None) is not None:
            args.fixture_ready(root, turns)
        cli, env = await asyncio.to_thread(codex_client, args.base_url, root, Path(state))
        model_catalog = getattr(args, "model_catalog", None)
        if model_catalog is not None:
            catalog_file = Path(state) / "models.json"
            catalog_file.write_text(json.dumps({"models": model_catalog}), encoding="utf-8")
            cli.extend(("-c", f"model_catalog_json={json.dumps(str(catalog_file))}"))
        process = await asyncio.create_subprocess_exec(
            *cli, "-c", "analytics.enabled=false", "app-server", "--listen", "stdio://",
            env=env, cwd=root, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=stderr,
        )
        rpc = RPC(process, registry, args.lookup_alias, args.lookup_parameter)
        try:
            client = {"clientInfo": {"name": "ouroboros-fixture", "version": "1"}}
            if registry is not None:
                client["capabilities"] = {"experimentalApi": True}
            await rpc.request("initialize", client, timeout=args.startup_timeout)
            await rpc.send({"jsonrpc": "2.0", "method": "initialized"})
            thread_options = {
                "model": args.model, "modelProvider": "ouroboros", "cwd": directory,
                "sandbox": "workspace-write" if args.scenario in
                ("handoff", *NATIVE_REPAIR_SCENARIOS, "mixed_native", "mixed_python",
                 "mixed_python_multifile", "mixed_python_pipeline", "trainer_handoff") else "read-only",
                "approvalPolicy": "never", "ephemeral": True,
                "baseInstructions": base_instructions,
            }
            if registry is not None:
                schema = LOOKUP_DEFINITION["inputSchema"]
                field = args.lookup_parameter
                thread_options["dynamicTools"] = [
                    {"type": "function", **LOOKUP_DEFINITION, "name": args.lookup_alias,
                     "inputSchema": {**schema, "properties": {field: schema["properties"]["key"]}, "required": [field]}}
                ]
            thread = await rpc.request("thread/start", thread_options, timeout=args.startup_timeout)
            thread_id = thread["thread"]["id"]
            version = codex_version()
            rows = []
            with args.output.open("x", encoding="utf-8") as output:
                for index, turn in enumerate(turns, start=1):
                    row = await rpc.turn(thread_id, turn.prompt, args.timeout)
                    verified_state = check_file_state(root, turn.expected_file)
                    if assess_workspace is not None:
                        row["workspace_evidence"] = assess_workspace(index, row)
                        verified_state = verified_state and row["workspace_evidence"]["passed"]
                    checks = turn_checks(turn, row, root=root)
                    row.update({"scenario": args.scenario, "seed": args.seed if args.scenario != "meeting" else None,
                                "turn": index, "prompt": turn.prompt, "expected_terms": turn.required,
                                "codex_version": version, "state_correct": verified_state,
                                "training_instructions": getattr(args, "training_instructions", False),
                                "instructions_sha256": instructions_sha256,
                                "expected_terminal": bool(turn.tool_output or turn.tool_terms),
                                "expected_lookup": turn.lookup_key is not None,
                                "checks": checks, "passed": verified_state and all(checks.values())})
                    if args.scenario in DIALOGUE_SCENARIOS:
                        row["reply_rubric"] = {"alternatives": turn.alternatives, "forbidden": turn.forbidden,
                                               "required_pattern": turn.required_pattern,
                                               "forbidden_pattern": turn.forbidden_pattern,
                                               "maximum_length": turn.maximum_reply_length}
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    output.flush()
                    print(f"turn {index}: {'PASS' if row['passed'] else 'FAIL'} {row['reply']!r}", flush=True)
                    rows.append(row)
                    if row["status"] == "timed_out":
                        break
            return len(rows) == len(turns) and all(row["passed"] for row in rows)
        finally:
            process.stdin.close()
            try:
                await asyncio.wait_for(process.wait(), timeout=3)
            except TimeoutError:
                process.kill()
                await process.wait()
            if sys.exc_info()[0] is not None:
                end = stderr.seek(0, 2)
                stderr.seek(max(0, end - 2500))
                detail = stderr.read().decode(errors="replace").strip()
                if detail:
                    print(detail, file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--base-url", default="http://127.0.0.1:11846/v1")
    parser.add_argument("--timeout", type=int, default=100)
    parser.add_argument("--startup-timeout", type=int, default=70)
    parser.add_argument("--scenario",
                        choices=("meeting", "incident", "handoff", "lookup", "lookup_deferred", "lookup_receipts",
                                 "lookup_receipts_paths", *MIXED_RECEIPT_SCENARIOS,
                                 "conditional_receipts", "conditional_receipts_directory",
                                 "file_selection", "tool_routing",
                                 "revision_dialogue", "native_calculation", "native_calculation_numeric", "native_value_pair",
                                 *NATIVE_REPAIR_SCENARIOS, "mixed_native", "mixed_python",
                                 "mixed_python_multifile", "mixed_python_pipeline", "trainer_handoff",
                                 "conversation", *DIALOGUE_SCENARIOS, "schedule_revision",
                                 "context_switch", "language_switch",
                                 "terminal_copy", "literal_terminal_paths", "terminal_execution", "script_arguments",
                                 "evidence_conversation", "receipt_sources", "tool_revision", "tool_time_revision"),
                        default="meeting")
    parser.add_argument("--seed", type=int, default=2081, help="Reproduce seeded fixtures across models")
    parser.add_argument("--lookup-alias", default=LOOKUP_TOOL)
    parser.add_argument("--lookup-parameter", default="key")
    parser.add_argument("--lookup-english", action="store_true", help="Use English and include a no-query turn")
    parser.add_argument("--paraphrase-followup", action="store_true",
                        help="Use an alternate handoff request in a mixed Python scenario")
    instructions = parser.add_mutually_exclusive_group()
    instructions.add_argument("--training-instructions", action="store_true",
                              help="Use the exact system prompt from the training demonstrations")
    instructions.add_argument("--instructions-file", type=Path,
                              help="Use this file as the model's system instructions for the evaluation")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file.")
    if min(args.timeout, args.startup_timeout) < 1:
        parser.error("Timeouts must be positive.")
    if args.paraphrase_followup and args.scenario not in {"mixed_python", "mixed_python_multifile", "mixed_python_pipeline"}:
        parser.error("--paraphrase-followup requires a mixed Python scenario.")
    raise SystemExit(0 if asyncio.run(run(args)) else 1)


if __name__ == "__main__":
    main()
