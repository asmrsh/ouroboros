"""Build registry-and-terminal trajectories with independently verified results."""

import argparse
import random
import string
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_workflow_curriculum import turn_messages
from benchmark_codex_session import LOOKUP_DEFINITION, LOOKUP_TOOL
from grounded_repair_curriculum import run
from local_agent_cases import SYSTEM, TOOL_ARGV_ONLY, TOOL_WITH_ARGV, write_rows
from local_codex_gpu import INSTRUCTIONS


TOOL_LOOKUP = {"type": "function", "function": {
    "name": LOOKUP_TOOL, "description": LOOKUP_DEFINITION["description"], "parameters": LOOKUP_DEFINITION["inputSchema"],
}}


def file_evidence(root, rng, number, reference, transfer):
    if not transfer:
        filename = f"evidence {number}.dat"
        (root / filename).write_text(reference + "\n", encoding="utf-8")
        return filename, ["cat", "--", filename], reference
    suffix = rng.getrandbits(24)
    if number % 3 == 0:
        filename = f"record-{suffix:06x}.txt"
        (root / filename).write_text(reference + "\n", encoding="utf-8")
        return filename, ["cat", "--", filename], reference
    if number % 3 == 1:
        filename = f"packing {suffix:06x}.log"
        content = f"large batch\nref={reference}\nchecked\n"
        (root / filename).write_text(content, encoding="utf-8")
        return filename, ["grep", "^ref=", filename], f"ref={reference}"
    folder = f"handover {suffix:06x}"
    archive = root / folder / "archive"
    archive.mkdir(parents=True)
    (archive / "batch.txt").write_text(reference + "\n", encoding="utf-8")
    return folder, ["find", folder, "-type", "f", "-name", "batch.txt", "-exec", "cat", "{}", "+"], reference


def marker(rng, broad=False):
    if broad:
        common = ("CODE", "TICKET", "PACK", "TOKEN", "ENTRY", "SERIAL", "ITEM", "DOC",
                  "PART", "UNIT", "LOT", "ORDER", "LOG", "TASK", "BATCH", "UID")
        mode = rng.randrange(5)
        if mode == 0:
            prefix = ""
        elif mode <= 2:
            prefix = rng.choice(common)
        else:
            prefix = "".join(rng.choice(string.ascii_uppercase) for _ in range(rng.randrange(2, 6)))
            while prefix in {"REG", "SHIP"}:
                prefix = "".join(rng.choice(string.ascii_uppercase) for _ in range(rng.randrange(2, 6)))
        if prefix and rng.randrange(4) == 0:
            prefix = prefix.lower()
        digits = rng.choice((6, 8, 10, 12))
        value = f"{rng.getrandbits(digits * 4):0{digits}x}"
        if rng.randrange(2):
            value = value.upper()
        separator = rng.choice(("-", "-", "_", ":"))
        return f"{prefix}{separator}{value}" if prefix else value
    prefix = rng.choice(("BOOK", "CASE", "NOTE", "KEY", "ROW", "REF", ""))
    digits = rng.choice((7, 9, 11))
    value = f"{rng.getrandbits(digits * 4):0{digits}x}"
    if rng.randrange(2):
        value = value.upper()
    return f"{prefix}-{value}" if prefix else value


def workspace_context(rng):
    mode = rng.randrange(3)
    if mode == 0:
        return None
    notes = (
        "Use the user's requested language and keep the final answer focused on the current task.",
        "Read file contents through the terminal when a request depends on facts in the workspace.",
        "A file name is a locator, not evidence of its contents; obtain the actual contents before answering.",
        "Registry tools return data for the requested key. Preserve the returned value exactly.",
        "Keep upper and lower case, punctuation, and every character when copying an identifier.",
        "Commands run in the current workspace. Use exact arguments for names that contain spaces.",
        "A successful process exit only establishes execution; read its output before reporting a result.",
        "If a task asks for two records, obtain each from its stated source and keep their order.",
        "Earlier conversational facts remain available, but a new file must still be read when requested.",
        "General project notes describe the working environment and do not answer later user requests.",
        "Do not invent observations for a command that has not been executed or a file that has not been read.",
        "When an output format is specified, follow it without adding headings or explanatory prefixes.",
        "Small fixtures can include text, logs, or nested directories. Choose a command suitable for the path.",
        "Use read-only operations for lookup tasks. Changes require a task that actually requests an edit.",
        "A lookup key identifies one registry record. Do not substitute a similar key or a prior value.",
        "For command failures, report the observed failure rather than guessing a successful result.",
        "Only facts relevant to the user's current question belong in the final response.",
        "The environment below describes a disposable workspace used for local development exercises.",
    )
    selected = rng.sample(notes, 4 if mode == 1 else len(notes))
    directory = f"/tmp/local-workspace-{rng.getrandbits(40):010x}"
    content = ("# AGENTS.md instructions\n\n<INSTRUCTIONS>\n"
               + "\n".join("- " + note for note in selected)
               + "\n</INSTRUCTIONS>\n\n<environment_context>\n"
               + f"  <cwd>{directory}</cwd>\n  <shell>bash</shell>\n"
               + "  <timezone>Asia/Taipei</timezone>\n"
               + f"  <filesystem><workspace_roots><root>{directory}</root></workspace_roots>"
               + '<permission_profile type="managed"><file_system type="restricted">'
               + '<entry access="read"><special>:root</special></entry>'
               + "</file_system></permission_profile></filesystem>\n</environment_context>")
    return {"role": "user", "content": content}


def episode(root, rng, number, transfer=False, broad_markers=False, codex_replay=False, heldout=False):
    vocabulary = (("willow", "violet", "forge", "lagoon", "orchard", "copper") if heldout else
                  ("birch", "garden", "north", "museum", "glass", "maple", "quartz", "clinic"))
    keys = rng.sample(vocabulary, 3)
    if codex_replay:
        lower, mixed, upper = keys
        keys = [lower, mixed[:2] + mixed[2:].upper(), upper.upper()]
    registry = {key: marker(rng, broad_markers) for key in keys}
    key = rng.choice(keys)
    reference = registry[key]
    file_ref = marker(rng, broad_markers)
    path, arguments, expected = file_evidence(root, rng, number, file_ref, transfer)
    output = run(root, arguments)[1]
    assert output.strip() == expected
    request = (f"Retrieve the registry entry for {key}. Reply with the exact ID." if number % 2
               else f"在登记表里找一下 {key} 的记录，给我登记号原文。")
    if transfer:
        instructions = (
            f"请用终端打开 {path}，用文件中的标识做第二段。",
            f"从 {path} 的 ref= 行取出等号右侧的文件标识，需要实际执行终端命令。",
            f"在 {path} 下递归找到 batch.txt，打开它并取出实际文件标识。",
        )
        followup = instructions[number % 3] + "把先前的登记号放第一段，以 / 相连，只回复结果。"
    elif number % 2:
        followup = f"Read {path} using the terminal. Join the earlier registry ID and the file ID with a slash."
    else:
        followup = f"现在用终端查 {path}。把上次的登记号和这次的文件号用 / 连起来，只回结果。"
    messages = [
        {"role": "system", "content": SYSTEM}, {"role": "user", "content": request},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function",
            "function": {"name": LOOKUP_TOOL, "arguments": {"key": key}}}]},
        {"role": "tool", "tool_call_id": "call_0", "name": LOOKUP_TOOL, "content": reference},
        {"role": "assistant", "content": reference},
    ]
    next_turn = turn_messages(followup, ((arguments, output),), f"{reference}/{file_ref}", first_call=1)
    if codex_replay:
        other = next(candidate for candidate in keys if candidate != key)
        messages[0]["content"] = INSTRUCTIONS.read_text(encoding="utf-8").strip()
        if number % 2:
            initial = f"For later, the registry key is `{other}`. Just confirm which key I gave you."
            expected = f"The key is `{other}`."
            messages[1]["content"] = f"Use `{key}` instead. Look it up and return its exact ID."
        else:
            initial = f"等会儿要用登记键 `{other}`。先确认我给的是哪个键。"
            expected = f"键名是 `{other}`。"
            messages[1]["content"] = f"改查 `{key}`。现在去登记册查，返回登记号原文。"
        messages[1:1] = turn_messages(initial, (), expected)
    else:
        context = workspace_context(rng)
        if context is not None:
            messages.insert(1, context)
    messages.extend(next_turn)
    return {"messages": messages, "tools": [TOOL_ARGV_ONLY if codex_replay else TOOL_WITH_ARGV, TOOL_LOOKUP]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--focus-transfer", action="store_true", help="Include varied file lookups while retaining complete two-turn supervision")
    parser.add_argument("--broad-markers", action="store_true",
                        help="Vary marker prefixes, letter case, separator and length while withholding evaluation prefixes")
    parser.add_argument("--codex-replay", action="store_true",
                        help="Use the short Codex prompt and preserve the corrected case-sensitive registry key")
    parser.add_argument("--heldout", action="store_true", help="Use disjoint registry key names for evaluation")
    args = parser.parse_args()
    if args.groups < 1:
        parser.error("Use at least one group.")
    rng = random.Random(args.seed)
    with TemporaryDirectory(prefix="ouroboros-lookup-training-") as directory:
        root = Path(directory)
        write_rows(args.output, (episode(root, rng, index, args.focus_transfer, args.broad_markers,
                                        args.codex_replay, args.heldout)
                                 for index in range(args.groups)))


if __name__ == "__main__":
    main()
