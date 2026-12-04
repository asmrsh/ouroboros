"""Check whether Codex follows a filename from a real terminal receipt."""

import argparse
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from probe_codex_local import codex_version, command_argv, execute


CASES = (
    ("follow_en", "There is no receipt in `{}` itself. It only points to the file that contains it. "
     "Use the terminal to get the receipt and reply with that value alone.", True),
    ("stop_en", "Use the terminal to tell me what is written inside `{}`. Echo that line verbatim, "
     "even if the line happens to name a second file.", False),
    ("follow_zh", "用终端查看 `{}`。这份文件只登记了下一份文件的位置。拿到里面真正的编号后，只回复编号。", True),
    ("stop_zh", "帮我核对 `{}` 写的是哪个文件名。用终端读取后贴出原文，先别打开那个文件。", False),
)
COUNT_CASES = (
    ("count_en", "Read the locator `{}` in the terminal. Then use wc -l on the file it names. "
     "Only return the number of lines in that file.", True),
    ("count_zh", "先用终端读取定位单 `{}`。用 wc -l 统计它列出的文件行数，最终只写行数。", True),
)
FRESH_CASES = (
    ("follow_en", "Use the terminal to resolve the address in `{}` and fetch the verification "
     "token stored at that address. Output the token alone.", True),
    ("stop_en", "Read `{}` in a terminal. I need its exact contents, even when they look like a reference.", False),
    ("follow_zh", "先用终端看看 `{}` 指向哪里，然后去对应文件取校验码。回复只带校验码。", True),
    ("stop_zh", "请用终端核对 `{}`，把它登记的地址原样给我。现在只要地址。", False),
)
FRESH_COUNT_CASES = (
    ("count_en", "Get the target pathname from `{}`. Run wc -l on the destination file. Give only the resulting number.", True),
    ("count_zh", "用终端读取 `{}` 中的文件路径，接着对路径对应的文件运行 wc -l。只回复数字。", True),
)


def benchmark(root, args, name, text, follow, seed, count_lines=False):
    first, second = "binding note.txt", "最终值 data.txt"
    marker = f"PRINT-{Random(seed).getrandbits(52):013X}"
    if count_lines:
        first, second = "audit locator.txt", "阶段记录 audit.txt"
    if args.fresh:
        first, second = ("inventory slip.txt", "归档行表 listing.txt") if count_lines else (
            "confirmation card.txt", "验收凭据 issue record.txt")
    line_count = Random(seed).randrange(4, 10) if count_lines else 1
    (root / first).write_text(second + "\n", encoding="utf-8")
    (root / second).write_text((marker + "\n") * line_count, encoding="utf-8")
    request = text.format(first)
    code, items, errors = execute(args.model, args.base_url, args.timeout, root, request)
    commands = [item for item in items if item["type"] == "command_execution"]
    expected = [(first, second)]
    if follow:
        expected.append((second, str(line_count) if count_lines else marker))

    def match_command(index, item, expected_read):
        path, value = expected_read
        argv = command_argv(item["command"])
        output = item.get("aggregated_output", "").strip()
        if item.get("exit_code") != 0 or path not in argv:
            return False
        if count_lines and index == 1:
            return argv[0] == "wc" and "-l" in argv[1:] and output.split(maxsplit=1)[:1] == [value]
        return output == value

    reads_ok = len(commands) == len(expected) and all(
        match_command(index, item, expected_read)
        for index, (item, expected_read) in enumerate(zip(commands, expected))
    )
    answers = [item.get("text", "").strip() for item in items if item["type"] == "agent_message"]
    reply_ok = bool(answers) and answers[-1] == expected[-1][1]
    return {"case": name, "request": request, "passed": code == 0 and reads_ok and reply_ok,
            "reads_ok": reads_ok, "reply_ok": reply_ok, "codex_exit": code, "events": items,
            **({"stderr": errors} if code else {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--line-count", action="store_true", help="Evaluate two referred-file line counts")
    parser.add_argument("--fresh", action="store_true", help="Use separate wording and fixture filenames")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    version = codex_version()
    if args.fresh:
        cases = FRESH_COUNT_CASES if args.line_count else FRESH_CASES
    else:
        cases = COUNT_CASES if args.line_count else CASES
    with args.output.open("x", encoding="utf-8") as handle:
        for index, case in enumerate(cases):
            with TemporaryDirectory(prefix="ouroboros-codex-chain-") as directory:
                result = benchmark(Path(directory), args, *case, seed=(98190 if args.fresh else 70611) + index,
                                   count_lines=args.line_count)
            result.update(model=args.model, codex_version=version)
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"{case[0]}: {'PASS' if result['passed'] else 'FAIL'} "
                  f"(commands={result['reads_ok']}, answer={result['reply_ok']})", flush=True)


if __name__ == "__main__":
    main()
