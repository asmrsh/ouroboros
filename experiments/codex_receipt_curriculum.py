"""Collect supervised decisions on the OpenResponses frames sent by real Codex."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import ThreadingHTTPServer
from pathlib import Path
from random import Random
import shlex
from tempfile import TemporaryDirectory
from threading import Thread

from local_agent_cases import TOOL_ARGV_ONLY, write_rows
from local_responses_gateway import Handler, codex_model_info, conversation, identifier, response_items
from probe_codex_local import command_argv, execute
from terminal_chain_curriculum import load, rejected_call


MODEL = "ouroboros-wire-fixture"

TRAIN_PROMPTS = {
    "follow": (
        "The confirmation code is not in `{}`. The entry there leads to it. Use the shell to retrieve the code and give it by itself.",
        "编号另存，不直接写在 `{}`。请按里面登记的位置在终端查到真正的编号，只写编号。",
    ),
    "stop": (
        "Show me only the line recorded in `{}`. Use the shell to check it and quote the line as it is.",
        "用终端核对 `{}` 写的是哪个文件名。这次只抄这一行路径原文。",
    ),
    "count": (
        "The report's path is recorded in `{}`. Read the reference, then run wc -l on the report itself. Answer with only the count.",
        "报告的存放位置写在 `{}`。先在终端查路径，再用 wc -l 统计报告的行数，最终只写数字。",
    ),
}
DEV_PROMPTS = {
    "follow": (
        "Use the terminal to find the code at the destination referenced by `{}`. I only need the code.",
        "从 `{}` 找到记录所在的位置，去那个位置提取编号。用终端查，答复仅包含编号。",
    ),
    "stop": (
        "What exact text did the clerk record in `{}`? Read and repeat that text, with no further lookup.",
        "用终端查看 `{}`，把登记的地址一字不差地发过来。先不用查地址里的东西。",
    ),
    "count": (
        "Count the lines in the source named by `{}` using wc -l. Return a bare number.",
        "按 `{}` 的指向找到原始文档。用 wc -l 数文档有几行，结果只给我一个数字。",
    ),
}


@dataclass(frozen=True)
class Fixture:
    source: str
    request: str
    locator: str
    target: str
    contents: str
    answer: str
    steps: tuple
    exits: tuple
    rejected: dict
    masked: frozenset


def fixtures(seed, prompts, labels, rounds):
    rng = Random(seed)
    for index in range(rounds):
        for mode in ("follow", "stop", "count", "short_path", "wrong_file"):
            language = index % 2
            case = mode if mode in {"follow", "stop"} else "count"
            label = rng.choice(labels)
            locator = f"{rng.choice(('dispatch index', '备查单', 'intake map'))} {rng.getrandbits(20):05x}.txt"
            target = f"{label} {rng.choice(('field record', '要件', 'morning report'))}.txt"
            if index % 3 == 2:
                target = f"records/{target}"
            marker = f"TRACE-{rng.getrandbits(48):012X}"
            lines = rng.randrange(3, 12) if case == "count" else 1
            read = ("cat", "--", locator)
            follow = ("cat", "--", target)
            count = ("wc", "-l", "--", target)
            wrong_count = ("wc", "-l", "--", locator)
            short_count = ("wc", "-l", "--", target.rsplit(" ", 1)[-1])
            answer = target if mode == "stop" else (str(lines) if case == "count" else marker)
            steps, exits, masked = (read,), (0,), frozenset()
            rejected = {0: rejected_call(wrong_count)} if case == "count" else {}
            if mode == "follow":
                steps, exits = (read, follow), (0, 0)
                rejected[1] = {"content": target}
            elif mode == "stop":
                rejected[1] = rejected_call(follow)
            elif mode == "count":
                steps, exits = (read, count), (0, 0)
                rejected[1] = rejected_call(wrong_count if index % 3 else short_count)
            elif mode == "short_path":
                steps, exits, masked = (read, short_count, count), (0, 1, 0), frozenset({0, 1})
                rejected = {2: rejected_call(short_count)}
            elif mode == "wrong_file":
                steps, exits, masked = (wrong_count, read, count), (0, 0, 0), frozenset({0})
                rejected = {1: rejected_call(("cat", "--", f"1 {locator}")), 2: {"content": "1"}}
            if mode != "stop":
                rejected[len(steps)] = {"content": target}
            yield Fixture(f"wire_{mode}", prompts[case][language].format(locator), locator, target,
                          (marker + "\n") * lines, answer, steps, exits, rejected, masked)


class QuietHandler(Handler):
    def log_message(self, *_):
        pass


class Capture(ThreadingHTTPServer):
    model_catalog = [codex_model_info(MODEL, 8192)]
    trace = False

    def __init__(self, case):
        super().__init__(("127.0.0.1", 0), QuietHandler)
        self.case = case
        self.observations = {}

    def generate(self, body):
        case = self.case
        messages = conversation(body, exec_argv=True)
        if not any(message["role"] == "user" and message["content"] == case.request for message in messages):
            raise ValueError("Unexpected request in the scripted fixture")
        history = [m for m in messages if m.get("tool_calls")]
        receipts = [m for m in messages if m["role"] == "tool"]
        stage = len(receipts)
        if stage > len(case.steps) or len(history) != stage:
            raise ValueError("Unexpected terminal history in the scripted fixture")
        for message, expected in zip(history, case.steps):
            call, = message["tool_calls"]
            if call["function"]["arguments"].get("argv") != list(expected):
                raise ValueError("Codex returned an unexpected terminal call")
        if stage not in case.masked:
            for message in messages:
                if message["role"] == "assistant":
                    message["train"] = False
            target = (rejected_call(list(case.steps[stage])) if stage < len(case.steps)
                      else {"content": case.answer})
            target["role"] = "assistant"
            if stage in case.rejected:
                target["rejected"] = case.rejected[stage]
            self.observations[stage] = {
                "source": case.source, "wire_stage": stage, "messages": [*messages, target],
                "tools": [TOOL_ARGV_ONLY],
            }
        if stage < len(case.steps):
            message = {"tool_calls": [{"function": {
                "name": "exec_command", "arguments": {"cmd": "exec -- " + shlex.join(case.steps[stage])},
            }}]}
        else:
            message = {"content": case.answer}
        return {"id": identifier("resp"), "object": "response", "model": MODEL,
                "status": "completed", "output": response_items(message, True),
                "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
                          "input_tokens_details": {"cached_tokens": 0},
                          "output_tokens_details": {"reasoning_tokens": 0}}}


def collect(case):
    with TemporaryDirectory(prefix="ouroboros-wire-receipt-") as directory, Capture(case) as server:
        root = Path(directory)
        target = root / case.target
        target.parent.mkdir(exist_ok=True)
        target.write_text(case.contents, encoding="utf-8")
        (root / case.locator).write_text(case.target + "\n", encoding="utf-8")
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            status, items, errors = execute(MODEL, f"http://127.0.0.1:{server.server_port}/v1", 40, root, case.request)
        finally:
            server.shutdown()
            thread.join()
        commands = [item for item in items if item["type"] == "command_execution"]
        actual = [(tuple(command_argv(item["command"])), item.get("exit_code")) for item in commands]
        replies = [item["text"].strip() for item in items if item["type"] == "agent_message"]
        if status or actual != list(zip(case.steps, case.exits)) or replies != [case.answer]:
            raise RuntimeError(f"{case.source} expected commands {case.steps} and answer {case.answer!r}; "
                               f"got {actual}, {replies}, status={status}: {errors[-400:]}")
        if set(server.observations) != set(range(len(case.steps) + 1)) - case.masked:
            raise RuntimeError(f"{case.source} did not record the complete accepted trajectory")
        for (argv, status), item in zip(actual, commands, strict=True):
            if status:
                continue
            output = item.get("aggregated_output", "").strip()
            if argv[0] == "cat":
                expected = case.target if argv[-1] == case.locator else case.contents.strip()
                verified = output == expected
            else:
                expected = "1" if argv[-1] == case.locator else case.answer
                verified = output.split(maxsplit=1)[:1] == [expected]
            if not verified:
                raise RuntimeError(f"{case.source} produced an unexpected result for {argv}")
        rows = list(server.observations.values())
        for row in rows:
            receipts = [m["content"] for m in row["messages"] if m["role"] == "tool"]
            for content, expected_exit in zip(receipts, case.exits):
                if content.startswith("[exit code ") != bool(expected_exit):
                    raise RuntimeError(f"{case.source} received an unrecognized tool status")
        print(f"Verified {case.source}: {len(actual)} commands and {len(rows)} training decisions", flush=True)
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.output.exists() or args.rounds < 2 or args.workers < 1:
        parser.error("Use a new output directory, at least two rounds, and a positive worker count.")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        train = [row for rows in pool.map(collect, fixtures(718399, TRAIN_PROMPTS,
                 ("财务结清", "matched evidence", "交收记录", "project annex"), args.rounds)) for row in rows]
        dev = [row for rows in pool.map(collect, fixtures(358602, DEV_PROMPTS,
               ("分组台账", "workshop register", "临时交接", "event roster"), 2)) for row in rows]
    args.output.mkdir()
    write_rows(args.output / "wire_train.jsonl", train)
    write_rows(args.output / "wire_dev.jsonl", dev)
    replay = load(args.replay / "train.jsonl")
    dialogue = [row for row in replay if not any(m.get("tool_calls") for m in row["messages"])]
    tools = [row for row in replay if any(m.get("tool_calls") for m in row["messages"])]
    mixed = [*train, *dialogue, *Random(25455).sample(tools, min(len(tools), 24))]
    Random(28405).shuffle(mixed)
    write_rows(args.output / "train.jsonl", mixed)
    write_rows(args.output / "dialogue_eval.jsonl", load(args.replay / "dialogue_eval.jsonl"))


if __name__ == "__main__":
    main()
