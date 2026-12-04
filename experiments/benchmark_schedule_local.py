"""Compare local schedule dialogue with or without a learned copy head."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from benchmark_codex_session import schedule_revision, turn_checks
from codex_preamble_curriculum import make_preamble
from grounded_repair_curriculum import run
from local_agent_cases import SYSTEM, TOOL_ARGV_ONLY
from local_hf_generation import LocalHF
from local_responses_gateway import RawQwen, unfinished_tool_call


def evaluate(raw, backend, root, seed, preamble):
    messages = [{"role": "system", "content": SYSTEM}]
    if preamble:
        messages.append({"role": "user", "content": make_preamble(Random(seed), 6)})
    options = {"temperature": 0, "num_ctx": 2048, "num_predict": 112}
    rows = []
    for index, turn in enumerate(schedule_revision(root, seed), 1):
        messages.append({"role": "user", "content": turn.prompt})
        commands = []
        reply = ""
        for attempt in range(3):
            payload = raw.payload(backend.name, messages, [TOOL_ARGV_ONLY], options, nonthinking_tools=True)
            response = backend.request("/api/generate", payload)
            if unfinished_tool_call(response["response"]):
                messages.append({"role": "assistant", "content": ""})
                break
            parsed = raw.message(response)
            calls = parsed["tool_calls"]
            messages.append(parsed)
            if not calls:
                reply = parsed["content"]
                break
            for call in calls:
                arguments = call["function"]["arguments"]
                argv = arguments.get("argv")
                if (set(arguments) == {"argv"} and turn.tool_file
                        and argv in (["cat", "--", turn.tool_file], ["cat", turn.tool_file])):
                    command, output = run(root, argv)
                    exit_code = 0
                else:
                    command, output, exit_code = repr(argv), "[exit code 126]\nCommand not available in this fixture.", 126
                commands.append({"command": command, "exitCode": exit_code, "aggregatedOutput": output})
                messages.append({"role": "tool", "name": "exec_command", "tool_call_id": f"call_{index}_{attempt}",
                                 "content": output})
        row = {"seed": seed, "turn": index, "status": "completed" if reply else "incomplete", "reply": reply,
               "prompt": turn.prompt, "commands": commands, "expected_terminal": bool(turn.tool_file),
               "preamble": preamble}
        row["checks"] = turn_checks(turn, row)
        rows.append({**row, "passed": all(row["checks"].values())})
    return rows


@torch.inference_mode()
def fact_score(backend, text, cue, values):
    tokenizer = backend.tokenizer
    prefix = tokenizer.encode(text + cue, add_special_tokens=False)
    scores = {}
    for value in values:
        target = tokenizer.encode(" " + value, add_special_tokens=False)
        tokens = torch.tensor([prefix + target], dtype=torch.long)
        logits = backend.model(tokens, use_cache=False).logits[0, len(prefix) - 1:-1]
        scores[value] = -float(F.cross_entropy(logits, torch.tensor(target)))
    return scores


def probe_facts(raw, backend, root, seed, preamble):
    system = {"role": "system", "content": SYSTEM}
    history = [system]
    if preamble:
        history.append({"role": "user", "content": make_preamble(Random(seed), 6)})
    turns = schedule_revision(root, seed)
    options = {"temperature": 0, "num_ctx": 2048, "num_predict": 112}
    english = seed % 2 == 1
    rows = []
    for index, turn in enumerate(turns, 1):
        event, time, room = turn.required
        history.append({"role": "user", "content": turn.prompt})
        if turn.tool_file:
            argv = ["cat", "--", turn.tool_file]
            _, observed = run(root, argv)
            if observed.strip() != room:
                raise ValueError("The recorded room must come from the fixture file.")
            tool = {"type": "function", "function": {"name": "exec_command", "arguments": {"argv": argv}}}
            history.extend(({"role": "assistant", "content": "", "tool_calls": [tool]},
                            {"role": "tool", "name": "exec_command", "content": observed}))
        reference = f"The {event} is in {room} at {time}." if english else f"{event}定在 {time}，地点是{room}。"
        supplied = (f"The confirmed plan is {event}, {time}, {room}. Restate all three details in one sentence."
                    if english else f"已经确认的安排是{event}、{time}、{room}。请用一句话复述这三项。")
        other_time = turns[2 if index < 3 else 0].required[1]
        other_room = turn.forbidden[0]
        for mode, messages in (("reference_history", history), ("supplied_facts", [system, {"role": "user", "content": supplied}])):
            payload = raw.payload(backend.name, messages, [], options, nonthinking_tools=True)
            reply = backend.request("/api/generate", payload)["response"].strip()
            text = payload["prompt"]
            fields = {"time": fact_score(backend, text, "Time:" if english else "时间是", (time, other_time)),
                      "room": fact_score(backend, text, "Venue:" if english else "地点是", (room, other_room))}
            answer_only = replace(turn, tool_file="", tool_output="", exact_read=False)
            checks = turn_checks(answer_only, {"status": "completed" if reply else "incomplete", "reply": reply, "commands": []})
            rows.append({"seed": seed, "turn": index, "mode": mode, "reply": reply, "expected_time": time,
                         "expected_room": room, "expected_event": event, "reply_correct": checks["reply_correct"],
                         "time_exact": time in reply, "room_exact": room in reply,
                         "time_ranked_first": fields["time"][time] > fields["time"][other_time],
                         "room_ranked_first": fields["room"][room] > fields["room"][other_room], "scores": fields})
        history.append({"role": "assistant", "content": reference})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--copy-head", type=Path)
    parser.add_argument("--preamble", action="store_true")
    parser.add_argument("--facts-probe", action="store_true", help="Supply prior correct replies or the exact current facts")
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.output.exists() or args.threads < 1:
        parser.error("Use a new output file and a positive thread count.")
    if args.facts_probe and args.copy_head:
        parser.error("The fact ranking probe scores the base language model without a copy head.")
    raw = RawQwen(args.model)
    backend = LocalHF(str(args.model), args.model, raw.tokenizer, args.threads, copy_head=args.copy_head)
    with args.output.open("x", encoding="utf-8") as output:
        for seed in range(233080, 233084):
            with TemporaryDirectory(prefix="ouroboros-schedule-evaluation-") as directory:
                check = probe_facts if args.facts_probe else evaluate
                rows = check(raw, backend, Path(directory), seed, args.preamble)
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
            key = "reply_correct" if args.facts_probe else "passed"
            print(seed, sum(row[key] for row in rows), "/", len(rows), flush=True)


if __name__ == "__main__":
    main()
