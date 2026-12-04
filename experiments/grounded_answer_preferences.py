"""Contrast correct final replies with error patterns observed in local Codex runs."""

import argparse
from copy import deepcopy
import json
import random
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_workflow_curriculum import transcript, turn_messages
from benchmark_codex_session import LOOKUP_TOOL, language_switch, lookup_session, native_calculation, terminal_execution
from grounded_lookup_curriculum import TOOL_LOOKUP, episode as lookup_episode
from grounded_repair_curriculum import run
from local_agent_cases import TOOL_ARGV_ONLY, write_rows
from local_codex_gpu import INSTRUCTIONS
from probe_codex_local import command_argv


def pair(case, chosen, bad, commands, required_terms=(), forbidden_terms=()):
    answer = chosen["messages"][-1]["content"]
    if answer == bad or not any(output for _, output in commands):
        raise ValueError(f"Incomplete preference evidence for {case}")
    rejected = {**chosen, "messages": [*chosen["messages"][:-1], {"role": "assistant", "content": bad}]}
    evidence = {"case": case, "scope": "final_answer", "commands": commands,
                "chosen_answer": answer, "rejected_answer": bad,
                "required_terms": required_terms, "forbidden_terms": forbidden_terms}
    return chosen, rejected, evidence


def examples(root, rng, index):
    first, second = (f"BOX-{rng.getrandbits(40):010x}" for _ in range(2))
    label_path, extra_path = f"label-{index}.txt", f"parcel-{index}.txt"
    (root / label_path).write_text(first + "\n")
    (root / extra_path).write_text(second + "\n")

    missing_path = f"new-label-{index}.txt"
    failed = run(root, ["cat", "--", missing_path], expected_code=1)
    found = run(root, ["find", ".", "-type", "f", "-name", f"label-{index}.txt", "-exec", "cat", "{}", "+"])
    assert found[1].strip() == first
    recovery = (failed, found)
    yield pair("answer_after_recovery",
               transcript(f"先读 {missing_path}。打不开就查找 label-*.txt，读出里面的原始条码。只回条码。",
                          recovery, first), "1", recovery)

    both = (run(root, ["cat", "--", label_path, extra_path]),)
    delimiter = ("/", "+", "::")[index % 3]
    answer = delimiter.join(both[0][1].splitlines())
    assert answer == first + delimiter + second
    yield pair("answer_two_markers",
               transcript(f"用终端读取 {label_path} 和 {extra_path}。用 {delimiter} 拼接两个原始条码。只回结果。",
                          both, answer), f"1{delimiter}2", both)

    manifest = f"record-{index}.json"
    (root / manifest).write_text(json.dumps({"revision": {"active": second}}))
    program = ("import json; from pathlib import Path; "
               f"print(json.loads(Path({manifest!r}).read_text())['revision']['active'])")
    value = (run(root, ["python3", "-c", program]),)
    assert value[0][1].strip() == second
    yield pair("answer_raw_json_string",
               transcript(f"从 {manifest} 读取 revision.active 的值，只回答原字符串，不加引号。",
                          value, second), json.dumps(second), value)

    team, owner = rng.sample(("航运", "工程", "仓储", "采购", "物业"), 2)
    title = f"设备移交 {rng.randrange(1000, 9999)}"
    start = transcript(f"{title} 交给{team}组跟进，先确认。", (), f"收到，{title} 由{team}组跟进。")
    read = (run(root, ["cat", "--", label_path]),)
    start["messages"].extend(turn_messages(f"现在改交给{owner}组。用终端读取 {label_path}，"
                                            "然后用一句话说出事项、当前跟进组和实际条码。", read,
                                            f"{title} 现由{owner}组跟进，条码为 {read[0][1].strip()}。"))
    yield pair("answer_keeps_dialogue_context", start, first, read, (title, owner, first), (team,))


def lookup_answer_examples(root, rng, index):
    reference = lookup_episode(root, rng, index, broad_markers=True)
    messages = reference["messages"]
    first, second = (message["content"].strip() for message in messages if message["role"] == "tool")
    if first == second or messages[-1]["content"] != f"{first}/{second}":
        raise ValueError("Lookup and terminal values must be distinct and exactly match the observed results.")
    path = messages[-3]["tool_calls"][0]["function"]["arguments"]["argv"][-1]
    followup = max(i for i, message in enumerate(messages) if message["role"] == "user")
    delimiter = ("/", "::", "+")[index % 3]
    for newest_first in (False, True):
        expected = (second, first) if newest_first else (first, second)
        if index % 2:
            order = "the file ID followed by the earlier registry ID" if newest_first else (
                "the earlier registry ID followed by the file ID")
            prompt = (f"Read {path} using the terminal. Join {order} with {delimiter!r}. "
                      "Preserve every character of both IDs and output only the joined result.")
        else:
            order = "文件编号在前、上一轮查到的登记号在后" if newest_first else (
                "上一轮查到的登记号在前、文件编号在后")
            prompt = (f"用终端读取 {path}。把两个编号用 {delimiter!r} 连起来，{order}。"
                      "保留编号的每个字符，只回拼接结果。")
        conversation = [*messages]
        conversation[followup] = {"role": "user", "content": prompt}
        conversation[-1] = {"role": "assistant", "content": delimiter.join(expected)}
        selected = {**reference, "messages": conversation}
        changed = (second if index % 2 else delimiter.join(reversed(expected)))
        if index % 3 == 2:
            truncated = second.split("-", 1)[-1].split("_", 1)[-1].split(":", 1)[-1]
            if truncated != second:
                changed = delimiter.join(truncated if value == second else value for value in expected)
        commands = [(messages[-3]["tool_calls"][0]["function"]["arguments"]["argv"], messages[-2]["content"])]
        chosen, rejected, evidence = pair("answer_from_registry_and_terminal", selected, changed, commands, expected)
        yield chosen, rejected, {**evidence, "registry_value": first, "file_value": second,
                                 "delimiter": delimiter, "newest_first": newest_first}


def lookup_transition_pair(root, rng, index, heldout=False):
    reference = lookup_episode(root, rng, index, broad_markers=True, codex_replay=True, heldout=heldout)
    (system, note, acknowledgement, lookup_request, lookup_call, lookup_receipt,
     lookup_reply, terminal_request, terminal_call, _, _) = reference["messages"]
    if index % 3 == 0:
        wrong = deepcopy(lookup_call)
        wrong["tool_calls"][0]["function"]["arguments"]["key"] = note["content"].split("`")[1]
        prefix, good, scope = [system, note], acknowledgement, "no_premature_lookup"
    elif index % 3 == 1:
        wrong = acknowledgement
        prefix = [system, note, acknowledgement, lookup_request]
        good, scope = lookup_call, "perform_requested_lookup"
    else:
        prefix = [system, note, acknowledgement, lookup_request, lookup_call, lookup_receipt,
                  lookup_reply, terminal_request]
        wrong = deepcopy(lookup_call)
        wrong["tool_calls"][0]["id"] = "call_repeated_lookup"
        good, scope = terminal_call, "switch_to_requested_terminal"
    split = "dev" if heldout else "train"
    evidence = {"case": f"lookup-transition-{split}-{index}", "scope": scope, "split": split}
    return ({**reference, "messages": [*prefix, good]},
            {**reference, "messages": [*prefix, wrong]}, evidence)


def observed_receipts(root, report):
    rows = [json.loads(line) for line in report.read_text(encoding="utf-8").splitlines()]
    if not rows:
        return
    scenario, seed = rows[0]["scenario"], rows[0]["seed"]
    if scenario == "lookup":
        turns, registry = lookup_session(root, seed, english=rows[0]["prompt"].isascii())
        tools = [TOOL_ARGV_ONLY, TOOL_LOOKUP]
    elif scenario == "language_switch":
        turns, registry = language_switch(root, seed), {}
        tools = [TOOL_ARGV_ONLY]
    else:
        raise ValueError(f"Unsupported receipt scenario: {scenario}")
    history = [{"role": "system", "content": INSTRUCTIONS.read_text(encoding="utf-8").strip()}]
    for offset, (turn, row) in enumerate(zip(turns, rows)):
        if (row["scenario"], row["seed"], row["turn"], row["prompt"], row["status"]) != (
                scenario, seed, offset + 1, turn.prompt, "completed"):
            return
        calls, commands = row["lookup_calls"], row["commands"]
        receipts = []
        if turn.lookup_key is not None:
            if commands or calls != [{"key": turn.lookup_key, "success": True}]:
                return
            call_id = f"call_lookup_{offset}"
            history.extend([
                {"role": "user", "content": turn.prompt},
                {"role": "assistant", "content": "", "tool_calls": [{
                    "id": call_id, "type": "function", "function": {
                        "name": LOOKUP_TOOL, "arguments": {"key": turn.lookup_key},
                    },
                }]},
                {"role": "tool", "tool_call_id": call_id, "name": LOOKUP_TOOL,
                 "content": registry[turn.lookup_key]},
            ])
        elif turn.tool_file:
            expected = (root / turn.tool_file).read_text(encoding="utf-8")
            if (calls or not commands or any(command["exitCode"] != 0 or command["aggregatedOutput"] != expected
                                             for command in commands)):
                return
            for command in commands:
                argv = command_argv(command["command"])
                allowed = (["cat", turn.tool_file], ["cat", "--", turn.tool_file],
                           ["bash", "-c", f"cat {turn.tool_file}"])
                if argv not in allowed:
                    return
                receipts.append((argv, command["aggregatedOutput"]))
            history.extend(turn_messages(turn.prompt, receipts, row["reply"], first_call=offset)[:-1])
        else:
            if calls or commands:
                return
            history.append({"role": "user", "content": turn.prompt})
        actual = row["reply"].strip()
        if turn.exact_reply and (turn.tool_file or turn.lookup_key) and actual and actual != turn.required[0]:
            answer = turn.required[0]
            case = f"{scenario}:{seed}:{offset + 1}"
            evidence = {"case": case, "scope": "final_answer", "report": str(report),
                        "seed": seed, "turn": offset + 1, "commands": commands, "lookup_calls": calls,
                        "chosen_answer": answer, "rejected_answer": actual}
            yield ({"tools": tools, "messages": [*history, {"role": "assistant", "content": answer}]},
                   {"tools": tools, "messages": [*history, {"role": "assistant", "content": actual}]},
                   evidence)
        history.append({"role": "assistant", "content": actual})


def observed_skipped_commands(root, report):
    rows = [json.loads(line) for line in report.read_text(encoding="utf-8").splitlines()]
    if not rows:
        return
    seed = rows[0]["seed"]
    history = [{"role": "system", "content": INSTRUCTIONS.read_text(encoding="utf-8").strip()}]
    for number, (turn, row) in enumerate(zip(native_calculation(root, seed), rows), start=1):
        if (row["scenario"], row["seed"], row["turn"], row["prompt"], row["status"]) != (
                "native_calculation", seed, number, turn.prompt, "completed") or row["lookup_calls"]:
            return
        actual = row["reply"].strip()
        commands = row["commands"]
        if turn.exact_command is not None:
            stdout = subprocess.check_output(turn.exact_command, cwd=root, text=True, timeout=5)
            if stdout.strip() != turn.tool_output:
                raise ValueError(f"Unexpected reference result in {report}, turn {number}.")
            verified = turn_messages(turn.prompt, [(list(turn.exact_command), stdout)], turn.tool_output,
                                     first_call=number)
            if commands:
                if (len(commands) != 1 or tuple(command_argv(commands[0]["command"])) != turn.exact_command
                        or commands[0]["exitCode"] != 0 or commands[0]["aggregatedOutput"] != stdout):
                    return
                history.extend(verified[:-1])
            else:
                history.append(verified[0])
                if actual:
                    evidence = {"case": f"native-execution:{seed}:{number}", "scope": "first_action",
                                "report": str(report), "seed": seed, "turn": number,
                                "chosen_command": turn.exact_command, "chosen_stdout": stdout,
                                "observed_answer": actual}
                    yield ({"tools": [TOOL_ARGV_ONLY], "messages": [*history, verified[1]]},
                           {"tools": [TOOL_ARGV_ONLY], "messages": [
                               *history, {"role": "assistant", "content": actual},
                           ]}, evidence)
        else:
            if commands:
                return
            history.append({"role": "user", "content": turn.prompt})
        history.append({"role": "assistant", "content": actual})


def observed_command_completion(root, report):
    rows = [json.loads(line) for line in report.read_text(encoding="utf-8").splitlines()]
    if not rows:
        return
    scenario, seed = rows[0]["scenario"], rows[0]["seed"]
    fixtures = {"native_calculation": native_calculation, "terminal_execution": terminal_execution}
    turns = fixtures[scenario](root, seed)
    history = [{"role": "system", "content": INSTRUCTIONS.read_text(encoding="utf-8").strip()}]
    for number, (turn, row) in enumerate(zip(turns, rows), start=1):
        if (row["scenario"], row["seed"], row["turn"], row["prompt"], row["status"]) != (
                scenario, seed, number, turn.prompt, "completed") or row["lookup_calls"]:
            return
        actual = row["reply"].strip()
        commands = row["commands"]
        history.append({"role": "user", "content": turn.prompt})
        if commands:
            if turn.exact_command is None:
                return
            result = subprocess.run(turn.exact_command, cwd=root, text=True, capture_output=True, timeout=5)
            if result.stdout.strip() != turn.tool_output or bool(result.returncode) != turn.tool_exit_nonzero:
                raise ValueError(f"Reference execution disagrees with {report}, turn {number}.")
            argv = [command_argv(command["command"]) for command in commands]
            if not all(argv):
                return
            logged = [(args, (f"[exit code {command['exitCode']}]\n" if command["exitCode"] else "")
                       + (command["aggregatedOutput"] or ""))
                      for args, command in zip(argv, commands, strict=True)]
            observed = turn_messages(turn.prompt, logged, actual, first_call=number * 100)
            evidence = {"case": f"{scenario}:{seed}:{number}", "report": str(report),
                        "seed": seed, "turn": number, "chosen_command": turn.exact_command,
                        "chosen_stdout": result.stdout, "observed_commands": commands}
            first = commands[0]
            if tuple(argv[0]) == turn.exact_command:
                if first["exitCode"] == result.returncode and first["aggregatedOutput"] == result.stdout:
                    response = {"role": "assistant", "content": turn.required[0]}
                    prefix = [*history, *observed[1:3]]
                    rejected = observed[3] if len(commands) > 1 else observed[-1]
                    if response != rejected:
                        yield ({"tools": [TOOL_ARGV_ONLY], "messages": [*prefix, response]},
                               {"tools": [TOOL_ARGV_ONLY], "messages": [*prefix, rejected]},
                               {**evidence, "scope": "finish_after_receipt"})
            else:
                expected, filename = list(turn.exact_command), turn.tool_file
                position = expected.index(filename)
                split_path = expected[:position] + filename.split() + expected[position + 1:]
                if argv[0] == split_path and first["exitCode"] != result.returncode:
                    good = turn_messages(turn.prompt, [(expected, result.stdout)], turn.required[0],
                                         first_call=number * 100)
                    yield ({"tools": [TOOL_ARGV_ONLY], "messages": [*history, good[1]]},
                           {"tools": [TOOL_ARGV_ONLY], "messages": [*history, observed[1]]},
                           {**evidence, "scope": "preserve_path_argument"})
            history.extend(observed[1:-1])
        history.append({"role": "assistant", "content": actual})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--groups", type=int, default=3)
    parser.add_argument("--cross-tool-lookup", action="store_true",
                        help="Contrast final answers grounded in a registry reply and terminal output")
    observed = parser.add_mutually_exclusive_group()
    observed.add_argument("--observed-receipts", nargs="+", type=Path,
                          help="Use actual failed final answers from Codex language_switch and lookup reports")
    observed.add_argument("--observed-skipped-commands", nargs="+", type=Path,
                          help="Pair skipped commands from native_calculation reports with verified tool calls")
    observed.add_argument("--observed-command-completion", nargs="+", type=Path,
                          help="Contrast split paths or repeated execution with verified commands and receipts")
    args = parser.parse_args()
    if args.groups < 1 or args.output.exists():
        parser.error("Use a new output directory and at least one group.")
    reports = args.observed_receipts or args.observed_skipped_commands or args.observed_command_completion
    if reports is None and args.seed is None:
        parser.error("Synthetic pairs require --seed.")
    rng = random.Random(args.seed)
    pairs = []
    with TemporaryDirectory(prefix="ouroboros-answer-pairs-") as directory:
        inputs = reports or range(args.groups)
        for index, source in enumerate(inputs):
            root = Path(directory, str(index))
            root.mkdir()
            if args.observed_receipts:
                pairs.extend(observed_receipts(root, source))
            elif args.observed_skipped_commands:
                pairs.extend(observed_skipped_commands(root, source))
            elif args.observed_command_completion:
                pairs.extend(observed_command_completion(root, source))
            else:
                generate = lookup_answer_examples if args.cross_tool_lookup else examples
                pairs.extend(generate(root, rng, index))
    if not pairs:
        parser.error("No verified answer preference pairs were found.")
    args.output.mkdir(parents=True)
    for name, rows in zip(("chosen", "rejected", "evidence"), zip(*pairs)):
        write_rows(args.output / f"{name}.jsonl", rows)
    print(f"{len(pairs)} preference pairs with verified tool output.")


if __name__ == "__main__":
    main()
