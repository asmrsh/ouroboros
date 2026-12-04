"""Measure executable rewards for complete terminal-based repair trajectories."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import re
from secrets import token_hex
from tempfile import TemporaryDirectory
from urllib.request import ProxyHandler, Request, build_opener

from benchmark_codex_native_repair import changed_instruction
from benchmark_native_repair import edited, execute, format_visible_failure
from benchmark_repair_stages import direct_patch_cases
from grounded_repair_curriculum import run
from local_agent_cases import SYSTEM, TOOL_ARGV_ONLY
from local_responses_gateway import RawQwen


CHECK = ["python3", "-B", "check.py"]
REPLACE_LINE = re.compile(r"([1-9][0-9]{0,3})c\\([^\r\n]+)")
UNVERIFIED_CHECK = "[exit code 11]\nThe public check passed, but independent verification did not pass."


class RepairEpisode:
    def __init__(self, root, case, source, *, failure_details=False, verified_markers=False):
        if verified_markers and not case.regression:
            raise ValueError("Verified repair rewards require independent regression cases.")
        self.root = root
        self.case = case
        self.visible = replace(case, regression=())
        self.original = source
        self.relative = "src/routine.s"
        self.target = root / self.relative
        self.target.parent.mkdir()
        self.target.write_text(source, encoding="utf-8")
        self.marker = f"REPAIR-PASS-{token_hex(6).upper()}"
        self.reproduced = False
        self.inspected = False
        self.verified_source = None
        self.final = ""
        self.failure_details = failure_details
        self.verified_markers = verified_markers

    def check(self):
        current = self.target.read_text(encoding="utf-8")
        self.verified_source = None
        result = execute(self.visible, current, report_witness=self.failure_details)
        if (result["phase"], result["exit"]) != ("test", 0):
            if current == self.original and (result["phase"], result["exit"]) == ("test", 10):
                self.reproduced = True
            if result["phase"] == "test":
                code = result["exit"] if result["exit"] is not None else 1
                witness = format_visible_failure(result["witness"]) if "witness" in result else ""
                return f"[exit code {code}]\nNative verification failed.\nFailed source: {self.relative}\n{witness}"
            return f"[exit code 1]\nThe native build failed.\n{result['cause']}\n"
        if self.inspected:
            try:
                repaired, _ = changed_instruction(self.original, current)
            except ValueError:
                pass
            else:
                score = execute(self.case, repaired)
                if (score["phase"], score["exit"]) == ("test", 0):
                    self.verified_source = current
        if self.verified_markers and self.verified_source != current:
            return UNVERIFIED_CHECK
        return self.marker + "\n"

    def command(self, argv):
        if not isinstance(argv, list) or not argv or any(not isinstance(arg, str) for arg in argv):
            return "[exit code 2]\nExpected one program and a list of string arguments."
        if argv == CHECK:
            return self.check()
        if argv in (["cat", "--", self.relative], ["cat", self.relative], ["nl", "-ba", "--", self.relative]):
            _, text = run(self.root, argv)
            if self.reproduced and self.target.read_text(encoding="utf-8") == self.original:
                self.inspected = True
            return text
        if len(argv) == 4 and argv[:2] == ["sed", "-i"] and argv[-1] == self.relative:
            match = REPLACE_LINE.fullmatch(argv[2])
            if match:
                try:
                    changed = edited(self.target.read_text(encoding="utf-8"),
                                     {"line": int(match[1]), "replacement": match[2]})
                except ValueError as error:
                    return f"[exit code 2]\n{error}"
                self.target.write_text(changed, encoding="utf-8")
                self.verified_source = None
                return ""
        return "[exit code 126]\nThis fixture accepts its check command, reads of the source, and a one-line source edit."

    def result(self):
        verified = self.verified_source is not None and self.target.read_text(encoding="utf-8") == self.verified_source
        complete = verified and self.final == self.marker
        reward = 1.0 if complete else 0.8 if verified else 0.25 if self.inspected else 0.1 if self.reproduced else 0.0
        return {"reproduced": self.reproduced, "read_after_failure": self.inspected, "native_verified": verified,
                "reported_marker": complete, "reward": reward, "expected_marker": self.marker, "final": self.final}


def workflow_prompt(world):
    return (f"Fix one instruction in {world.relative}. {world.case.requirement} "
            "First run python3 -B check.py to reproduce the bug. Read the source with cat or nl -ba, "
            "make a one-line edit with sed -i, and rerun check.py. Return only the successful check's marker.")


def episode(group, case, source, ask, turns, *, failure_details=False, verified_markers=False):
    initial = execute(case, source)
    if (initial["phase"], initial["exit"]) != ("test", 10):
        raise ValueError(f"The training episode did not reproduce the known failure in {group}.")
    with TemporaryDirectory(prefix="ouroboros-reward-episode-") as directory:
        world = RepairEpisode(Path(directory), case, source, failure_details=failure_details,
                              verified_markers=verified_markers)
        return {"group": group, "family": case.name, **play(world, workflow_prompt(world), ask, turns)}


def play(world, prompt, ask, turns):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    trace = []
    previous = {}
    initial_source = world.target.read_bytes()
    checked_source = None
    for step in range(turns):
        before = world.target.read_bytes()
        state = [world.reproduced, world.inspected, before != initial_source, before == checked_source]
        reply = ask(messages)
        message = RawQwen.message({"response": reply})
        calls = message["tool_calls"]
        decision = {"reply": reply, "state": state, "source_changed": False, "check_marker": False}
        trace.append(decision)
        if not calls:
            world.final = message["content"].strip()
            break
        if len(calls) != 1 or message["content"]:
            output = "[exit code 2]\nExpected exactly one terminal tool call at a time."
        else:
            arguments = calls[0]["function"]["arguments"]
            request = json.dumps(arguments, sort_keys=True)
            key = request, before
            count, last = previous.get(key, (0, ""))
            limit = 2 if last.startswith("[exit code ") else 3
            if count >= limit:
                trace[-1]["output"] = "Command stopped after repeated identical results."
                break
            argv = arguments.get("argv")
            output = (world.command(argv) if set(arguments) == {"argv"}
                      else "[exit code 2]\nThe terminal expects the argv field.")
            previous[key] = (count + 1, output) if last == output else (1, output)
            after = world.target.read_bytes()
            decision["source_changed"] = after != before
            if decision["source_changed"] or (isinstance(argv, list) and argv[:2] == ["sed", "-i"] and not output):
                checked_source = None
            if argv == CHECK and output.strip() == world.marker:
                decision["check_marker"] = True
                checked_source = after
        trace[-1]["output"] = output
        messages.extend((message, {"role": "tool", "tool_call_id": f"repair-{step}", "content": output}))
    outcome = world.result()
    return {"trace": trace, **outcome, "action_rewards": action_rewards(trace, outcome)}


def action_rewards(trace, outcome):
    rewards = [0.0] * len(trace)
    final_state = [outcome["reproduced"], outcome["read_after_failure"]]
    for index, decision in enumerate(trace):
        following = trace[index + 1]["state"] if index + 1 < len(trace) else final_state
        for field, reward in ((0, 0.1), (1, 0.15)):
            if not decision["state"][field] and following[field]:
                rewards[index] += reward
    if outcome.get("native_verified") or outcome.get("verified_patch"):
        edit = max(index for index, action in enumerate(trace) if action["source_changed"])
        check = next(index for index in range(edit + 1, len(trace)) if trace[index]["check_marker"])
        rewards[edit] += 0.35
        rewards[check] += 0.20
    if outcome["reported_marker"]:
        rewards[-1] += 0.20
    return rewards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case-count", type=int, default=4)
    parser.add_argument("--draws", type=int, default=2)
    parser.add_argument("--turns", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.55)
    args = parser.parse_args()
    if args.output.exists() or min(args.case_count, args.draws, args.turns, args.threads) < 1 or not 0 <= args.temperature <= 2:
        parser.error("Use a new output, positive limits, and a temperature between zero and two.")
    raw = RawQwen(args.tokenizer)
    opener = build_opener(ProxyHandler({}))
    seed = 232901
    options = {"temperature": args.temperature, "num_ctx": 4096, "num_predict": 128, "num_thread": args.threads,
               "num_gpu": 0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0}

    def ask(messages):
        nonlocal seed
        payload = raw.payload(args.model, messages, [TOOL_ARGV_ONLY], {**options, "seed": seed}, nonthinking_tools=True)
        seed += 1
        request = Request("http://127.0.0.1:11434/api/generate", json.dumps(payload).encode(),
                          {"Content-Type": "application/json"})
        with opener.open(request, timeout=120) as response:
            return json.load(response)["response"]

    with args.output.open("x", encoding="utf-8") as handle:
        for group, case, source in list(direct_patch_cases(args.cases))[:args.case_count]:
            for draw in range(args.draws):
                result = episode(group, case, source, ask, args.turns)
                print(json.dumps({"model": args.model, "draw": draw, "cpu_only_requested": True, **result},
                                 ensure_ascii=False), file=handle, flush=True)
                print(group, draw, result["reward"], flush=True)


if __name__ == "__main__":
    main()
