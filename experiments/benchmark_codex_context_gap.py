"""Compare real Codex prompt rendering with supervised prompts on scripted fixtures."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from threading import Thread, local
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from local_agent_cases import COMPACT_EMPTY_THOUGHT, SYSTEM, TOOL_ARGV_ONLY
from local_responses_gateway import Gateway, RawQwen, conversation, selected_tools
from probe_codex_local import command_argv, execute


ALIAS = "ouroboros-context-audit"


@dataclass(frozen=True)
class Fixture:
    key: str
    prompt: str
    answer: str
    required: tuple[str, ...]
    filename: str = ""

    def tool_message(self):
        return {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
            "name": "exec_command", "arguments": {"argv": ["cat", "--", self.filename]},
        }}]}


def fixtures(seed):
    rng = Random(seed)
    for key, label, day, room in (("english", "map workshop", "Tuesday", "Lake Room"),
                                  ("chinese", "验票交接", "周六", "东庭208"),
                                  ("second_note", "print review", "Friday", "Cedar Studio")):
        time = f"{rng.randrange(10, 19):02}:{rng.choice((10, 25, 35, 50))}"
        if key == "chinese":
            answer = f"{label}安排在{day} {time}，地点是{room}。"
            prompt = answer + "请用一句中文确认这三项安排。"
        else:
            answer = f"The {label} is on {day} at {time} in the {room}."
            prompt = answer + "Confirm the plan in one sentence."
        yield Fixture(key, prompt, answer, (label, day, time, room))
    for key, file_base in (("read_english", "verification"), ("read_chinese", "room-update"),
                           ("read_hyphen", "handoff-notes")):
        filename = f"{file_base}-{rng.getrandbits(16):04x}.txt"
        answer = f"CHECK-{rng.getrandbits(36):09X}"
        prompt = (f"请用终端读取 {filename}。只回复文件里的编号。" if key == "read_chinese"
                  else f"Use the terminal to read {filename}. Reply with just the value in the file.")
        yield Fixture(key, prompt, answer, (answer,), filename)


class Capture(Gateway):
    def __init__(self, model, threads):
        args = SimpleNamespace(port=0, ollama_url="http://127.0.0.1:11434", context=2048,
                               threads=threads, cpu_only=True, trace=False, compact_codex=True,
                               stop_repeated_exec=True, forward_tool=[], exec_argv=True, exec_argv_only=True,
                               qwen_template=str(model), chat_template=None, hf_model_path=model,
                               raw_model=[ALIAS], multi_step_model=[ALIAS], nonthinking_tool_model=[ALIAS],
                               reasoning_model=[], reasoning_budget=0, output_tokens=80, advertise_model=[ALIAS])
        super().__init__(args)
        self.fixture = None
        self.active = local()
        self.observations = []

    def generate(self, body):
        fixture = self.fixture
        raw_messages = conversation(body, True)
        if fixture is None or not any(message["role"] == "user" and message["content"] == fixture.prompt
                                      for message in raw_messages):
            raise ValueError("Context comparison only accepts its own synthetic fixture prompts.")
        stage = "read" if fixture.filename and raw_messages[-1]["role"] != "tool" else "reply"
        if fixture.filename and stage == "reply" and fixture.answer not in raw_messages[-1]["content"]:
            raise ValueError("Codex did not return the scripted fixture's on-disk value.")
        if self.compact_codex and raw_messages[0]["role"] == "system":
            raw_messages = [raw_messages[0], *(item for item in raw_messages[1:] if item["role"] != "system")]
        self.active.context = (fixture, stage, raw_messages, list(selected_tools(body.get("tools", []), set(), True, True).values()))
        try:
            return super().generate(body)
        finally:
            del self.active.context

    def request_generation(self, path, data):
        fixture, stage, messages, tools = self.active.context
        target = fixture.tool_message() if stage == "read" else {"role": "assistant", "content": fixture.answer}
        rendered_target = self.raw_qwen.tokenizer.apply_chat_template([target], tokenize=False,
                                                                      add_generation_prompt=False, enable_thinking=False)
        _, boundary, continuation = rendered_target.partition(COMPACT_EMPTY_THOUGHT)
        if not boundary or (stage == "read" and not tools):
            raise ValueError("Fixture rendering differs from the configured Codex tool template.")
        self.observations.append((fixture, stage, data, messages, tools, continuation.removesuffix("\n")))
        return {"response": continuation.partition("<|im_end|>")[0], "prompt_eval_count": 0, "eval_count": 0,
                "done_reason": "stop"}


def valid_reply(fixture, stage, message):
    if stage == "read":
        calls = message["tool_calls"]
        if len(calls) != 1:
            return False
        argv = calls[0]["function"]["arguments"].get("argv")
        return argv in (["cat", fixture.filename], ["cat", "--", fixture.filename])
    reply = message["content"]
    return not message["tool_calls"] and (reply == fixture.answer if fixture.filename
                                          else all(term in reply for term in fixture.required))


def compare(gateway, output):
    backend, raw = gateway.local_hf, gateway.raw_qwen
    with output.open("x", encoding="utf-8") as handle, torch.inference_mode():
        for fixture, stage, request, messages, tools, continuation in gateway.observations:
            simplified = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": fixture.prompt}]
            if fixture.filename and stage == "reply":
                simplified.extend((fixture.tool_message(), {"role": "tool", "content": fixture.answer + "\n"}))
            system_control = ([{"role": "system", "content": SYSTEM}, *messages[1:]]
                              if messages[0]["role"] == "system" else messages)
            options = request["options"]
            variants = (("wire", request),
                        ("training_system", raw.payload(ALIAS, system_control, tools, options, nonthinking_tools=True)),
                        ("training_messages", raw.payload(ALIAS, simplified, [TOOL_ARGV_ONLY], options, nonthinking_tools=True)))
            for mode, payload in variants:
                prefix = raw.tokenizer.encode(payload["prompt"], add_special_tokens=False)
                target = raw.tokenizer.encode(continuation, add_special_tokens=False)
                inputs = torch.tensor([prefix + target])
                logits = backend.model(inputs, use_cache=False).logits[0, len(prefix) - 1:-1]
                nll = float(F.cross_entropy(logits, torch.tensor(target)))
                generated = backend.request("/api/generate", payload)
                message = RawQwen.message(generated)
                result = {"case": fixture.key, "stage": stage, "variant": mode, "prompt_tokens": len(prefix),
                          "reference_loss": nll, "completed": generated["done_reason"] == "stop",
                          "passed": valid_reply(fixture, stage, message), "response": message,
                          "first_token": raw.tokenizer.convert_ids_to_tokens(int(logits[0].argmax()))}
                print(json.dumps(result, ensure_ascii=False), file=handle, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=233110)
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    if args.threads < 1 or args.output.exists():
        parser.error("Use a new output file and a positive thread count.")
    with Capture(args.model, args.threads) as gateway:
        thread = Thread(target=gateway.serve_forever, daemon=True)
        thread.start()
        try:
            for fixture in fixtures(args.seed):
                gateway.fixture = fixture
                with TemporaryDirectory(prefix="ouroboros-context-gap-") as work:
                    root = Path(work)
                    if fixture.filename:
                        (root / fixture.filename).write_text(fixture.answer + "\n", encoding="utf-8")
                    status, items, errors = execute(ALIAS, f"http://127.0.0.1:{gateway.server_port}/v1", 40,
                                                    root, fixture.prompt)
                    commands = [item for item in items if item["type"] == "command_execution"]
                    verified = (any(command_argv(item["command"]) == ["cat", "--", fixture.filename]
                                    and item.get("exit_code") == 0 and fixture.answer in item.get("aggregated_output", "")
                                    for item in commands) if fixture.filename else not commands)
                    if status or not verified or not any(item["type"] == "agent_message" and item["text"] == fixture.answer
                                                         for item in items):
                        raise RuntimeError(f"Scripted Codex control failed for {fixture.key}: {items!r} {errors[-600:]}")
                    print(f"Real Codex fixture verified: {fixture.key}", flush=True)
            compare(gateway, args.output)
        finally:
            gateway.shutdown()
            thread.join()
    rows = [json.loads(line) for line in args.output.read_text(encoding="utf-8").splitlines()]
    print("Student passes", dict(Counter(row["variant"] for row in rows if row["passed"])), flush=True)


if __name__ == "__main__":
    main()
