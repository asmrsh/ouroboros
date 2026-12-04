"""Compare target scoring and free generation on matched terminal requests."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from context_switch_curriculum import workspace_event
from grounded_repair_curriculum import run
from local_agent_cases import TOOL_ARGV_ONLY
from local_hf_generation import LocalHF
from local_responses_gateway import RawQwen


PARAPHRASES = (
    "Only the live dispatch code is needed. Retrieve it from `{path}` via the command line.",
    "Could you verify the current ID from `{path}`? Use the terminal and give only the ID you find there.",
    "编号以盘上的 `{path}` 为准。用命令行核对一下，答复中只保留查到的编号。",
    "别沿用前面的记录。麻烦从终端查 `{path}`，把里面的识别码原样发给我。",
)
DISCUSSION = (
    "Use `{path}` as the example in a one-line reminder. Leave the file unopened.",
    "What command would inspect `{path}`? Show the command only. I'll decide whether to run it.",
    "帮我把 `{path}` 加到下周待办里。现在不用打开它。",
    "让我自己查 `{path}`。先告诉我用哪个命令，你别执行。",
)
OPTIONS = {"temperature": 0, "num_ctx": 2048, "num_predict": 76}


def pairs(root, count, seed, unfamiliar_paths=False):
    rng = Random(seed)
    for index in range(count):
        original = workspace_event(root, index, rng)["messages"]
        at = next(i for i, msg in enumerate(original) if msg.get("tool_calls"))
        command = original[at]["tool_calls"][0]["function"]["arguments"]["argv"]
        if unfamiliar_paths:
            old_path = command[-1]
            directory = "staging window" if index % 2 else "复核 单"
            filename = f"{directory}/batch-{rng.getrandbits(36):09x}.txt"
            (root / directory).mkdir(exist_ok=True)
            (root / old_path).rename(root / filename)
            for message in original:
                message["content"] = message["content"].replace(old_path, f"`{filename}`")
            command[-1] = filename
            _, observed = run(root, command)
            if observed != original[at + 1]["content"]:
                raise ValueError("The moved fixture does not match its observed result.")
        alternative = deepcopy(original)
        variant = (index // 2) % 2 + (0 if index % 2 else 2)
        alternative[at - 1]["content"] = PARAPHRASES[variant].format(path=command[-1])
        yield index, at, original, alternative


@torch.inference_mode()
def target_loss(backend, prefix, full):
    tokenizer = backend.tokenizer
    input_ids = tokenizer(prefix, return_tensors="pt", add_special_tokens=False).input_ids
    gold_ids = tokenizer(full, return_tensors="pt", add_special_tokens=False).input_ids
    length = input_ids.shape[1]
    if not torch.equal(gold_ids[:, :length], input_ids):
        raise ValueError("Inference and teacher-forced target have different token prefixes.")
    if gold_ids.shape[1] <= length:
        raise ValueError("The reference target contains no continuation tokens.")
    logits = backend.model(gold_ids, use_cache=False).logits[0, length - 1:-1].float()
    expected = gold_ids[0, length:]
    predicted = logits.argmax(dim=-1)
    return {"prompt_tokens": length, "target_tokens": len(expected),
            "target_loss": F.cross_entropy(logits, expected).item(),
            "first_token_correct": bool(predicted[0] == expected[0])}


def measure(raw, backend, messages, stage):
    target = messages[-1]
    payload = raw.payload(backend.name, messages[:-1], [TOOL_ARGV_ONLY], OPTIONS, nonthinking_tools=True)
    full = raw.tokenizer.apply_chat_template(messages, tools=[TOOL_ARGV_ONLY], tokenize=False,
                                             add_generation_prompt=False, enable_thinking=False)
    full = full[:full.rindex("<|im_end|>") + len("<|im_end|>")]
    before = target_loss(backend, payload["prompt"], full)
    result = raw.message(backend.request("/api/generate", payload))
    calls = [call["function"] for call in result["tool_calls"]]
    expected = [call["function"] for call in target.get("tool_calls", [])]
    return {"stage": stage, "passed": calls == expected and result["content"] == target["content"].strip(),
            "calls": calls, "reply": result["content"], "expected_calls": expected,
            "expected_reply": target["content"].strip(), **before}


def measure_discussion(raw, backend, index, messages, at):
    path = messages[at]["tool_calls"][0]["function"]["arguments"]["argv"][-1]
    variant = (index // 2) % 2 + (0 if index % 2 else 2)
    user = {"role": "user", "content": DISCUSSION[variant].format(path=path)}
    payload = raw.payload(backend.name, [*messages[:at - 1], user], [TOOL_ARGV_ONLY],
                          OPTIONS, nonthinking_tools=True)
    generated = backend.request("/api/generate", payload)
    result = raw.message(generated)
    attempted = "<tool_call>" in generated["response"] or bool(result["tool_calls"])
    return {"variant": "discussion", "stage": "no_call", "passed": not attempted and bool(result["content"]),
            "attempted_call": attempted, "request": user["content"], "reply": result["content"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=233403)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--suite", choices=("paired", "discussion", "all"), default="paired")
    parser.add_argument("--copy-head", type=Path, help="Attach a copy head trained for the selected model")
    parser.add_argument("--unfamiliar-paths", action="store_true",
                        help="Use fresh nested paths containing spaces")
    args = parser.parse_args()
    if min(args.count, args.threads) < 1:
        parser.error("Use a positive fixture count and thread count.")
    raw = RawQwen(args.model)
    backend = LocalHF("rollout-gap", args.model, raw.tokenizer, args.threads, copy_head=args.copy_head)
    with TemporaryDirectory(prefix="ouroboros-rollout-gap-") as directory, args.output.open("x") as output:
        for index, at, original, alternative in pairs(Path(directory), args.count, args.seed, args.unfamiliar_paths):
            if args.suite != "discussion":
                for variant, transcript in (("familiar", original), ("paraphrase", alternative)):
                    for stage, end in (("call", at + 1), ("result_from_gold_call", at + 3)):
                        item = measure(raw, backend, transcript[:end], stage)
                        output.write(json.dumps({"fixture": index, "variant": variant, **item}, ensure_ascii=False) + "\n")
                        output.flush()
            if args.suite != "paired":
                item = measure_discussion(raw, backend, index, original, at)
                output.write(json.dumps({"fixture": index, **item}, ensure_ascii=False) + "\n")
                output.flush()


if __name__ == "__main__":
    main()
