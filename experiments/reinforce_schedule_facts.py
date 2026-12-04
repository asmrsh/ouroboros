"""Use checked schedule facts as rewards for sampled local dialogue."""

import argparse
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import torch

from benchmark_schedule_local import evaluate
from benchmark_trainer_repair import repairs
from benchmark_trainer_workflow import benchmark
from local_agent_cases import TOOL_ARGV_ONLY
from local_hf_generation import LocalHF
from local_responses_gateway import RawQwen, unfinished_tool_call
from reinforce_hf_repairs import prompt_tokens, samples, stop_tokens, update
from reinforce_sampled_native import replay_samples
from schedule_dialogue_curriculum import examples


CLOCK = re.compile(r"(?<!\d)\d{1,2}:\d{2}(?!\d)")


def answer_reward(reply, facts):
    message = RawQwen.message({"response": reply})
    content = message["content"].strip().casefold()
    if (message["tool_calls"] or unfinished_tool_call(reply) or not content or len(content) > 180
            or any(marker in content for marker in ("<tool_call", "</tool_call", "```", "\n"))):
        return {"reward": 0.0, "facts": [], "stale": False, "extra_times": []}
    times = set(CLOCK.findall(content))
    present = [key for key in ("event", "room") if facts[key].casefold() in content]
    if facts["time"] in times:
        present.append("time")
    stale = any(value.casefold() in content for value in facts["stale"])
    extra_times = sorted(times - {facts["time"]})
    reward = 0.0 if stale or extra_times else 0.15 * len(present)
    if reward and len(present) == 3 and content.endswith((".", "。", "!", "！")):
        reward = 1.0
    return {"reward": reward, "facts": present, "stale": stale, "extra_times": extra_times}


def training_states(count):
    for index, row in enumerate(examples(233084, count)):
        group = index // 2
        if row["tool_required"] != bool((group // 2) % 2):
            continue
        messages = row["messages"]
        replies = [position for position, message in enumerate(messages)
                   if message["role"] == "assistant" and not message.get("tool_calls")]
        selected = (group // 4) % 3
        position = replies[selected]
        facts = row["facts"][selected]
        if answer_reward(messages[position]["content"], facts)["reward"] != 1:
            raise ValueError("The demonstrated answer must satisfy its fact contract.")
        yield row["group"], row["language"], messages[:position], facts


def evaluate_heldout(raw, backend):
    dialogue = []
    for seed in range(233080, 233084):
        with TemporaryDirectory(prefix="ouroboros-reward-heldout-") as directory:
            dialogue.extend(evaluate(raw, backend, Path(directory), seed, True))

    def ask(messages):
        options = {"temperature": 0, "num_ctx": 2048, "num_predict": 112}
        payload = raw.payload(backend.name, messages, [TOOL_ARGV_ONLY], options, nonthinking_tools=True)
        return backend.request("/api/generate", payload)["response"]

    return {"dialogue": dialogue, "repair": [benchmark(case, ask, 7) for case in repairs()]}


def reinforce(backend, raw, args):
    trajectories = []
    rows = []
    stop = stop_tokens(raw.tokenizer)
    for group, language, messages, facts in training_states(args.groups):
        prefix = prompt_tokens(raw, messages)
        candidates = []
        for ids, text in samples(backend.model, raw.tokenizer, prefix, args.draws, args.temperature, 96, stop):
            candidates.append({"ids": ids, "text": text, **answer_reward(text, facts)})
        rewards = [row["reward"] for row in candidates]
        if len(set(rewards)) > 1:
            total = sum(rewards)
            trajectories.extend((prefix, row["ids"], (len(rewards) * row["reward"] - total) / (len(rewards) - 1))
                                for row in candidates)
        rows.append({"group": group, "language": language, "prompt_ids": prefix, "target": facts, "candidates": candidates})
    report = {"groups": len(rows), "rollouts": rows, "contrasting_actions": len(trajectories),
              "model_updated": bool(trajectories)}
    if trajectories:
        optimizer = torch.optim.AdamW(backend.model.parameters(), lr=args.learning_rate, weight_decay=0)
        replay = replay_samples(args.replay, raw.tokenizer)
        report.update(update(backend.model, optimizer, trajectories, args.temperature, replay))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--groups", type=int, default=12)
    parser.add_argument("--draws", type=int, default=6)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--learning-rate", type=float, default=0.00001)
    args = parser.parse_args()
    if (args.output.exists() or args.draws < 2 or min(args.groups, args.threads) < 1
            or not (0 < args.temperature <= 2 and 0 < args.learning_rate <= 0.01)):
        parser.error("Use a new output path and positive training budgets.")
    torch.manual_seed(233084)
    raw = RawQwen(args.model)
    backend = LocalHF(str(args.model), args.model, raw.tokenizer, args.threads)
    with args.output.open("x", encoding="utf-8") as output:
        def record(mode, **evidence):
            result = evaluate_heldout(raw, backend)
            print(json.dumps({"mode": mode, "model": str(args.model), **evidence, **result}, ensure_ascii=False),
                  file=output, flush=True)
            print(mode, {label: sum(row[key] for row in result[label])
                         for label, key in (("dialogue", "passed"), ("repair", "reported_marker"))}, flush=True)

        record("baseline")
        evidence = reinforce(backend, raw, args)
        print("Reward update", evidence["model_updated"], evidence["contrasting_actions"], flush=True)
        record("rewarded" if evidence["model_updated"] else "reward_without_update", **evidence)


if __name__ == "__main__":
    main()
