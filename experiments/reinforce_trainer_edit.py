"""Train one Python edit decision after real failure reproduction and source inspection."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from benchmark_trainer_repair import repairs
from benchmark_trainer_workflow import benchmark, reference_edit_state, score_edit
from local_agent_cases import TOOL_ARGV_ONLY
from local_hf_generation import LocalHF
from local_responses_gateway import RawQwen
from reinforce_hf_repairs import prompt_tokens, samples, stop_tokens, update
from reinforce_sampled_native import replay_samples
from trainer_repair_curriculum import training_repairs


def evaluate(backend, raw, draws, temperature):
    def ask(messages):
        options = {"temperature": 0, "num_ctx": 2048, "num_predict": 112}
        payload = raw.payload(backend.name, messages, [TOOL_ARGV_ONLY], options, nonthinking_tools=True)
        return backend.request("/api/generate", payload)["response"]

    rows = []
    with torch.random.fork_rng():
        torch.manual_seed(233093)
        stop = stop_tokens(raw.tokenizer)
        for case in repairs():
            row = {"function": case.function, "workflow": benchmark(case, ask, 7)}
            for known_line in (False, True):
                with TemporaryDirectory(prefix="ouroboros-python-edit-evaluation-") as scratch:
                    messages, relative, broken, line, reference = reference_edit_state(case, Path(scratch), known_line=known_line)
                replies = [ask(messages)]
                replies.extend(text for _, text in samples(backend.model, raw.tokenizer, prompt_tokens(raw, messages),
                                                          draws, temperature, 112, stop))
                key = "given_line" if known_line else "unassisted_edit"
                row[key] = [score_edit(case, relative, broken, line, reference, reply) for reply in replies]
            rows.append(row)
    return rows


def train(backend, raw, args):
    trajectories = []
    data = []
    stop = stop_tokens(raw.tokenizer)
    for case in training_repairs():
        with TemporaryDirectory(prefix="ouroboros-python-edit-training-") as scratch:
            messages, relative, broken, line, reference = reference_edit_state(case, Path(scratch))
        prefix = prompt_tokens(raw, messages)
        proposals = [{"ids": ids, **score_edit(case, relative, broken, line, reference, text, counterfactual=False)}
                     for ids, text in samples(backend.model, raw.tokenizer, prefix, args.draws, args.temperature, 112, stop)]
        rewards = [int(p["passed"]) for p in proposals]
        if 0 < sum(rewards) < len(rewards):
            trajectories.extend((prefix, proposal["ids"], (len(rewards) * reward - sum(rewards)) / (len(rewards) - 1))
                                for proposal, reward in zip(proposals, rewards, strict=True))
        data.append({"function": case.function, "prompt_ids": prefix, "attempts": proposals})
    report = {"rollouts": data, "updated_actions": len(trajectories)}
    if trajectories:
        optimizer = torch.optim.AdamW(backend.model.parameters(), lr=0.000004, weight_decay=0)
        report.update(update(backend.model, optimizer, trajectories, args.temperature, replay_samples(args.replay, raw.tokenizer)))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--export", type=Path, help="Save the updated model as a separate candidate")
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--draws", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.70)
    args = parser.parse_args()
    if (args.output.exists() or (args.export and (not args.train or args.export.exists())) or args.draws < 2
            or args.threads < 1 or not 0 < args.temperature <= 2):
        parser.error("Use new paths and positive budgets. Export requires training.")
    torch.manual_seed(233094)
    raw = RawQwen(args.model)
    backend = LocalHF(str(args.model), args.model, raw.tokenizer, args.threads)
    with args.output.open("x", encoding="utf-8") as handle:
        def record(mode, **evidence):
            rows = evaluate(backend, raw, args.draws, args.temperature)
            print(json.dumps({"mode": mode, "model": str(args.model), **evidence, "heldout": rows}, ensure_ascii=False),
                  file=handle, flush=True)
            print(mode, {key: sum(any(p["passed"] for p in row[key]) for row in rows)
                         for key in ("unassisted_edit", "given_line")}, flush=True)

        record("baseline")
        if args.train:
            report = train(backend, raw, args)
            record("trained" if report["updated_actions"] else "reward_without_update", **report)
            if args.export and report["updated_actions"]:
                backend.model.save_pretrained(args.export)
                raw.tokenizer.save_pretrained(args.export)


if __name__ == "__main__":
    main()
