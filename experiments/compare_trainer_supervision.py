"""Compare complete and targeted trainer-repair supervision on CPU."""

import argparse
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import torch

from benchmark_trainer_repair import grade, prompt, repairs, verified_source
from benchmark_trainer_workflow import benchmark, probe_stages
from local_agent_cases import SYSTEM, TOOL_ARGV_ONLY, write_rows
from local_hf_generation import LocalHF
from local_responses_gateway import RawQwen
from repair_episode_rewards import CHECK
from sft_code_agent import batch_indices, unique_samples
from train_local_agent import objective
from trainer_repair_curriculum import training_repairs


def focused_rows(sources):
    known = {(case.file, case.function) for case in training_repairs()}
    held_out = {(case.file, case.function) for case in repairs()}
    for source in sources:
        with source.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                key = row["source_file"], row["source_function"]
                if key not in known or key in held_out:
                    raise ValueError(f"Unexpected source function in training: {key}")
                assistant = [message for message in row["messages"] if message["role"] == "assistant"]
                checks = [message for message in assistant if any(call["function"]["arguments"] == {"argv": CHECK}
                          for call in message.get("tool_calls", []))]
                if len(assistant) != 5 or len(checks) != 2 or checks[0] is not assistant[0] or checks[1] is not assistant[3]:
                    raise ValueError("Expected check, read, edit, recheck, and report turns.")
                checks[1]["train"] = False
                yield row


def train(model, raw, samples, ordered, learning_rate):
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    tool = raw.tokenizer.convert_tokens_to_ids("<tool_call>")
    losses = []
    model.train()
    for batch in ordered:
        optimizer.zero_grad(set_to_none=True)
        losses.append(0.0)
        for index in batch:
            loss = objective(model, samples[index], tool, 0.15) / len(batch)
            loss.backward()
            losses[-1] += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
    model.eval()
    return losses


def evaluate(model, raw, name, direct):
    def ask(messages, tools=(TOOL_ARGV_ONLY,)):
        options = {"temperature": 0, "num_ctx": 2048, "num_predict": 112}
        payload = raw.payload(name, messages, list(tools), options, nonthinking_tools=True)
        return model.request("/api/generate", payload)["response"]

    rows = []
    for case in repairs():
        row = {"probe": probe_stages(case, ask), "episode": benchmark(case, ask, 7)}
        if direct:
            correct, broken = verified_source(case)
            (faulty_line,) = (index for index, pair in enumerate(zip(broken.splitlines(), correct.splitlines(), strict=True), 1)
                              if pair[0] != pair[1])
            for mode, known in (("blind_patch", None), ("known_line_patch", faulty_line)):
                messages = [{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": prompt(case, broken, known)}]
                reply = ask(messages, tools=()).strip()
                try:
                    parsed = json.loads(reply)
                except ValueError:
                    parsed = None
                parsed_line = parsed.get("line") if isinstance(parsed, dict) else None
                row[mode] = {"reply": reply, "correct_line": parsed_line == faulty_line,
                             **grade(case, broken, reply)}
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--demonstrations", type=Path, action="append", required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    mix = parser.add_mutually_exclusive_group()
    mix.add_argument("--direct", type=Path, help="Compare terminal-only SFT with a mixture of terminal and direct patches")
    mix.add_argument("--pipeline-workflows", type=Path, help="Mix verified generated pipeline workflows into the comparison")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.output.exists() or min(args.steps, args.threads) < 1:
        parser.error("Use a new output file and positive training limits.")
    name = str(args.model)
    with TemporaryDirectory(prefix="ouroboros-focused-supervision-") as directory:
        raw = RawQwen(args.model)
        backend = LocalHF(name, args.model, raw.tokenizer, args.threads, checkpoint=args.checkpoint)
        focused_path = Path(directory) / "focused.jsonl"
        replay = unique_samples([args.replay], raw.tokenizer, True, True)
        complete = unique_samples(args.demonstrations, raw.tokenizer, True, True)
        if complete.keys() & replay.keys():
            raise ValueError("The comparison requires separate replay examples.")
        lost_tokens = 0
        replay_rows = list(replay.values())
        complete_rows = replay_rows + list(complete.values())
        groups = ([index for index, row in enumerate(replay_rows) if not row[2]],
                  list(range(len(replay_rows), len(complete_rows))))
        rng = Random(233025)
        pending = [[], []]
        ordered = [list(batch_indices(rng, groups, (1, 2), pending)) for _ in range(args.steps)]
        mix_path = args.direct or args.pipeline_workflows
        if mix_path:
            with mix_path.open(encoding="utf-8") as handle:
                known = {(case.file, case.function) for case in training_repairs()}
                if args.direct:
                    permitted = all((row["source_file"], row["source_function"]) in known for row in map(json.loads, handle))
                else:
                    permitted = all(row["source_file"] == "generated.py" and row["source_function"].startswith("process_")
                                    and row["family"].startswith("pipeline_") for row in map(json.loads, handle))
                if not permitted:
                    raise ValueError("The mixed dataset may only include eligible training functions.")
            terminal = args.pipeline_workflows is not None
            extra = unique_samples([mix_path], raw.tokenizer, terminal, terminal)
            if not extra or extra.keys() & (complete.keys() | replay.keys()):
                raise ValueError("The comparison needs a distinct mixed dataset.")
            mixed_rows = complete_rows + list(extra.values())
            indices = range(len(complete_rows), len(mixed_rows))
            extra_indices = batch_indices(rng, [indices], [args.steps], [[]])
            mixed = [batch[:2] + [index] for batch, index in zip(ordered, extra_indices, strict=True)]
            variants = (("complete", complete_rows, ordered), ("mixed", mixed_rows, mixed))
        else:
            write_rows(focused_path, focused_rows(args.demonstrations))
            focused = unique_samples([focused_path], raw.tokenizer, True, True)
            if complete.keys() != focused.keys():
                raise ValueError("The comparison requires identical repair prompts.")
            lost_tokens = sum(sum(a >= 0 and b == -100 for a, b in zip(row[1], focused[key][1], strict=True))
                              for key, row in complete.items())
            if lost_tokens < len(complete):
                raise ValueError("Focused examples must change assistant supervision.")
            focused_rows_aligned = replay_rows + [focused[key] for key in complete]
            variants = (("complete", complete_rows, ordered), ("focused", focused_rows_aligned, ordered))
        with args.output.open("x", encoding="utf-8") as handle:
            def record(label, losses):
                print(json.dumps({"mode": label, "checkpoint_step": backend.checkpoint_step,
                                  "masked_recheck_tokens": lost_tokens, "losses": losses,
                                  "results": evaluate(backend, raw, name, args.direct is not None)},
                                 ensure_ascii=False), file=handle, flush=True)
                print(label, "evaluated", flush=True)

            record("baseline", [])
            initial = {key: weight.clone() for key, weight in backend.model.state_dict().items()}
            for label, records, batches in variants:
                backend.model.load_state_dict(initial, strict=True)
                torch.manual_seed(233025)
                record(label, train(backend.model, raw, records, batches, 0.00018))


if __name__ == "__main__":
    main()
