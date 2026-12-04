"""Tune a local code checkpoint on verified chat and tool transcripts."""

import argparse
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from local_agent_cases import COMPACT_EMPTY_THOUGHT, QWEN_EMPTY_THOUGHT
from train_local_agent import load_samples, objective, sample_loss


MARKERS = ("<|im_start|>", "<|im_end|>", "<think>", "</think>",
           "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")
TEMPLATE = Path(__file__).with_name("local_chat_template.jinja")


def identity(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def chat_template(legacy=False):
    # End the generation prefix with the special </think> token. Trailing
    # whitespace can merge with the first supervised token during training.
    template = TEMPLATE.read_text(encoding="utf-8")
    if legacy:
        compact = COMPACT_EMPTY_THOUGHT.replace("\n", r"\n")
        long_prefix = QWEN_EMPTY_THOUGHT.replace("\n", r"\n")
        template = template.replace(f"'{compact}'", f"'{long_prefix}'")
    return template


def unique_samples(paths, tokenizer, argv_only=False, prefer_direct_argv=False, focus_weight=1.0):
    by_text = {}
    for path in paths:
        for record in load_samples(path, tokenizer, nonthinking_tool_calls=True, codex_tools=True, argv_only=argv_only,
                                   prefer_direct_argv=prefer_direct_argv, focus_weight=focus_weight):
            key = tuple(record[0])
            if key in by_text and by_text[key][1:] != record[1:]:
                raise ValueError(f"Duplicate conversation has conflicting assistant targets in {path}")
            by_text.setdefault(key, record)
    return by_text


def metrics(model, records):
    model.eval()
    report = {label: sample_loss(model, subset)
              for label, tool in (("chat_loss", False), ("tool_loss", True))
              if (subset := [sample for sample in records if sample[2] == tool])}
    model.train()
    return report


def batch_indices(rng, groups, quotas, orders):
    for eligible, quota, order in zip(groups, quotas, orders, strict=True):
        for _ in range(quota):
            if not order:
                order.extend(rng.sample(eligible, len(eligible)))
            yield order.pop()


def code_replay(args, tokenizer):
    if not (args.repair_replay or args.statement_replay):
        return []
    from benchmark_trainer_infill import git_samples
    from train_python_statement_infill import encode, read_rows

    groups = []
    if args.repair_replay:
        groups.append((args.repair_replay, git_samples(args.repair_replay, tokenizer, 1280)))
    if args.statement_replay:
        samples = []
        for row in read_rows(args.statement_replay):
            prefix, target = encode(row, tokenizer)
            if len(prefix) + len(target) <= 768:
                samples.append((prefix + target, [-100] * len(prefix) + target, False))
        if not samples:
            raise ValueError("No statement replay examples fit the context budget.")
        groups.append((args.statement_replay, samples))
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train", type=Path, action="append", required=True)
    parser.add_argument("--dev", type=Path, action="append", required=True)
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--chat-per-batch", type=int, help="Reserve this many samples in each batch for chat without tools")
    parser.add_argument("--repair-replay", type=Path, help="Reserve one batch slot for verified repair infill")
    parser.add_argument("--statement-replay", type=Path, help="Reserve one batch slot for source statement infill")
    parser.add_argument("--marker-source", type=Path, help="Initialize only missing chat-marker embeddings from this model")
    parser.add_argument("--dialogue-renderer", action="store_true", help="Train generation with explicit dialogue fact markers")
    parser.add_argument("--focus-weight", type=float, default=1.0,
                        help="Increase loss weight on explicitly annotated facts or tool arguments in assistant targets")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="Run training and validation on CPU or the default CUDA device")
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--seed", type=int, default=7461)
    parser.add_argument("--checkpoint-every", type=int, default=150)
    parser.add_argument("--tool-route-weight", type=float, default=0.0,
                        help="Add binary tool-selection loss at the first token of every assistant turn")
    parser.add_argument("--argv-only", action="store_true", help="Require an explicit terminal argument array")
    parser.add_argument("--prefer-direct-argv", action="store_true", help="Use direct argv for literal external commands")
    parser.add_argument("--legacy-assistant-prefix", action="store_true",
                        help="Use the original whitespace prefix for reproducing or resuming older runs")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    checkpoint = args.output / "checkpoint.pt"
    if (args.output.exists() != args.resume or (args.resume and not checkpoint.is_file())
            or min(args.steps, args.batch, args.threads, args.checkpoint_every) < 1
            or not math.isfinite(args.learning_rate) or args.learning_rate <= 0
            or not math.isfinite(args.tool_route_weight) or args.tool_route_weight < 0
            or not math.isfinite(args.focus_weight) or args.focus_weight < 1):
        parser.error("Use a new output path or resume an existing checkpoint, with positive training parameters.")
    if args.prefer_direct_argv and not args.argv_only:
        parser.error("Direct argv normalization requires --argv-only.")
    if args.device == "cuda" and not args.validate_only and not torch.cuda.is_available():
        parser.error("CUDA was requested, but this PyTorch runtime cannot access a CUDA GPU.")
    dialogue_slots = args.batch - sum(path is not None for path in (args.repair_replay, args.statement_replay))
    if dialogue_slots < 1 or (args.chat_per_batch is not None and not 0 < args.chat_per_batch < dialogue_slots):
        parser.error("--chat-per-batch must leave room for both chat and tool examples.")

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    template = chat_template(args.legacy_assistant_prefix)
    tokenizer.chat_template = template
    markers = MARKERS
    if args.dialogue_renderer:
        from dialogue_state import SLOTS

        markers = (*MARKERS, *SLOTS.values())
    vocabulary = tokenizer.get_vocab()
    original_pieces = {marker: tokenizer.encode(marker, add_special_tokens=False) for marker in markers
                       if marker not in vocabulary}
    tokenizer.add_special_tokens({"additional_special_tokens": list(markers)})
    tool_token = tokenizer.convert_tokens_to_ids("<tool_call>")
    training = unique_samples(args.train, tokenizer, args.argv_only, args.prefer_direct_argv, args.focus_weight)
    development = unique_samples(args.dev, tokenizer, args.argv_only, args.prefer_direct_argv)
    excluded = len(training.keys() & development.keys())
    training = [sample for key, sample in training.items() if key not in development]
    development = list(development.values())
    if not training or not development:
        raise ValueError("Both splits need examples after removing transcript overlap.")
    report = {"train": {str(path): identity(path) for path in args.train},
              "dev": {str(path): identity(path) for path in args.dev}, "dev_examples": len(development),
              "removed_shared_examples": excluded, "train_examples": len(training),
              "train_tool_examples": sum(sample[2] for sample in training),
              "dev_tool_examples": sum(sample[2] for sample in development),
              "largest_context": max(len(sample[0]) for sample in [*training, *development]),
              "vocabulary": len(tokenizer)}
    dialogue_count = len(training)
    groups = [range(dialogue_count)]
    quotas = [dialogue_slots]
    if args.chat_per_batch is not None:
        groups = [[index for index, row in enumerate(training) if row[2] == tool] for tool in (False, True)]
        quotas = [args.chat_per_batch, dialogue_slots - args.chat_per_batch]
        if not all(groups):
            raise ValueError("Balanced batches require both chat and tool examples.")
        report["chat_per_batch"] = args.chat_per_batch
    replay_groups = code_replay(args, tokenizer)
    if replay_groups:
        report["code_replay"] = []
        for path, samples in replay_groups:
            groups.append(range(len(training), len(training) + len(samples)))
            quotas.append(1)
            training.extend(samples)
            report["code_replay"].append({"path": str(path), "sha256": identity(path), "examples": len(samples)})
        report["largest_context"] = max(report["largest_context"], max(len(sample[0]) for sample in training))
    if args.marker_source:
        report["marker_source_sha256"] = identity(args.marker_source / "model.safetensors")
    print(json.dumps(report), flush=True)
    if args.validate_only:
        return

    model = AutoModelForCausalLM.from_pretrained(args.base, local_files_only=True, dtype=torch.float32)
    if report["largest_context"] > model.config.max_position_embeddings:
        raise ValueError("A demonstration exceeds the model's context window.")
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    with torch.no_grad():
        embeddings = model.get_input_embeddings().weight
        if args.marker_source and original_pieces:
            from safetensors import safe_open

            donor_tokens = AutoTokenizer.from_pretrained(args.marker_source, local_files_only=True).get_vocab()
            if not original_pieces.keys() <= donor_tokens.keys():
                raise ValueError("The marker source does not contain all required chat markers.")
            with safe_open(args.marker_source / "model.safetensors", framework="pt", device="cpu") as donor:
                donor_embedding = donor.get_slice("model.embed_tokens.weight")
                if donor_embedding.get_shape()[1] != embeddings.shape[1]:
                    raise ValueError("The marker source embedding width does not match the base model.")
                for marker in original_pieces:
                    embeddings[tokenizer.convert_tokens_to_ids(marker)] = donor_embedding[donor_tokens[marker]]
            original_pieces = {}
        for marker, pieces in original_pieces.items():
            embeddings[tokenizer.convert_tokens_to_ids(marker)] = embeddings[pieces].mean(0)
    model.tie_weights()
    model.to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    rng = random.Random(args.seed)
    signature = {"initial_weight_sha256": identity(args.base / "model.safetensors"),
                 "tokenizer_sha256": identity(args.base / "tokenizer.json"),
                 "template_sha256": sha256(template.encode("utf-8")).hexdigest(),
                 "train_sources": list(report["train"].items()), "dev_sources": list(report["dev"].items()),
                 "batch": args.batch, "learning_rate": args.learning_rate, "seed": args.seed, "threads": args.threads}
    if args.device == "cuda":
        signature["device"] = args.device
        report["hardware"] = {"device": str(next(model.parameters()).device), "gpu": torch.cuda.get_device_name()}
        torch.cuda.reset_peak_memory_stats()
    if args.argv_only:
        signature["argv_only"] = report["argv_only"] = True
    if args.prefer_direct_argv:
        signature["prefer_direct_argv"] = report["prefer_direct_argv"] = True
    if args.tool_route_weight:
        signature["tool_route_weight"] = report["tool_route_weight"] = args.tool_route_weight
    if args.chat_per_batch is not None:
        signature["chat_per_batch"] = args.chat_per_batch
    if args.focus_weight != 1.0:
        signature["focus_weight"] = report["focus_weight"] = args.focus_weight
    if replay_groups:
        signature["code_replay"] = report["code_replay"]
    if args.marker_source:
        signature["marker_source_sha256"] = report["marker_source_sha256"]
        signature["marker_tokenizer_sha256"] = identity(args.marker_source / "tokenizer.json")
    if args.dialogue_renderer:
        signature["extra_markers"] = list(markers[len(MARKERS):])
        report["dialogue_renderer"] = True
    orders = [[] for _ in groups]
    finished = 0
    if args.resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["signature"] != signature or state["step"] > args.steps:
            raise ValueError("Resume requires the same inputs and a budget that covers the saved step.")
        if state["step"] == args.steps and (args.output / "report.json").is_file():
            raise ValueError("This run has already completed the requested number of updates.")
        model.load_state_dict(state["weights"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        if args.device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        rng.setstate(state["sampler_rng"])
        finished, report["before"] = state["step"], state["before"]
        orders = [state["order"]] if len(groups) == 1 else state["order"]
        del state
        print(f"Resuming after update {finished}", flush=True)
    else:
        report["before"] = metrics(model, development)
        print(json.dumps({"before": report["before"]}), flush=True)
        args.output.mkdir(parents=True)
    model.train()
    for step in range(finished + 1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        for index in batch_indices(rng, groups, quotas, orders):
            route_weight = args.tool_route_weight if index < dialogue_count else 0.0
            loss = objective(model, training[index], tool_token, route_weight)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at update {step}")
            (loss / args.batch).backward()
            running += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(f"Update {step}/{args.steps}: loss {running / args.batch:.4f}", flush=True)
        if step % args.checkpoint_every == 0 or step == args.steps:
            pending = checkpoint.with_suffix(".pending")
            state = {"weights": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                     "sampler_rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
                     "order": orders[0] if len(groups) == 1 else orders,
                     "before": report["before"], "signature": signature}
            if args.device == "cuda":
                state["cuda_rng"] = torch.cuda.get_rng_state()
            torch.save(state, pending)
            pending.replace(checkpoint)

    report["after"] = metrics(model, development)
    if args.device == "cuda":
        report["hardware"]["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    report.update({"initial_weight_sha256": signature["initial_weight_sha256"], "steps": args.steps,
                   "batch": args.batch, "learning_rate": args.learning_rate, "seed": args.seed})
    model.save_pretrained(args.output / "model")
    tokenizer.save_pretrained(args.output / "model")
    pending_report = args.output / "report.pending"
    pending_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    pending_report.replace(args.output / "report.json")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
