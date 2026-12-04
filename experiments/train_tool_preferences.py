"""Update a last-block checkpoint using verified and rejected terminal decisions."""

import argparse
import hashlib
import json
import math
import random
import resource
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer

from export_local_agent_gguf import PROJECTIONS
from train_local_agent import load_samples
from train_local_agent_layerwise import (
    Backbone, Qwen3RMSNorm, export_adapter, frozen_prefix, install_last_block_adapters, loss_for, selected_logits,
)


def preference_history(sample):
    start = next(index for index, label in enumerate(sample[1]) if label >= 0)
    return tuple(sample[0][:start])


def load_pairs(directory, tokenizer, argv_only=False, *, focus_weight=1.0, max_captured_tokens=1280):
    paths = [directory / name for name in ("chosen.jsonl", "rejected.jsonl", "evidence.jsonl")]
    chosen, rejected = [load_samples(path, tokenizer, nonthinking_tool_calls=True, last_assistant_only=True,
                                     argv_only=argv_only, prefer_direct_argv=argv_only, focus_weight=focus_weight,
                                     max_captured_tokens=max_captured_tokens)
                        for path in paths[:2]]
    with paths[2].open(encoding="utf-8") as handle:
        evidence = [json.loads(line) for line in handle]
    if not chosen or len(chosen) != len(rejected) or len(chosen) != len(evidence):
        raise ValueError("Chosen, rejected and evidence records must match.")
    for good, bad in zip(chosen, rejected):
        if preference_history(good) != preference_history(bad) or good[0] == bad[0]:
            raise ValueError("Preference pair must have the same history and different final assistant replies.")
        if (len(good) == 4) != (len(bad) == 4):
            raise ValueError("Annotate the behavior-specific spans on both sides of a preference pair.")
    return chosen, rejected, evidence


def load_pair_sources(directories, tokenizer, argv_only=False, *, focus_weight=1.0, max_captured_tokens=1280):
    chosen, rejected, evidence, sources = [], [], [], []
    previous_pairs = set()
    for directory in directories:
        good, bad, rows = load_pairs(directory, tokenizer, argv_only, focus_weight=focus_weight,
                                     max_captured_tokens=max_captured_tokens)
        keys = {(tuple(first[0]), tuple(second[0])) for first, second in zip(good, bad, strict=True)}
        if previous_pairs & keys:
            raise ValueError(f"Preference pairs are duplicated across input sources: {directory}")
        if any(row.get("split") in ("dev", "test", "heldout", "validation") for row in rows):
            raise ValueError(f"A training preference source contains held-out examples: {directory}")
        previous_pairs.update(keys)
        chosen.extend(good)
        rejected.extend(bad)
        evidence.extend(rows)
        sources.append({"directory": str(directory), "pairs": len(rows)})
    return chosen, rejected, evidence, sources


def preference_sources(evidence):
    sources = set()
    for row in evidence:
        if row.get("source_sha256"):
            sources.add(("content", row["source_sha256"]))
        if row.get("source_file") and row.get("source_function"):
            sources.add(("function", row["source_file"], row["source_function"]))
    return sources


def comparison_report(evidence, before, after):
    return [{"case": row["case"], "scope": row.get("scope", "first_action"),
             "parent_gap": initial, "trained_gap": learned}
            for row, initial, learned in zip(evidence, before, after, strict=True)]


def first_difference_target(chosen, rejected):
    chosen_ids, chosen_labels = chosen[:2]
    rejected_ids, rejected_labels = rejected[:2]
    if len(chosen_ids) != len(chosen_labels) or len(rejected_ids) != len(rejected_labels):
        raise ValueError("Preference token IDs and labels must have matching lengths.")
    position = next((index for index, (good, bad) in enumerate(zip(chosen_ids, rejected_ids))
                     if good != bad), None)
    if position is None:
        raise ValueError("Preference pair has no token divergence.")
    if position <= 0 or chosen_ids[:position] != rejected_ids[:position]:
        raise ValueError("The first token divergence must follow an identical nonempty prefix.")
    if (chosen_labels[position] < 0 or rejected_labels[position] < 0
            or chosen_labels[position] != chosen_ids[position]
            or rejected_labels[position] != rejected_ids[position]):
        raise ValueError("The first token divergence must be supervised in both replies.")
    labels = [-100] * len(chosen_labels)
    labels[position] = chosen_labels[position]
    return {"position": position, "chosen_token_id": chosen_ids[position],
            "rejected_token_id": rejected_ids[position], "labels": labels}


def decision_report(evidence, targets, before, after, tokenizer):
    return [{"case": row["case"], "scope": row.get("scope", "first_action"),
             "position": target["position"],
             "chosen_token_id": target["chosen_token_id"],
             "chosen_token": tokenizer.convert_ids_to_tokens(target["chosen_token_id"]),
             "rejected_token_id": target["rejected_token_id"],
             "rejected_token": tokenizer.convert_ids_to_tokens(target["rejected_token_id"]),
             "before": initial, "after": learned}
            for row, target, initial, learned in zip(evidence, targets, before, after, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--parent", type=Path, help="Starting LoRA to load on the supplied base GGUF")
    parser.add_argument("--pairs", type=Path, required=True, action="append",
                        help="Training preference directory. Repeat to use multiple independently exported sources.")
    parser.add_argument("--validation-pairs", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--output", type=Path)
    inspection = parser.add_mutually_exclusive_group()
    inspection.add_argument("--validate-only", action="store_true",
                            help="Verify preference pairs and optional replay using only the tokenizer")
    inspection.add_argument("--score-only", action="store_true",
                            help="Score the parent checkpoint on the planned batches without updating weights")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--projections", nargs="+", choices=tuple(PROJECTIONS),
                        default=["self_attn.q_proj", "self_attn.v_proj"],
                        help="Last-block projections to load and adapt, matching the parent checkpoint")
    parser.add_argument("--train-projections", nargs="+", choices=tuple(PROJECTIONS),
                        help="Update only these loaded projections and retain the others in the exported adapter")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--prefix-cache", type=Path, help="Reuse CPU activations for matching frozen weights and tokens")
    parser.add_argument("--lr", type=float, default=0.00015)
    parser.add_argument("--decision-weight", type=float, default=0.0,
                        help="Add chosen-token cross entropy at the first reply divergence; zero disables it")
    parser.add_argument("--focus-weight", type=float, default=1.0,
                        help="Upweight annotated assistant spans in chosen and rejected response scoring")
    parser.add_argument("--argv-only", action="store_true", help="Use the Codex terminal argv schema")
    parser.add_argument("--replay-per-kind", type=int, default=3,
                        help="Retain this many examples each from dialogue and tool replay")
    parser.add_argument("--max-captured-tokens", type=int, default=1280,
                        help="Maximum tokens per captured prompt plus continuation")
    parser.add_argument("--trim-heap", action="store_true",
                        help="Return unused glibc CPU heap pages between training phases")
    args = parser.parse_args()
    if args.score_only and (args.gguf is None or args.replay is None):
        parser.error("Scoring requires --gguf and --replay.")
    training = not (args.validate_only or args.score_only)
    if training and any(path is None for path in (args.gguf, args.replay, args.output)):
        parser.error("Training requires --gguf, --replay and --output.")
    if ((training and args.output.exists())
            or min(args.steps, args.threads, args.rank, args.group_size, args.replay_per_kind, args.max_captured_tokens) < 1
            or not math.isfinite(args.lr) or args.lr <= 0
            or not math.isfinite(args.decision_weight) or args.decision_weight < 0
            or not math.isfinite(args.focus_weight) or args.focus_weight < 1):
        parser.error("Use a new output directory and positive training budgets.")
    if len(args.projections) != len(set(args.projections)):
        parser.error("--projections must not contain duplicates.")
    train_projections = args.train_projections or args.projections
    if len(train_projections) != len(set(train_projections)) or not set(train_projections) <= set(args.projections):
        parser.error("--train-projections must be a unique subset of --projections.")
    trim_heap = None
    if args.trim_heap:
        import ctypes
        import gc
        trim_heap = getattr(ctypes.CDLL(None), "malloc_trim", None)
        if trim_heap is None:
            parser.error("--trim-heap requires glibc malloc_trim support.")
        trim_heap.argtypes = [ctypes.c_size_t]
        trim_heap.restype = ctypes.c_int

    def release_heap():
        if trim_heap is not None:
            gc.collect()
            trim_heap(0)

    def memory_marker(phase):
        if args.trim_heap:
            status = Path("/proc/self/status")
            rss = next((int(line.split()[1]) / 1024 for line in status.read_text().splitlines()
                        if line.startswith("VmRSS:")), None) if status.exists() else None
            print(f"Memory {phase}: RSS={rss} MiB, "
                  f"peak={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.1f} MiB", flush=True)

    started = time.monotonic()
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    rng = random.Random(41)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    chosen, rejected, evidence, sources = load_pair_sources(
        args.pairs, tokenizer, args.argv_only, focus_weight=args.focus_weight,
        max_captured_tokens=args.max_captured_tokens)
    validation = ([], [], [])
    if args.validation_pairs:
        validation = load_pairs(args.validation_pairs, tokenizer, args.argv_only, focus_weight=args.focus_weight,
                                max_captured_tokens=args.max_captured_tokens)
        training_histories = {preference_history(row) for row in chosen}
        if any(preference_history(row) in training_histories for row in validation[0]):
            raise ValueError("Validation pairs overlap training conversation histories.")
        if preference_sources(evidence) & preference_sources(validation[2]):
            raise ValueError("Validation pairs overlap a training source or function.")
    if args.decision_weight > 0:
        decisions = [first_difference_target(good, bad) for good, bad in zip(chosen, rejected, strict=True)]
        validation_decisions = [first_difference_target(good, bad)
                                for good, bad in zip(validation[0], validation[1], strict=True)]
    focus_report = {"focus_weight": args.focus_weight, "train_pairs_with_focus": sum(len(row) == 4 for row in chosen),
                    "validation_pairs_with_focus": sum(len(row) == 4 for row in validation[0])} if args.focus_weight > 1 else {}
    plan = {"train_pairs": len(chosen), "pair_sources": sources, "validation_pairs": len(validation[0]), **focus_report}
    if args.decision_weight > 0:
        plan["train_decision_targets"] = len(decisions)
        plan["validation_decision_targets"] = len(validation_decisions)
    replay = []
    if args.replay is not None:
        pool = load_samples(args.replay, tokenizer, nonthinking_tool_calls=True, argv_only=args.argv_only,
                            prefer_direct_argv=args.argv_only, max_captured_tokens=args.max_captured_tokens)
        tools = [row for row in pool if row[2]]
        chat = [row for row in pool if not row[2]]
        replay = (rng.sample(tools, min(len(tools), args.replay_per_kind))
                  + rng.sample(chat, min(len(chat), args.replay_per_kind)))
        if not replay:
            raise ValueError("At least one replay example is required.")
        plan["replay_examples"] = len(replay)
        plan["replay_tool_examples"] = sum(row[2] for row in replay)
    if args.validate_only:
        print(json.dumps(plan), flush=True)
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable.")
    validation_offset = len(chosen) + len(rejected) + len(replay)
    records = chosen + rejected + replay + validation[0] + validation[1]
    backbone = Backbone(args.gguf, tokenizer, args.device)
    layer = backbone.config.num_hidden_layers - 1
    cached = frozen_prefix(backbone, records, args.group_size, args.prefix_cache)
    release_heap()
    block = backbone.block(layer)
    adapters = install_last_block_adapters(block, args.rank, layer, args.parent, args.projections)
    for name, adapter in adapters.items():
        if name not in train_projections:
            adapter.requires_grad_(False)
    norm = Qwen3RMSNorm(backbone.config.hidden_size, eps=backbone.config.rms_norm_eps)
    norm.weight = nn.Parameter(backbone.weights_float("output_norm.weight"), requires_grad=False)
    head_name = "output.weight" if "output.weight" in backbone.weights else "token_embd.weight"
    backbone.release_file_pages()
    release_heap()
    memory_marker("before_head")
    head = backbone.weights_float(head_name).to(backbone.device)
    block.to(backbone.device)
    norm.to(backbone.device)
    backbone.release_file_pages()
    release_heap()
    memory_marker("after_head")
    width = len(chosen)

    def score(index):
        record = records[index]
        weights = record[3] if len(record) == 4 else None
        return -loss_for(backbone, block, norm, head, cached[index], record[1], token_weights=weights)

    def gap(index):
        return score(index) - score(index + width)

    def validation_gaps():
        count = len(validation[0])
        return [(score(index) - score(index + count)).item()
                for index in range(validation_offset, validation_offset + count)]

    def decision_metrics(index, target):
        logits, expected = selected_logits(backbone, block, norm, head, cached[index], target["labels"])
        values = logits[0].float()
        good, bad = target["chosen_token_id"], target["rejected_token_id"]
        cross_entropy = F.cross_entropy(logits, expected).item()
        return {"chosen_probability": math.exp(-cross_entropy),
                "argmax_is_chosen": values.argmax().item() == good,
                "chosen_minus_rejected_logit_margin": (values[good] - values[bad]).item(),
                "cross_entropy": cross_entropy}

    with torch.no_grad():
        baseline = [gap(i).item() for i in range(width)]
        replay_before = [-score(i).item() for i in range(2 * width, validation_offset)]
        validation_before = validation_gaps()
        if args.decision_weight > 0:
            decision_before = [decision_metrics(index, target) for index, target in enumerate(decisions)]
            validation_decision_before = [decision_metrics(validation_offset + index, target)
                                          for index, target in enumerate(validation_decisions)]
    release_heap()
    memory_marker("after_reference")
    if args.score_only:
        if not all(math.isfinite(value) for value in baseline + validation_before + replay_before):
            raise RuntimeError("Non-finite parent checkpoint score.")
        def parent_report(rows, gaps):
            return [{"case": row["case"], "scope": row.get("scope", "first_action"), "parent_gap": value}
                    for row, value in zip(rows, gaps, strict=True)]

        report = {**plan, "training_updates": 0, "projections": args.projections,
                  "pairs": parent_report(evidence, baseline),
                  "validation": parent_report(validation[2], validation_before),
                  "replay_mean_loss": sum(replay_before) / len(replay_before)}
        if args.decision_weight > 0:
            report["train_decisions"] = decision_before
            report["validation_decisions"] = validation_decision_before
        print(json.dumps(report), flush=True)
        return
    print("Parent chosen-minus-rejected log probabilities:", baseline, flush=True)
    trainable = [value for value in block.parameters() if value.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    order = list(range(width))
    for step in range(args.steps):
        if step % width == 0:
            rng.shuffle(order)
        index = order[step % width]
        optimizer.zero_grad(set_to_none=True)
        anchor = -score(2 * width + step % len(replay))
        if not torch.isfinite(anchor):
            raise RuntimeError("Non-finite replay objective.")
        # Accumulate the same objective before one optimizer step, releasing replay activations first.
        (0.4 * anchor).backward()
        release_heap()
        decision_loss = None
        if args.decision_weight > 0:
            decision_loss = loss_for(backbone, block, norm, head, cached[index], decisions[index]["labels"])
            weighted_decision = args.decision_weight * decision_loss
            if not torch.isfinite(weighted_decision):
                raise RuntimeError("Non-finite first-divergence objective.")
            weighted_decision.backward()
            release_heap()
        chosen_score, rejected_score = score(index), score(index + width)
        preference = F.softplus(-4 * (chosen_score - rejected_score - baseline[index]))
        loss = preference - 0.1 * chosen_score
        if not torch.isfinite(loss + 0.4 * anchor.detach()):
            raise RuntimeError("Non-finite preference objective.")
        loss.backward()
        release_heap()
        nn.utils.clip_grad_norm_(trainable, 1)
        optimizer.step()
        if step == 0 or (step + 1) % 5 == 0 or step + 1 == args.steps:
            memory_marker(f"update_{step + 1}")
            print(f"Update {step + 1}/{args.steps}: preference={preference.item():.4f}, "
                  f"replay={anchor.item():.4f}"
                  + (f", decision_ce={decision_loss.item():.4f}" if decision_loss is not None else ""), flush=True)
    with torch.no_grad():
        learned = [gap(i).item() for i in range(width)]
        replay_after = [-score(i).item() for i in range(2 * width, validation_offset)]
        validation_after = validation_gaps()
        if args.decision_weight > 0:
            decision_after = [decision_metrics(index, target) for index, target in enumerate(decisions)]
            validation_decision_after = [decision_metrics(validation_offset + index, target)
                                         for index, target in enumerate(validation_decisions)]
    block.to("cpu")
    args.output.mkdir(parents=True)
    weights = {f"model.layers.{layer}.{projection}.{field}": getattr(adapter, field).detach()
               for projection, adapter in adapters.items() for field in ("down", "up")}
    torch.save({"parameters": {"rank": args.rank, "steps": args.steps}, "weights": weights},
               args.output / "adapter.pt")
    export_adapter(args.output / "adapter.gguf", layer, adapters, args.rank)
    report = {"base": args.gguf.name,
              "steps": args.steps, "rank": args.rank, "device": args.device, "group_size": args.group_size,
              "wall_s": time.monotonic() - started,
              "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
              "objective": "length_normalized_reference_preferences", "trim_heap": args.trim_heap,
              "argv_only": args.argv_only, "replay_examples": len(replay),
              "pair_sources": sources, "projections": args.projections, "train_projections": train_projections,
              "pairs": comparison_report(evidence, baseline, learned),
              "replay_mean_before": sum(replay_before) / len(replay_before),
              "replay_mean_after": sum(replay_after) / len(replay_after)}
    report.update(focus_report)
    if args.parent:
        report["parent_sha256"] = hashlib.sha256(args.parent.read_bytes()).hexdigest()
    if args.device == "cuda":
        report["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
    if args.prefix_cache:
        report["frozen_prefix_cache"] = str(args.prefix_cache)
    if args.validation_pairs:
        report["validation_pairs"] = comparison_report(validation[2], validation_before, validation_after)
    if args.decision_weight > 0:
        report["decision"] = {
            "objective": "first_difference_cross_entropy", "weight": args.decision_weight,
            "train": decision_report(evidence, decisions, decision_before, decision_after, tokenizer),
            "validation": decision_report(validation[2], validation_decisions,
                                          validation_decision_before, validation_decision_after, tokenizer),
        }
    (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
