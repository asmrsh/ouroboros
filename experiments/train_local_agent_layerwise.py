"""Train a Qwen3 last-block LoRA using one dequantized frozen layer at a time."""

import argparse
import hashlib
import json
import math
import mmap
import random
import resource
import time
from dataclasses import dataclass
from pathlib import Path

import gguf
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding

from export_local_agent_gguf import PROJECTIONS
from train_local_agent import Adapter, load_samples


WEIGHT_NAMES = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    **{f"{name}.weight": f"{tensor}.weight" for name, tensor in PROJECTIONS.items()},
}


class Backbone:
    def __init__(self, path, tokenizer, device="cpu"):
        self.device = torch.device(device)
        self.source = gguf.GGUFReader(path)
        if self.source.get_field("general.architecture").contents() != "qwen3":
            raise ValueError("Expected a dense Qwen3 GGUF")
        self.weights = {item.name: item for item in self.source.tensors}
        tokens = self.source.get_field("tokenizer.ggml.tokens")
        for name in ("<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>"):
            index = tokenizer.convert_tokens_to_ids(name)
            if not isinstance(index, int) or tokens.contents(index) != name:
                raise ValueError(f"Tokenizer does not match the GGUF ID for {name!r}")

        def get(key):
            return self.source.get_field(f"qwen3.{key}").contents()

        self.config = Qwen3Config(
            vocab_size=int(self.weights["token_embd.weight"].shape[1]),
            hidden_size=get("embedding_length"),
            intermediate_size=get("feed_forward_length"),
            num_hidden_layers=get("block_count"),
            num_attention_heads=get("attention.head_count"),
            num_key_value_heads=get("attention.head_count_kv"),
            head_dim=get("attention.key_length"),
            max_position_embeddings=get("context_length"),
            rms_norm_eps=get("attention.layer_norm_rms_epsilon"),
            rope_parameters={"rope_type": "default", "rope_theta": get("rope.freq_base")},
            attention_bias=False,
            use_cache=False,
        )
        self.config._attn_implementation = "sdpa"
        self.rotary = Qwen3RotaryEmbedding(self.config).to(self.device)

    def release_file_pages(self):
        # Torch owns copied weights; the read-only GGUF can fault these pages back in.
        if hasattr(mmap, "MADV_DONTNEED"):
            self.source.data._mmap.madvise(mmap.MADV_DONTNEED)

    def weights_float(self, name):
        entry = self.weights[name]
        shape = tuple(int(length) for length in entry.shape[::-1])
        if len(shape) == 1:
            return torch.as_tensor(np.array(entry.data, dtype=np.float32))
        result = torch.empty(shape, dtype=torch.float32)
        # Dequantize large matrices in slices to cap temporary NumPy allocations.
        for offset in range(0, shape[0], 512):
            end = min(offset + 512, shape[0])
            rows = gguf.dequantize(entry.data[offset:end], entry.tensor_type)
            if not rows.flags.writeable:
                rows = rows.copy()
            result[offset:end].copy_(torch.from_numpy(rows))
        return result

    def block(self, index):
        with torch.device("meta"):
            layer = Qwen3DecoderLayer(self.config, index)
        values = {name: self.weights_float(f"blk.{index}.{source}") for name, source in WEIGHT_NAMES.items()}
        layer.load_state_dict(values, assign=True)
        return layer.requires_grad_(False).eval()

    def embed(self, ids):
        entry = self.weights["token_embd.weight"]
        unique, index = ids.unique(return_inverse=True)
        rows = gguf.dequantize(entry.data[unique.numpy()], entry.tensor_type)
        return torch.as_tensor(rows.astype(np.float32, copy=False))[index]


@dataclass
class SequenceGroup:
    indices: list[int]
    activations: torch.Tensor
    positions: torch.Tensor
    rope: tuple[torch.Tensor, torch.Tensor]


def make_groups(backbone, records, group_size):
    ordered = sorted(range(len(records)), key=lambda index: len(records[index][0]))
    groups = []
    for offset in range(0, len(ordered), group_size):
        indices = ordered[offset:offset + group_size]
        width = max(len(records[index][0]) for index in indices)
        ids = torch.zeros((len(indices), width), dtype=torch.long)
        for row, index in enumerate(indices):
            sequence = records[index][0]
            ids[row, :len(sequence)] = torch.tensor(sequence)
        activations = backbone.embed(ids).to(backbone.device)
        positions = torch.arange(width, dtype=torch.long, device=backbone.device).unsqueeze(0)
        groups.append(SequenceGroup(indices, activations, positions, backbone.rotary(activations, positions)))
    return groups


@torch.no_grad()
def compute_frozen_prefix(backbone, records, group_size):
    groups = make_groups(backbone, records, group_size)
    total = backbone.config.num_hidden_layers - 1
    print(f"Frozen prefix: {total} blocks, {len(records)} examples, "
          f"{sum(group.activations.shape[0] * group.activations.shape[1] for group in groups)} padded tokens",
          flush=True)
    for index in range(total):
        started = time.monotonic()
        block = backbone.block(index).to(backbone.device)
        for group in groups:
            group.activations = block(group.activations, position_ids=group.positions,
                                      position_embeddings=group.rope)
        del block
        backbone.release_file_pages()
        if index == 0 or (index + 1) % 5 == 0 or index + 1 == total:
            print(f"Frozen block {index + 1}/{total}, {time.monotonic() - started:.1f}s for this block; "
                  f"peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MiB", flush=True)
    cache = [None] * len(records)
    for group in groups:
        for row, index in enumerate(group.indices):
            size = len(records[index][0])
            cache[index] = group.activations[row:row + 1, :size].contiguous().cpu()
    return cache


def frozen_prefix(backbone, records, group_size, cache_dir=None):
    if cache_dir is None:
        return compute_frozen_prefix(backbone, records, group_size)
    from frozen_prefix_cache import load_or_compute

    return load_or_compute(backbone, records, group_size, cache_dir, compute_frozen_prefix)


def selected_logits(backbone, block, norm, head, cached, labels):
    cached = cached.to(head.device)
    size = cached.shape[1]
    positions = torch.arange(size, device=head.device).unsqueeze(0)
    rope = backbone.rotary(cached, positions)
    features = block(cached, position_ids=positions, position_embeddings=rope)[0, :-1]
    labels = torch.as_tensor(labels[1:], device=head.device)
    used = labels >= 0
    return F.linear(norm(features[used]), head), labels[used]


def assistant_start_rows(labels):
    # load_samples labels each assistant body (including EOS) as one dense span.
    # Return row indices after selected_logits applies labels[1:] and filters -100.
    positions = [index for index, label in enumerate(labels) if label >= 0]
    if not positions or positions[0] == 0:
        raise ValueError("Assistant supervision needs a nonempty preceding prompt.")
    return [row for row, position in enumerate(positions) if labels[position - 1] < 0]


def loss_for(backbone, block, norm, head, cached, labels, start_weight=0.0, *, token_weights=None):
    logits, expected = selected_logits(backbone, block, norm, head, cached, labels)
    if token_weights is None and start_weight <= 0:
        return F.cross_entropy(logits, expected)
    token_losses = F.cross_entropy(logits, expected, reduction="none")
    if token_weights is None:
        loss = token_losses.mean()
    else:
        if len(token_weights) != len(labels):
            raise ValueError("Token weights must align with the full sequence of labels.")
        supervised = torch.as_tensor(labels[1:]) >= 0
        weights = torch.as_tensor(token_weights[1:], dtype=token_losses.dtype)[supervised].to(token_losses.device)
        loss = (token_losses * weights).sum() / weights.sum()
    if start_weight > 0:
        loss = loss + start_weight * token_losses[assistant_start_rows(labels)].mean()
    return loss


@torch.no_grad()
def development_metrics(backbone, block, norm, head, records, activations, tool_token, include_starts=False):
    total_loss = 0.0
    tool_decisions = 0
    correct_decisions = 0
    if include_starts:
        start_totals = {kind: {"ce_sum": 0.0, "matched": 0, "total": 0}
                        for kind in ("all", "tool", "chat", "tool_call", "tool_text")}
    for record, hidden in zip(records, activations, strict=True):
        logits, expected = selected_logits(backbone, block, norm, head, hidden, record[1])
        if include_starts:
            token_losses = F.cross_entropy(logits, expected, reduction="none")
            total_loss += token_losses.mean().item()
            rows = assistant_start_rows(record[1])
            start_losses = token_losses[rows].tolist()
            start_targets = expected[rows].tolist()
            start_matches = (logits[rows].argmax(dim=-1) == expected[rows]).tolist()
            for ce, target, matched in zip(start_losses, start_targets, start_matches, strict=True):
                kinds = ["all", "tool" if record[2] else "chat"]
                if record[2]:
                    kinds.append("tool_call" if target == tool_token else "tool_text")
                for kind in kinds:
                    bucket = start_totals[kind]
                    bucket["ce_sum"] += ce
                    bucket["matched"] += int(matched)
                    bucket["total"] += 1
            del token_losses
        else:
            total_loss += F.cross_entropy(logits, expected).item()
        decisions = expected == tool_token
        tool_decisions += decisions.sum().item()
        correct_decisions += (logits[decisions].argmax(dim=-1) == tool_token).sum().item()
        del logits, expected
    result = (total_loss / len(records), {"matched": correct_decisions, "total": tool_decisions})
    if include_starts:
        starts = {kind: {"cross_entropy": bucket["ce_sum"] / bucket["total"] if bucket["total"] else None,
                         "top1": bucket["matched"] / bucket["total"] if bucket["total"] else None,
                         "matched": bucket["matched"], "total": bucket["total"]}
                  for kind, bucket in start_totals.items()}
        return (*result, starts)
    return result


def export_adapter(path, block_id, adapters, rank):
    writer = gguf.GGUFWriter(path, arch="qwen3")
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, 2.0 * rank)
    for projection, layer in adapters.items():
        name = f"blk.{block_id}.{PROJECTIONS[projection]}.weight"
        writer.add_tensor(name + ".lora_a", layer.down.detach().half().numpy())
        writer.add_tensor(name + ".lora_b", layer.up.detach().half().numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def install_last_block_adapters(block, rank, block_id, parent=None, projections=("self_attn.q_proj", "self_attn.v_proj")):
    state = torch.load(parent, map_location="cpu", weights_only=True) if parent else None
    if state and state["parameters"]["rank"] != rank:
        raise ValueError("The parent rank does not match.")
    adapters = {}
    allowed = {f"model.layers.{block_id}.{name}.{field}" for name in projections for field in ("down", "up")}
    if state and not state["weights"].keys() <= allowed:
        raise ValueError("The parent contains adapters outside the requested projections.")
    with torch.no_grad():
        for projection in projections:
            section, attribute = projection.split(".")
            module = getattr(block, section)
            adapter = Adapter(getattr(module, attribute), rank, rank * 2)
            name = f"model.layers.{block_id}.{projection}"
            if state and name + ".down" in state["weights"]:
                adapter.down.copy_(state["weights"][name + ".down"])
                adapter.up.copy_(state["weights"][name + ".up"])
            setattr(module, attribute, adapter)
            adapters[projection] = adapter
    return adapters


def training_units(path, count, paired):
    if not paired:
        return [[index] for index in range(count)]
    units = []
    pairs = {}
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            group = json.loads(line).get("pair_group")
            if group is None:
                units.append([index])
            else:
                if not isinstance(group, str) or not group:
                    raise ValueError("A pair group must be a nonempty string.")
                if group not in pairs:
                    pairs[group] = []
                    units.append(pairs[group])
                pairs[group].append(index)
    if sum(map(len, units)) != count or not pairs or any(len(unit) != 2 for unit in pairs.values()):
        raise ValueError("Paired training requires exactly two examples per pair and no skipped training rows.")
    return units


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parent", type=Path, help="Initialize LoRA weights from an existing adapter.pt")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--projections", nargs="+", choices=tuple(PROJECTIONS),
                        default=("self_attn.q_proj", "self_attn.v_proj"))
    parser.add_argument("--argv-only", action="store_true", help="Train with the Codex terminal argv schema")
    parser.add_argument("--paired-rows", action="store_true", help="Use both rows in each pair_group in one optimizer update")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="Run the frozen blocks and adapter training on this device")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--prefix-cache", type=Path, help="Reuse activations for matching frozen weights and token sequences")
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--start-weight", type=float, default=0.0,
                        help="Add mean cross entropy at each supervised assistant span start; zero disables it")
    parser.add_argument("--trim-heap", action="store_true",
                        help="Return unused glibc CPU heap pages between training phases")
    parser.add_argument("--trial-learning-rate", type=float, action="append", default=[],
                        help="Compare another rate with the same starting weights and training order")
    args = parser.parse_args()
    rates = list(dict.fromkeys([args.learning_rate, *args.trial_learning_rate]))
    if (args.output.exists() or min(args.steps, args.rank, args.threads, args.group_size) < 1
            or any(not math.isfinite(rate) or rate <= 0 for rate in rates)
            or not math.isfinite(args.start_weight) or args.start_weight < 0):
        parser.error("Use a new output directory and positive training budgets.")
    if len(args.projections) != len(set(args.projections)):
        parser.error("Every projection may be selected once.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable.")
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

    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    train = load_samples(args.train, tokenizer, nonthinking_tool_calls=True, argv_only=args.argv_only,
                         prefer_direct_argv=args.argv_only)
    dev = load_samples(args.dev, tokenizer, nonthinking_tool_calls=True, argv_only=args.argv_only,
                       prefer_direct_argv=args.argv_only)
    if not train or not dev:
        raise ValueError("Training and development datasets must both contain examples")
    units = training_units(args.train, len(train), args.paired_rows)
    keys = {tuple(item[0]) for item in train}
    if any(tuple(item[0]) in keys for item in dev):
        raise ValueError("Development examples overlap the training set")
    backbone = Backbone(args.gguf, tokenizer, args.device)
    began = time.monotonic()
    cache = frozen_prefix(backbone, train + dev, args.group_size, args.prefix_cache)
    release_heap()
    block_id = backbone.config.num_hidden_layers - 1
    block = backbone.block(block_id)
    final_norm = Qwen3RMSNorm(backbone.config.hidden_size, eps=backbone.config.rms_norm_eps)
    final_norm.weight = nn.Parameter(backbone.weights_float("output_norm.weight"), requires_grad=False)
    head_name = "output.weight" if "output.weight" in backbone.weights else "token_embd.weight"
    backbone.release_file_pages()
    release_heap()
    head = backbone.weights_float(head_name).to(backbone.device)
    backbone.release_file_pages()
    release_heap()
    adapters = install_last_block_adapters(block, args.rank, block_id, args.parent, args.projections)
    block.to(backbone.device)
    final_norm.to(backbone.device)
    weights = [parameter for parameter in block.parameters() if parameter.requires_grad]
    dev_cache = cache[len(train):]
    tool_token = tokenizer.convert_tokens_to_ids("<tool_call>")
    track_starts = args.start_weight > 0
    before_metrics = development_metrics(backbone, block, final_norm, head, dev, dev_cache, tool_token,
                                         include_starts=track_starts)
    start, decisions_before = before_metrics[:2]
    release_heap()
    if track_starts:
        train_starts_before = development_metrics(backbone, block, final_norm, head, train, cache[:len(train)],
                                                 tool_token, include_starts=True)[2]
        release_heap()
    print(f"Development before: {start:.4f}; {sum(p.numel() for p in weights)} trainable parameters", flush=True)
    initial = [parameter.detach().clone() for parameter in weights]
    trials = []
    winner = None
    for rate in rates:
        with torch.no_grad():
            for parameter, value in zip(weights, initial):
                parameter.copy_(value)
        optimizer = torch.optim.AdamW(weights, lr=rate)
        rng = random.Random(42)
        order = list(range(len(units)))
        grad_norms = []
        paired_updates = 0
        example_visits = 0
        for step in range(args.steps):
            if step % len(order) == 0:
                rng.shuffle(order)
            unit = units[order[step % len(order)]]
            optimizer.zero_grad(set_to_none=True)
            mean_loss = 0.0
            for row in unit:
                loss = loss_for(backbone, block, final_norm, head, cache[row], train[row][1], args.start_weight)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss on training step {step + 1} with learning rate {rate:g}")
                (loss / len(unit)).backward()
                mean_loss += loss.detach().item() / len(unit)
            release_heap()
            paired_updates += len(unit) == 2
            example_visits += len(unit)
            grad_norm = float(nn.utils.clip_grad_norm_(weights, 1, error_if_nonfinite=True))
            grad_norms.append(grad_norm)
            optimizer.step()
            if step == 0 or (step + 1) % 8 == 0 or step + 1 == args.steps:
                print(f"Train {step + 1}/{args.steps} (lr={rate:g}): loss={mean_loss:.4f}; "
                      f"grad_norm={grad_norm:.6g}", flush=True)
        after_metrics = development_metrics(backbone, block, final_norm, head, dev, dev_cache, tool_token,
                                            include_starts=track_starts)
        dev_loss, decisions = after_metrics[:2]
        release_heap()
        if not math.isfinite(dev_loss):
            raise RuntimeError(f"Non-finite development loss with learning rate {rate:g}")
        norms = {"min": min(grad_norms), "max": max(grad_norms),
                 "mean": sum(grad_norms) / len(grad_norms),
                 "nonzero_updates": sum(value > 0 for value in grad_norms), "updates": len(grad_norms)}
        if args.steps <= 4:
            norms["values"] = grad_norms
        trial = {"learning_rate": rate, "dev_loss": dev_loss, "tool_starts": decisions, "grad_norm": norms,
                 "paired_updates": paired_updates, "example_visits": example_visits}
        if track_starts:
            train_starts_after = development_metrics(backbone, block, final_norm, head, train, cache[:len(train)],
                                                    tool_token, include_starts=True)[2]
            release_heap()
            trial["assistant_starts"] = {
                "train": {"before": train_starts_before, "after": train_starts_after},
                "dev": {"before": before_metrics[2], "after": after_metrics[2]},
            }
        trials.append(trial)
        print(f"Development after (lr={rate:g}): {dev_loss:.4f}; "
              f"tool starts {decisions['matched']}/{decisions['total']}", flush=True)
        if winner is None or dev_loss < winner[0]:
            winner = dev_loss, rate, decisions, [parameter.detach().clone() for parameter in weights]
            winner_trial = trial
    end, learning_rate, decisions_after, best_weights = winner
    with torch.no_grad():
        for parameter, value in zip(weights, best_weights):
            parameter.copy_(value)
    assert any(torch.count_nonzero(adapter.up) for adapter in adapters.values())
    block.to("cpu")
    args.output.mkdir(parents=True)
    states = {
        f"model.layers.{block_id}.{projection}.{field}": getattr(adapter, field).detach()
        for projection, adapter in adapters.items() for field in ("down", "up")
    }
    torch.save({"parameters": {"rank": args.rank, "steps": args.steps}, "weights": states},
               args.output / "adapter.pt")
    export_adapter(args.output / "adapter.gguf", block_id, adapters, args.rank)
    report = {
        "base": args.gguf.name, "block": block_id, "rank": args.rank, "steps": args.steps, "device": args.device,
        "projections": args.projections, "argv_only": args.argv_only,
        "learning_rate": learning_rate, "train_examples": len(train), "dev_examples": len(dev),
        "training_units": len(units), "paired_updates": winner_trial["paired_updates"],
        "example_visits": winner_trial["example_visits"],
        "group_size": args.group_size, "trim_heap": args.trim_heap, "start_weight": args.start_weight,
        "grad_norm": winner_trial["grad_norm"],
        "train_sha256": hashlib.sha256(args.train.read_bytes()).hexdigest(),
        "dev_sha256": hashlib.sha256(args.dev.read_bytes()).hexdigest(),
        "before": start, "after": end, "wall_s": time.monotonic() - began,
        "tool_starts": {"before": decisions_before, "after": decisions_after},
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    if track_starts:
        report["assistant_starts"] = {
            "objective": "mean_token_ce_plus_weighted_mean_assistant_start_ce",
            "aggregation": "metrics average over starts; objective averages starts within each example",
            "categories": "tool/chat split by record tools; tool_call/tool_text split tool-record starts",
            "selection_metric": "dev_token_loss",
            **winner_trial["assistant_starts"],
        }
    if len(rates) > 1:
        report["learning_rate_trials"] = trials
        report["total_updates"] = args.steps * len(trials)
    if args.parent:
        report["parent_sha256"] = hashlib.sha256(args.parent.read_bytes()).hexdigest()
    if args.device == "cuda":
        report["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
    if args.prefix_cache:
        report["frozen_prefix_cache"] = str(args.prefix_cache)
    (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
