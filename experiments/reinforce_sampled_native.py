"""Take one policy-gradient step from sampled and executed native patches."""

import argparse
import json
import math
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn import functional as F

from benchmark_repair_stages import direct_outcome, direct_patch_cases, direct_patch_prompt
from local_agent_cases import SYSTEM, TOOL_ARGV_ONLY
from local_responses_gateway import RawQwen
from train_local_agent import load_samples
from train_local_agent_layerwise import (
    Backbone, Qwen3RMSNorm, export_adapter, frozen_prefix, install_last_block_adapters, loss_for, selected_logits,
)


def rewarded_samples(report, case_data, raw):
    if not report["terminal_schema"] or report["rollouts_per_case"] < 2 or report["temperature"] <= 0:
        raise ValueError("Use sampled patches with the terminal schema.")
    options = report["sampling_options"]
    if any(options.get(key) != value for key, value in {
        "top_k": 0, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0,
    }.items()):
        raise ValueError("The collected policy must use an untruncated temperature distribution.")
    units = []
    results = []
    for (group, case, source), row in zip(direct_patch_cases(case_data), report["details"], strict=True):
        if (group, case.name) != (row["group"], row["case"]):
            raise ValueError("The rollout report and source cases are out of order.")
        stage = row["stages"]["direct_edit"]
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": direct_patch_prompt(case, source)}]
        if stage["messages"] != messages:
            raise ValueError("The rollout prompt does not match its verification case.")
        prefix = raw.payload(report["model"], messages, [TOOL_ARGV_ONLY], {}, nonthinking_tools=True)["prompt"]
        prefix_ids = raw.tokenizer.encode(prefix, add_special_tokens=False)
        samples, rewards = [], []
        for draw in stage["draws"]:
            emitted = draw["sample"]
            checked = direct_outcome(case, source, emitted.strip())
            if checked["passed"] != draw["passed"]:
                raise ValueError(f"The sampled reward changed for {group}.")
            ids = raw.tokenizer.encode(prefix + emitted, add_special_tokens=False)
            aligned = ids[:len(prefix_ids)] == prefix_ids and len(ids) > len(prefix_ids)
            samples.append((ids, [-100] * len(prefix_ids) + ids[len(prefix_ids):], False) if aligned else None)
            rewards.append(int(checked["passed"]))
        if len(rewards) != report["rollouts_per_case"]:
            raise ValueError(f"The number of sampled rewards changed for {group}.")
        aligned_group = all(sample is not None for sample in samples)
        results.append({"group": group, "family": case.name, "rewards": rewards,
                        "all_samples_aligned": aligned_group})
        if aligned_group and len(set(rewards)) > 1:
            observed = sum(rewards)
            advantage = [(len(rewards) * reward - observed) / (len(rewards) - 1) for reward in rewards]
            units.append(list(zip(samples, advantage, strict=True)))
    return units, results


def replay_samples(path, tokenizer):
    if path is None:
        return []
    pool = load_samples(path, tokenizer, nonthinking_tool_calls=True, argv_only=True, prefer_direct_argv=True)
    rng = random.Random(230415)
    result = []
    for uses_tool in (False, True):
        rows = [row for row in pool if row[2] == uses_tool]
        result.extend(rng.sample(rows, min(len(rows), 4)))
    return result


def update(args, report, units, results, replay, raw):
    records = [row for unit in units for row, _ in unit] + replay
    backbone = Backbone(args.gguf, raw.tokenizer)
    hidden = frozen_prefix(backbone, records, args.group_size)
    block_id = backbone.config.num_hidden_layers - 1
    block = backbone.block(block_id)
    norm = Qwen3RMSNorm(backbone.config.hidden_size, eps=backbone.config.rms_norm_eps)
    norm.weight = nn.Parameter(backbone.weights_float("output_norm.weight"), requires_grad=False)
    head_name = "output.weight" if "output.weight" in backbone.weights else "token_embd.weight"
    head = backbone.weights_float(head_name)
    backbone.release_file_pages()
    adapters = install_last_block_adapters(block, args.rank, block_id)
    trainable = [parameter for parameter in block.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0)
    eligible = sum(map(len, units))
    optimizer.zero_grad(set_to_none=True)
    position = 0
    policy_loss = 0.0
    for unit in units:
        for record, advantage in unit:
            logits, expected = selected_logits(backbone, block, norm, head, hidden[position], record[1])
            logp = F.log_softmax(logits.float() / report["temperature"], dim=-1)
            score = logp.gather(-1, expected[:, None]).sum()
            loss = -score * advantage / eligible
            loss.backward()
            policy_loss += loss.detach().item()
            position += 1
    reward_gradient = math.sqrt(sum(float(parameter.grad.square().sum())
                                    for parameter in trainable if parameter.grad is not None))
    if not math.isfinite(policy_loss) or not math.isfinite(reward_gradient) or reward_gradient <= 0:
        raise ValueError("The sampled rewards did not produce a finite nonzero policy gradient.")
    for i, record in enumerate(replay, position):
        loss = 0.2 * loss_for(backbone, block, norm, head, hidden[i], record[1]) / len(replay)
        loss.backward()
    norm_value = float(nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True))
    if norm_value <= 0:
        raise ValueError("The sampled policy step did not produce a finite nonzero gradient.")
    optimizer.step()
    weights = {f"model.layers.{block_id}.{projection}.{field}": getattr(adapter, field).detach()
               for projection, adapter in adapters.items() for field in ("down", "up")}
    args.output.mkdir(parents=True)
    torch.save({"parameters": {"rank": args.rank, "steps": 1}, "weights": weights}, args.output / "adapter.pt")
    export_adapter(args.output / "adapter.gguf", block_id, adapters, args.rank)
    summary = {"base": args.gguf.name, "algorithm": "one policy-gradient step with leave-one-out reward",
               "model": report["model"], "rollouts": sum(len(row["rewards"]) for row in results),
               "passing_rollouts": sum(sum(row["rewards"]) for row in results),
               "mixed_reward_cases": len(units), "reinforced_rollouts": eligible, "replay_examples": len(replay),
               "steps": 1, "policy_loss": policy_loss, "reward_gradient_norm": reward_gradient,
               "gradient_norm": norm_value,
               "reward_observations": results}
    (args.output / "training.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "reward_observations"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--parent-blob", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=3)
    parser.add_argument("--rank", type=int, default=12)
    parser.add_argument("--lr", type=float, default=0.0002)
    args = parser.parse_args()
    if args.output.exists() or min(args.threads, args.group_size, args.rank) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Use a new output path and positive training parameters.")
    if args.gguf.name != args.parent_blob.read_text(encoding="utf-8").strip():
        parser.error("The supplied GGUF must be the exact one used to collect the rollouts.")
    torch.set_num_threads(args.threads)
    torch.manual_seed(230416)
    raw = RawQwen(args.tokenizer)
    report = json.loads(args.rollouts.read_text(encoding="utf-8"))
    units, results = rewarded_samples(report, args.cases, raw)
    if not units:
        raise ValueError("The sampled cases contained no groups with different execution rewards.")
    update(args, report, units, results, replay_samples(args.replay, raw.tokenizer), raw)


if __name__ == "__main__":
    main()
