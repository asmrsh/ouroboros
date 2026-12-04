"""Rank existing patch candidates with a frozen preference checkpoint before running tests."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from transformers import AutoTokenizer

from benchmark_trainer_repair import grade, run_checks
from export_local_agent_gguf import PROJECTIONS
from local_agent_cases import write_rows
from python_patch_generation import python_line_edit_messages
from train_local_agent import load_samples
from train_local_agent_layerwise import (
    Backbone, Qwen3RMSNorm, frozen_prefix, install_last_block_adapters, loss_for,
)
from train_python_patch_location import holdout, request


def prepare(pool):
    cases = {(family, case.function): (case, source)
             for family, case, source, _ in holdout() if family != "trainer"}
    seen = set()
    rows, groups = [], []
    for line in pool.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        key = (item["family"], item["function"])
        if key[0] == "trainer":
            continue
        if key not in cases or key in seen:
            raise ValueError(f"Unexpected or duplicate evaluation case: {key}")
        seen.add(key)
        case, source = cases[key]
        source = "# Trainer implementation\n" + "\n" * 12 + source
        failure = run_checks(case, source)
        if failure["exit"] != 1 or "AssertionError" not in failure["diagnostic"]:
            raise ValueError(f"The candidate pool source no longer reproduces the failure: {key}")
        prompt = python_line_edit_messages(request(case), failure["diagnostic"], source)
        replies = list(dict.fromkeys(json.dumps({"line": candidate["line"], "replacement": candidate["replacement"]},
                                               ensure_ascii=False) for candidate in item["pool"]))
        groups.append((key, case, source, replies))
        rows.extend({"messages": [*prompt, {"role": "assistant", "content": reply}]} for reply in replies)
    if seen != cases.keys() or not rows:
        raise ValueError("The evaluation pool must include all generated holdout cases.")
    return rows, groups


@torch.inference_mode()
def score(args, rows):
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    with TemporaryDirectory(prefix="ouroboros-candidate-score-") as scratch:
        path = Path(scratch) / "candidates.jsonl"
        write_rows(path, rows)
        samples = load_samples(path, tokenizer, nonthinking_tool_calls=True,
                               last_assistant_only=True, argv_only=True, prefer_direct_argv=True)
    backbone = Backbone(args.gguf, tokenizer)
    layer = backbone.config.num_hidden_layers - 1
    cached = frozen_prefix(backbone, samples, args.group_size)
    block = backbone.block(layer)
    install_last_block_adapters(block, args.rank, layer, args.parent, args.projections)
    norm = Qwen3RMSNorm(backbone.config.hidden_size, eps=backbone.config.rms_norm_eps)
    norm.weight = nn.Parameter(backbone.weights_float("output_norm.weight"), requires_grad=False)
    head_name = "output.weight" if "output.weight" in backbone.weights else "token_embd.weight"
    head = backbone.weights_float(head_name)
    scores = [-loss_for(backbone, block, norm, head, activations, sample[1]).item()
              for activations, sample in zip(cached, samples, strict=True)]
    if not all(map(math.isfinite, scores)):
        raise ValueError("The frozen checkpoint returned a non-finite candidate score.")
    return scores


def evaluate(groups, scores):
    offset = 0
    for (family, function), case, source, replies in groups:
        values = scores[offset:offset + len(replies)]
        offset += len(replies)
        ranking = sorted(range(len(replies)), key=values.__getitem__, reverse=True)
        candidates = []
        for reply, value in zip(replies, values, strict=True):
            visible = grade(case, source, reply, regression=False)["passed"]
            independent = visible and grade(case, source, reply, regression=True)["passed"]
            candidates.append({**json.loads(reply), "mean_log_probability": value,
                               "visible": visible, "independent": independent})
        generation = list(range(len(replies)))
        first_public_pass = {
            name: next((index for index in order if candidates[index]["visible"]), None)
            for name, order in (("generation", generation), ("frozen_score", ranking))
        }
        yield {"family": family, "function": function, "candidates": candidates, "ranking": ranking,
               "first_public_pass": first_public_pass}
    if offset != len(scores):
        raise ValueError("Evaluation pools and model scores have different lengths.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--projections", nargs="+", choices=tuple(PROJECTIONS), required=True)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--group-size", type=int, default=3)
    args = parser.parse_args()
    if args.output.exists() or min(args.rank, args.threads, args.group_size) < 1:
        parser.error("Use a new output file and positive CPU budgets.")
    if len(args.projections) != len(set(args.projections)):
        parser.error("--projections must not contain duplicates.")
    torch.set_num_threads(args.threads)
    rows, groups = prepare(args.pool)
    results = list(evaluate(groups, score(args, rows)))
    report = {"weights_updated": False, "pool": str(args.pool), "base_gguf": str(args.gguf),
              "parent": str(args.parent), "tokenizer": str(args.tokenizer),
              "projections": args.projections, "cases": results}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
