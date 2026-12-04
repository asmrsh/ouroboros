"""Grow a dense Qwen3 code checkpoint while preserving its initial predictions."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, Qwen3ForCausalLM

from sft_code_agent import identity


@torch.no_grad()
def grow(parent, insert_after, width):
    original = parent.config
    if original.use_sliding_window or set(original.layer_types) != {"full_attention"}:
        raise ValueError("Growth currently supports dense, full-attention Qwen3 models.")
    if width < original.intermediate_size or any(not 0 <= index < original.num_hidden_layers for index in insert_after):
        raise ValueError("Choose existing insertion points and a feed-forward width no smaller than the original.")
    positions = []
    for index in range(original.num_hidden_layers):
        positions.append(index)
        positions.extend([None] * insert_after.count(index))
    config = deepcopy(original)
    config.num_hidden_layers = len(positions)
    config.layer_types = ["full_attention"] * len(positions)
    config.intermediate_size = width
    candidate = Qwen3ForCausalLM(config)
    candidate_state = candidate.state_dict()
    parent_state = parent.state_dict()
    for name, value in candidate_state.items():
        if not name.startswith("model.layers."):
            value.copy_(parent_state[name])
            continue
        _, _, index, component = name.split(".", 3)
        original_index = positions[int(index)]
        if original_index is None:
            if component in ("self_attn.o_proj.weight", "mlp.down_proj.weight"):
                value.zero_()
            continue
        prior = parent_state[f"model.layers.{original_index}.{component}"]
        if value.shape == prior.shape:
            value.copy_(prior)
        elif component == "mlp.down_proj.weight":
            value.zero_()
            value[:, :prior.shape[1]].copy_(prior)
        elif component in ("mlp.gate_proj.weight", "mlp.up_proj.weight"):
            value[:prior.shape[0]].copy_(prior)
        else:
            raise ValueError(f"Unexpected shape change for {name}")
    return candidate.eval(), positions


def verify(parent, candidate, tokenizer, positions):
    prompts = ("def clamp(x, low, high):\n    return max(low, min(x, high))\n",
               "fn increasing(xs: &[i32]) -> bool { xs.windows(2).all(|w| w[0] <= w[1]) }\n",
               ".text\nscale:\n    leaq (%rdi,%rdi,4), %rax\n    ret\n")
    checks = []
    with torch.no_grad():
        for prompt in prompts:
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            old = parent(**inputs, use_cache=False).logits
            new = candidate(**inputs, use_cache=False).logits
            checks.append({"tokens": old.shape[1], "max_logit_delta": float((old - new).abs().max()),
                           "same_greedy_tokens": bool(torch.equal(old.argmax(-1), new.argmax(-1)))})
            torch.testing.assert_close(old, new, rtol=1e-5, atol=3e-5)
            if not checks[-1]["same_greedy_tokens"]:
                raise ValueError("The growth changed a greedy token in the verification prompts.")
    inputs = tokenizer(prompts[0], return_tensors="pt", add_special_tokens=False)
    scores = candidate(**inputs, use_cache=False).logits[0, :-1]
    F.cross_entropy(scores, inputs.input_ids[0, 1:]).backward()
    added = {}
    for index, original_index in enumerate(positions):
        layer = candidate.model.layers[index]
        if original_index is None:
            added[f"{index}.attention_out"] = float(layer.self_attn.o_proj.weight.grad.norm())
            added[f"{index}.feed_forward_out"] = float(layer.mlp.down_proj.weight.grad.norm())
        elif candidate.config.intermediate_size > parent.config.intermediate_size:
            added[f"{index}.feed_forward_extra"] = float(
                layer.mlp.down_proj.weight.grad[:, parent.config.intermediate_size:].norm())
    if not added or any(not norm > 0 for norm in added.values()):
        raise ValueError("At least one added component received no training gradient.")
    candidate.zero_grad(set_to_none=True)
    return checks, added


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--state", type=Path, help="Use weights from a pretraining checkpoint")
    parser.add_argument("--insert-after", type=int, action="append", default=[], help="Zero-based layer index")
    parser.add_argument("--intermediate-size", type=int)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.threads < 1 or (not args.insert_after and args.intermediate_size is None):
        parser.error("Use a new output path and request a layer insertion or feed-forward expansion.")
    torch.set_num_threads(args.threads)
    torch.manual_seed(2199)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    parent = Qwen3ForCausalLM.from_pretrained(args.base, local_files_only=True, dtype=torch.float32).eval()
    base_hash = identity(args.base / "model.safetensors")
    step = None
    if args.state:
        state = torch.load(args.state, weights_only=True, map_location="cpu")
        if state["signature"].get("initial_model_sha256") != base_hash:
            raise ValueError("The supplied training state used different initial weights.")
        parent.load_state_dict(state["weights"], strict=True)
        step = state["step"]
        del state
    candidate, positions = grow(parent, args.insert_after, args.intermediate_size or parent.config.intermediate_size)
    checks, gradients = verify(parent, candidate, tokenizer, positions)
    report = {"base_sha256": base_hash, "training_step": step, "parent_layers": parent.config.num_hidden_layers,
              "layer_mapping": positions, "parent_intermediate_size": parent.config.intermediate_size,
              "intermediate_size": candidate.config.intermediate_size,
              "parent_parameters": sum(p.numel() for p in parent.parameters()),
              "parameters": sum(p.numel() for p in candidate.parameters()), "logit_checks": checks,
              "new_parameter_gradient_norms": gradients}
    args.output.mkdir(parents=True)
    candidate.save_pretrained(args.output / "model")
    tokenizer.save_pretrained(args.output / "model")
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
