"""Train small Qwen tool-use adapters and optionally export merged weights."""

import argparse
import json
import math
import random
import re
import shutil
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from local_agent_cases import (
    COMPACT_EMPTY_THOUGHT, QWEN_EMPTY_THOUGHT, TOOL_ARGV_ONLY, TOOL_WITH_ARGV, command_as_argv, prefill_tool_turns,
)


ASSISTANT = re.compile(r"<\|im_start\|>assistant\n(.*?)<\|im_end\|>", re.DOTALL)


class Adapter(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.down = nn.Parameter(torch.empty(rank, base.in_features))
        self.up = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def forward(self, inputs):
        adapter = F.linear(F.linear(inputs, self.down.to(inputs.dtype)), self.up.to(inputs.dtype))
        return self.base(inputs) + adapter * self.scale

    @torch.no_grad()
    def merge(self):
        change = (self.up @ self.down) * self.scale
        self.base.weight.copy_((self.base.weight.float() + change).to(self.base.weight.dtype))
        return self.base


def install_adapters(model, rank):
    model.requires_grad_(False)
    adapters = {}
    for name, module in list(model.named_modules()):
        if name.rsplit(".", 1)[-1] not in {"q_proj", "v_proj"}:
            continue
        if not isinstance(module, nn.Linear):
            raise ValueError(f"Expected a linear module at {name}")
        parent, child = name.rsplit(".", 1)
        adapter = Adapter(module, rank, rank * 2)
        setattr(model.get_submodule(parent), child, adapter)
        adapters[name] = adapter
    if not adapters:
        raise ValueError("No adapter targets found")
    return adapters


def sample_rows(handle, runtime_turns, skip_rows):
    for row_index, line in enumerate(handle):
        if row_index in skip_rows:
            continue
        row = json.loads(line)
        if "rendered_prefix" in row:
            if runtime_turns:
                raise ValueError("A captured prompt supervises exactly one continuation.")
            yield row, row["offers_tools"]
            continue
        messages = row["messages"]
        uses_tools = any(message.get("tool_calls") for message in messages)
        if not runtime_turns:
            yield row, uses_tools
            continue
        for index, message in enumerate(messages):
            if message["role"] == "assistant" and message.get("train", True) is not False:
                yield {**row, "messages": messages[:index + 1]}, uses_tools


def load_samples(path, tokenizer, nonthinking_tool_calls=False, last_assistant_only=False,
                 codex_tools=False, argv_only=False, prefer_direct_argv=False, focus_weight=1.0,
                 respect_dialogue_tools=False, runtime_turns=False, skip_rows=(), native_prompt=None,
                 max_native_tokens=1280, max_captured_tokens=1280):
    thought_prefix = (COMPACT_EMPTY_THOUGHT if repr(COMPACT_EMPTY_THOUGHT) in (tokenizer.chat_template or "")
                      else QWEN_EMPTY_THOUGHT)
    samples = []
    with path.open(encoding="utf-8") as handle:
        for row, uses_tools in sample_rows(handle, runtime_turns, skip_rows):
            if "rendered_prefix" in row:
                prefix = tokenizer.encode(row["rendered_prefix"], add_special_tokens=False)
                continuation = row["continuation"]
                target_text = continuation + "<|im_end|>"
                focus = row.get("focus", []) if focus_weight != 1.0 else []
                if focus:
                    if not isinstance(focus, list) or any(not isinstance(value, str) or not value for value in focus):
                        raise ValueError(f"Invalid captured continuation focus in {path}")
                    spans = []
                    for value in focus:
                        matches = list(re.finditer(re.escape(value), continuation))
                        if not matches:
                            raise ValueError(f"A focus value is absent from its captured continuation in {path}")
                        spans.extend((match.start(), match.end()) for match in matches)
                    encoded = tokenizer(target_text, add_special_tokens=False, return_offsets_mapping=True)
                    target = encoded["input_ids"]
                    weights = [focus_weight if any(left < end and start < right for left, right in spans) else 1.0
                               for start, end in encoded["offset_mapping"]]
                else:
                    target = tokenizer.encode(target_text, add_special_tokens=False)
                if native_prompt is not None or not prefix or not target or len(prefix) + len(target) > max_captured_tokens:
                    raise ValueError(f"Invalid captured prompt or continuation in {path}")
                sample = prefix + target, [-100] * len(prefix) + target, uses_tools
                if focus:
                    sample = (*sample, [1.0] * len(prefix) + weights)
                samples.append(sample)
                continue
            for message in row["messages"]:
                for call in message.get("tool_calls", []):
                    function = call["function"]
                    if isinstance(function["arguments"], str):
                        function["arguments"] = json.loads(function["arguments"])
                    if argv_only and function["name"] == "exec_command":
                        arguments = function["arguments"]
                        if set(arguments) == {"cmd"} and isinstance(arguments["cmd"], str):
                            function["arguments"] = {"argv": command_as_argv(arguments["cmd"], prefer_direct_argv)}
                        elif (set(arguments) != {"argv"} or not isinstance(arguments["argv"], list)
                              or not arguments["argv"] or not all(isinstance(value, str) for value in arguments["argv"])):
                            raise ValueError(f"Cannot convert terminal arguments losslessly in {path}.")
            tools = row.get("tools")
            contains_tool_use = bool(tools)
            if codex_tools or argv_only:
                contains_tool_use = uses_tools
                if tools or contains_tool_use or not respect_dialogue_tools:
                    terminal = TOOL_ARGV_ONLY if argv_only else TOOL_WITH_ARGV
                    tools = [terminal, *(tool for tool in tools or [] if tool["function"]["name"] != "exec_command")]
            if native_prompt is not None:
                offered = {tool["function"]["name"] for tool in tools or []}
                sample = native_prompt.sample(row["messages"], "exec_command" in offered, contains_tool_use,
                                              offer_patch="apply_patch" in offered)
                if len(sample[0]) > max_native_tokens:
                    raise ValueError(f"Native training sequence of {len(sample[0])} tokens exceeds {max_native_tokens}")
                samples.append(sample)
                continue
            rendered = tokenizer.apply_chat_template(row["messages"], tools=tools, tokenize=False,
                                                     add_generation_prompt=False, enable_thinking=False)
            if nonthinking_tool_calls:
                rendered = prefill_tool_turns(rendered)
            spans, focus_spans = [], []
            matches = list(ASSISTANT.finditer(rendered))
            assistant_messages = [message for message in row["messages"] if message["role"] == "assistant"]
            if len(matches) != len(assistant_messages):
                raise ValueError("Rendered assistant turns do not match the transcript")
            assistant_spans = list(zip(matches, assistant_messages))
            for match, message in assistant_spans[-1:] if last_assistant_only or runtime_turns else assistant_spans:
                if message.get("train", True) is False:
                    continue
                start = match.start(1)
                if nonthinking_tool_calls and match[1].startswith(thought_prefix):
                    start += len(thought_prefix)
                spans.append((start, match.end()))
                if focus_weight != 1.0:
                    values = message.get("focus", [])
                    if not isinstance(values, list) or any(not isinstance(value, str) or not value for value in values):
                        raise ValueError(f"Invalid assistant focus annotation in {path}")
                    for value in values:
                        occurrences = list(re.finditer(re.escape(value), rendered[start:match.end(1)]))
                        if not occurrences:
                            raise ValueError(f"An annotated value is absent from its assistant target in {path}")
                        focus_spans.extend((start + item.start(), start + item.end()) for item in occurrences)
            item = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
            inputs = item["input_ids"]
            labels = [token if any(begin <= start < end for begin, end in spans) else -100
                      for token, (start, _) in zip(inputs, item["offset_mapping"])]
            if not any(label >= 0 for label in labels) or len(labels) > 1280:
                raise ValueError(f"Invalid training sequence of {len(labels)} tokens")
            sample = inputs, labels, contains_tool_use
            if focus_spans:
                weights = [focus_weight if label >= 0 and any(left < end and start < right for left, right in focus_spans)
                           else 1.0 for label, (start, end) in zip(labels, item["offset_mapping"], strict=True)]
                sample = (*sample, weights)
            samples.append(sample)
    return samples


def objective(model, sample, tool_token=None, tool_route_weight=0.0, measure_route=False, preference_weight=0.0):
    device = next(model.parameters()).device
    inputs = torch.tensor([sample[0]], dtype=torch.long, device=device)
    labels = torch.tensor(sample[1][1:], dtype=torch.long, device=device)
    valid = labels >= 0
    hidden = model.model(input_ids=inputs, use_cache=False).last_hidden_state[0, :-1]
    logits = model.lm_head(hidden[valid]).float()
    if len(sample) >= 4 and sample[3] is not None:
        weights = torch.tensor(sample[3][1:], dtype=torch.float32, device=device)[valid]
        loss = (F.cross_entropy(logits, labels[valid], reduction="none") * weights).sum() / weights.sum()
    else:
        loss = F.cross_entropy(logits, labels[valid])
    if tool_route_weight > 0 or measure_route:
        previous_supervised = F.pad(valid[:-1], (1, 0), value=False)
        starts = ~previous_supervised[valid]
        first_logits = logits[starts]
        expected_route = labels[valid][starts].eq(tool_token)
    if tool_route_weight > 0:
        other_logits = torch.cat((first_logits[:, :tool_token], first_logits[:, tool_token + 1:]), dim=1)
        relative_tool_score = first_logits[:, tool_token] - other_logits.logsumexp(dim=1)
        loss = loss + tool_route_weight * F.binary_cross_entropy_with_logits(relative_tool_score, expected_route.float())
    if preference_weight > 0 and len(sample) == 5:
        index, preferred, rejected = sample[4]
        loss = loss + preference_weight * F.softplus(logits[index, rejected] - logits[index, preferred])
    if measure_route:
        return loss, expected_route.tolist(), first_logits.argmax(dim=1).eq(tool_token).tolist()
    return loss


@torch.no_grad()
def sample_loss(model, samples):
    return sum(objective(model, sample).item() for sample in samples) / len(samples)


@torch.no_grad()
def tool_metrics(model, samples, tool_token):
    metrics = {"tool": {"correct": 0, "total": 0}, "reply": {"correct": 0, "total": 0}}
    losses = []
    for sample in samples:
        loss, expected, actual = objective(model, sample, tool_token, measure_route=True)
        losses.append(loss.item())
        for should_call, did_call in zip(expected, actual, strict=True):
            counts = metrics["tool" if should_call else "reply"]
            counts["total"] += 1
            counts["correct"] += should_call == did_call
    return sum(losses) / len(losses), metrics

def save(model, adapters, base, target, parameters, merged, export_shard_size=None):
    target.mkdir(parents=True)
    state = {f"{name}.{field}": getattr(module, field).detach().clone()
             for name, module in adapters.items() for field in ("down", "up")}
    torch.save({"parameters": parameters, "weights": state}, target / "adapter.pt")
    if merged:
        for name, module in adapters.items():
            parent, child = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), child, module.merge())
        exported = target / "merged"
        model.to(torch.bfloat16)
        export_options = {"max_shard_size": export_shard_size} if export_shard_size else {}
        model.save_pretrained(exported, safe_serialization=True, **export_options)
        for artifact in base.iterdir():
            if artifact.suffix in {".json", ".txt", ".jinja"} and artifact.name not in {
                "config.json", "model.safetensors.index.json", "generation_config.json",
            }:
                shutil.copyfile(artifact, exported / artifact.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, help="Load local GGUF weights instead of Safetensors")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--tool-dev", type=Path,
                        help="Use a separate tool development set instead of reserving examples from train.jsonl")
    parser.add_argument("--dialogue-dev-limit", type=int, default=6,
                        help="Number of dialogue development turns to score")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--gradient-checkpointing", action="store_true",
                        help="Recompute activations during backward to reduce training memory")
    parser.add_argument("--argv-only", action="store_true",
                        help="Train non-thinking turns with the Codex terminal argv schema")
    parser.add_argument("--respect-dialogue-tools", action="store_true",
                        help="With --argv-only, leave the terminal schema out of dialogue-only rows with no tools")
    parser.add_argument("--runtime-turns", action="store_true",
                        help="Train each assistant reply on the prefix present when that reply is generated")
    parser.add_argument("--learning-rate", type=float, default=0.0008)
    parser.add_argument("--native-responses", action="store_true",
                        help="Use the native Qwen3 Open Responses prompt and tool receipt layout")
    parser.add_argument("--max-native-tokens", type=int, default=1280,
                        help="Maximum complete sample length with --native-responses")
    parser.add_argument("--tool-route-weight", type=float, default=0.0,
                        help="Weight the assistant's first-token choice to call a tool or reply")
    parser.add_argument("--preference-weight", type=float, default=0.0,
                        help="Weight a native example's reference over its rejected token at their first divergence")
    parser.add_argument("--resume-adapter", type=Path)
    parser.add_argument("--curriculum", type=Path)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--export-shard-size",
                        help="Maximum merged Safetensors shard size, for example 1GB")
    args = parser.parse_args()
    if (args.output.exists() or min(args.steps, args.rank, args.threads, args.dialogue_dev_limit) < 1
            or args.learning_rate <= 0):
        parser.error("Use positive budgets and a new output directory.")
    if args.device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        parser.error("CUDA adapter training requires a CUDA GPU with bfloat16 support.")
    if args.respect_dialogue_tools and not args.argv_only:
        parser.error("--respect-dialogue-tools requires --argv-only.")
    if args.export_shard_size and not args.merge:
        parser.error("--export-shard-size requires --merge.")
    if args.native_responses and not (args.argv_only and args.runtime_turns):
        parser.error("--native-responses requires --argv-only and --runtime-turns.")
    if args.max_native_tokens < 1:
        parser.error("--max-native-tokens must be positive.")
    if not math.isfinite(args.tool_route_weight) or args.tool_route_weight < 0:
        parser.error("--tool-route-weight must be finite and nonnegative.")
    if (not math.isfinite(args.preference_weight) or args.preference_weight < 0
            or (args.preference_weight > 0 and not args.native_responses)):
        parser.error("Use a finite nonnegative preference weight with --native-responses.")

    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    rng = random.Random(42)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    rendering = {"nonthinking_tool_calls": args.argv_only, "argv_only": args.argv_only,
                 "prefer_direct_argv": args.argv_only, "respect_dialogue_tools": args.respect_dialogue_tools}
    if args.native_responses:
        from native_responses_training import NativeTrainingPrompt

        rendering["native_prompt"] = NativeTrainingPrompt(tokenizer)
        rendering["max_native_tokens"] = args.max_native_tokens
    tool_token = tokenizer.convert_tokens_to_ids("<tool_call>")
    measure_routes = args.native_responses or args.tool_route_weight > 0
    if measure_routes and (tool_token is None or tool_token == tokenizer.unk_token_id):
        parser.error("The tokenizer must define <tool_call> for routing supervision.")
    training_path = args.cases / "train.jsonl"
    holdout = load_samples(args.cases / "dialogue_eval.jsonl", tokenizer, runtime_turns=args.runtime_turns, **rendering)
    dialogue_dev = holdout[:args.dialogue_dev_limit]
    if args.tool_dev:
        development = load_samples(args.tool_dev, tokenizer, runtime_turns=args.runtime_turns, **rendering)
        training = load_samples(training_path, tokenizer, runtime_turns=args.runtime_turns, **rendering)
    else:
        samples = load_samples(training_path, tokenizer, **rendering)
        tool_rows = [index for index, sample in enumerate(samples) if sample[2]]
        held_rows = set(tool_rows[-12:])
        development = [sample for index, sample in enumerate(samples) if index in held_rows]
        if args.runtime_turns:
            training = load_samples(training_path, tokenizer, runtime_turns=True, skip_rows=held_rows, **rendering)
        else:
            training = [sample for index, sample in enumerate(samples) if index not in held_rows]
    curriculum = (load_samples(args.curriculum, tokenizer, runtime_turns=args.runtime_turns, **rendering)
                  if args.curriculum else None)
    if args.tool_dev:
        training_keys = {tuple(sample[0]) for sample in (*training, *(curriculum or []))}
        if any(tuple(sample[0]) in training_keys for sample in (*development, *holdout)):
            parser.error("Development examples must be distinct from training and curriculum examples.")
    if not (training and development and holdout):
        parser.error("Training, tool development, and dialogue development require examples.")
    preferences = sum(len(sample) == 5 for sample in [*training, *(curriculum or [])])
    if args.preference_weight and not preferences:
        parser.error("Preference training requires rejected continuations in the training set.")
    weights = {"gguf_file": str(args.gguf.resolve())} if args.gguf else {}
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    if args.device == "cuda" and not args.gguf:
        weights["device_map"] = {"": args.device}
    model = AutoModelForCausalLM.from_pretrained(args.base, local_files_only=True, dtype=dtype, **weights)
    adapters = install_adapters(model, args.rank)
    if args.resume_adapter:
        checkpoint = torch.load(args.resume_adapter, map_location="cpu", weights_only=True)
        weights = checkpoint["weights"]
        with torch.no_grad():
            if checkpoint["parameters"]["rank"] != args.rank or len(weights) != 2 * len(adapters):
                raise ValueError("Resume checkpoint does not match this adapter configuration")
            for name, adapter in adapters.items():
                adapter.up.copy_(weights[f"{name}.up"])
                adapter.down.copy_(weights[f"{name}.down"])
    model.to(args.device)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    print(f"Trainable parameters={sum(parameter.numel() for parameter in trainable)}; training rows={len(training)}",
          flush=True)
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)

    scored_tool_dev = development if measure_routes else development[:6]

    def metrics():
        if measure_routes:
            loss, route = tool_metrics(model, scored_tool_dev, tool_token)
            return {"tool_loss": loss, "tool_route": route, "chat_loss": sample_loss(model, dialogue_dev)}
        return {"tool_loss": sample_loss(model, scored_tool_dev), "chat_loss": sample_loss(model, dialogue_dev)}

    model.eval()
    before = metrics()
    print(f"Before: tool dev loss={before['tool_loss']:.3f}; dialogue held-out loss={before['chat_loss']:.3f}",
          flush=True)
    if measure_routes:
        print(f"Before tool routing: {before['tool_route']}", flush=True)
    model.train()
    order = rng.sample(training, len(training))
    if curriculum:
        fresh = rng.sample(curriculum, len(curriculum))
        # Replay one original example after every three new demonstrations.
        mixed = []
        for index, sample in enumerate(fresh):
            mixed.append(sample)
            if index % 3 == 2:
                mixed.append(order[index // 3 % len(order)])
        order = mixed
    for step in range(1, args.steps + 1):
        if step > 1 and (step - 1) % len(order) == 0:
            rng.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model, order[(step - 1) % len(order)], tool_token, args.tool_route_weight,
                         preference_weight=args.preference_weight)
        if not loss.isfinite():
            raise RuntimeError("Training loss is non-finite")
        loss.backward()
        nn.utils.clip_grad_norm_(trainable, 1)
        optimizer.step()
        if step == 1 or step % 8 == 0 or step == args.steps:
            print(f"Update {step}/{args.steps}: loss={loss.item():.3f}", flush=True)
    model.eval()
    after = metrics()
    print(f"After: tool dev loss={after['tool_loss']:.3f}; dialogue held-out loss={after['chat_loss']:.3f}",
          flush=True)
    if measure_routes:
        print(f"After tool routing: {after['tool_route']}", flush=True)
    assert all(torch.isfinite(module.up).all() for module in adapters.values())
    assert any(torch.count_nonzero(module.up) for module in adapters.values())
    parameters = {"rank": args.rank, "steps": args.steps}
    if args.device == "cuda":
        parameters["device"] = str(next(model.parameters()).device)
        parameters["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    if args.gradient_checkpointing:
        model.disable_input_require_grads()
        model.gradient_checkpointing_disable()
    model.to("cpu")
    save(model, adapters, args.base, args.output, parameters, args.merge, args.export_shard_size)
    (args.output / "report.json").write_text(json.dumps({
        **parameters, "before": before, "after": after, "learning_rate": args.learning_rate,
        "train_examples": len(training),
        "tool_dev_examples_measured": len(scored_tool_dev),
        "dialogue_dev_examples_measured": len(dialogue_dev), "argv_only": args.argv_only,
        "respect_dialogue_tools": args.respect_dialogue_tools, "runtime_turns": args.runtime_turns,
        "native_responses": args.native_responses,
        "max_native_tokens": args.max_native_tokens if args.native_responses else None,
        "tool_route_weight": args.tool_route_weight,
        "preference_weight": args.preference_weight, "preference_examples": preferences,
        "gradient_checkpointing": args.gradient_checkpointing,
        "export_shard_size": args.export_shard_size,
        "gguf": str(args.gguf.resolve()) if args.gguf else None,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
