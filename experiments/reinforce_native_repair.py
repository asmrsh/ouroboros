"""Train a local model's patch selection with native execution rewards."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark_native_repair import edited, execute
from local_agent_cases import SYSTEM, TOOL_WITH_ARGV
from native_repair_curriculum import example
from sft_code_agent import identity, unique_samples
from train_local_agent import objective


KINDS = ("affine", "negate", "invert")
TURN_END = "<|im_end|>"


@dataclass(frozen=True)
class Episode:
    kind: str
    messages: list
    actions: tuple
    rewards: tuple


def alternatives(kind, line):
    if kind == "affine":
        return tuple(line.replace(",%rdi,2)", f",%rdi,{scale})") for scale in (1, 2, 4, 8))
    if kind == "negate":
        return tuple(line.replace("addq ", opcode + " ", 1) for opcode in ("addq", "subq", "orq", "xorq"))
    if kind == "invert":
        return tuple(line.replace("orq ", opcode + " ", 1) for opcode in ("orq", "xorq", "andq", "addq"))
    return tuple(line.replace("setg ", opcode + " ", 1) for opcode in ("setg", "setge", "setl", "setle"))


def call(argv):
    return {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
        "name": "exec_command", "arguments": {"argv": argv}}}]}


def scenario(kind, rng):
    identifier = f"{rng.getrandbits(32):08x}"
    source, case, requirements = example(kind, rng.randrange(4, 28), identifier)
    lines = source.splitlines()
    line_number = next(index for index, line in enumerate(lines, 1) if case.broken in line)
    old = lines[line_number - 1].strip()
    shuffled = rng.sample(alternatives(kind, old), 4)
    observed = execute(case, source)
    if (observed["phase"], observed["exit"]) != ("test", 10):
        raise RuntimeError(f"Failed to reproduce the native training case: {observed}")
    prompt = (f"Run bash check.sh, inspect rules.s, and repair it. {requirements[1]} "
              "Change only rules.s and run the check after editing.")
    history = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt},
               call(["bash", "check.sh"]), {"role": "tool", "content": "[exit code 10]\nnative check failed (10)\n"},
               call(["cat", "--", "rules.s"]), {"role": "tool", "content": source}]
    actions, rewards = [], []
    for replacement in shuffled:
        candidate = edited(source, {"line": line_number, "replacement": replacement})
        result = execute(case, candidate)
        if result["phase"] != "test" or result["exit"] not in (0, 10, 11):
            raise RuntimeError(f"A native training action did not reach a test result: {result}")
        rewards.append(float(result["exit"] == 0))
        patch = ("from pathlib import Path;p=Path('rules.s');s=p.read_text();"
                 f"assert s.count({old!r})==1;p.write_text(s.replace({old!r},{replacement!r},1))")
        actions.append(call(["python3", "-c", patch]))
    if rewards.count(1.0) != 1:
        raise RuntimeError(f"The fixture must have exactly one passing edit among its candidate actions: {kind}")
    return Episode(kind, history, tuple(actions), tuple(rewards))


def encode_episode(tokenizer, case):
    def render(messages, generation):
        return tokenizer.apply_chat_template(messages, tools=[TOOL_WITH_ARGV], tokenize=False,
                                             add_generation_prompt=generation, enable_thinking=False)

    prefix = render(case.messages, True)
    context = tokenizer.encode(prefix, add_special_tokens=False)
    samples = []
    for action in case.actions:
        completed = render([*case.messages, action], False)
        if not completed.startswith(prefix):
            raise ValueError("The model template renders different training and generation prefixes.")
        target = completed[len(prefix):].split(TURN_END, 1)[0] + TURN_END
        continuation = tokenizer.encode(target, add_special_tokens=False)
        samples.append((context + continuation, [-100] * len(context) + continuation, True))
    return samples


def policy(model, choices, temperature):
    return (-torch.stack([objective(model, sample) for sample in choices]) / temperature).log_softmax(0)


def update(model, optimizer, samples, rewards, reference, replay, rng, temperature, rollouts):
    optimizer.zero_grad(set_to_none=True)
    distribution = policy(model, samples, temperature)
    with torch.no_grad():
        indices = torch.multinomial(distribution.exp(), rollouts, replacement=True, generator=rng)
        observed = rewards[indices]
        advantage = (observed * rollouts - observed.sum()) / (rollouts - 1)
    policy_loss = -(advantage * distribution[indices]).mean()
    divergence = (distribution.exp() * (distribution - reference)).sum()
    loss = policy_loss + 0.08 * divergence
    if replay is not None:
        loss = loss + 0.2 * objective(model, replay)
    loss.backward()
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True))
    optimizer.step()
    return float(observed.mean()), norm, float(policy_loss.detach()), bool((advantage != 0).any())


@torch.inference_mode()
def evaluate(model, samples, temperature):
    values = []
    for episode, choices in samples:
        log_probs = policy(model, choices, temperature).exp()
        values.append((episode.rewards[int(log_probs.argmax())], float(log_probs @ torch.tensor(episode.rewards))))
    return {"episodes": len(values), "greedy_passed": sum(value == 1 for value, _ in values),
            "mean_policy_reward": sum(value for _, value in values) / len(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", type=Path, action="append", default=[])
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--variants", type=int, default=8)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--rollouts", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=14939)
    parser.add_argument("--verify-environment", action="store_true")
    args = parser.parse_args()
    if (args.output.exists() or min(args.steps, args.variants, args.threads) < 1 or args.rollouts < 2
            or not math.isfinite(args.temperature) or args.temperature <= 0):
        parser.error("Use a new output path, positive training parameters, and at least two rollouts.")
    rng = random.Random(args.seed)
    train = [scenario(kind, rng) for kind in KINDS for _ in range(args.variants)]
    dev = [scenario(kind, rng) for kind in (*KINDS, "signed_threshold") for _ in range(max(1, args.variants // 2))]
    print(f"Verified {len(train)} training and {len(dev)} development prompts with four real native edit outcomes each.",
          flush=True)
    if args.verify_environment:
        return

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.base, local_files_only=True, dtype=torch.float32).eval()
    prepared = [(case, encode_episode(tokenizer, case)) for case in train]
    heldout = [(case, encode_episode(tokenizer, case)) for case in dev]
    replay = list(unique_samples(args.replay, tokenizer).values())
    baseline = evaluate(model, heldout, args.temperature)
    print(json.dumps({"before": baseline}), flush=True)
    with torch.no_grad():
        reference = [policy(model, samples, args.temperature) for _, samples in prepared]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00006)
    updates = []
    order = []
    for step in range(args.steps):
        if not order:
            order = rng.sample(range(len(prepared)), len(prepared))
        index = order.pop()
        case, samples = prepared[index]
        rewards = torch.tensor(case.rewards)
        result = update(model, optimizer, samples, rewards, reference[index], rng.choice(replay) if replay else None,
                        generator, args.temperature, args.rollouts)
        updates.append({"step": step + 1, "kind": case.kind, "sampled_reward": result[0], "gradient_norm": result[1],
                        "policy_loss": result[2], "reward_varied": result[3]})
        if step == 0 or (step + 1) % 12 == 0:
            print(json.dumps(updates[-1]), flush=True)
    if not any(update_stats["reward_varied"] for update_stats in updates):
        raise RuntimeError("All sampled repair groups had flat rewards. No reward-driven learning was verified.")
    after = evaluate(model, heldout, args.temperature)
    report = {"algorithm": "on-policy REINFORCE over verified terminal edits", "before": baseline, "after": after,
              "seed": args.seed, "variants": args.variants, "temperature": args.temperature, "rollouts": args.rollouts,
              "initial_weight_sha256": identity(args.base / "model.safetensors"), "updates": updates}
    args.output.mkdir(parents=True)
    model.save_pretrained(args.output / "model")
    tokenizer.save_pretrained(args.output / "model")
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"before": baseline, "after": after}), flush=True)


if __name__ == "__main__":
    main()
