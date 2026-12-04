"""Train a local Transformers model on CPU using executable repair rewards."""

import argparse
from collections import defaultdict
from hashlib import file_digest
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, GenerationConfig

from benchmark_native_repair import execute
from benchmark_repair_stages import direct_outcome, direct_patch_cases, direct_patch_prompt
from local_agent_cases import SYSTEM, TOOL_ARGV_ONLY
from local_responses_gateway import RawQwen
from reinforce_sampled_native import replay_samples
from train_local_agent import objective


def samples(model, tokenizer, prefix, draws, temperature, limit, stop, *, stop_strings=None):
    inputs = torch.tensor([prefix], dtype=torch.long)
    generation = GenerationConfig(do_sample=True, temperature=temperature, top_k=0, top_p=1.0,
                                  repetition_penalty=1.0, num_return_sequences=draws, max_new_tokens=limit,
                                  eos_token_id=stop, pad_token_id=stop[0], use_cache=True, stop_strings=stop_strings)
    stopping = {"tokenizer": tokenizer} if stop_strings else {}
    with torch.inference_mode():
        outputs = model.generate(inputs, attention_mask=torch.ones_like(inputs), generation_config=generation, **stopping)
    for tokens in outputs[:, len(prefix):].tolist():
        end = next((i for i, token in enumerate(tokens) if token in stop), len(tokens))
        text = tokenizer.decode(tokens[:end], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if stop_strings:
            # Batched generation pads rows that reached a stop string early.
            # Exclude the artificial padding, while retaining sampled EOS when it ended the row.
            sampled_end = next((i for i in range(1, end + 1)
                                if any(marker in tokenizer.decode(tokens[:i], skip_special_tokens=False,
                                                                  clean_up_tokenization_spaces=False)
                                       for marker in stop_strings)), None)
            if sampled_end is not None:
                yield tokens[:sampled_end], tokenizer.decode(tokens[:sampled_end], skip_special_tokens=False,
                                                              clean_up_tokenization_spaces=False)
                continue
        yield tokens[:end + 1], text


def stop_tokens(tokenizer):
    stop = list(dict.fromkeys((tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>"))))
    if any(token is None or token < 0 for token in stop) or tokenizer.convert_ids_to_tokens(stop[-1]) != "<|im_end|>":
        raise ValueError("Expected an SFT model with <|im_end|> in its tokenizer.")
    return stop


def prompt_tokens(raw, messages):
    prompt = raw.payload("local-rl", messages, [TOOL_ARGV_ONLY], {}, nonthinking_tools=True)["prompt"]
    return raw.tokenizer.encode(prompt, add_special_tokens=False)


def collect(model, raw, cases, args, handle, round_number):
    eligible = []
    scores = []
    tokenizer = raw.tokenizer
    stop = stop_tokens(tokenizer)
    for group, case, source in direct_patch_cases(cases):
        if not case.regression:
            raise ValueError(f"The reward fixture {group} has no independent regression cases.")
        baseline = execute(case, source)
        if (baseline["phase"], baseline["exit"]) != ("test", 10):
            raise ValueError(f"The training fixture {group} did not reproduce the stated failure.")
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": direct_patch_prompt(case, source)}]
        prefix = prompt_tokens(raw, messages)
        if not prefix or len(prefix) + args.max_new_tokens > model.config.max_position_embeddings:
            raise ValueError(f"The requested context and output do not fit {group}.")
        trajectories = []
        for generated, reply in samples(model, tokenizer, prefix, args.draws, args.temperature,
                                        args.max_new_tokens, stop):
            outcome = direct_outcome(case, source, reply.strip())
            trajectories.append({**outcome, "generated_ids": generated})
        rewards = [int(row["passed"]) for row in trajectories]
        scores.append(rewards)
        if 0 < sum(rewards) < len(rewards):
            for trajectory, reward in zip(trajectories, rewards, strict=True):
                advantage = (len(rewards) * reward - sum(rewards)) / (len(rewards) - 1)
                eligible.append((prefix, trajectory["generated_ids"], advantage))
        print(json.dumps({"round": round_number, "case": case.name, "group": group,
                           "prompt_ids": prefix, "draws": trajectories}, ensure_ascii=False), file=handle, flush=True)
    return eligible, scores


def collect_workflows(model, raw, cases, args, handle, round_number):
    from repair_episode_rewards import episode

    if args.trainer_workflow:
        from benchmark_trainer_workflow import benchmark
        from trainer_repair_curriculum import training_repairs

        curated = {(case.file, case.function): case for case in training_repairs()}
        with cases.open(encoding="utf-8") as handle_in:
            rows = map(json.loads, handle_in)
            keys = dict.fromkeys((row["source_file"], row["source_function"]) for row in rows)
        if not keys or not keys.keys() <= curated.keys():
            raise ValueError("Trainer rewards require functions from the training curriculum.")
        fixtures = [(f"{file}:{function}", curated[file, function], None) for file, function in keys]

        def run_episode(group, case, source, ask, turns):
            result = benchmark(case, ask, turns, verified_markers=True)
            reward = (1.0 if result["reported_marker"] else 0.8 if result["verified_patch"] else
                      0.25 if result["read_after_failure"] else 0.1 if result["reproduced"] else 0.0)
            return {"group": group, "reward": reward, **result}
    else:
        fixtures = direct_patch_cases(cases)
        def run_episode(group, case, source, ask, turns):
            return episode(group, case, source, ask, turns, verified_markers=True)
    tokenizer = raw.tokenizer
    stop = stop_tokens(tokenizer)
    eligible = []
    scores = []
    for group, case, source in fixtures:
        rewards = []
        traces = []
        results = []
        for draw in range(args.draws):
            sampled_actions = []

            def ask(messages):
                prefix = prompt_tokens(raw, messages)
                limit = min(args.max_new_tokens, model.config.max_position_embeddings - len(prefix))
                if not prefix or limit < 1:
                    return ""
                (generated, text), = samples(model, tokenizer, prefix, 1, args.temperature, limit, stop)
                sampled_actions.append((prefix, generated))
                return text

            result = run_episode(group, case, source, ask, args.workflow_turns)
            rewards.append(result["reward"])
            traces.append(sampled_actions)
            results.append(result)
            print(json.dumps({"round": round_number, "draw": draw, **result,
                              "sampled_actions": sampled_actions}, ensure_ascii=False), file=handle, flush=True)
        if args.action_credit:
            eligible.extend(action_advantages(traces, results))
        elif len(set(rewards)) > 1:
            for actions, reward in zip(traces, rewards, strict=True):
                advantage = (len(rewards) * reward - sum(rewards)) / (len(rewards) - 1)
                eligible.extend((prefix, generated, advantage) for prefix, generated in actions)
        scores.append(rewards)
    return eligible, scores


def action_advantages(traces, results):
    states = []
    for trace, result in zip(traces, results, strict=True):
        observed = list(zip(result["trace"], result["action_rewards"], strict=True))
        if len(observed) not in (len(trace), len(trace) + 1):
            raise ValueError("Sampled actions do not match the episode trace.")
        groups = defaultdict(list)
        for decision, reward in observed[:len(trace)]:
            groups[tuple(decision["state"])].append(reward)
        states.append({state: sum(rewards) / len(rewards) for state, rewards in groups.items()})
    eligible = []
    for index, (trace, result) in enumerate(zip(traces, results, strict=True)):
        siblings = [context for other, context in enumerate(states) if other != index]
        for (prefix, ids), decision, reward in zip(trace, result["trace"], result["action_rewards"]):
            state = tuple(decision["state"])
            comparable = [context[state] for context in siblings if state in context]
            baseline = sum(comparable) / len(comparable) if comparable else 0.0
            advantage = reward - baseline
            if abs(advantage) > 1e-12:
                eligible.append((prefix, ids, advantage))
    return eligible


def update(model, optimizer, trajectories, temperature, replay):
    optimizer.zero_grad(set_to_none=True)
    objective_value = 0.0
    for prefix, generated, advantage in trajectories:
        ids = torch.tensor([prefix + generated], dtype=torch.long)
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, len(prefix) - 1:-1]
        logits = model.lm_head(hidden).float() / temperature
        chosen = ids[0, len(prefix):]
        logp = F.log_softmax(logits, dim=-1).gather(1, chosen[:, None]).sum()
        loss = -logp * advantage / len(trajectories)
        loss.backward()
        objective_value += loss.item()
    parameters = list(model.parameters())
    reward_gradient = math.sqrt(sum(float(p.grad.square().sum()) for p in parameters if p.grad is not None))
    if not math.isfinite(objective_value) or not math.isfinite(reward_gradient) or reward_gradient <= 0:
        raise ValueError("The execution rewards did not produce a finite nonzero gradient.")
    for sample in replay:
        anchor = 0.2 * objective(model, sample) / len(replay)
        anchor.backward()
    norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True))
    optimizer.step()
    return {"policy_loss": objective_value, "reward_gradient_norm": reward_gradient, "gradient_norm": norm}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("cases", type=Path, help="Repair fixtures reserved for training")
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=232317)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--learning-rate", type=float, default=0.000004)
    parser.add_argument("--workflow", action="store_true", help="Sample a full repair episode instead of one patch")
    parser.add_argument("--trainer-workflow", action="store_true", help="Use the Python trainer repair curriculum with --workflow")
    parser.add_argument("--action-credit", action="store_true", help="Compare individual decisions at the same repair stage")
    parser.add_argument("--workflow-turns", type=int, default=7)
    args = parser.parse_args()
    if (args.output.exists() or min(args.rounds, args.threads, args.max_new_tokens, args.workflow_turns) < 1 or args.draws < 2
            or ((args.trainer_workflow or args.action_credit) and not args.workflow)
            or any(not math.isfinite(x) or x <= 0 for x in (args.temperature, args.learning_rate))):
        parser.error("Use a new output, positive budgets, and at least two samples per task.")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    raw = RawQwen(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.float32).eval()
    if model.config.vocab_size != len(raw.tokenizer):
        raise ValueError("Model and tokenizer vocabulary sizes differ.")
    replay = replay_samples(args.replay, raw.tokenizer)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0)
    args.output.mkdir()
    rounds = []
    sampler = collect_workflows if args.workflow else collect
    with (args.output / "rollouts.jsonl").open("x", encoding="utf-8") as handle:
        for round_number in range(1, args.rounds + 1):
            eligible, scores = sampler(model, raw, args.cases, args, handle, round_number)
            if not scores:
                raise ValueError("No training fixtures were supplied.")
            row = {"round": round_number, "cases": len(scores), "proposals": sum(map(len, scores)),
                   "passing": sum(reward == 1 for group in scores for reward in group), "updated": bool(eligible)}
            if args.workflow:
                row.update(mean_episode_reward=sum(map(sum, scores)) / row["proposals"], updated_actions=len(eligible))
            else:
                row["updated_proposals"] = len(eligible)
            if eligible:
                row.update(update(model, optimizer, eligible, args.temperature, replay))
            rounds.append(row)
            print(json.dumps(row), flush=True)
            if not eligible:
                break
    updates = sum(row["updated"] for row in rounds)
    if updates:
        model.save_pretrained(args.output / "model")
        raw.tokenizer.save_pretrained(args.output / "model")
    with (args.output / "report.json").open("x", encoding="utf-8") as handle:
        with (args.model / "model.safetensors").open("rb") as weights:
            checkpoint_sha256 = file_digest(weights, "sha256").hexdigest()
        json.dump({"model": str(args.model), "checkpoint_sha256": checkpoint_sha256, "workflow": args.workflow,
                   "trainer_workflow": args.trainer_workflow, "action_credit": args.action_credit,
                   "seed": args.seed, "temperature": args.temperature, "updates": updates,
                   "replay_examples": len(replay), "rounds": rounds}, handle, indent=2)


if __name__ == "__main__":
    main()
