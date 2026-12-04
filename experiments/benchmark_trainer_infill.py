"""Train and evaluate Python patch infill with the faulty line supplied."""

import argparse
import json
import math
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from benchmark_trainer_repair import grade, repairs
from benchmark_trainer_workflow import validated_sources
from code_execution_curriculum import DEV_KINDS
from local_hf_generation import LocalHF
from local_responses_gateway import RawQwen
from pretrain_code import INFILL_MARKERS
from python_repair_examples import generated_patch_examples, pipeline_patch_examples
from train_local_agent import objective
from trainer_repair_curriculum import verified_patch_examples


def prompt(case, source, line):
    prefix, suffix, middle = INFILL_MARKERS
    lines = source.splitlines(keepends=True)
    failed = case.witness.strip().splitlines()[-1].strip()
    problem = f"# {case.contract}\n# Failing check: {failed}\n# Faulty line: {lines[line - 1].strip()}\n"
    return prefix + problem + "".join(lines[:line - 1]) + suffix + "".join(lines[line:]) + middle


def example(case, source, line, replacement, tokenizer):
    prefix = tokenizer.encode(prompt(case, source, line), add_special_tokens=False)
    target = tokenizer.encode(replacement + "\n", add_special_tokens=False)
    return prefix, target


def heldout_trainer_patches():
    for case in repairs():
        correct, broken = validated_sources(case)
        ((line, replacement),) = ((index, b) for index, (a, b) in enumerate(
            zip(broken.splitlines(), correct.splitlines(), strict=True), 1) if a != b)
        yield "trainer", case, broken, line, replacement


def completions(model, tokenizer, prefix, budget, beams=1):
    inputs = torch.tensor([prefix], dtype=torch.long)
    rows = model.generate(inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=budget,
                          num_beams=beams, num_return_sequences=beams, do_sample=False,
                          eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id,
                          stop_strings=["\n"], tokenizer=tokenizer, use_cache=True)
    texts = [tokenizer.decode(tokens[len(prefix):], skip_special_tokens=True, clean_up_tokenization_spaces=False)
             for tokens in rows]
    return [output.partition("\n")[0].strip() for output in texts]


def checked_candidates(model, tokenizer, prefix, budget, beams, case, broken, line):
    answers = completions(model, tokenizer, prefix, budget, beams)
    candidates = []
    for replacement in dict.fromkeys(answers):
        patch = json.dumps({"line": line, "replacement": replacement})
        visible = grade(case, broken, patch, regression=False)
        candidates.append({"completion": replacement, "visible": visible,
                           "independent": grade(case, broken, patch) if visible["passed"] else None})
    selected = next((candidate for candidate in candidates if candidate["visible"]["passed"]), None)
    return {"search_candidates": candidates,
            "passed_visible_selected": bool(selected and selected["independent"]["passed"]),
            "verified_candidate_exists": any(candidate["independent"] and candidate["independent"]["passed"]
                                             for candidate in candidates)}


@torch.inference_mode()
def search_trainer_repairs(model, tokenizer, budget, beams):
    for case in repairs():
        _, broken = validated_sources(case)
        attempts = []
        selected = None
        for line, source in enumerate(broken.splitlines(), 1):
            if not source.startswith(" ") or not source.strip() or source.lstrip().startswith("#"):
                continue
            prefix = tokenizer.encode(prompt(case, broken, line), add_special_tokens=False)
            for replacement in dict.fromkeys(completions(model, tokenizer, prefix, budget, beams)):
                if not replacement or replacement == source.strip():
                    continue
                patch = json.dumps({"line": line, "replacement": replacement})
                visible = grade(case, broken, patch, regression=False)
                attempts.append({"line": line, "replacement": replacement, "visible": visible})
                if visible["passed"]:
                    selected = {"line": line, "replacement": replacement,
                                "independent": grade(case, broken, patch)}
                    break
            if selected:
                break
        yield {"file": case.file, "function": case.function, "attempts": attempts,
               "selected": selected, "passed": bool(selected and selected["independent"]["passed"])}


@torch.inference_mode()
def evaluate(model, tokenizer, budget, cases, beams):
    rows = []
    for family, case, broken, line, replacement in cases:
        fault = broken.splitlines()[line - 1]
        prefix, target = example(case, broken, line, replacement, tokenizer)
        wrong = tokenizer.encode(fault + "\n", add_special_tokens=False)
        result = {"file": case.file, "function": case.function, "known_line": line, "family": family}
        for label, candidate in (("fixed", target), ("original", wrong)):
            inputs = torch.tensor([prefix + candidate], dtype=torch.long)
            logits = model(inputs, use_cache=False).logits[0, len(prefix) - 1:-1]
            result[label + "_mean_nll"] = float(F.cross_entropy(logits, torch.tensor(candidate)))
        (replacement,) = completions(model, tokenizer, prefix, budget)
        result.update({"completion": replacement, **grade(case, broken, json.dumps({"line": line, "replacement": replacement}))})
        if beams > 1 and (family == "trainer" or family in DEV_KINDS):
            result.update(checked_candidates(model, tokenizer, prefix, budget, beams, case, broken, line))
        rows.append(result)
    return rows


def git_infill_prompt(row):
    prefix_tag, suffix_tag, middle_tag = INFILL_MARKERS
    tests = "\n".join(row["failed_tests"])
    diagnostic = row["before"]["output"][-700:]
    return (f"{prefix_tag}# Repair {row['path']} near line {row['start_line']}.\n"
            f"# Failing checks:\n{tests}\n# Pytest output:\n{diagnostic}\n"
            f"# Broken span:\n{row['removed']}\n# Source before the span:\n{row['prefix']}"
            f"{suffix_tag}{row['suffix']}{middle_tag}")


def compact_git_infill_prompt(row, tokenizer, prompt_limit):
    prompt = git_infill_prompt(row)
    if len(tokenizer.encode(prompt, add_special_tokens=False)) <= prompt_limit:
        return prompt
    prefix_tag, suffix_tag, middle_tag = INFILL_MARKERS
    before = row["prefix"].splitlines(keepends=True)
    after = row["suffix"].splitlines(keepends=True)
    header = (f"{prefix_tag}# Repair {row['path']}:{row['start_line']}.\n"
              f"# Failing check: {row['failed_tests'][0]}\n"
              f"# Broken span:\n{row['removed']}\n# Source before the span:\n")
    while True:
        prompt = header + "".join(before) + suffix_tag + "".join(after) + middle_tag
        if len(tokenizer.encode(prompt, add_special_tokens=False)) <= prompt_limit:
            return prompt
        if not before and not after:
            return None
        if len(before) >= len(after):
            before = before[1:]
        else:
            after = after[:-1]


def git_samples(path, tokenizer, context_limit, *, completion_budget=None):
    if completion_budget is not None and not 0 < completion_budget < context_limit:
        raise ValueError("The Git completion budget must fit within the context.")
    rows, seen = [], set()
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            key = row["path"], row["old_source_sha256"], row["fixed_source_sha256"]
            if key in seen:
                continue
            if row["before"]["exit"] != 1 or row["after"]["exit"] != 0 or not row["failed_tests"]:
                raise ValueError(f"Unverified Git repair for {row['path']} at {row['commit']}.")
            seen.add(key)
            target = tokenizer.encode(row["replacement"], add_special_tokens=False) + [tokenizer.eos_token_id]
            if completion_budget is None:
                prompt = git_infill_prompt(row)
            else:
                if len(target) > completion_budget:
                    continue
                prompt = compact_git_infill_prompt(row, tokenizer, context_limit - completion_budget)
                if prompt is None:
                    continue
            prefix = tokenizer.encode(prompt, add_special_tokens=False)
            if len(prefix) + len(target) <= context_limit:
                rows.append((prefix + target, [-100] * len(prefix) + target, False))
    if not rows:
        raise ValueError("No verified Git repairs fit the model context.")
    return rows


def train(model, tokenizer, steps, generated_count, pipeline_count, git_path=None, *, learning_rate=0.00015):
    def sample(case, source, line, replacement):
        prefix, target = example(case, source, line, replacement, tokenizer)
        return prefix + target, [-100] * len(prefix) + target, False

    samples = [sample(*item) for item in verified_patch_examples()]
    generated = [sample(*item) for _, *item in generated_patch_examples(generated_count, 233061)]
    pipeline = [sample(*item) for _, *item in pipeline_patch_examples(pipeline_count, 233064)]
    historical = git_samples(git_path, tokenizer, model.config.max_position_embeddings) if git_path else []
    rng = Random(233054)
    history_rng = Random(233102)
    history_order = []
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    losses = []
    model.train()
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        if pipeline and generated:
            batch = rng.sample(samples, 1) + rng.sample(generated, 1) + rng.sample(pipeline, 2)
        elif pipeline or generated:
            batch = rng.sample(samples, 1) + rng.sample(pipeline or generated, 3)
        else:
            batch = rng.sample(samples, 4)
        if historical:
            if not history_order:
                history_order = history_rng.sample(historical, len(historical))
            batch[-1] = history_order.pop()
        for record in batch:
            loss = objective(model, record) / 4
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(total)
        if (step + 1) % 12 == 0:
            print(f"Infill update {step + 1}/{steps}, loss {total:.3f}", flush=True)
    model.eval()
    return {"examples": len(samples), "generated_examples": len(generated), "pipeline_examples": len(pipeline),
            "git_examples": len(historical), "learning_rate": learning_rate, "losses": losses}


def reinforce(model, tokenizer, count, draws, budget, use_pipeline, replay_path):
    from reinforce_hf_repairs import samples as policy_samples, update as policy_update
    from reinforce_sampled_native import replay_samples

    fixtures = list(generated_patch_examples(count, 233068))
    if use_pipeline:
        fixtures.extend(pipeline_patch_examples(count, 233069))
    temperature = 0.8
    stop = [tokenizer.eos_token_id]
    if "<|im_end|>" in tokenizer.get_vocab():
        stop = list(dict.fromkeys((*stop, tokenizer.convert_tokens_to_ids("<|im_end|>"))))
    eligible = []
    results = []
    for family, case, broken, line, _ in fixtures:
        prefix = tokenizer.encode(prompt(case, broken, line), add_special_tokens=False)
        proposals = []
        for ids, text in policy_samples(model, tokenizer, prefix, draws, temperature, budget, stop,
                                        stop_strings=["\n"]):
            replacement = text.partition("\n")[0].strip()
            patch = json.dumps({"line": line, "replacement": replacement})
            proposals.append({"ids": ids, "text": text, "grade": grade(case, broken, patch)})
        rewards = [int(proposal["grade"]["passed"]) for proposal in proposals]
        total = sum(rewards)
        if 0 < total < len(rewards):
            eligible.extend((prefix, proposal["ids"], (len(rewards) * reward - total) / (len(rewards) - 1))
                            for proposal, reward in zip(proposals, rewards, strict=True))
        results.append({"family": family, "function": case.function, "prefix_ids": prefix,
                        "proposals": proposals, "passing": total})
    report = {"rollouts": results, "passing_rollouts": sum(row["passing"] for row in results),
              "sampled_rollouts": count * draws * (2 if use_pipeline else 1), "updated_actions": len(eligible),
              "temperature": temperature}
    if eligible:
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.000004, weight_decay=0)
        report.update(policy_update(model, optimizer, eligible, temperature, replay_samples(replay_path, tokenizer)))
    print(f"Infill rewards: {report['passing_rollouts']}/{report['sampled_rollouts']} verified, "
          f"{len(eligible)} samples with an advantage", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Supervised training checkpoint over the same base")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=0.00015, help="Learning rate for supervised repair updates")
    parser.add_argument("--generated-repairs", type=int, default=0, help="Mix in verified generated Python tasks")
    parser.add_argument("--pipeline-repairs", type=int, default=0, help="Mix in verified pipeline-shaped Python tasks")
    parser.add_argument("--git-repairs", type=Path, help="Use one verified repair from project history per update")
    parser.add_argument("--export", type=Path, help="Save the trained weights and tokenizer for reuse")
    parser.add_argument("--reward-examples", type=int, default=0, help="Run one executable reward update on new training fixtures")
    parser.add_argument("--reward-draws", type=int, default=4)
    parser.add_argument("--reward-replay", type=Path, help="Preserve a fixed sample of prior dialogue and terminal behavior")
    parser.add_argument("--unseen-families", action="store_true", help="Evaluate three additional Python families reserved for testing")
    parser.add_argument("--beams", type=int, default=1, help="Try several ranked candidates on trainer functions and unseen families")
    parser.add_argument("--search-lines", action="store_true",
                        help="Evaluate trainer repairs without supplying faulty lines or using held-out tests to select patches")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=68)
    args = parser.parse_args()
    if (args.output.exists() or args.steps < 0 or any(count != 0 and count < 3 for count in (args.generated_repairs, args.pipeline_repairs))
            or args.reward_examples < 0 or args.reward_draws < 2 or min(args.threads, args.max_new_tokens, args.beams) < 1
            or not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error("Use a new output path and valid CPU budgets.")
    if (args.git_repairs and (not args.steps or not args.git_repairs.is_file())
            or args.export and (args.export.exists() or not (args.steps or args.reward_examples))):
        parser.error("Git repairs require training and a corpus. Export requires a new model directory and a training phase.")
    if args.search_lines and any((args.steps, args.reward_examples, args.generated_repairs,
                                  args.pipeline_repairs, args.unseen_families)):
        parser.error("Line search is an evaluation on the held-out trainer functions.")
    torch.manual_seed(233054)
    raw = RawQwen(args.model)
    backend = LocalHF(str(args.model), args.model, raw.tokenizer, args.threads, checkpoint=args.checkpoint)
    markers = {tag: raw.tokenizer.encode(tag, add_special_tokens=False) for tag in INFILL_MARKERS}
    if any(not ids or raw.tokenizer.decode(ids, clean_up_tokenization_spaces=False) != tag for tag, ids in markers.items()):
        raise ValueError("The tokenizer must represent the infill delimiters verbatim.")
    marker_lengths = {tag: len(ids) for tag, ids in markers.items()}
    if args.search_lines:
        with args.output.open("x", encoding="utf-8") as output:
            for row in search_trainer_repairs(backend.model, raw.tokenizer, args.max_new_tokens, args.beams):
                print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
                print(row["function"], row["passed"], flush=True)
        return
    heldout = list(heldout_trainer_patches())
    if args.generated_repairs:
        heldout.extend(generated_patch_examples(10, 233062))
    if args.unseen_families:
        heldout.extend(generated_patch_examples(6, 233063, unseen_families=True))
    if args.pipeline_repairs:
        heldout.extend(pipeline_patch_examples(8, 233065))
    with args.output.open("x", encoding="utf-8") as output:
        def measure(mode, **metrics):
            beams = args.beams if mode == "trained_infill" or not args.steps else 1
            rows = evaluate(backend.model, raw.tokenizer, args.max_new_tokens, heldout, beams)
            print(json.dumps({"mode": mode, "model": str(args.model), "checkpoint_step": backend.checkpoint_step,
                              "marker_token_counts": marker_lengths, "beams": beams, **metrics, "rows": rows},
                             ensure_ascii=False), file=output, flush=True)
            print(mode, sum(row["passed"] for row in rows), "/", len(rows), flush=True)

        measure("baseline")
        if args.steps:
            measure("trained_infill", **train(backend.model, raw.tokenizer, args.steps,
                                              args.generated_repairs, args.pipeline_repairs, args.git_repairs,
                                              learning_rate=args.learning_rate))
        if args.reward_examples:
            reward = reinforce(backend.model, raw.tokenizer, args.reward_examples, args.reward_draws,
                               args.max_new_tokens, args.pipeline_repairs > 0, args.reward_replay)
            measure("reinforced_infill" if reward["updated_actions"] else "reward_without_update", **reward)
        if args.export:
            backend.model.save_pretrained(args.export)
            raw.tokenizer.save_pretrained(args.export)


if __name__ == "__main__":
    main()
