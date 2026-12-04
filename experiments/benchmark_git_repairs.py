"""Evaluate patch generation on file-disjoint repairs with executable regression tests."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from git_repair_corpus import blob, git, pytest_run, snapshot, test_functions


def split_keys(row):
    return {
        "paths": {row["path"]},
        "revisions": {row["commit"], row["parent"]},
        "source_blobs": {row["old_source_sha256"], row["fixed_source_sha256"]},
        "tests": set(row["tests"]),
    }


def split_inventory(rows):
    inventory = {"paths": set(), "revisions": set(), "source_blobs": set(), "tests": set()}
    for row in rows:
        for category, values in split_keys(row).items():
            inventory[category].update(values)
    return inventory


def audit_split(training, heldout):
    train_inventory = split_inventory(training)
    heldout_inventory = split_inventory(heldout)
    return {"training_repairs": len(training), "heldout_repairs": len(heldout),
            "overlap": {category: sorted(values & heldout_inventory[category])
                        for category, values in train_inventory.items()}}


def overlaps(row, inventory):
    return any(values & inventory[category] for category, values in split_keys(row).items())


def read_repairs(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def split(inputs, train, heldout, count, excluded_snapshot=None):
    rows = {}
    for path in inputs:
        for row in read_repairs(path):
            key = row["path"], row["old_source_sha256"], row["fixed_source_sha256"]
            rows.setdefault(key, row)
    candidates = sorted(rows.values(), key=lambda row: sha256(row["path"].encode()).digest())
    selected = {}
    snapshot_files = {}
    for row in candidates:
        path = row["path"]
        if (not row["removed"] or not 1 <= len(row["replacement"].splitlines()) <= 6
                or overlaps(row, split_inventory(selected.values()))):
            continue
        if excluded_snapshot:
            repo, revision = excluded_snapshot
            if path not in snapshot_files:
                try:
                    snapshot_files[path] = git(repo, "show", f"{revision}:{path}", stderr=subprocess.DEVNULL).decode()
                except subprocess.CalledProcessError:
                    snapshot_files[path] = ""
            if row["replacement"] in snapshot_files[path]:
                continue
        selected[path] = row
        if len(selected) == count:
            break
    reserved = split_inventory(selected.values())
    training = [row for row in rows.values() if not overlaps(row, reserved)]
    if len(selected) != count or not training:
        raise ValueError("Too few independent repairs for the requested training and evaluation split.")
    for path, subset in ((train, training), (heldout, selected.values())):
        with path.open("x", encoding="utf-8") as output:
            for row in subset:
                print(json.dumps(row, ensure_ascii=False), file=output)
    report = audit_split(training, selected.values())
    report["excluded_repairs"] = len(rows) - len(training) - len(selected)
    print(json.dumps(report), flush=True)


def patched_source(source, row, replacement):
    lines = source.splitlines(keepends=True)
    start = row["start_line"] - 1
    stop = start + len(row["removed"].splitlines())
    if "".join(lines[start:stop]) != row["removed"]:
        raise ValueError(f"The original source span changed for {row['path']}.")
    return "".join(lines[:start]) + replacement + "".join(lines[stop:])


def expand_to_statement(repo, row):
    source = blob(repo, row["parent"], row["path"])
    old_start = row["start_line"] - 1
    old_end = old_start + len(row["removed"].splitlines())
    lines = source.splitlines(keepends=True)
    code = [line for line in range(old_start, old_end)
            if lines[line].strip() and not lines[line].lstrip().startswith("#")]
    candidates = []
    if code:
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.stmt) and node.lineno - 1 <= code[0] and node.end_lineno > code[-1]:
                start, end = min(old_start, node.lineno - 1), max(old_end, node.end_lineno)
                candidates.append((end - start, start, end))
    if not candidates or min(candidates)[0] > 16:
        return {**row, "complete_statement_span": False}
    _, start, end = min(candidates)
    expanded = {**row, "complete_statement_span": True, "start_line": start + 1,
                "removed": "".join(lines[start:end]),
                "replacement": "".join(lines[start:old_start]) + row["replacement"] + "".join(lines[old_end:end]),
                "prefix": "".join(lines[max(0, start - 20):start]), "suffix": "".join(lines[end:end + 20])}
    if patched_source(source, expanded, expanded["replacement"]) != patched_source(source, row, row["replacement"]):
        raise ValueError(f"Expanded statement does not preserve the reference patch for {row['path']}.")
    return expanded


def passed(run):
    return run["exit"] == 0 and not run["skipped"]


def regression_tests(root, row, visible, run):
    test_path, _ = visible.split("::", 1)
    additional = (f"{test_path}::{node}" for node in test_functions((root / test_path).read_text(encoding="utf-8")))
    candidates = [node for node in dict.fromkeys([*row["tests"], *additional]) if node != visible]
    checks = candidates[:4]
    return checks if checks and passed(run(checks)) else []


def retry_prompt(prompt, failure):
    marker = "<|fim_prefix|>"
    patch = failure["replacement"].replace("<|", "< |")[-640:]
    diagnostic = failure["diagnostic"].replace("<|", "< |")[-640:]
    lines = ["Revise the failed replacement below. Return a complete replacement for the original span.",
             "Previous replacement:", *patch.splitlines(),
             "Observed checker output:", *diagnostic.splitlines()]
    return marker + "".join(f"# {line}\n" for line in lines) + prompt.removeprefix(marker)


def generate_candidates(backend, prefix, beams, token_limit, judge):
    import torch

    tokenizer, model = backend.tokenizer, backend.model
    budget = min(token_limit, model.config.max_position_embeddings - len(prefix))
    if budget < 1:
        return []
    inputs = torch.tensor([prefix])
    with torch.inference_mode():
        generations = model.generate(inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=budget,
                                     num_beams=beams, num_return_sequences=beams, do_sample=False,
                                     eos_token_id=backend.eos, pad_token_id=backend.eos, use_cache=True)
    candidates, seen = [], set()
    for sequence in generations[:, len(prefix):].tolist():
        complete = backend.eos in sequence
        tokens = sequence[:sequence.index(backend.eos)] if complete else sequence
        if tuple(tokens) in seen:
            continue
        seen.add(tuple(tokens))
        replacement = tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        candidate = {"replacement": replacement, "terminated": complete, "compiles": False,
                     "visible": False, "independent": None}
        if not (set(tokens) & set(tokenizer.all_special_ids)):
            judge(candidate)
        candidates.append(candidate)
    return candidates


def repair_outcome(candidates, retries, independent_tests):
    # Select using the same public feedback the model can observe.
    selected = next((candidate for candidate in candidates + retries if candidate["visible"]), None)
    verified = selected is not None and selected["independent"] is True
    if selected is None:
        status = "public_failed"
    elif verified:
        status = "verified"
    elif selected["independent"] is False:
        status = "regression_failed"
    else:
        status = "regression_unavailable" if not independent_tests else "regression_inconclusive"
    return {"status": status, "passed": selected is not None,
            "selected_independently_verified": verified,
            "independently_verified": any(candidate["independent"] is True for candidate in candidates + retries)}


def assess(repo, row, backends, packages, python, beams, token_limit, *,
           retry=False, record_prompt=False, context_tokens=None):
    import torch
    from torch.nn import functional as F

    from benchmark_trainer_infill import compact_git_infill_prompt, git_infill_prompt

    old = blob(repo, row["parent"], row["path"])
    fixed = blob(repo, row["commit"], row["path"])
    if (sha256(old.encode()).hexdigest() != row["old_source_sha256"]
            or patched_source(old, row, row["replacement"]) != fixed):
        raise ValueError(f"Patch provenance does not match Git for {row['path']}.")
    visible = row["failed_tests"][0]
    with TemporaryDirectory(prefix="ouroboros-git-repair-eval-") as directory:
        root = Path(directory)
        snapshot(repo, row["commit"], root, "astrbot")
        (root / "data").mkdir(exist_ok=True)
        source_path = root / row["path"]

        def run(tests):
            return pytest_run(root, packages, python, tests)

        reference = run([visible])
        if not passed(reference):
            raise ValueError(f"The reference patch did not pass {visible}: {reference['output']}")
        hidden = regression_tests(root, row, visible, run)
        source_path.write_bytes(old.encode())
        baseline = run([visible])
        if baseline["exit"] != 1 or not baseline["assertion_failed"]:
            raise ValueError(f"The original source did not reproduce {visible}: {baseline['output']}")
        prompt_data = {**row, "failed_tests": [visible], "before": baseline}

        def judge(candidate):
            source = patched_source(old, row, candidate["replacement"])
            try:
                compile(source, row["path"], "exec")
            except (ValueError, SyntaxError) as error:
                candidate["error"] = str(error)
                if candidate["terminated"]:
                    candidate["failure_stage"] = "compile"
                    candidate["diagnostic"] = str(error)
                return
            candidate["compiles"] = True
            if not candidate["terminated"]:
                return
            source_path.write_bytes(source.encode())
            result = run([visible])
            candidate["visible"] = passed(result)
            if candidate["visible"] and hidden:
                regression = run(hidden)
                if passed(regression):
                    candidate["independent"] = True
                elif regression["exit"] == 1 and regression["failed"] and not regression["skipped"]:
                    candidate["independent"] = False
            elif not candidate["visible"] and result["exit"] == 1 and result["output"].strip():
                candidate["failure_stage"] = "test"
                candidate["diagnostic"] = result["output"][-1000:]

        for backend in backends:
            tokenizer, model = backend.tokenizer, backend.model
            context_limit = model.config.max_position_embeddings
            if context_tokens is not None and context_tokens > context_limit:
                raise ValueError(f"Requested context exceeds the context of {backend.name}.")
            metrics = {"model": backend.name, "path": row["path"], "commit": row["commit"], "visible_test": visible,
                       "independent_tests": hidden, "context_tokens": context_tokens,
                       "completion_budget": token_limit}
            prompt = (git_infill_prompt(prompt_data) if context_tokens is None else
                      compact_git_infill_prompt(prompt_data, tokenizer, context_tokens - token_limit))
            if prompt is None:
                yield {**metrics, **repair_outcome([], [], hidden), "status": "prompt_budget_exceeded",
                       "prompt_tokens": None, "candidates": [], "retry_candidates": []}
                continue
            prefix = tokenizer.encode(prompt, add_special_tokens=False)
            target = tokenizer.encode(row["replacement"], add_special_tokens=False) + [backend.eos]
            reference_loss = None
            if context_tokens is None and len(prefix) + len(target) > context_limit:
                raise ValueError(f"Repair prompt exceeds the context for {row['path']}.")
            if context_tokens is None or len(prefix) + len(target) <= context_tokens:
                with torch.inference_mode():
                    logits = model(torch.tensor([prefix + target]), use_cache=False).logits[0, len(prefix) - 1:-1]
                    reference_loss = float(F.cross_entropy(logits, torch.tensor(target)))
            candidates = generate_candidates(backend, prefix, beams, token_limit, judge)
            failure = next((candidate for stage in ("test", "compile") for candidate in candidates
                            if candidate.get("failure_stage") == stage), None)
            retries = []
            retry_budget_exceeded = False
            if retry and failure and not any(candidate["visible"] for candidate in candidates):
                correction = tokenizer.encode(retry_prompt(prompt, failure), add_special_tokens=False)
                retry_budget_exceeded = context_tokens is not None and len(correction) + token_limit > context_tokens
                if not retry_budget_exceeded:
                    retries = generate_candidates(backend, correction, beams, token_limit, judge)
            yield {**metrics, "prompt_tokens": len(prefix), "retry_budget_exceeded": retry_budget_exceeded,
                   "reference_mean_nll": reference_loss, "reference_tokens": len(target),
                   "candidates": candidates, "retry_candidates": retries,
                   **repair_outcome(candidates, retries, hidden),
                   **({"prompt": prompt} if record_prompt else {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    partition = modes.add_parser("split")
    partition.add_argument("train", type=Path)
    partition.add_argument("heldout", type=Path)
    partition.add_argument("input", type=Path, nargs="+")
    partition.add_argument("--count", type=int, default=6)
    partition.add_argument("--exclude-snapshot", nargs=2, metavar=("REPO", "REVISION"),
                           help="Skip holdout patches whose replacement is already present at that path in this snapshot")
    audit = modes.add_parser("audit-split")
    audit.add_argument("train", type=Path)
    audit.add_argument("heldout", type=Path)
    evaluate = modes.add_parser("evaluate")
    evaluate.add_argument("repo", type=Path)
    evaluate.add_argument("heldout", type=Path)
    evaluate.add_argument("output", type=Path)
    evaluate.add_argument("model", type=Path, nargs="+")
    evaluate.add_argument("--packages", type=Path, required=True)
    evaluate.add_argument("--python", default="/usr/bin/python3.12")
    evaluate.add_argument("--beams", type=int, default=4)
    evaluate.add_argument("--max-new-tokens", type=int, default=96)
    evaluate.add_argument("--context-tokens", type=int,
                          help="Use the compact repair prompt within this prompt-plus-completion budget")
    evaluate.add_argument("--threads", type=int, default=4)
    evaluate.add_argument("--whole-statement", action="store_true",
                          help="Expand each fault span to its smallest containing statement when feasible")
    evaluate.add_argument("--retry", action="store_true", help="Retry once with the actual compile or test failure")
    evaluate.add_argument("--record-prompt", action="store_true", help="Record the initial prompt for training rollouts")
    args = parser.parse_args()
    if args.mode == "split":
        if args.count < 1 or args.train == args.heldout or args.train.exists() or args.heldout.exists():
            parser.error("Use two new paths and a positive holdout size.")
        if args.exclude_snapshot:
            repo, revision = args.exclude_snapshot
            git(repo, "rev-parse", "--verify", revision + "^{commit}")
        split(args.input, args.train, args.heldout, args.count, args.exclude_snapshot)
        return
    if args.mode == "audit-split":
        training, heldout = read_repairs(args.train), read_repairs(args.heldout)
        report = audit_split(training, heldout)
        print(json.dumps(report, indent=2))
        if not training or not heldout or any(report["overlap"].values()):
            raise SystemExit(1)
        return

    if min(args.beams, args.max_new_tokens, args.threads) < 1 or args.output.exists():
        parser.error("Use a new output path and positive inference parameters.")
    if args.context_tokens is not None and args.context_tokens <= args.max_new_tokens:
        parser.error("--context-tokens must leave room for the repair prompt.")

    from local_hf_generation import LocalHF
    from local_responses_gateway import RawQwen

    backends = [LocalHF(str(model), model, RawQwen(model).tokenizer, args.threads) for model in args.model]
    rows = [json.loads(line) for line in args.heldout.read_text(encoding="utf-8").splitlines()]
    with args.output.open("x", encoding="utf-8") as output:
        for row in rows:
            if args.whole_statement:
                row = expand_to_statement(args.repo, row)
            for result in assess(args.repo, row, backends, args.packages.resolve(), args.python,
                                 args.beams, args.max_new_tokens, retry=args.retry, record_prompt=args.record_prompt,
                                 context_tokens=args.context_tokens):
                if args.whole_statement:
                    result["complete_statement_span"] = row["complete_statement_span"]
                    result["start_line"] = row["start_line"]
                print(json.dumps(result, ensure_ascii=False), file=output, flush=True)
                print(f"{result['model']} {result['path']} {result['status']}", flush=True)


if __name__ == "__main__":
    main()
