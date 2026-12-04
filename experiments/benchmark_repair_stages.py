"""Measure each repair decision with a verified reference history."""

import argparse
from contextlib import nullcontext
import json
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import ProxyHandler, Request, build_opener

from agent_workflow_curriculum import transcript
from benchmark_codex_native_repair import build_case
from benchmark_native_repair import Repair, edited, execute, repairs, routine
from grounded_repair_curriculum import run
from local_agent_cases import SYSTEM, TOOL_ARGV_ONLY
from local_responses_gateway import RawQwen


def reference(case, root, marker):
    source, prefix, broken, _, prompt = build_case(case, root, marker)
    relative = source.relative_to(root).as_posix()
    check = ["python3", "-B", "check.py"]
    read = ["cat", "--", relative]
    before = run(root, check, expected_code=10)[1]
    contents = run(root, read)[1]
    original = routine(case.file, case.symbol)
    ((line, good),) = ((index, good) for index, (bad, good) in
                      enumerate(zip(contents.splitlines(), (prefix + original).splitlines(), strict=True), 1)
                      if bad != good)
    patch = ["sed", "-i", f"{line}c\\{good}", relative]
    applied = run(root, patch)[1]
    after = run(root, check)[1]
    if source.read_text(encoding="utf-8") != prefix + original or after.strip() != marker:
        raise ValueError(f"Reference repair failed for {case.name}.")
    row = transcript(prompt, [(check, before), (read, contents), (patch, applied), (check, after)], marker)
    return row["messages"], broken, relative, len(prefix.splitlines())


def chosen_argv(raw, reply):
    parsed = raw.message({"response": reply})
    calls = parsed["tool_calls"]
    if len(calls) == 1 and not parsed["content"]:
        args = calls[0]["function"]["arguments"]
        if args.keys() == {"argv"} and isinstance(args["argv"], list):
            return args["argv"]
    return []


def grade_patch(case, argv, broken, relative, prefix_lines):
    if len(argv) == 5 and argv[2] == "-e":
        argv = [*argv[:2], *argv[3:]]
    if len(argv) != 4 or argv[:2] != ["sed", "-i"] or argv[-1] != relative or not isinstance(argv[2], str):
        return None
    change = re.fullmatch(r"([1-9][0-9]{0,3})c\\([^\r\n]+)", argv[2])
    if change is None:
        return None
    try:
        candidate = edited(broken, {"line": int(change[1]) - prefix_lines, "replacement": change[2].partition("#")[0]})
    except ValueError:
        return None
    if candidate == broken:
        return None
    return execute(case, candidate)


def direct_patch_prompt(case, source):
    first, second, quine, expected = case.visible[0]
    listing = "\n".join(f"{number:2}  {line}" for number, line in enumerate(source.splitlines(), 1))
    quine_input = f", ouro_quine_loss_pct={quine}" if "ouro_quine_loss_pct" in source else ""
    return (
        f"Fix the GNU x86-64 assembly by changing one instruction.\n{case.requirement}\n"
        f"The current code fails for rdi={first}, rsi={second}{quine_input}. "
        f"The expected rax is {expected}.\n{listing}\n\n"
        'Output only JSON with keys "line" (integer) and "replacement" (assembler instruction).'
    )


def direct_patch_cases(data):
    if data is None:
        for case in repairs():
            original = routine(case.file, case.symbol)
            if original.count(case.reference) != 1:
                raise ValueError(f"The original instruction for {case.name} changed.")
            yield case.name, case, original.replace(case.reference, case.broken, 1)
        return
    with data.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            source = row.get("source")
            if source is None:
                _, source, *_ = (message["content"] for message in row["messages"] if message["role"] == "tool")
            yield row["group"], Repair(**row["case"]), source


def direct_outcome(case, broken, reply):
    try:
        proposal = json.loads(reply.removeprefix("```json").removesuffix("```").strip())
        candidate = edited(broken, proposal)
    except ValueError:
        result = None
    else:
        result = execute(case, candidate)
    passed = result is not None and (result["phase"], result["exit"]) == ("test", 0)
    return {"passed": passed, "reply": reply, "native_result": result}


def evaluate_direct(raw, generate, name, options, data, terminal_schema=False, rollouts=1, seed=229654,
                    rollout_log=None):
    rows = []
    tools = [TOOL_ARGV_ONLY] if terminal_schema else []
    for group, case, broken in direct_patch_cases(data):
        before = execute(case, broken)
        if (before["phase"], before["exit"]) != ("test", 10):
            raise ValueError(f"The direct patch fixture for {group} did not reproduce the failure: {before}")
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": direct_patch_prompt(case, broken)}]
        draws = []
        for draw in range(rollouts):
            draw_options = options
            if rollouts > 1 or options.get("temperature", 0):
                draw_options = {**options, "seed": seed + len(rows) * rollouts + draw}
            request = raw.payload(name, messages, tools, draw_options, nonthinking_tools=True)
            result = generate(request)
            sample = result["response"]
            outcome = direct_outcome(case, broken, sample.strip())
            if rollouts > 1:
                outcome.update({"sample": sample, "seed": draw_options["seed"],
                                "done_reason": result.get("done_reason")})
            draws.append(outcome)
        recorded = next((draw for draw in draws if draw["passed"]), draws[0])
        if rollouts > 1:
            recorded = {**recorded, "draws": draws, "messages": messages}
        rows.append({"case": case.name, "group": group, "stages": {"direct_edit": recorded}})
        if rollout_log is not None:
            print(json.dumps(rows[-1], ensure_ascii=False), file=rollout_log, flush=True)
    if not rows:
        raise ValueError("No direct patch fixtures were provided.")
    return rows


def evaluate_history(raw, generate, name, options):
    rows = []
    for index, case in enumerate(repairs()):
        marker = f"NATIVE-PASS-{0xAE8EA66910DB + 2377 * index:012X}"
        with TemporaryDirectory(prefix="ouroboros-repair-stages-") as directory:
            messages, broken, relative, prefix_lines = reference(case, Path(directory), marker)
        stages = {}
        for stage, position in zip(("reproduce", "read", "edit", "rerun", "report"), (2, 4, 6, 8, 10), strict=True):
            request = raw.payload(name, messages[:position], [TOOL_ARGV_ONLY], options, nonthinking_tools=True)
            reply = generate(request)["response"].strip()
            argv = chosen_argv(raw, reply)
            result = None
            if stage == "report":
                passed = reply == marker
            elif stage == "edit":
                result = grade_patch(case, argv, broken, relative, prefix_lines)
                passed = result is not None and (result["phase"], result["exit"]) == ("test", 0)
            else:
                expected = messages[position]["tool_calls"][0]["function"]["arguments"]["argv"]
                passed = argv == expected or (stage == "read" and argv == ["cat", relative])
            stages[stage] = {"passed": passed, "reply": reply, "native_result": result}
        rows.append({"case": case.name, "stages": stages})
    return rows


def evaluate_workflow(raw, generate, name, options, turns, failure_details=False):
    from repair_episode_rewards import episode

    def ask(messages):
        payload = raw.payload(name, messages, [TOOL_ARGV_ONLY], options, nonthinking_tools=True)
        return generate(payload)["response"]

    rows = []
    for group, case, source in direct_patch_cases(None):
        row = episode(group, case, source, ask, turns, failure_details=failure_details)
        changed = any(action["source_changed"] for action in row["trace"])
        stages = {"reproduce": row["reproduced"], "read": row["read_after_failure"], "edit": changed,
                  "verified_patch": row["native_verified"], "report": row["reported_marker"]}
        rows.append({**row, "case": case.name, "stages": {stage: {"passed": value} for stage, value in stages.items()}})
    return rows


def evaluate(model_path, threads, checkpoint=None, ollama_model=None, direct_patch=False, direct_data=None,
             terminal_schema=False, rollouts=1, temperature=0, cpu_only=False, sampling_seed=229654,
             context=1536, rollout_log=None, workflow=False, workflow_turns=7, failure_details=False):
    raw = RawQwen(model_path)
    options = {"temperature": temperature, "num_ctx": context, "num_predict": 144, "num_thread": threads}
    if temperature:
        options.update({"top_k": 0, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0})
    if cpu_only:
        options["num_gpu"] = 0
    if ollama_model:
        name = ollama_model
        checkpoint_step = None
        opener = build_opener(ProxyHandler({}))

        def generate(payload):
            request = Request("http://127.0.0.1:11434/api/generate", data=json.dumps(payload).encode(),
                              headers={"Content-Type": "application/json"})
            with opener.open(request, timeout=120) as response:
                return json.load(response)
    else:
        from local_hf_generation import LocalHF

        model = LocalHF("candidate", model_path, raw.tokenizer, threads, checkpoint=checkpoint)
        name = model.name
        checkpoint_step = model.checkpoint_step

        def generate(payload):
            return model.request("/api/generate", payload)

    if direct_patch:
        rows = evaluate_direct(raw, generate, name, options, direct_data, terminal_schema, rollouts, sampling_seed,
                               rollout_log)
    elif workflow:
        rows = evaluate_workflow(raw, generate, name, options, workflow_turns, failure_details)
    else:
        rows = evaluate_history(raw, generate, name, options)
    report = {"model": ollama_model or str(model_path), "checkpoint_step": checkpoint_step,
              "cpu_only_requested": cpu_only,
              "cases": len(rows), "stage_passes": {
        stage: sum(row["stages"][stage]["passed"] for row in rows)
        for stage in rows[0]["stages"]}, "details": rows}
    if direct_patch:
        report["terminal_schema"] = terminal_schema
    if workflow:
        report["workflow_turns"] = workflow_turns
        report["failure_details"] = failure_details
    if rollouts > 1:
        draws = [draw for row in rows for draw in row["stages"]["direct_edit"]["draws"]]
        report.update({"rollouts_per_case": rollouts, "temperature": temperature,
                       "sampling_seed": sampling_seed,
                       "sampling_options": options,
                       "passing_draws": sum(draw["passed"] for draw in draws), "total_draws": len(draws)})
    if direct_data:
        groups = {}
        for row in rows:
            groups.setdefault(row["group"], []).append(row["stages"]["direct_edit"]["passed"])
        report["paired_cases"] = sum(len(outcomes) == 2 for outcomes in groups.values())
        report["pairs_correct"] = sum(len(outcomes) == 2 and all(outcomes) for outcomes in groups.values())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Local Hugging Face model or tokenizer directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--context", type=int, default=1536)
    parser.add_argument("--checkpoint", type=Path, help="Evaluate a saved supervised training step of the base model")
    parser.add_argument("--ollama-model", help="Evaluate a local Ollama model using the supplied tokenizer directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--direct-patch", action="store_true", help="Give the model the source and grade a direct edit without tools")
    mode.add_argument("--workflow", action="store_true", help="Execute each predicted tool call in a restricted repair episode")
    parser.add_argument("--workflow-turns", type=int, default=7)
    parser.add_argument("--failure-details", action="store_true", help="Return the visible input and observed register value on failure")
    parser.add_argument("--direct-data", type=Path, help="Use a counterfactual repair dataset in direct-patch mode")
    parser.add_argument("--terminal-schema", action="store_true",
                        help="Include the terminal tool definition used to train direct patches")
    parser.add_argument("--rollouts", type=int, default=1, help="Draw several direct edit proposals per case")
    parser.add_argument("--rollout-log", type=Path, help="Write incremental JSONL results for direct edits")
    parser.add_argument("--temperature", type=float, default=0, help="Sampling temperature for Ollama direct edits")
    parser.add_argument("--cpu-only", action="store_true",
                        help="Disable Ollama GPU offload. Local Transformers always uses CPU.")
    parser.add_argument("--sampling-seed", type=int, default=229654, help="Seed for the first sampled edit")
    args = parser.parse_args()
    if args.output.exists() or min(args.threads, args.rollouts, args.context, args.workflow_turns) < 1:
        parser.error("Use a new output file and positive thread count.")
    if args.checkpoint and args.ollama_model:
        parser.error("An Ollama model cannot use a local Hugging Face checkpoint.")
    if args.failure_details and not args.workflow:
        parser.error("--failure-details requires --workflow.")
    if (args.direct_data or args.terminal_schema or args.rollout_log) and not args.direct_patch:
        parser.error("--direct-data, --terminal-schema, and --rollout-log require --direct-patch.")
    if args.rollout_log and (args.rollout_log.exists() or args.rollout_log.resolve() == args.output.resolve()):
        parser.error("Use a new rollout log path distinct from the final report.")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("Temperature must be finite and nonnegative.")
    if args.sampling_seed < 0:
        parser.error("The sampling seed must be nonnegative.")
    if args.rollouts > 1 and args.temperature == 0:
        parser.error("Multiple rollouts require a positive sampling temperature.")
    if args.temperature and not (args.direct_patch and args.ollama_model):
        parser.error("Sampling requires direct-patch mode with Ollama.")
    with (args.rollout_log.open("x", encoding="utf-8") if args.rollout_log else nullcontext()) as log:
        report = evaluate(args.model, args.threads, args.checkpoint, args.ollama_model, args.direct_patch,
                          args.direct_data, args.terminal_schema, args.rollouts, args.temperature, args.cpu_only,
                          args.sampling_seed, args.context, log, args.workflow, args.workflow_turns, args.failure_details)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps({key: val for key, val in report.items() if key != "details"}))


if __name__ == "__main__":
    main()
