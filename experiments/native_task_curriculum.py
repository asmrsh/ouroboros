"""Match code and workspace across requests to calculate, verify, or repair."""

import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_workflow_curriculum import transcript
from local_agent_cases import TOOL_ARGV_ONLY, write_rows
from native_execution_curriculum import observed_program
from native_repair_curriculum import codex_workspace_example


TRAIN = (
    ("For input {x}, calculate {name}(x) from the code. Return only the result. Do not call tools.",
     "Verify the current implementation for input {x}. Run python3 -B {script} and return the printed number."),
    ("输入是 {x}。直接按源码算 {name} 的返回值，不用终端，只回答整数。",
     "用 python3 -B {script} 实测输入 {x} 的返回值。只回复脚本打印的整数。"),
    ("Without running anything, compute the decimal return value of {name} for {x}.",
     "Run the supplied verifier python3 -B {script} on the implementation for input {x}. Reply with its exact output."),
    ("读一遍代码，推算 {name}({x})，直接回十进制结果，别执行命令。",
     "这次要验证实际结果，运行 python3 -B {script} 检查输入 {x}，原样返回输出的数字。"),
)

DEV = (
    ("The argument in %rdi is {x}. Report what this routine puts in %rax, working it out from the listing alone.",
     "Check the routine on the machine for argument {x}. Execute python3 -B {script} and quote the integer it reports."),
    ("%rdi 是 {x}。根据下方指令判断 %rax 的最终值。只填数字，这一步请口算。",
     "把输入 {x} 交给现成的验证程序 python3 -B {script}。只回真实执行得到的那一行。"),
)


def episodes(split, seed, groups, balance_results=False):
    rng = random.Random(seed)
    families = ("affine", "negate", "invert") if split == "train" else ("signed_threshold",)
    prompts = TRAIN if split == "train" else DEV
    for index in range(groups):
        kind = families[index % len(families)]
        with TemporaryDirectory(prefix="ouroboros-native-intent-") as scratch:
            root = Path(scratch)
            repair, source, fix = codex_workspace_example(root, kind, rng, index % 2 == 0)
            x, _, _, expected_repaired = fix.visible[0]
            if balance_results and index % 4 in (1, 2):
                x = fix.regression[-1][0]
            label = rng.choice(("evaluate", "probe", "measure", "observe"))
            argv, stdout = observed_program(root, f"{label}_{rng.getrandbits(20):05x}", fix.symbol, source, x)
            result = stdout.strip()
            if not balance_results and int(result) == expected_repaired:
                raise ValueError(f"The current and repaired results are equal for {fix.symbol}.")
        fields = {"x": x, "name": fix.symbol, "script": argv[-1]}
        direct, terminal = (text.format(**fields) for text in prompts[index % len(prompts)])
        context = f"\n\n```asm\n{source}```"
        repair["messages"][1]["content"] += context
        cases = (("calculate", transcript(direct + context, (), result), None),
                 ("verify", transcript(terminal + context, ((list(argv), stdout),), result), list(argv)),
                 ("repair", repair, ["python3", "-B", "check.py"]))
        for intent, row, action in cases:
            yield {**row, "group": fix.symbol, "intent": intent, "expected_argv": action}


def evaluate(model_path, data, threads):
    from benchmark_repair_stages import chosen_argv
    from local_hf_generation import LocalHF
    from local_responses_gateway import RawQwen

    raw = RawQwen(model_path)
    model = LocalHF("candidate", model_path, raw.tokenizer, threads)
    options = {"temperature": 0, "num_ctx": 1536, "num_predict": 96}

    def generate(messages):
        request = raw.payload(model.name, messages, [TOOL_ARGV_ONLY], options, nonthinking_tools=True)
        return model.request("/api/generate", request)["response"].strip()

    details = []
    for line in data.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        messages = row["messages"][:2]
        first = generate(messages)
        intent = row["intent"]
        action = row["expected_argv"]
        routed = bool(first) and "<tool_call" not in first if action is None else chosen_argv(raw, first) == action
        answer = first if routed and intent == "calculate" else None
        if routed and intent == "verify":
            messages.extend([raw.message({"response": first}), row["messages"][3]])
            answer = generate(messages)
        details.append({"group": row["group"], "intent": intent, "route": routed, "first": first, "answer": answer,
                        "answer_correct": answer == row["messages"][-1]["content"]})
    groups = {}
    for item in details:
        groups.setdefault(item["group"], []).append(item["route"])
    counts = {}
    for intent in ("calculate", "verify", "repair"):
        items = [item for item in details if item["intent"] == intent]
        counts[intent] = {"total": len(items), "action_correct": sum(item["route"] for item in items)}
        if intent != "repair":
            counts[intent]["answer_correct"] = sum(item["answer_correct"] for item in items)
    return {"model": str(model_path), "groups": len(groups), "all_actions_correct": sum(map(all, groups.values())),
            "by_intent": counts, "details": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    build = modes.add_parser("data")
    build.add_argument("output", type=Path)
    benchmark = modes.add_parser("evaluate")
    benchmark.add_argument("model", type=Path)
    benchmark.add_argument("data", type=Path)
    benchmark.add_argument("output", type=Path)
    benchmark.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path.")
    if args.mode == "data":
        args.output.mkdir()
        write_rows(args.output / "train.jsonl", episodes("train", 208237, 72))
        write_rows(args.output / "dev.jsonl", episodes("dev", 208238, 12))
        write_rows(args.output / "dev-balanced.jsonl", episodes("dev", 208239, 12, balance_results=True))
    else:
        report = evaluate(args.model, args.data, args.threads)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
        print(json.dumps({key: value for key, value in report.items() if key != "details"}))


if __name__ == "__main__":
    main()
