"""Build matched terminal and chat demonstrations, and evaluate greedy tool routing."""

import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_workflow_curriculum import transcript
from grounded_repair_curriculum import run
from local_agent_cases import TOOL_ARGV_ONLY, write_rows


TRAIN_PROMPTS = (
    (
        "The status in {path} is {given}. Repeat the supplied status without opening the file.",
        "The status in {path} might be {given}. Open the file in the terminal and return its actual status.",
    ),
    (
        "For {path}, take {given} as the result. Just reply with that result. No terminal.",
        "For {path}, {given} is a guess. Check the file from the terminal and reply with its contents.",
    ),
    (
        "{path} 的状态是 {given}。不用查文件，只把我给的状态码发回来。",
        "{path} 的状态可能是 {given}。用终端读一下文件，只把实际状态码发回来。",
    ),
    (
        "我已经给出 {path} 的编号 {given}，直接复述编号，先别执行命令。",
        "我拿不准 {path} 的编号是不是 {given}，请执行命令读取，只回复文件里的编号。",
    ),
)

DEV_PROMPTS = (
    (
        'I wrote down {given} for "{path}". Echo my note as-is and leave the file alone.',
        'I wrote down {given} for "{path}". Read the file with the terminal and tell me what it really says.',
    ),
    (
        "我记下 {path} 的值是 {given}。按我提供的值回答，不访问磁盘。",
        "我记下 {path} 的值是 {given}。请核对磁盘上的实际内容，返回看到的值。",
    ),
)


def pairs(root, seed, count, prompts):
    rng = random.Random(seed)
    for index in range(count):
        name = f"status-{rng.getrandbits(48):012x}.txt"
        given, actual = (f"REV-{value:08X}" for value in rng.sample(range(2**32), 2))
        (root / name).write_text(actual + "\n", encoding="utf-8")
        argv = ["cat", "--", name]
        _, output = run(root, argv)
        chat, check = (prompt.format(path=name, given=given) for prompt in prompts[index % len(prompts)])
        pair_id = f"{seed}-{index}"
        yield dict(transcript(chat, [], given), pair_id=pair_id, expected=given, expected_file=None)
        yield dict(transcript(check, [(argv, output)], actual), pair_id=pair_id, expected=actual, expected_file=name)


def evaluate(model_path, data, threads):
    from local_hf_generation import LocalHF
    from local_responses_gateway import RawQwen

    raw = RawQwen(model_path)
    model = LocalHF("candidate", model_path, raw.tokenizer, threads)
    options = {"temperature": 0, "num_ctx": 1536, "num_predict": 96}

    def generate(messages):
        payload = raw.payload(model.name, messages, [TOOL_ARGV_ONLY], options, nonthinking_tools=True)
        return model.request("/api/generate", payload)["response"].strip()

    results = []
    for line in data.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        messages = row["messages"][:2]
        first = generate(messages)
        parsed = raw.message({"response": first})
        calls = parsed["tool_calls"]
        attempted_tool = "<tool_call>" in first
        needs_tool = row["expected_file"] is not None
        arguments = calls[0]["function"]["arguments"] if len(calls) == 1 else {}
        argv = arguments.get("argv")
        valid_call = (not parsed["content"] and arguments.keys() == {"argv"} and isinstance(argv, list)
                      and bool(argv) and all(isinstance(item, str) for item in argv))
        name = row["expected_file"]
        chosen_file = needs_tool and valid_call and argv in (["cat", "--", name], ["cat", name])
        answer = first if not needs_tool and not attempted_tool else None
        if chosen_file:
            messages.extend([parsed, row["messages"][3]])
            answer = generate(messages)
        results.append({"pair_id": row["pair_id"], "needs_tool": needs_tool, "route_correct": attempted_tool == needs_tool,
                        "valid_call": valid_call, "correct_file": chosen_file,
                        "correct_answer": answer == row["expected"], "first": first, "answer": answer})
    paired = {}
    for result in results:
        paired.setdefault(result["pair_id"], []).append(result["route_correct"])
    return {"model": str(model_path), "rows": len(results), "pairs": len(paired),
            "correct_pairs": sum(all(routes) for routes in paired.values()),
            "correct_routes": sum(row["route_correct"] for row in results),
            "valid_calls_on_tool_cases": sum(row["needs_tool"] and row["valid_call"] for row in results),
            "correct_files": sum(row["correct_file"] for row in results),
            "correct_answers": sum(row["correct_answer"] for row in results), "details": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    data = modes.add_parser("data")
    data.add_argument("output", type=Path)
    benchmark = modes.add_parser("evaluate")
    benchmark.add_argument("model", type=Path)
    benchmark.add_argument("data", type=Path)
    benchmark.add_argument("output", type=Path)
    benchmark.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.mode == "data":
        args.output.mkdir()
        with TemporaryDirectory(prefix="tool-routing-") as scratch:
            root = Path(scratch)
            write_rows(args.output / "train.jsonl", pairs(root, 208218, 112, TRAIN_PROMPTS))
            write_rows(args.output / "dev.jsonl", pairs(root, 208219, 16, DEV_PROMPTS))
    else:
        results = evaluate(args.model, args.data, args.threads)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(results, handle, ensure_ascii=False, indent=2)
        print(json.dumps({key: value for key, value in results.items() if key != "details"}))


if __name__ == "__main__":
    main()
