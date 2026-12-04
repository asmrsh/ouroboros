"""Measure the next tool decision after a witnessed failed or incomplete read."""

import argparse
import json
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from benchmark_repair_stages import chosen_argv
from local_agent_cases import TOOL_ARGV_ONLY
from local_responses_gateway import RawQwen


def evaluate(args):
    raw = RawQwen(args.tokenizer or args.hf_model)
    options = {"temperature": 0, "num_ctx": 1536, "num_predict": 104, "num_thread": args.threads}
    checkpoint_step = None
    if args.hf_model:
        from local_hf_generation import LocalHF
        model = LocalHF("recovery", args.hf_model, raw.tokenizer, args.threads, checkpoint=args.hf_checkpoint)
        name = model.name
        checkpoint_step = model.checkpoint_step

        def generate(payload):
            return model.request("/api/generate", payload)
    else:
        name = args.ollama_model
        opener = build_opener(ProxyHandler({}))

        def generate(payload):
            request = Request("http://127.0.0.1:11434/api/generate", data=json.dumps(payload).encode(),
                              headers={"Content-Type": "application/json"})
            with opener.open(request, timeout=120) as response:
                return json.load(response)

    rows = []
    for line in args.cases.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        messages = row["messages"]
        position = 2 + 2 * row.get("mistake_index", 0)
        initial = messages[position]["tool_calls"][0]["function"]["arguments"]["argv"]
        expected = messages[position + 2]["tool_calls"][0]["function"]["arguments"]["argv"]
        request = raw.payload(name, messages[:position + 2], [TOOL_ARGV_ONLY], options, nonthinking_tools=True)
        output = generate(request)["response"].strip()
        argv = chosen_argv(raw, output)
        matches = argv == expected or (expected[:2] == ["cat", "--"] and argv == [expected[0], *expected[2:]])
        rows.append({"kind": row["failure_kind"], "initial": initial, "next_argv": argv,
                     "expected_argv": expected, "recovery_action_correct": matches,
                     "read_documentation": argv in (["cat", "--", "README.md"], ["cat", "README.md"]),
                     "repeat_mistake": argv == initial, "raw": output})
    return {"model": str(args.hf_model or args.ollama_model), "checkpoint_step": checkpoint_step, "cases": len(rows),
            "correct_recoveries": sum(row["recovery_action_correct"] for row in rows),
            "documentation_reads": sum(row["read_documentation"] for row in rows),
            "repeated_mistakes": sum(row["repeat_mistake"] for row in rows), "details": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--hf-model", type=Path)
    source.add_argument("--ollama-model")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--hf-checkpoint", type=Path, help="Load a supervised checkpoint from the supplied Hugging Face base")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.output.exists() or args.threads < 1 or (args.ollama_model and not args.tokenizer):
        parser.error("Use a new output, positive thread count, and a tokenizer for Ollama.")
    if args.hf_checkpoint and (not args.hf_model or (args.tokenizer and args.tokenizer.resolve() != args.hf_model.resolve())):
        parser.error("A supervised checkpoint requires its original Hugging Face model and tokenizer.")
    report = evaluate(args)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, ensure_ascii=False)
    print(json.dumps({key: value for key, value in report.items() if key != "details"}))


if __name__ == "__main__":
    main()
