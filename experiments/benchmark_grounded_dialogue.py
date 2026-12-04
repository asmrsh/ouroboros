"""Evaluate independent factual dialogue pairs while keeping content and format separate."""

import argparse
import json
from pathlib import Path

from evaluate_local_agent import Ollama
from local_agent_cases import SYSTEM
from dialogue_replay_curriculum import check_responses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = [json.loads(line) for line in args.cases.read_text(encoding="utf-8").splitlines()]
    if args.output.exists():
        parser.error("Use a new output file.")
    model = Ollama("http://127.0.0.1:11434", args.model, args.tokenizer)
    pairs = {}
    with args.output.open("x", encoding="utf-8") as handle:
        for case in cases:
            messages = [{"role": "system", "content": SYSTEM}]
            responses = []
            unexpected_tools = False
            for prompt in case["prompts"]:
                messages.append({"role": "user", "content": prompt})
                reply = model.chat(messages)
                unexpected_tools |= bool(reply.get("tool_calls"))
                messages.append(reply)
                responses.append(reply.get("content", "").strip())
            checks = check_responses(case, responses, unexpected_tools)
            row = {"case": case["name"], "pair": case["pair"], "model": args.model,
                   "prompts": case["prompts"], "responses": responses, **checks}
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            pairs.setdefault(case["pair"], []).append(checks["automatic_pass"])
            print(f"{case['name']}: content={checks['content_checks_pass']} "
                  f"format={checks['format_checks_pass']} nonempty={checks['all_turns_nonempty']} "
                  f"reply={responses[-1]!r}", flush=True)
    summary = {"model": args.model,
               "pairs": {name: {"variants": len(values), "passed": len(values) == 2 and all(values)}
                         for name, values in pairs.items()},
               "human_semantic_review_required": True}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
