"""Evaluate whether a local model answers from held-out terminal output and dialogue."""

import argparse
import json
from pathlib import Path

from evaluate_local_agent import Ollama, cases


def grade_answer(reply, evidence):
    response = reply.get("content", "").strip()
    required = evidence.get("required_terms", [])
    forbidden = evidence.get("forbidden_terms", [])
    if required:
        passed = all(term in response for term in required) and not any(term in response for term in forbidden)
    else:
        passed = response == evidence["chosen_answer"]
    return {"case": evidence["case"], "reply": response, "expected": evidence["chosen_answer"],
            "passed": passed and not reply.get("tool_calls"), "requested_extra_tool": bool(reply.get("tool_calls"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    args = parser.parse_args()
    held_out = cases(args.cases / "chosen.jsonl")
    evidence = cases(args.cases / "evidence.jsonl")
    if not held_out or len(held_out) != len(evidence):
        parser.error("The fixture must include a complete history and evidence for every case.")
    client = Ollama(args.base_url, args.model, args.tokenizer, nonthinking_tools=True)
    with args.output.open("x", encoding="utf-8") as output:
        for sample, expected in zip(held_out, evidence):
            if sample["messages"][-1]["content"] != expected["chosen_answer"]:
                raise ValueError("The expected answer does not match the fixture.")
            message = client.chat(sample["messages"][:-1], sample.get("tools"))
            result = grade_answer(message, expected)
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
            print(f"{result['case']}: {'PASS' if result['passed'] else 'FAIL'} {result['reply']!r}", flush=True)


if __name__ == "__main__":
    main()
