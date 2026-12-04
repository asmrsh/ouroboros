"""Score a model's final answer after both reference tools have returned."""

import argparse
import json
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from grounded_lookup_curriculum import TOOL_LOOKUP
from local_agent_cases import TOOL_ARGV_ONLY
from local_responses_gateway import RawQwen


def evaluate(model, tokenizer, data, threads, cpu_only=False):
    raw = RawQwen(tokenizer)
    opener = build_opener(ProxyHandler({}))
    tools = [TOOL_ARGV_ONLY, TOOL_LOOKUP]
    options = {"temperature": 0, "num_ctx": 4096, "num_predict": 95, "num_thread": threads}
    if cpu_only:
        options["num_gpu"] = 0
    chosen = list(map(json.loads, (data / "chosen.jsonl").read_text(encoding="utf-8").splitlines()))
    evidence = list(map(json.loads, (data / "evidence.jsonl").read_text(encoding="utf-8").splitlines()))
    rows = []
    for example, truth in zip(chosen, evidence, strict=True):
        messages = example["messages"]
        observed = [message["content"].strip() for message in messages if message["role"] == "tool"]
        if observed != [truth["registry_value"], truth["file_value"]] or messages[-1]["content"] != truth["chosen_answer"]:
            raise ValueError("Reference tools and expected cross-tool answer disagree.")
        payload = raw.payload(model, messages[:-1], tools, options, nonthinking_tools=True)
        request = Request("http://127.0.0.1:11434/api/generate", data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        with opener.open(request, timeout=120) as response:
            reply = json.load(response)["response"].strip()
        rows.append({"passed": reply == truth["chosen_answer"], "kept_registry": observed[0] in reply,
                     "kept_file": observed[1] in reply, "newest_first": truth["newest_first"],
                     "expected": truth["chosen_answer"], "reply": reply})
    if not rows:
        raise ValueError("The held-out answer set is empty.")
    return {"model": model, "cases": len(rows), "cpu_only_requested": cpu_only,
            **{key: sum(row[key] for row in rows) for key in ("passed", "kept_registry", "kept_file")},
            "details": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--cpu-only", action="store_true", help="Disable Ollama GPU offload")
    args = parser.parse_args()
    if args.output.exists() or args.threads < 1:
        parser.error("Use a new output file and positive thread count.")
    report = evaluate(args.model, args.tokenizer, args.data, args.threads, args.cpu_only)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps({key: value for key, value in report.items() if key != "details"}))


if __name__ == "__main__":
    main()
