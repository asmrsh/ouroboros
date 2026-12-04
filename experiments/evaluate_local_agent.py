"""Check local Ollama dialogue grounding and terminal use on held-out fixtures."""

import argparse
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import ProxyHandler, Request, build_opener

from local_agent_cases import DAYS, EVAL_LABELS, SYSTEM, TOOL
from local_responses_gateway import RawQwen


def cases(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class Ollama:
    def __init__(self, base_url, model, tokenizer=None, continue_tools=False, nonthinking_tools=False):
        self.url = base_url.rstrip("/")
        self.model = model
        self.raw = RawQwen(tokenizer) if tokenizer else None
        self.continue_tools = continue_tools
        self.nonthinking_tools = nonthinking_tools
        self.http = build_opener(ProxyHandler({}))

    def chat(self, messages, tools=None):
        options = {"temperature": 0, "num_ctx": 4096, "num_predict": 160, "num_thread": 4}
        data = {
            "model": self.model, "messages": messages, "think": False, "stream": False,
            "options": options,
        }
        if tools is not None:
            data["tools"] = tools
        path = "/api/chat"
        if self.raw:
            path = "/api/generate"
            data = self.raw.payload(self.model, messages, tools, options, continue_tools=self.continue_tools,
                                    nonthinking_tools=self.nonthinking_tools)
        request = Request(self.url + path, data=json.dumps(data, ensure_ascii=False).encode(),
                          headers={"Content-Type": "application/json"})
        with self.http.open(request, timeout=90) as response:
            generated = json.load(response)
        return self.raw.message(generated) if self.raw else generated["message"]


def validate_terminal(client, task, directory):
    path = Path(directory, task["filename"])
    path.write_text(task["content"])
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task["prompt"]}]
    decision = client.chat(messages, [TOOL])
    calls = decision.get("tool_calls", [])
    if len(calls) != 1:
        return {"tool_executed": False, "matched": False, "answer": decision.get("content", "")}
    function = calls[0].get("function", {})
    arguments = function.get("arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            arguments = {}
    command = arguments.get("cmd", "") if isinstance(arguments, dict) else ""
    # Always execute the local fixture command after the model independently selects it.
    # No other model-generated text reaches the shell.
    valid = (function.get("name") == "exec_command" and isinstance(command, str)
             and command.strip() == task["command"])
    if not valid:
        return {"tool_executed": False, "matched": False, "command": command}
    executed = subprocess.run(task["command"], shell=True, cwd=directory, check=True,
                              capture_output=True, text=True, timeout=5)
    assert executed.stdout.strip() == task["expected"]
    messages.extend((decision, {"role": "tool", "tool_name": "exec_command", "content": executed.stdout}))
    answer = client.chat(messages, [TOOL]).get("content", "").strip()
    return {"tool_executed": True, "matched": answer == task["expected"], "answer": answer}


def validate_dialogue(client, case):
    system, first, _, followup, ideal = case["messages"]
    messages = [system, first]
    initial = client.chat(messages)
    answer = client.chat([*messages, initial, followup]).get("content", "").strip()
    expected = ideal["content"]
    return {"matched": matches_facts(answer, expected), "answer": answer, "expected": expected}


def matches_facts(answer, expected):
    name = next(label for label in EVAL_LABELS if label in expected)
    day = next((label for label in DAYS if label in expected), None)
    if day:
        normalized = re.sub(r"星期|礼拜", "周", answer)
        facts = day in normalized and all(other not in normalized for other in DAYS if other != day)
    else:
        count = re.search(r"\b(\d+) drafts?", expected)[1]
        facts = bool(re.search(rf"(?<!\d){count}(?!\d)", answer))
    return name in answer and facts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--qwen-template", type=Path)
    parser.add_argument("--continue-tools", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.output.exists() or (args.limit is not None and args.limit < 1):
        parser.error("Use a new report path and a positive limit.")
    model = Ollama(args.base_url, args.model, args.qwen_template, args.continue_tools)
    terminal = cases(args.cases / "terminal_eval.jsonl")[:args.limit]
    dialogue = cases(args.cases / "dialogue_eval.jsonl")[:args.limit]
    with TemporaryDirectory(prefix="ouroboros-agent-eval-") as workspace:
        terminal_results = [validate_terminal(model, task, workspace) for task in terminal]
    dialogue_results = [validate_dialogue(model, task) for task in dialogue]
    print(f"{args.model}: terminal execution {sum(row['tool_executed'] for row in terminal_results)}/{len(terminal)}, "
          f"terminal exact {sum(row['matched'] for row in terminal_results)}/{len(terminal)}, "
          f"dialogue facts {sum(row['matched'] for row in dialogue_results)}/{len(dialogue)}")
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump({"model": args.model, "terminal": terminal_results, "dialogue": dialogue_results},
                  handle, ensure_ascii=False, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
