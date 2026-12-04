"""Check native prompt lengths, tool routing, and exact answers after a receipt."""

import argparse
import json
import shlex
from pathlib import Path
from urllib.request import Request, urlopen

from transformers import AutoTokenizer

from native_responses_training import NativeTrainingPrompt


TOOL = {"type": "function", "name": "exec_command",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}
PATCH = {"type": "custom", "name": "apply_patch", "format": {"type": "text"}}


def wire_messages(messages):
    call_count = 0
    for message in messages:
        if message.get("tool_calls"):
            call, = message["tool_calls"]
            function = call["function"]
            call_count += 1
            if function["name"] == "apply_patch":
                yield {"type": "custom_tool_call", "name": "apply_patch", "call_id": f"call_{call_count}",
                       "input": function["arguments"]["patch"]}
                continue
            argv = call["function"]["arguments"]["argv"]
            cmd = "exec --" + "".join(" '" + value.replace("'", "'\\''") + "'" for value in argv)
            yield {"type": "function_call", "name": "exec_command", "call_id": f"call_{call_count}",
                   "arguments": json.dumps({"cmd": cmd}, ensure_ascii=False)}
        elif message["role"] == "tool":
            content = message["content"]
            if message.get("name") == "apply_patch":
                yield {"type": "custom_tool_call_output", "call_id": f"call_{call_count}", "output": content}
                continue
            exit_status = "0"
            if content.startswith("[exit code ") and "\n" in content:
                status, _, content = content.partition("\n")
                exit_status = status.removeprefix("[exit code ").removesuffix("]")
            yield {"type": "function_call_output", "call_id": f"call_{call_count}",
                   "output": f"Process exited with code {exit_status}\nFinal output:\n{content}"}
        else:
            yield {"type": "message", "role": message["role"], "content": message["content"]}


def evaluate(url, renderer, row):
    messages = row["messages"]
    if "wire_stage" in row:
        target_index = len(messages) - 1
    else:
        target_index = next(index for index in range(1, len(messages))
                            if messages[index - 1]["role"] == "tool" and messages[index]["role"] == "assistant"
                            and messages[index].get("train", True))
    prefix = messages[:target_index]
    target = messages[target_index]
    offer_patch = any(tool["function"]["name"] == "apply_patch" for tool in row.get("tools", []))
    payload = {"model": "ouroboros-0.4.0", "tools": [TOOL, PATCH] if offer_patch else [TOOL],
               "input": list(wire_messages(prefix)),
               "max_output_tokens": 160 if offer_patch else 80}
    data = json.dumps(payload, ensure_ascii=False).encode()
    with urlopen(Request(url, data, {"Content-Type": "application/json"}), timeout=75) as handle:
        response = json.load(handle)
    expected_tokens = len(renderer.prefix(prefix, True, offer_patch=offer_patch))
    count_matches = response["usage"]["input_tokens"] == expected_tokens
    item, = response["output"]
    called = item["type"] in {"function_call", "custom_tool_call"}
    need_call = bool(target.get("tool_calls"))
    if item["type"] == "custom_tool_call":
        actual = {"name": item["name"], "patch": item["input"]}
    elif called:
        actual = shlex.split(json.loads(item["arguments"])["cmd"])
    else:
        actual = item["content"][0]["text"].strip()
    if need_call:
        function = target["tool_calls"][0]["function"]
        expected = ({"name": "apply_patch", "patch": function["arguments"]["patch"]}
                    if function["name"] == "apply_patch" else ["exec", "--", *function["arguments"]["argv"]])
    else:
        expected = target["content"]
    return {"case": row["source"], **({"wire_stage": row["wire_stage"]} if "wire_stage" in row else {}),
            "count_matches": count_matches, "tokens": response["usage"]["input_tokens"],
            "expected_tokens": expected_tokens, "route_correct": called == need_call,
            "exact": count_matches and actual == expected, "actual": actual, "expected": expected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    renderer = NativeTrainingPrompt(AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True))
    url = args.base_url.rstrip("/") + "/responses"
    with args.cases.open(encoding="utf-8") as source, args.output.open("x", encoding="utf-8") as report:
        for line in source:
            result = evaluate(url, renderer, json.loads(line))
            print(result["case"], result["count_matches"], result["route_correct"], result["exact"], flush=True)
            report.write(json.dumps(result, ensure_ascii=False) + "\n")
            report.flush()


if __name__ == "__main__":
    main()
