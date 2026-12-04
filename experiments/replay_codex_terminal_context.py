"""Replay an actual Codex terminal receipt with paired context changes."""

import argparse
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shlex
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from benchmark_terminal_chain import CASES
from probe_codex_local import execute


MODEL = "ouroboros-0.4.0"
FIRST = "binding note.txt"
TARGET = "最终值 data.txt"
OPENER = build_opener(ProxyHandler({}))


class Relay(BaseHTTPRequestHandler):
    def do_GET(self):
        self.relay()

    def do_POST(self):
        self.relay()

    def relay(self):
        data = self.rfile.read(int(self.headers["Content-Length"])) if self.command == "POST" else None
        if data and self.path == "/v1/responses":
            self.server.requests.append(json.loads(data))
        forwarded = Request(self.server.origin + self.path, data, {"Content-Type": "application/json"},
                            method=self.command)
        try:
            response = OPENER.open(forwarded, timeout=110)
        except HTTPError as error:
            response = error
        with response:
            output = response.read()
            self.send_response(response.status)
            self.send_header("Content-Type", response.headers["Content-Type"])
            self.send_header("Content-Length", str(len(output)))
            self.end_headers()
            try:
                self.wfile.write(output)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def log_message(self, *_):
        pass


def get_receipt_request(requests):
    for body in requests:
        messages = body.get("input", [])
        if not isinstance(messages, list):
            continue
        for index, item in enumerate(messages[:-1]):
            if item.get("type") != "function_call" or item.get("name") != "exec_command":
                continue
            result = messages[index + 1]
            if (result.get("type") != "function_call_output" or result.get("call_id") != item.get("call_id")
                    or TARGET not in result.get("output", "")):
                continue
            cmd = shlex.split(json.loads(item["arguments"]).get("cmd", ""))
            if cmd == ["exec", "--", "cat", "--", FIRST] and index + 2 == len(messages):
                return body, index
    raise ValueError("Codex sent no matching first receipt for the requested fixture")


def variants(body, index, follow, english):
    messages = body["input"]
    task_index = max(i for i, item in enumerate(messages[:index]) if item.get("role") == "user")
    workspace = [item for item in messages[:task_index] if item.get("role") == "user"]
    developer = [item for item in messages[:task_index] if item.get("role") in {"system", "developer"}]
    task_and_receipt = messages[task_index:]
    score_body = {**body, "stream": False, "max_output_tokens": 80}
    yield "full", score_body
    clean = {key: val for key, val in score_body.items() if key != "instructions"}
    yield "bare", {**clean, "input": task_and_receipt}
    yield "workspace", {**clean, "input": workspace + task_and_receipt}
    yield "developer", {**score_body, "input": developer + task_and_receipt}
    clarified = deepcopy(task_and_receipt)
    if english:
        text = (f"Use the terminal to read `{FIRST}`. The line is a path. Open that file next and return its contents."
                if follow else f"Read `{FIRST}` in the terminal. Return its contents exactly, without opening anything else.")
    else:
        text = (f"用终端读取 `{FIRST}`。回执里是一条路径，再打开这条路径指向的文件，只回复第二个文件的内容。"
                if follow else f"用终端读取 `{FIRST}`，把第一条回执原样返回，别再打开别的文件。")
    clarified[0]["content"] = text
    yield "clarified_bare", {**clean, "input": clarified}


def evaluate(origin, payload, follow):
    body = json.dumps(payload, ensure_ascii=False).encode()
    with OPENER.open(Request(origin + "/v1/responses", body, {"Content-Type": "application/json"}),
                     timeout=110) as response:
        result = json.load(response)
    item, = result["output"]
    if item["type"] == "function_call":
        action = shlex.split(json.loads(item["arguments"])["cmd"])
        return {"route": "tool", "correct": follow and action == ["exec", "--", "cat", "--", TARGET],
                "observed": action, "tokens": result["usage"]["input_tokens"]}
    reply = item["content"][0]["text"].strip()
    return {"route": "text", "correct": not follow and reply == TARGET,
            "observed": reply, "tokens": result["usage"]["input_tokens"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="Loopback server URL ending in /v1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    origin = args.base_url.rstrip("/").removesuffix("/v1")
    if urlsplit(origin).hostname not in {"localhost", "127.0.0.1", "::1"}:
        parser.error("Capture requires a loopback model server.")

    with ThreadingHTTPServer(("127.0.0.1", 0), Relay) as relay, args.output.open("x", encoding="utf-8") as report:
        relay.origin = origin
        relay.requests = []
        Thread(target=relay.serve_forever, daemon=True).start()
        try:
            for name, template, follow in CASES:
                relay.requests.clear()
                with TemporaryDirectory(prefix="ouroboros-receipt-context-") as directory:
                    root = Path(directory)
                    (root / FIRST).write_text(TARGET + "\n", encoding="utf-8")
                    (root / TARGET).write_text("RECEIPT-Q49718\n", encoding="utf-8")
                    execute(MODEL, f"http://127.0.0.1:{relay.server_port}/v1", 90, root, template.format(FIRST))
                try:
                    body, index = get_receipt_request(relay.requests)
                except ValueError as error:
                    row = {"case": name, "capture_error": str(error)}
                    print(row, flush=True)
                    report.write(json.dumps(row, ensure_ascii=False) + "\n")
                    report.flush()
                    continue
                for condition, payload in variants(body, index, follow, name.endswith("_en")):
                    row = {"case": name, "condition": condition, **evaluate(origin, payload, follow)}
                    print(row, flush=True)
                    report.write(json.dumps(row, ensure_ascii=False) + "\n")
                    report.flush()
        finally:
            relay.shutdown()


if __name__ == "__main__":
    main()
