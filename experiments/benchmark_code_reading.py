"""Measure fresh terminal reads, recovery, and answer accuracy in the native model."""

import argparse
import json
from pathlib import Path
import shlex
import socket
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
import time
from urllib.request import ProxyHandler, Request, build_opener


HTTP = build_opener(ProxyHandler({}))
TOOLS = [{"type": "function", "name": "exec_command", "parameters": {
    "type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"],
}}]


def post(url, history):
    payload = json.dumps({"input": history, "tools": TOOLS, "max_output_tokens": 96}).encode()
    req = Request(url + "/responses", data=payload, headers={"Content-Type": "application/json"})
    with HTTP.open(req, timeout=60) as response:
        item, = json.load(response)["output"]
    return item


def returned(call, status, text):
    return {"type": "function_call_output", "call_id": call["call_id"],
            "output": f"Process exited with code {status}\nFinal output:\n{text}"}


def run_python(root, argv):
    # Mount only the OS tools and the generated fixture, with resource limits
    # and a separate network. Capture into bounded files rather than pipes.
    command = [
        "prlimit", "--as=536870912", "--cpu=3", "--fsize=16384", "--",
        "bwrap", "--unshare-all", "--die-with-parent", "--cap-drop", "ALL",
        "--clearenv", "--setenv", "PATH", "/usr/bin", "--ro-bind", "/usr", "/usr",
        "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib", "/lib64",
        "--dev", "/dev", "--ro-bind", root, "/workspace", "--chdir", "/workspace",
        "/usr/bin/python3", "-I", "-B", "-c", argv[-1],
    ]
    with TemporaryFile() as out, TemporaryFile() as err:
        try:
            execution = subprocess.run(command, stdout=out, stderr=err, timeout=5)
        except subprocess.TimeoutExpired:
            return 124, "Python execution timed out."
        with (out if execution.returncode == 0 else err) as output:
            output.seek(0)
            return execution.returncode, output.read(4096).decode(errors="replace")


def evaluate(url, row):
    history = row["messages"][:3]
    seen = []
    successful = set()
    executed_answer = False
    answer = ""
    with TemporaryDirectory(prefix="ouroboros-code-reading-eval-") as directory:
        root = Path(directory)
        for path, contents in row["files"].items():
            (root / path).write_text(contents, encoding="utf-8")
        if row["source"] == "code_reading_retry":
            argv = row["messages"][3]["tool_calls"][0]["function"]["arguments"]["argv"]
            failed = subprocess.run(argv, cwd=root, capture_output=True, text=True, timeout=5)
            assert failed.returncode != 0
            command = "exec -- " + " ".join(f"'{value}'" for value in argv)
            call = {"type": "function_call", "name": "exec_command", "call_id": "seeded_failure",
                    "arguments": json.dumps({"cmd": command})}
            history = [*history, call, returned(call, failed.returncode, failed.stderr)]
        for _ in range(7 if row.get("execution") else 5):
            item = post(url, history)
            if item["type"] == "message":
                answer = item["content"][0]["text"].strip()
                break
            if item["type"] != "function_call" or item["name"] != "exec_command":
                raise ValueError(item)
            argv = shlex.split(json.loads(item["arguments"])["cmd"])
            seen.append(argv)
            if len(argv) == 5 and argv[:4] == ["exec", "--", "cat", "--"] and argv[4] in row["files"]:
                executed = subprocess.run(argv[2:], cwd=root, capture_output=True, text=True, timeout=5)
                assert executed.returncode == 0, executed.stderr
                successful.add(argv[4])
                result = returned(item, 0, executed.stdout)
            elif (row.get("execution") and len(argv) == 7
                  and argv[:6] == ["exec", "--", "python3", "-I", "-B", "-c"]
                  and len(argv[-1]) <= 1024):
                status, text = run_python(root, argv)
                executed_answer |= (status == 0 and text.strip() == row["expected_answer"]
                                    and successful == row["files"].keys())
                result = returned(item, status, text)
            else:
                result = returned(item, 1, "This command did not match a fixture file.")
            history.extend([item, result])
    correct = answer == row["expected_answer"]
    all_read = successful == row["files"].keys()
    repeats = len(seen) - len({tuple(argv) for argv in seen})
    grounded = executed_answer if row.get("execution") else all_read
    return {"case_id": row["case_id"], "source": row["source"], "expected": row["expected_answer"],
            "answer": answer, "correct": correct, "reads": sorted(successful), "all_read": all_read,
            "executed_answer": executed_answer, "repeats": repeats, "commands": seen,
            "passed": correct and grounded and repeats == 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("cases", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.cases.read_text(encoding="utf-8").splitlines()]
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}/v1"
    with subprocess.Popen([args.binary.resolve(), "--serve-only", "--serve", str(port),
                           "--transformer-weights", args.weights.resolve()], stdout=subprocess.DEVNULL) as server:
        try:
            for _ in range(80):
                try:
                    with HTTP.open(url + "/models", timeout=1):
                        break
                except OSError:
                    if server.poll() is not None:
                        raise RuntimeError(f"Native server exited {server.returncode}")
                    time.sleep(0.1)
            else:
                raise RuntimeError("Native server did not open its listener")
            for row in rows:
                print(json.dumps(evaluate(url, row), ensure_ascii=False), flush=True)
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    main()
