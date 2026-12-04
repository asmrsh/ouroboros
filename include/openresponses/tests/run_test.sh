#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -B - <<'PY'
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory(prefix="openresponses-test-") as tmp:
    echo = Path(tmp) / "echo"
    obj = echo.with_suffix(".o")
    subprocess.run(["as", "--fatal-warnings", "-I", "include", "examples/echo.s", "-o", obj], check=True)
    subprocess.run(["ld", "-o", echo, obj], check=True)
    archive = Path("build/libopenresponses.a")
    static_echo = echo.with_name("static-echo")
    if archive.is_file():
        subprocess.run(["as", "--fatal-warnings", "-I", "include", "--defsym",
                        "OPENRESPONSES_DECLARATIONS_ONLY=1", "examples/echo.s", "-o", obj], check=True)
        subprocess.run(["ld", "-o", static_echo, obj, archive], check=True)
        args = {"input": b'{"input":"linked with archive"}', "capture_output": True, "check": True}
        assert subprocess.run([echo, "tool"], **args).stdout == subprocess.run([static_echo, "tool"], **args).stdout

    def invoke(payload, tool=False):
        return subprocess.run([echo, *(["tool"] if tool else [])], input=payload, capture_output=True)

    for value in ("", 'a"b\\c\n\t\x01', "中文和🧪", "x" * 511):
        for ascii_only in (False, True):
            payload = json.dumps({"metadata": {"input": "nested"}, "input": value},
                                 ensure_ascii=ascii_only).encode()
            result = invoke(payload, tool=True)
            assert result.returncode == 0, (value, result.returncode)
            response = json.loads(result.stdout)
            assert response["object"] == "response" and response["status"] == "completed"
            assert response["model"] == "assembly-echo"
            call, message = response["output"]
            assert call["call_id"] == "call_1" and call["name"] == "echo"
            assert json.loads(call["arguments"]) == {"source": "stdin"}
            assert message["content"][0]["text"] == value
            assert response["usage"]["total_tokens"] == 0

    reply = json.loads(invoke(b'{"input":"plain"}').stdout)
    assert [item["type"] for item in reply["output"]] == ["message"]
    history = [
        {"id": "tool", "type": "function_call_output", "output": "ignored"},
        {"role": "user", "content": "earlier"},
        {"role": "assistant", "content": [{"type": "output_text", "text": "assistant"}]},
        {"content": [{"text": "你好 🧪", "type": "input_text"}, {"type": "input_image"}], "role": "user"},
    ]
    for value in (history, [{"role": "user", "content": "你好 🧪"}]):
        result = invoke(json.dumps({"input": value, "stream": True}, ensure_ascii=True).encode())
        assert result.returncode == 0 and json.loads(result.stdout)["output"][0]["content"][0]["text"] == "你好 🧪"
    for malformed in (b'{}', b'{"input":[]}', b'{"data":[{"input":"nested"}]}',
                      b'{"input":[{"role":"assistant","content":"not a user"}]}',
                      b'{"input":[{"role":"user","content":"old"},{"role":"user","content":[]}]}',
                      br'{"input":"\uD800"}', br'{"input":"\u0000"}', b'{"input":"unfinished',
                      json.dumps({"input": "x" * 512}).encode()):
        result = invoke(malformed)
        assert result.returncode == 1 and not result.stdout, malformed
print("Standalone Open Responses codec tests passed.")
PY
