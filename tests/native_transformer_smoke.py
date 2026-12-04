"""Exercise a running native Transformer server with an instruction checkpoint."""

import argparse
import json
import shlex
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def request(url, *, timeout=45, **options):
    body = json.dumps({"input": "Name a common fruit in one word.", **options}).encode()
    query = Request(url, body, {"Content-Type": "application/json"})
    with urlopen(query, timeout=timeout) as response:
        return response.read().decode()


def text(response):
    return response["output"][0]["content"][0]["text"]


def room_history(name):
    return [
        {"role": "user", "content": [{"type": "input_text", "text": f"The reading room is {name}."},
                                     {"type": "input_text", "text": "Keep the name unchanged."}]},
        {"role": "assistant", "content": [{"type": "output_text", "text": "Understood."}]},
        {"role": "developer", "content": "Use the conversation to answer."},
        {"role": "user", "content": "Which room was named?"},
    ]


def terminal_round_trip(url):
    path = "receipt note.txt"
    messages = [{"role": "user", "content": f"Read `{path}` with the terminal. Respond with exactly the line from the file."}]
    tools = [{"type": "function", "name": "exec_command",
              "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}]
    response = json.loads(request(url, input=messages, tools=tools))
    call, = response["output"]
    assert call["type"] == "function_call" and call["name"] == "exec_command"
    assert shlex.split(json.loads(call["arguments"])["cmd"]) == ["exec", "--", "cat", "--", path]
    truncated = json.loads(request(url, input=messages, tools=tools, max_output_tokens=1))
    assert truncated["status"] == "incomplete"
    assert truncated["incomplete_details"] == {"reason": "max_output_tokens"}
    assert truncated["output"][0]["type"] == "message"
    assert "invalid terminal tool call" in text(truncated) and "<tool_call>" not in text(truncated)
    partial_stream = request(url, input=messages, tools=tools, max_output_tokens=1, stream=True)
    events = [json.loads(line[6:]) for line in partial_stream.splitlines() if line.startswith("data: ")]
    assert events[-1]["type"] == "response.incomplete"
    assert events[-1]["response"]["output"][0]["type"] == "message"
    assert text(events[-1]["response"]) == text(truncated)
    assert "<tool_call>" not in partial_stream
    marker = "MAPLE-RECEIPT-8391"
    receipt = {"type": "function_call_output", "call_id": call["call_id"],
               "output": f"Process exited with code 0\nFinal output:\n{marker}\n"}
    continued = json.loads(request(url, input=[*messages, call, receipt], tools=tools))
    assert text(continued).strip() == marker
    unavailable = json.loads(request(url, input=messages, tools=tools, tool_choice="none"))
    assert all(item["type"] != "function_call" for item in unavailable["output"])
    receipt["call_id"] = "unmatched"
    try:
        request(url, input=[*messages, call, receipt], tools=tools)
    except HTTPError as error:
        assert error.code == 400
    else:
        raise AssertionError("An unmatched terminal receipt must not be accepted.")


def native_patch_round_trip(url):
    patch = "*** Begin Patch\n*** Update File: basket.txt\n@@\n-apples=2\n+apples=3\n*** End Patch"
    tool = {"type": "custom", "name": "apply_patch", "format": {"type": "text"}}
    frame = {"name": "apply_patch", "arguments": {"patch": patch}}
    prompt = f"Call apply_patch using this exact JSON and nothing else:\n<tool_call>\n{json.dumps(frame)}\n</tool_call>"
    options = dict(input=prompt, tools=[tool], tool_choice={"name": "apply_patch", "type": "custom"},
                   instructions="Use the apply_patch tool. Emit the JSON tool call exactly as instructed.",
                   max_output_tokens=100)
    for stream in (False, True):
        raw = request(url, stream=stream, **options)
        if stream:
            events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: ")]
            assert events[-1]["type"] == "response.completed"
            call, = events[-1]["response"]["output"]
            assert events[-2]["item"] == call
        else:
            call, = json.loads(raw)["output"]
        assert (call["type"], call["name"], call["input"]) == ("custom_tool_call", "apply_patch", patch)

    messages = [{"role": "user", "content": "What did apply_patch return? Copy the witness."}, call]
    receipt = {"type": "custom_tool_call_output", "call_id": call["call_id"],
               "output": "Exit code: 0\nOutput:\nPATCH-WITNESS-527389"}
    answer = json.loads(request(url, input=[*messages, receipt], tools=[tool], max_output_tokens=50))
    assert text(answer).strip() == "PATCH-WITNESS-527389"
    receipt["call_id"] = "unmatched"
    try:
        request(url, input=[*messages, receipt], tools=[tool])
    except HTTPError as error:
        assert error.code == 400
    else:
        raise AssertionError("An unmatched patch receipt must not be accepted.")


def long_code_response(url):
    options = {
        "input": "Write a Python program implementing a SQLite inventory tracker. Include create, add, "
                 "remove, list, and total commands, with type hints and a command-line interface. Output the program.",
        "max_output_tokens": 280,
    }
    response = json.loads(request(url, **options))
    size = len(text(response).encode())
    assert size > 512 and response["usage"]["output_tokens"] > 255, (size, response["usage"])
    stream = request(url, stream=True, **options)
    events = [json.loads(line[6:]) for line in stream.splitlines() if line.startswith("data: ")]
    assert [event["sequence_number"] for event in events] == list(range(len(events)))
    assert "".join(event["delta"] for event in events if event["type"] == "response.output_text.delta") == text(response)
    assert events[-1]["type"] == f"response.{response['status']}"
    streamed = events[-1]["response"]
    assert text(streamed) == text(response) and streamed["usage"] == response["usage"]
    assert streamed.get("incomplete_details") == response.get("incomplete_details")
    print(f"Long code response matched in JSON and SSE: {size} bytes, {response['usage']['output_tokens']} tokens.")


def large_request(url):
    # Codex can send large descriptors that this backend does not advertise.
    # They add to the HTTP body but should not take model context.
    response = json.loads(request(url, max_output_tokens=1, tools=[
        {"type": "function", "name": "fixture_unused", "description": "descriptor " * 13000,
         "parameters": {"type": "object", "properties": {}}},
    ]))
    assert response["usage"]["input_tokens"] < 128, response["usage"]
    # The decoded developer message crosses 32 KiB but fits the token window.
    prompt = " development documentation" * 1300
    response = json.loads(request(url, instructions=prompt, max_output_tokens=1, timeout=160))
    assert 32 * 1024 < len(prompt.encode()) < 64 * 1024
    assert 1300 < response["usage"]["input_tokens"] < 8192, response["usage"]

    for payload, expected in (
        ({"instructions": "x" * 65536}, "decoded text exceeds the per-message byte limit"),
        ({"input": " note" * 9000}, "prompt tokens exceed the model context limit"),
    ):
        try:
            request(url, max_output_tokens=1, **payload)
        except HTTPError as error:
            assert error.code == 400 and json.load(error)["error"] == expected
        else:
            raise AssertionError("An oversized decoded message or token context must be rejected.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="Native server URL ending in /v1")
    parser.add_argument("--long-output", action="store_true")
    parser.add_argument("--large-request", action="store_true")
    parser.add_argument("--custom-patch", action="store_true")
    args = parser.parse_args()
    url = args.base_url.rstrip("/") + "/responses"

    reply = json.loads(request(url))
    assert text(reply), "Requests without max_output_tokens must generate a reply."
    assert reply["usage"]["output_tokens"] > 0
    limited = json.loads(request(url, max_output_tokens=1))
    assert limited["usage"]["output_tokens"] == 1
    assert limited["status"] == limited["output"][0]["status"] == "incomplete"
    assert limited["incomplete_details"] == {"reason": "max_output_tokens"}
    limited_stream = request(url, max_output_tokens=1, stream=True)
    limited_events = [json.loads(line[6:]) for line in limited_stream.splitlines() if line.startswith("data: ")]
    assert limited_events[-1]["type"] == "response.incomplete"
    assert limited_events[-2]["item"]["status"] == "incomplete"
    assert text(limited_events[-1]["response"]) == text(limited)

    stream = request(url, stream=True)
    events = [json.loads(line[6:]) for line in stream.splitlines() if line.startswith("data: ")]
    assert [event["sequence_number"] for event in events] == list(range(len(events)))
    assert events[0]["type"] == "response.output_item.added"
    deltas = [event for event in events if event["type"] == "response.output_text.delta"]
    assert deltas and all(event["item_id"] == events[0]["item"]["id"] for event in deltas)
    assert events[-1]["type"] == "response.completed"
    assert "".join(event["delta"] for event in deltas) == text(events[-1]["response"]) == text(reply)
    for room in ("Birch Hall", "Maple Hall", "Birch Hall"):
        history = json.loads(request(url, input=room_history(room), instructions="Answer in one short line."))
        assert room in text(history), text(history)
        assert history["usage"]["input_tokens"] > reply["usage"]["input_tokens"]
    for bad_options in ({"max_output_tokens": 0}, {"input": "x" * 65536}):
        try:
            request(url, **bad_options)
        except HTTPError as error:
            assert error.code == 400
        else:
            raise AssertionError("An invalid generation limit or oversized message must be rejected.")
    terminal_round_trip(url)
    print("Native Transformer JSON, streaming, history, token limits, and terminal receipts passed.")
    if args.long_output:
        long_code_response(url)
    if args.large_request:
        large_request(url)
    if args.custom_patch:
        native_patch_round_trip(url)


if __name__ == "__main__":
    main()
