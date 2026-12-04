"""Separate choosing a Python edit location from writing its replacement line."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark_trainer_repair import grade, repairs
from benchmark_trainer_workflow import observed_edit_state, reference_edit_state
from local_agent_cases import TOOL_ARGV_ONLY, write_rows
from local_hf_generation import LocalHF
from local_responses_gateway import RawQwen
from python_repair_examples import pipeline_patch_examples
from trainer_repair_curriculum import verified_patch_examples


LOCATE = ("Based on the failed check and the numbered source, identify the one faulty line. "
          'For this step return only a JSON object with "file" and integer "line". Do not write the patch yet.')


def edit_request(location, source):
    line = location["line"]
    return {"role": "user", "content": (f"Write the corrected Python line for {location['file']} at line {line}. "
                                        f"The current line is `{source.splitlines()[line - 1].strip()}`. "
                                        "Return only the full replacement line, with no markdown or tool call.")}


def location_reply(location):
    return {"role": "assistant", "content": json.dumps(location, ensure_ascii=False)}


def read_location(reply, relative, source):
    try:
        value = json.loads(reply)
    except ValueError:
        return None
    if not isinstance(value, dict) or set(value) != {"file", "line"} or value["file"] != relative:
        return None
    line = value["line"]
    lines = source.splitlines()
    if type(line) is not int or not 2 <= line <= len(lines) or not lines[line - 1].startswith(" "):
        return None
    return value


def evaluate(backend, raw):
    options = {"temperature": 0, "num_ctx": 2048, "num_predict": 112}

    def ask(messages):
        request = raw.payload(backend.name, messages, [TOOL_ARGV_ONLY], options, nonthinking_tools=True)
        return backend.request("/api/generate", request)["response"].strip()

    for case in repairs():
        with TemporaryDirectory(prefix="ouroboros-split-edit-eval-") as directory:
            messages, relative, source, target, _ = reference_edit_state(case, Path(directory))
        context = [*messages, {"role": "user", "content": LOCATE}]
        first = ask(context)
        location = read_location(first, relative, source)
        row = {"function": case.function, "target": target, "location_reply": first, "location_valid": location is not None,
               "correct_location": bool(location and location["line"] == target)}
        for mode, selected in (("inferred", location), ("given_line", {"file": relative, "line": target})):
            if selected is None:
                row[mode] = {"attempted": False, "passed": False}
                continue
            replacement = ask([*context, location_reply(selected), edit_request(selected, source)])
            candidate = json.dumps({"line": selected["line"], "replacement": replacement}, ensure_ascii=False)
            row[mode] = {"attempted": True, "reply": replacement, **grade(case, source, candidate)}
        yield row


def demonstration(case, source, line, replacement, relative):
    with TemporaryDirectory(prefix="ouroboros-split-edit-training-") as directory:
        messages, relative = observed_edit_state(case, Path(directory), source, relative=relative)
    location = {"file": relative, "line": line}
    answer = replacement.strip()
    if not grade(case, source, json.dumps({"line": line, "replacement": answer}))["passed"]:
        raise ValueError(f"The split edit did not pass independent tests: {case.function}")
    return {"messages": [*messages, {"role": "user", "content": LOCATE}, location_reply(location),
                         edit_request(location, source), {"role": "assistant", "content": answer}],
            "tools": [TOOL_ARGV_ONLY], "source_file": case.file, "source_function": case.function}


def build(count):
    for case, source, line, replacement in verified_patch_examples():
        yield demonstration(case, source, line, replacement, f"experiments/{case.file}")
    for _, case, source, line, replacement in pipeline_patch_examples(count, 233098):
        yield demonstration(case, source, line, replacement, f"experiments/{case.function}.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    train = modes.add_parser("build")
    train.add_argument("output", type=Path)
    train.add_argument("--pipeline-count", type=int, default=48)
    test = modes.add_parser("evaluate")
    test.add_argument("model", type=Path)
    test.add_argument("output", type=Path)
    test.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file.")
    if args.mode == "build":
        if args.pipeline_count < 0:
            parser.error("The pipeline example count cannot be negative.")
        rows = list(build(args.pipeline_count))
        write_rows(args.output, rows)
        print(f"Verified {len(rows)} two-step edit demonstrations.")
    else:
        if args.threads < 1:
            parser.error("Use a positive CPU thread count.")
        raw = RawQwen(args.model)
        backend = LocalHF(str(args.model), args.model, raw.tokenizer, args.threads)
        with args.output.open("x", encoding="utf-8") as handle:
            for row in evaluate(backend, raw):
                print(json.dumps(row, ensure_ascii=False), file=handle, flush=True)
                print(row["function"], row["correct_location"], row["inferred"]["passed"], row["given_line"]["passed"], flush=True)


if __name__ == "__main__":
    main()
