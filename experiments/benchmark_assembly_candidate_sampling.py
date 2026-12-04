"""Sample patches from recorded Codex repair prompts and grade each in isolation."""

import argparse
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from benchmark_codex_native_repair import build_case, verify_patch
from benchmark_codex_ollama import native_patch_in_scope, native_source
from benchmark_codex_session import native_repair_kind, single_file_read
from benchmark_native_repair import repairs
from grounded_repair_curriculum import run
from local_codex_gpu import ollama_gpu_model, ollama_request
from local_responses_gateway import PATCH_TOOL_NAME, RawQwen, completed_commands
from probe_codex_local import command_argv


def captured_prompts(wire):
    seen = set()
    for line in wire.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["scenario"] != "native_repair_ordered_witness_variant" or not row["calls"]:
            continue
        kind = native_repair_kind(row["scenario"], row["seed"])
        if kind in seen:
            continue
        commands = completed_commands(row["request"]["input"])
        if len(commands) != 2:
            continue
        ((check, _), failure, diagnostic), ((read, _), status, source) = commands
        if (command_argv(check) != ["python3", "-B", "check.py"] or failure != "10" or status != "0"
                or "Expected rax=" not in diagnostic or not single_file_read(read, native_source(kind))):
            continue
        first = row["calls"][0]
        payload = first["input"]
        if first["path"] != "/api/generate" or not payload.get("raw") or not payload["prompt"].endswith("</think>\n\n"):
            continue
        seen.add(kind)
        yield kind, source, payload, row["request"]


def verify_candidate(case, captured_source, patch):
    if not native_patch_in_scope(patch, case.name):
        return {"phase": "scope", "exit": None}
    with TemporaryDirectory(prefix="ouroboros-assembly-candidate-") as directory:
        root = Path(directory)
        source, prefix, broken, _, _ = build_case(case, root, "CANDIDATE-PASS")
        if source.read_text(encoding="utf-8").rstrip("\n") != captured_source.rstrip("\n"):
            raise ValueError(f"The recorded source for {case.name} differs from its current fixture.")
        try:
            run(root, ["apply_patch", patch])
        except RuntimeError as error:
            return {"phase": "apply", "exit": None, "cause": str(error)}
        result, instruction = verify_patch(case, source, prefix, broken)
        return {**result, "line": instruction}


def sample(request, case, source, payload, samples, report):
    evaluated = {}
    for draw in range(samples):
        started = monotonic()
        temperature = (0, 0.3, 0.3, 0.55, 0.55, 0.75)[draw % 6]
        options = {**payload["options"], "temperature": temperature, "seed": 1901 + draw}
        generated = request("/api/generate", {**payload, "options": options})
        calls = RawQwen.message(generated, (PATCH_TOOL_NAME,))["tool_calls"]
        patch = calls[0]["function"]["arguments"].get("patch") if len(calls) == 1 else None
        result = {"phase": "proposal", "exit": None}
        if isinstance(patch, str):
            if patch not in evaluated:
                evaluated[patch] = verify_candidate(case, source, patch)
            result = evaluated[patch]
        row = {"case": case.name, "draw": draw, "temperature": temperature, "proposal": patch,
               "result": result, "passed": (result["phase"], result["exit"]) == ("test", 0),
               "seconds": round(monotonic() - started, 3)}
        report.write(json.dumps(row, ensure_ascii=False) + "\n")
        report.flush()
        print(case.name, draw, result["phase"], result["exit"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wire", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=6, choices=range(1, 13))
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    args = parser.parse_args()
    examples = list(captured_prompts(args.wire))
    models = {payload["model"] for _, _, payload, _ in examples}
    contexts = {payload["options"]["num_ctx"] for _, _, payload, _ in examples}
    if len(models) != 1 or len(contexts) != 1:
        parser.error("The trace must contain eligible repair prompts from one model and context size.")
    cases = {case.name: case for case in repairs()}
    request = partial(ollama_request, args.ollama_url)
    with args.output.open("x", encoding="utf-8") as report, ollama_gpu_model(
            args.ollama_url, models.pop(), contexts.pop()):
        for kind, source, payload, _ in examples:
            sample(request, cases[kind], source, payload, args.samples, report)


if __name__ == "__main__":
    main()
