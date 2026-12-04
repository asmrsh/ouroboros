"""Grade one-line repairs to Python functions from Ouroboros's own training pipeline."""

import argparse
import ast
from dataclasses import dataclass
import json
from pathlib import Path
from secrets import token_hex
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
from urllib.request import ProxyHandler, Request, build_opener

from local_agent_cases import QWEN_ASSISTANT_START, QWEN_EMPTY_THOUGHT, SYSTEM


@dataclass(frozen=True)
class Repair:
    file: str
    function: str
    old: str
    broken: str
    contract: str
    setup: str
    witness: str
    regression: str


def repairs():
    return (
        Repair("train_local_agent_layerwise.py", "training_units", "len(unit) != 2", "len(unit) < 2",
               "Group same-key training examples. Every named group must contain exactly two records; reject other sizes. "
               "Keep optimizer units in first-occurrence order. Ungrouped records are separate units.",
               "import json\n", "assert units([{'pair_group': 'x'}] * 3) is None\n",
               "assert units([{'pair_group': 'x'}]) is None\n"
               "assert units([{'pair_group': 'x'}, {}, {'pair_group': 'x'}]) == [[0, 2], [1]]\n"
               "assert units([{}, {}]) is None\n"
               "assert units([{'pair_group': ''}, {'pair_group': ''}]) is None\n"
               "assert units([{}, {}, {}], False) == [[0], [1], [2]]\n"),
        Repair("local_agent_cases.py", "prefill_tool_turns", "+ \"<tool_call>\")", "+ \"<tool_call>\", 1)",
               "Insert the empty reasoning prefix before every tool call immediately after an assistant boundary. "
               "Preserve ordinary text and tool calls that already have a reasoning prefix.",
               f"QWEN_ASSISTANT_START = {QWEN_ASSISTANT_START!r}\nQWEN_EMPTY_THOUGHT = {QWEN_EMPTY_THOUGHT!r}\n",
               "assert prefill_tool_turns(start + tool + start + tool) == wanted + wanted\n",
               "assert prefill_tool_turns(wanted + start + tool) == wanted + wanted\n"
               "assert prefill_tool_turns((start + tool) * 3) == wanted * 3\n"
               "assert prefill_tool_turns('quoted <tool_call>' + start + 'hello') == 'quoted <tool_call>' + start + 'hello'\n"
               "assert prefill_tool_turns(start + tool) == wanted\n"),
        Repair("sft_code_agent.py", "batch_indices", "yield order.pop()", "yield order.pop(0)",
               "For each group, yield its quota by consuming the last entry in its current shuffled order. "
               "Refill that order from the eligible indices only when it is empty. Keep any remainder for the next call.",
               "", "assert list(batch_indices(rng, [[4, 7]], [2], [[4, 7]])) == [7, 4]\n",
               "assert list(batch_indices(rng, [[4, 7], [9]], [3, 2], orders)) == [7, 4, 7, 9, 9]\n"
               "assert orders == [[4], []]\n"
               "assert list(batch_indices(rng, [[4, 7], [9]], [1, 0], orders)) == [4]\n"),
    )


SUPPORT = {
    "training_units": """\
from pathlib import Path
import json
from tempfile import TemporaryDirectory
def units(rows, paired=True):
    with TemporaryDirectory() as temp:
        path = Path(temp) / 'rows.jsonl'
        path.write_text(''.join(json.dumps(row) + '\\n' for row in rows))
        try:
            return training_units(path, len(rows), paired)
        except ValueError:
            return None
""",
    "prefill_tool_turns": """\
from candidate import QWEN_ASSISTANT_START as start, QWEN_EMPTY_THOUGHT
tool = '<tool_call>{}</tool_call>\\n'
wanted = start + QWEN_EMPTY_THOUGHT + tool
""",
    "batch_indices": """\
class FixedOrder:
    def sample(self, eligible, count):
        assert count == len(eligible)
        return list(eligible)
rng = FixedOrder()
orders = [[4, 7], []]
""",
}


def trainer_function(source, name):
    (node,) = (node for node in ast.parse(source).body
               if isinstance(node, ast.FunctionDef) and node.name == name)
    return node, ast.get_source_segment(source, node) + "\n"


def verified_source(case, *, full_source=False):
    path = Path(__file__).with_name(case.file)
    module = path.read_text(encoding="utf-8")
    node, text = trainer_function(module, case.function)
    if text.count(case.old) != 1:
        raise ValueError(f"The reference instruction changed in {case.file}:{case.function}.")
    broken = text.replace(case.old, case.broken, 1)
    if not full_source:
        return text, broken
    lines = module.splitlines(keepends=True)
    if not lines[node.end_lineno - 1].endswith("\n"):
        broken = broken.removesuffix("\n")
    lines[node.lineno - 1:node.end_lineno] = [broken]
    return module, "".join(lines)


def check_harness(case, marker, regression=False):
    checks = case.witness + (case.regression if regression else "")
    return f"from candidate import {case.function}\n{SUPPORT.get(case.function, '')}\n{checks}print({marker!r})\n"


def run_checks(case, source, regression=False):
    with TemporaryDirectory(prefix="ouroboros-trainer-patch-") as directory:
        root = Path(directory)
        (root / "candidate.py").write_text(case.setup + source, encoding="utf-8")
        marker = token_hex(16)
        (root / "checks.py").write_text(check_harness(case, marker, regression), encoding="utf-8")
        args = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
                "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
                "--symlink", "usr/lib64", "/lib64", "--ro-bind", directory, "/case",
                "--tmpfs", "/tmp", "--chdir", "/case", "/usr/bin/prlimit", "--as=268435456", "--cpu=2", "--fsize=8192",
                "--", "/usr/bin/python3", "-E", "-B", "-S", "checks.py"]
        with TemporaryFile() as output, TemporaryFile() as errors:
            try:
                result = subprocess.run(args, stdout=output, stderr=errors, timeout=5, check=False)
            except subprocess.TimeoutExpired:
                return {"passed": False, "exit": None, "diagnostic": "timeout"}
            output.seek(0)
            errors.seek(0)
            passed = result.returncode == 0 and output.read().strip() == marker.encode()
            diagnostic = errors.read().decode(errors="replace")[-800:]
        if result.returncode == 0 and not passed:
            diagnostic = "Regression checks did not complete."
        return {"passed": passed, "exit": result.returncode, "diagnostic": diagnostic}


def replace_line(source, line, replacement):
    lines = source.splitlines()
    if (type(line) is not int or not 2 <= line <= len(lines) or not lines[line - 1].startswith(" ")
            or not isinstance(replacement, str) or not 0 < len(replacement) <= 240
            or not replacement.isprintable() or not replacement.strip()):
        raise ValueError("Expected one printable, indented source line.")
    original_line = lines[line - 1]
    indent = original_line[:len(original_line) - len(original_line.lstrip())]
    lines[line - 1] = indent + replacement.strip()
    return "\n".join(lines) + "\n"


def grade(case, source, answer, *, regression=True):
    try:
        proposed = json.loads(answer)
        candidate = replace_line(source, proposed["line"], proposed["replacement"])
        compile(candidate, case.file, "exec")
    except (TypeError, ValueError, KeyError, SyntaxError) as error:
        return {"passed": False, "exit": None, "diagnostic": str(error)}
    return run_checks(case, candidate, regression=regression)


def prompt(case, source, known_line=None):
    listing = "\n".join(f"{number:2}  {line}" for number, line in enumerate(source.splitlines(), 1))
    location = f"\nThe faulty line is {known_line}." if known_line is not None else ""
    return (f"Repair one line in {case.file}:{case.function}. {case.contract}\n"
            f"This check currently fails: {case.witness.strip()}{location}\n{listing}\n"
            'Return JSON with an integer "line" and a string "replacement" containing the complete corrected line.')


def ask(opener, raw, model, text, threads, *, generate=None, token_limit=120,
        constrain=True, think=None, metrics=None, allowed_lines=None):
    schema = {"type": "object", "properties": {"line": {"type": "integer"}, "replacement": {"type": "string"}},
              "required": ["line", "replacement"], "additionalProperties": False}
    if allowed_lines is not None:
        schema["properties"]["line"]["enum"] = allowed_lines
        schema["properties"]["replacement"].update(minLength=1, maxLength=240, pattern=r"^[^\r\n]+$")
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    options = {"temperature": 0, "num_ctx": 2048, "num_predict": token_limit, "num_thread": threads, "num_gpu": 0}
    if raw:
        path = "generate"
        request = raw.payload(model, messages, [], options, nonthinking_tools=True)
    else:
        path = "chat"
        request = {"model": model, "messages": messages, "stream": False, "options": options}
        if think is not None:
            request["think"] = think
    if generate is not None:
        return generate(f"/api/{path}", request)["response"].strip()
    if constrain:
        request["format"] = schema
    payload = Request(f"http://127.0.0.1:11434/api/{path}", json.dumps(request).encode(),
                      {"Content-Type": "application/json"})
    with opener.open(payload, timeout=120) as response:
        result = json.load(response)
    if metrics is not None:
        metrics.update({key: result[key] for key in ("done_reason", "eval_count", "prompt_eval_count") if key in result})
    return (result["response"] if raw else result["message"]["content"]).strip()


def search_fragments(opener, model, case, source, threads, budget):
    from python_patch_generation import fragment_anchors, propose_fragment, rank_fragment_lines

    def propose(system, text, fields, tokens):
        payload = {
            "model": model, "stream": False, "think": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
            "format": {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False},
            "options": {"temperature": 0, "seed": 0, "num_ctx": 2048, "num_predict": tokens,
                        "num_thread": threads, "num_gpu": 0},
        }
        request = Request("http://127.0.0.1:11434/api/chat", json.dumps(payload).encode(),
                          {"Content-Type": "application/json"})
        with opener.open(request, timeout=120) as result:
            return json.load(result)["message"].get("content", "")

    anchors = fragment_anchors(source)
    task = f"Requirement: {case.contract}\nFailed test: {case.witness.strip()}"
    ranked, preferred = rank_fragment_lines(propose, task, source, anchors)
    order = list(dict.fromkeys([*preferred, *reversed(anchors)]))[:budget]
    attempts = []
    selected = None
    for line in order:
        raw, edit = propose_fragment(propose, task, source, line, anchors[line])
        proposal = json.dumps({"line": edit[0], "replacement": edit[1]}) if edit else None
        visible = grade(case, source, proposal, regression=False) if proposal else None
        attempts.append({"line": line, "reply": raw, "edit": edit, "visible": visible})
        if visible and visible["passed"]:
            selected = {"edit": edit, "independent": grade(case, source, proposal)}
            break
    return {"rank_reply": ranked, "preferred_lines": preferred, "attempts": attempts, "selected": selected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--model", help="Local Ollama model")
    models.add_argument("--hf-model", type=Path, help="Local Transformers export with its training tokenizer")
    parser.add_argument("--tokenizer", type=Path, help="Use this training tokenizer instead of Ollama's native template")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--unconstrained-json", action="store_true",
                        help="Ask for the same JSON reply without enforcing the decoding schema")
    parser.add_argument("--bounded-edit", action="store_true",
                        help="Constrain decoded edits to an indented source line and a single replacement line")
    parser.add_argument("--known-line", action="store_true",
                        help="Supply the faulty line number to measure generation with localization given")
    parser.add_argument("--search-fragments", type=int, metavar="LINES",
                        help="Try local model fragments at up to LINES locations, selecting only by the public test")
    parser.add_argument("--no-thinking", action="store_true", help="Request direct answers from Ollama chat")
    args = parser.parse_args()
    if args.output.exists() or min(args.threads, args.max_new_tokens) < 1 or (args.tokenizer and not args.model):
        parser.error("Use a new output path and positive threads. A separate tokenizer requires an Ollama model.")
    if args.bounded_edit and (not args.model or args.unconstrained_json):
        parser.error("--bounded-edit requires schema-constrained Ollama decoding.")
    if args.search_fragments is not None and (args.search_fragments < 1 or not args.model or args.tokenizer
                                               or args.known_line or args.unconstrained_json or args.bounded_edit):
        parser.error("--search-fragments needs a positive line budget, native Ollama chat and its default decoding.")
    raw = None
    generate = None
    opener = None
    model = str(args.hf_model) if args.hf_model is not None else args.model
    if args.tokenizer or args.hf_model:
        from local_responses_gateway import RawQwen

        raw = RawQwen(args.tokenizer or args.hf_model)
    if args.model:
        opener = build_opener(ProxyHandler({}))
    if args.hf_model:
        from local_hf_generation import LocalHF

        generate = LocalHF(model, args.hf_model, raw.tokenizer, args.threads).request
    with args.output.open("x", encoding="utf-8") as output:
        for case in repairs():
            source, broken = verified_source(case)
            witness = run_checks(case, broken)
            verified = run_checks(case, source, regression=True)
            if (witness["exit"] != 1 or "AssertionError" not in witness["diagnostic"] or not verified["passed"]):
                raise ValueError(f"Invalid repair fixture {case.function}: {witness}, {verified}")
            result = {"function": case.function, "file": case.file, "broken": witness, "reference": verified}
            if args.search_fragments:
                search = search_fragments(opener, model, case, broken, args.threads, args.search_fragments)
                selected = search["selected"]
                result.update({"model": model, "cpu_only_requested": True, "fragment_search": search,
                               "candidate": selected["independent"] if selected else {"passed": False}})
            elif model:
                known_line = None
                if args.known_line:
                    (known_line,) = [index for index, (correct, fault) in
                                     enumerate(zip(source.splitlines(), broken.splitlines(), strict=True), 1)
                                     if correct != fault]
                text = prompt(case, broken, known_line)
                metrics = {}
                allowed_lines = None
                if args.bounded_edit:
                    allowed_lines = [index for index, line in enumerate(broken.splitlines(), 1)
                                     if index >= 2 and line.startswith(" ")]
                answer = ask(opener, raw, model, text, args.threads, generate=generate,
                             token_limit=args.max_new_tokens, constrain=not args.unconstrained_json,
                             think=False if args.no_thinking else None, metrics=metrics, allowed_lines=allowed_lines)
                result.update({"model": model, "cpu_only_requested": True,
                               "format_constrained": generate is None and not args.unconstrained_json,
                               "edit_bounds_constrained": args.bounded_edit,
                               "known_line": known_line,
                               "generation": metrics, "completion_budget": args.max_new_tokens,
                               "prompt": text, "reply": answer,
                               "candidate": grade(case, broken, answer)})
            print(json.dumps(result, ensure_ascii=False), file=output, flush=True)
            print(case.function, result.get("candidate", verified)["passed"], flush=True)


if __name__ == "__main__":
    main()
