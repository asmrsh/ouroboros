"""Create supervised terminal repairs from training-only Ouroboros functions."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_workflow_curriculum import transcript
from benchmark_trainer_repair import Repair, grade, prompt, repairs, run_checks, verified_source
from benchmark_trainer_workflow import TrainerWorkflow
from local_agent_cases import SYSTEM, TOOL_ARGV_ONLY, write_rows
from python_repair_examples import pipeline_patch_examples
from repair_episode_rewards import CHECK


def training_repairs():
    return (
        Repair("pretrain_code.py", "text_documents", "len(document.encode())", "len(document)",
               "Validate the UTF-8 byte size of each text field; return valid records as bytes.",
               "import json\nMAX_BYTES = 5\n",
               "import json\nfrom io import StringIO\n"
               "class Input:\n"
               "    text = ''\n"
               "    def open(self, **kwargs): return StringIO(self.text)\n"
               "path = Input()\n"
               "def read(value):\n"
               "    path.text = json.dumps({'text': value})\n"
               "    try: return list(text_documents(path))\n"
               "    except ValueError: return None\n"
               "assert read('雪山') is None\n",
               "assert read('abcdé') is None\n"
               "assert read('雪ab') == [(path, '雪ab'.encode())]\n"
               "assert read('abcde') == [(path, b'abcde')]\n"
               "assert read(None) is None\n"),
        Repair("pretrain_code.py", "library_documents", "path.stat().st_size <= MAX_BYTES",
               "path.stat().st_size < MAX_BYTES",
               "Include regular nonempty source files up to and including the byte limit.",
               "SUFFIXES = {'.py'}\nMAX_BYTES = 5\n",
               "from tempfile import TemporaryDirectory\nfrom pathlib import Path\n"
               "with TemporaryDirectory() as directory:\n"
               "    root = Path(directory)\n"
               "    path = root / 'limit.py'\n"
               "    path.write_bytes(b'12345')\n"
               "    assert list(library_documents(root)) == [(path, b'12345')]\n",
               "    for name, data in [('empty.py', b''), ('large.py', b'123456'), ('doc.txt', b'x')]:\n"
               "        (root / name).write_bytes(data)\n"
               "    (root / 'short.py').write_bytes(b'x')\n"
               "    assert [item[0].name for item in library_documents(root)] == ['limit.py', 'short.py']\n"),
        Repair("train_local_agent_layerwise.py", "assistant_start_rows", "labels[position - 1] < 0",
               "labels[position - 1] >= 0",
               "Find the first supervised row of each consecutive assistant span, after masking prompt tokens.",
               "", "assert assistant_start_rows([-100, 12, 13, -100, 15]) == [0, 2]\n",
               "assert assistant_start_rows([-100, -100, 1, -100, 2, 3, -100, 4, 5]) == [0, 1, 3]\n"
               "assert assistant_start_rows([-100, 0, 0]) == [0]\n"),
        Repair("local_agent_cases.py", "command_as_argv", "if prefer_direct:", "if not prefer_direct:",
               "Use a direct argv for canonical literal commands only when the caller opts in. Preserve shell fallback.",
               "import shlex\n", "assert command_as_argv('cat trace.py', True) == ['cat', 'trace.py']\n",
               "assert command_as_argv('cat trace.py') == ['bash', '-c', 'cat trace.py']\n"
               "assert command_as_argv('cat   trace.py', True) == ['bash', '-c', 'cat   trace.py']\n"
               "assert command_as_argv('head -n 2 trace.py', True) == ['head', '-n', '2', 'trace.py']\n"),
        Repair("benchmark_code_semantics.py", "normalize_completion", "[0].strip()", "[-1].strip()",
               "Grade only the first line of the model completion and trim surrounding whitespace.",
               "", "assert normalize_completion(' 42  \\nextra') == '42'\n",
               "assert normalize_completion(' \\n99') == ''\n"
               "assert normalize_completion('  code  ') == 'code'\n"
               "assert normalize_completion('one\\ntwo\\nthree') == 'one'\n"),
        Repair("reinforce_hf_repairs.py", "stop_tokens", "stop[-1]", "stop[0]",
               "Validate the final stop token as the assistant terminator and keep the original EOS first, deduplicated.",
               "", "class Tokenizer:\n"
               "    eos_token_id = 4\n"
               "    def convert_tokens_to_ids(self, token): return 8\n"
               "    def convert_ids_to_tokens(self, index): return {4: '<eos>', 8: '<|im_end|>'}[index]\n"
               "def stops(tokenizer):\n"
               "    try: return stop_tokens(tokenizer)\n"
               "    except ValueError: return None\n"
               "assert stops(Tokenizer()) == [4, 8]\n",
               "tokenizer = Tokenizer()\n"
               "tokenizer.eos_token_id = 8\n"
               "assert stops(tokenizer) == [8]\n"
               "tokenizer.eos_token_id = -1\n"
               "assert stops(tokenizer) is None\n"),
    )


def terminal_demonstration(case, broken, line, replacement, path, read, prompt):
    with TemporaryDirectory(prefix="ouroboros-trainer-demonstration-") as scratch:
        world = TrainerWorkflow(Path(scratch), case, broken, path)
        edit = ["sed", "-i", f"{line}c\\{replacement.strip()}", path]
        commands = [(command, world.command(command)) for command in (CHECK, read, edit, CHECK)]
        world.final = commands[-1][1].strip()
        if not world.result()["reported_marker"]:
            raise ValueError(f"Unverified trainer repair demonstration: {case.function}")
        row = transcript(prompt, commands, world.final)
        return {**row, "tools": [TOOL_ARGV_ONLY], "source_file": case.file, "source_function": case.function}


def demonstrations():
    heldout = {(case.file, case.function) for case in repairs()}
    for case in training_repairs():
        if (case.file, case.function) in heldout:
            raise ValueError(f"Training repair overlaps a held-out function: {case.function}")
        correct, broken = verified_source(case)
        changes = [(number, line) for number, (line, old) in enumerate(
            zip(correct.splitlines(), broken.splitlines(), strict=True), 1) if line != old]
        (line, replacement), = changes
        for prefix in ("experiments", "workbench/trainers", "src/model", "local tools", "sandbox/code"):
            path = f"{prefix}/{case.file}"
            prompts = (
                f"Please fix {case.function} in {path}. {case.contract} Start by running check.py; return its success marker.",
                f"{path} 里的 {case.function} 有个错误。{case.contract} 请先复现，再改源码并重跑测试，只回复成功标记。",
            )
            for read, prompt in zip((["nl", "-ba", "--", path], ["nl", "-ba", path]), prompts, strict=True):
                yield terminal_demonstration(case, broken, line, replacement, path, read, prompt)


def pipeline_demonstrations(count):
    for index, (family, case, broken, line, replacement) in enumerate(pipeline_patch_examples(count, 233067)):
        path = f"experiments/{family.removeprefix('pipeline_')}_{case.function.removeprefix('process_')}.py"
        if index % 2:
            task = (f"请运行 python3 -B check.py 复现失败，再读 {path}，修复其中的 {case.function}。"
                    f"{case.contract} 改完重跑检查，只回复成功标记。")
        else:
            task = (f"Fix {case.function} in {path}. {case.contract} Reproduce with python3 -B check.py, "
                    "read and edit the source, rerun the check, and copy its success marker.")
        row = terminal_demonstration(case, broken, line, replacement, path, ["nl", "-ba", "--", path], task)
        yield {**row, "family": family}


def verified_patch_examples():
    alternate = {
        "text_documents": "len(document.encode()) // 2",
        "library_documents": "path.stat().st_size < MAX_BYTES - 1",
        "assistant_start_rows": "labels[position - 1] > 0",
        "command_as_argv": "if False and prefer_direct:",
        "normalize_completion": "[0].lstrip()",
        "stop_tokens": "stop[len(stop) - 2]",
    }
    heldout = {(case.file, case.function) for case in repairs()}
    for original in training_repairs():
        if (original.file, original.function) in heldout:
            raise ValueError(f"Training repair overlaps a held-out function: {original.function}")
        for case in (original, replace(original, broken=alternate[original.function])):
            correct, broken = verified_source(case)
            failure = run_checks(case, broken)
            if failure["exit"] != 1 or "AssertionError" not in failure["diagnostic"]:
                raise ValueError(f"The training mutation did not reproduce the failure: {case.function}")
            for layout in ("", "# Trainer routine\n", "# Extracted for a failing regression\n\n",
                           "# Python source\n# Training pipeline\n\n"):
                source = layout + broken
                ((line, replacement),) = ((index, fixed) for index, (faulty, fixed) in enumerate(
                    zip(source.splitlines(), (layout + correct).splitlines(), strict=True), 1) if faulty != fixed)
                answer = json.dumps({"line": line, "replacement": replacement.strip()}, ensure_ascii=False)
                if not grade(case, source, answer)["passed"]:
                    raise ValueError(f"Generated patch failed independent tests: {case.function}:{line}")
                yield case, source, line, replacement


def direct_demonstrations():
    for case, source, line, replacement in verified_patch_examples():
        answer = json.dumps({"line": line, "replacement": replacement.strip()}, ensure_ascii=False)
        for known_line in (None, line):
            yield {"messages": [{"role": "system", "content": SYSTEM},
                                {"role": "user", "content": prompt(case, source, known_line)},
                                {"role": "assistant", "content": answer}],
                   "source_file": case.file, "source_function": case.function,
                   "given_line": known_line is not None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--direct", action="store_true", help="Generate direct patch examples with and without the faulty line")
    mode.add_argument("--pipeline-workflows", type=int, help="Generate this many terminal workflows for pipeline-shaped code")
    args = parser.parse_args()
    if args.output.exists() or (args.pipeline_workflows is not None and args.pipeline_workflows < 1):
        parser.error("Use a new dataset path and a positive example count.")
    if args.pipeline_workflows:
        rows = list(pipeline_demonstrations(args.pipeline_workflows))
    else:
        rows = list(direct_demonstrations() if args.direct else demonstrations())
    write_rows(args.output, rows)
    functions = {(row["source_file"], row["source_function"]) for row in rows}
    print(f"Verified {len(rows)} {'direct patches' if args.direct else 'terminal traces'} on {len(functions)} training functions.")


if __name__ == "__main__":
    main()
