"""Build verified Python reading and tool-stopping examples for Open Responses."""

import argparse
import json
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory


SYSTEM = Path(__file__).with_name("local_agent_instructions.md").read_text(encoding="utf-8").strip()
DIRECTORIES = "The skill roots r0 and r2 refer to installed skills. Workspace paths are relative to the working directory."


def call(path, *, train=True):
    return terminal_call(["cat", "--", path], train=train)


def terminal_call(argv, *, train=True):
    return {"role": "assistant", "content": "", "train": train, "tool_calls": [
        {"type": "function", "function": {"name": "exec_command", "arguments": {"argv": argv}}}
    ]}


def receipt(root, path, *, success=True):
    read = subprocess.run(["cat", "--", path], cwd=root, capture_output=True, text=True, timeout=5)
    if (read.returncode == 0) != success:
        raise ValueError(f"Unexpected read outcome for {path}")
    content = read.stdout if success else f"[exit code {read.returncode}]\n{read.stderr}"
    return {"role": "tool", "content": content}


def case(index, kind, seed, held_out=False, execution=False, alternate_policy=False):
    rng = random.Random(seed)
    values = rng.sample(range(3, 90), 4)
    argument = values[:3] if kind in {"value", "retry"} else values
    if held_out:
        body = "sum(values[1:]) - values[0]" if kind in {"value", "retry"} else "max(values) - min(values)"
    else:
        body = ("sum(values) // len(values)", "sum(values) - min(values)", "max(values) + values[-1]")[index % 3]
    function = ("reduce_bins", "count_units", "adjust_inventory", "measure_stock", "pack_order")[index % 5]
    label = rng.randrange(0x100000, 0xFFFFFF)
    code_path = f"{'inventory' if held_out else 'module'}_{label:x}.py"
    policy_path = f"rules_{label:x}.txt"
    source = f"def {function}(values):\n    return {body}\n"
    if alternate_policy:
        policy = f"{function} must return the sum of all entries minus the number of entries.\n"
        policy_expression = f"sum({argument!r}) - len({argument!r})"
        required = sum(argument) - len(argument)
    else:
        policy = f"{function} must return twice the sum of every entry in values.\n"
        policy_expression = f"2 * sum({argument!r})"
        required = 2 * sum(argument)
    namespace = {}
    # Compile only the source constructed above. The fixtures contain no input or external imports.
    exec(compile(source, code_path, "exec"), namespace)
    actual = namespace[function](argument)
    files = {code_path: source}
    zh = index % 2 == 1
    if kind == "diagnose":
        files[policy_path] = policy
        prompt = (
            f"用终端读取 `{code_path}` 和 `{policy_path}`。对于 {argument}，只写实际值和规则要求的值，用逗号隔开。"
            if zh else f"Read `{code_path}` and `{policy_path}` using the terminal. For {argument}, report "
            "the actual value and the value the rule requires. Reply with the two integers separated by a comma."
        )
        answer = f"{actual}, {required}"
    else:
        prompt = (
            f"用终端读取 `{code_path}`，然后只写 {function}({argument}) 的返回值。"
            if zh else f"Read `{code_path}` using the terminal. What does {function}({argument}) return? "
            "Reply with just the integer."
        )
        answer = str(actual)
    if execution:
        verification = ("读完后，用终端运行 Python 核对数值。" if zh else
                        "After reading the files, use Python in the terminal to verify the values.")
        prompt += " " + verification
    messages = [{"role": "system", "content": SYSTEM}, {"role": "system", "content": DIRECTORIES},
                {"role": "user", "content": prompt}]
    with TemporaryDirectory(prefix="ouroboros-code-reading-") as directory:
        root = Path(directory)
        for path, content in files.items():
            (root / path).write_text(content, encoding="utf-8")
        if kind == "retry":
            wrong = "r0/" + code_path
            messages.extend([call(wrong, train=False), receipt(root, wrong, success=False)])
        messages.extend([call(code_path), receipt(root, code_path)])
        if kind == "diagnose":
            followup = call(policy_path)
            followup["rejected"] = call(code_path)
            messages.extend([followup, receipt(root, policy_path)])
        if execution:
            invocation = f"import runpy; print(runpy.run_path({code_path!r})[{function!r}]({argument!r})"
            if kind == "diagnose":
                invocation += f", {policy_expression}, sep=', '"
            argv = ["python3", "-I", "-B", "-c", invocation + ")"]
            output = subprocess.check_output(argv, cwd=root, env={"PATH": "/usr/bin:/bin"}, text=True, timeout=5)
            if output.strip() != answer:
                raise ValueError(f"Execution contradicted the reference for {code_path}")
            run = terminal_call(argv)
            run["rejected"] = {"role": "assistant", "content": answer}
            messages.extend([run, {"role": "tool", "content": output}])
    messages.append({"role": "assistant", "content": answer, "rejected": call(code_path)})
    return {"source": f"code_reading_{kind}", "case_id": f"{kind}-{label:x}",
            "files": files, "expected_answer": answer, "messages": messages, "execution": execution}


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--execution", action="store_true", help="Verify values using a Python tool turn.")
    args = parser.parse_args()
    kinds = ("value", "diagnose", "retry")
    training = [case(i, kind, 110000 + i * 3 + j, execution=args.execution)
                for i in range(12) for j, kind in enumerate(kinds)]
    development = [case(i, kind, 312000 + i * 3 + j, held_out=True, execution=args.execution)
                   for i in range(2) for j, kind in enumerate(kinds)]
    evaluation = [case(i, kind, 678000 + i * 3 + j, held_out=True, execution=args.execution)
                  for i in range(2, 4) for j, kind in enumerate(kinds)]
    assert len({row["case_id"] for row in (*training, *development, *evaluation)}) == (
        len(training) + len(development) + len(evaluation))
    args.output.mkdir()
    write_rows(args.output / "train.jsonl", training)
    write_rows(args.output / "dev.jsonl", development)
    write_rows(args.output / "behavior.jsonl", evaluation)
    print(f"{len(training)} training, {len(development)} development, {len(evaluation)} behavior cases.")


if __name__ == "__main__":
    main()
