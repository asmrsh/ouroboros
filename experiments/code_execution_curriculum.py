"""Build paired code reasoning examples with results verified by Python."""

import argparse
import random
import subprocess
import sys
from pathlib import Path

from agent_workflow_curriculum import transcript
from local_agent_cases import SYSTEM, write_rows


TRAIN_KINDS = ("affine", "branch", "slice", "mask_and_add", "filter")
DEV_KINDS = ("reverse_index", "stateful_sum", "nested_branch")


def program(kind, rng):
    offset = rng.randrange(3, 13)
    numbers = rng.sample(range(2, 40), 8)
    if kind == "affine":
        return f"    return (x + {offset}) * 3 - 2", tuple(rng.sample(range(-9, 10), 2))
    if kind == "branch":
        return f"    if x > {offset}:\n        return x - {offset}\n    return {offset} + x", (offset + 3, offset - 1)
    if kind == "slice":
        return f"    numbers = {sorted(numbers)!r}\n    return sum(numbers[x:x + 3])", (0, 5)
    if kind == "mask_and_add":
        return f"    return ((x >> 1) & 7) ^ {offset}", (4, 14)
    if kind == "filter":
        return f"    numbers = {numbers!r}\n    return sum(n for n in numbers if n >= x)", (min(numbers), max(numbers))
    if kind == "reverse_index":
        return f"    items = {numbers!r}\n    return items[::-1][x]", (2, 3)
    if kind == "stateful_sum":
        return f"    total = {offset}\n    for index in range(x):\n        total = total * 2 - index\n    return total", (1, 4)
    return (f"    if x % 2:\n        if x > {offset}:\n            return x - 1\n        return x + 5\n"
            f"    return x - {offset}", (offset * 2 + 1, offset * 2))


def source_and_outputs(kind, rng, symbol):
    body, arguments = program(kind, rng)
    source = f"def {symbol}(x):\n{body}\n"
    outputs = []
    for value in arguments:
        invocation = source + f"\nprint({symbol}({value}))\n"
        command = ["python3", "-I", "-B", "-c", invocation]
        output = subprocess.check_output([sys.executable, *command[1:]], text=True, timeout=5)
        if str(int(output.strip())) != output.strip():
            raise ValueError("The execution did not return a canonical integer.")
        outputs.append((value, command, output))
    if outputs[0][2] == outputs[1][2]:
        raise ValueError(f"The inputs for {kind} produced the same result.")
    return source, outputs


def dialogues(kind, rng, index):
    name = f"compute_{rng.getrandbits(32):08x}"
    code, verified = source_and_outputs(kind, rng, name)
    for position, (value, argv, output) in enumerate(verified):
        prompt = (f"Read the Python code below. What does {name}({value}) return? Reply with just the integer.\n\n"
                  if index % 2 == 0 else f"阅读这段 Python。{name}({value}) 返回什么？只回整数。\n\n")
        prompt += f"```python\n{code}```"
        assistant = {"role": "assistant", "content": output.strip()}
        row = {"pair": name, "kind": kind, "variant": position, "messages": [
            {"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}, assistant]}
        yield row
        if index % 3 == 0:
            tool_instruction = ("Run this exact call in Python using the terminal. " if index % 2 == 0 else
                                "请用终端实际运行这次 Python 调用。")
            tool_case = transcript(tool_instruction + prompt, ((argv, output),), output.strip())
            yield {"pair": name, "kind": kind, "variant": position, **tool_case}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("train", "dev"), required=True)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.rounds < 1:
        parser.error("Use a new output and at least one round.")
    kinds = TRAIN_KINDS if args.split == "train" else DEV_KINDS
    rng = random.Random(args.seed)
    rows = [sample for kind in kinds for index in range(args.rounds) for sample in dialogues(kind, rng, index)]
    rng.shuffle(rows)
    write_rows(args.output, rows)
    print(f"Verified {len(rows)} {args.split} examples from {args.rounds * len(kinds)} paired programs.")


if __name__ == "__main__":
    main()
