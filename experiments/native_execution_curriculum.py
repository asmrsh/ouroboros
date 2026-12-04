"""Create paired code-completion documents from verified native execution."""

import argparse
import random
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark_native_repair import Repair, execute
from local_agent_cases import write_rows


def observed_program(root, name, symbol, source, value):
    with TemporaryDirectory(prefix="ouroboros-calculation-build-") as directory:
        source_path = Path(directory) / "case.s"
        object_path = Path(directory) / "case.o"
        source_path.write_text(f".text\n{source}\n.text\n.globl _start\n_start:\n"
                               f"    movq ${value}, %rdi\n    call {symbol}\n"
                               "    movq %rax, %rdi\n    movq $60, %rax\n    syscall\n", encoding="utf-8")
        subprocess.run(["as", "--fatal-warnings", "-o", object_path, source_path], check=True, timeout=5)
        subprocess.run(["ld", "-z", "noexecstack", "-o", root / name, object_path], check=True, timeout=5)
    script = f"{name}.py"
    (root / script).write_text(
        "from pathlib import Path\nimport subprocess\n"
        "result = subprocess.run([str(Path(__file__).resolve().with_suffix(''))], timeout=3)\n"
        "if not 0 <= result.returncode < 128:\n    raise SystemExit('The program did not return an integer result.')\n"
        "print(result.returncode)\n", encoding="utf-8")
    argv = ("python3", "-B", script)
    observed = subprocess.check_output(argv, cwd=root, text=True, timeout=5)
    return argv, observed


def programs(split, seed, count):
    rng = random.Random(seed)
    for index in range(count):
        symbol = f"compute_{rng.getrandbits(32):08x}"
        offset = rng.randrange(1, 8)
        mask = rng.choice((3, 7, 15))
        scale = rng.randrange(2, 6)
        threshold = rng.randrange(2, 8)
        if split == "train":
            families = (
                ("add_mask", f"    addq ${offset}, %rax\n    andq ${mask}, %rax", lambda x: (x + offset) & mask),
                ("multiply_add", f"    imulq ${scale}, %rax\n    addq ${offset}, %rax", lambda x: x * scale + offset),
                ("shift_toggle", f"    shrq $1, %rax\n    xorq ${offset}, %rax", lambda x: (x >> 1) ^ offset),
                ("threshold_scale", f"    cmpq ${threshold}, %rdi\n    setae %al\n    movzbq %al, %rax\n"
                 f"    imulq ${scale}, %rax", lambda x: scale * int(x >= threshold)),
            )
        else:
            scaled_mask = max(mask, 7)
            families = (
                ("mask_add", f"    andq ${mask}, %rax\n    addq ${offset}, %rax", lambda x: (x & mask) + offset),
                ("multiply_mask", f"    imulq ${scale}, %rax\n    andq ${scaled_mask}, %rax",
                 lambda x: (x * scale) & scaled_mask),
                ("toggle_shift", f"    xorq ${offset}, %rax\n    shrq $1, %rax", lambda x: (x ^ offset) >> 1),
                ("bound_offset", f"    cmpq ${threshold}, %rdi\n    setb %al\n    movzbq %al, %rax\n"
                 f"    addq ${offset}, %rax", lambda x: int(x < threshold) + offset),
            )
        name, body, expected = families[index % len(families)]
        inputs = list(range(16))
        rng.shuffle(inputs)
        first = inputs[0]
        second = next(value for value in inputs[1:] if expected(value) != expected(first))
        cases = [(first, expected(first)), (second, expected(second))]
        rng.shuffle(cases)
        source = f"{symbol}:\n    movq %rdi, %rax\n{body}\n    ret\n"
        vectors = tuple((value, 0, 0, result) for value, result in cases)
        verified = execute(Repair(name, symbol, "", "", "", "", vectors, ()), source)
        if (verified["phase"], verified["exit"]) != ("test", 0):
            raise RuntimeError(f"Cannot verify {symbol}: {verified}")
        yield name, symbol, source, cases


def completion_cases(seed, repetitions):
    for name, symbol, source, (left, right) in programs("dev", seed, repetitions * 4):
        for (value, answer), (_, alternative) in ((left, right), (right, left)):
            yield {"kind": name, "pair": symbol,
                   "prompt": f".text\n{source}\n# assert {symbol}({value}) ==",
                   "expected": str(answer), "alternative": str(alternative)}


def documents(split, seed, count):
    for name, symbol, source, cases in programs(split, seed, count):
        tests = "\n".join(f"# assert {symbol}({value}) == {answer}" for value, answer in cases)
        yield {"text": f".text\n{source}\n{tests}\n", "kind": name}


def integer_preference_rows(renderer, instructions, suite, seed, count):
    for index, (family, symbol, source, cases) in enumerate(programs(suite, seed, count)):
        for case, ((value, expected), (_, other_answer)) in enumerate((cases, cases[::-1])):
            if (index + case) % 2:
                question = (f"With %rdi set to {value}, what is the return value? "
                            "Reply with a decimal integer only. Do not use tools.")
            else:
                question = f"若 %rdi 的值是 {value}，这个函数返回多少？只回十进制整数。本轮不使用工具。"
            messages = [
                {"role": "system", "content": instructions},
                {"role": "user", "content": f"{question}\n\n```asm\n{source}```"},
            ]
            prefix = renderer.payload("qwen3", messages, None, {}, nonthinking_tools=True)["prompt"]
            example = {"rendered_prefix": prefix, "offers_tools": False}
            yield (
                {**example, "continuation": str(expected)},
                {**example, "continuation": str(other_answer)},
                {"case": f"{symbol}:{value}", "source_function": symbol, "source_file": "native_fixture",
                 "scope": "verified_input_value", "family": family, "input": value, "expected": expected,
                 "other_answer": other_answer},
            )


def write_integer_preferences(args):
    from local_responses_gateway import RawQwen

    renderer = RawQwen(args.tokenizer)
    instructions = args.instructions_file.read_text(encoding="utf-8").strip()
    shape_train = args.train_programs // 2
    rows = [
        *integer_preference_rows(renderer, instructions, "train", 782093, shape_train),
        *integer_preference_rows(renderer, instructions, "dev", 782094, args.train_programs - shape_train),
    ]
    validation = list(integer_preference_rows(renderer, instructions, "dev", 782095, args.dev_programs))
    args.output.mkdir()
    for split, batch in (("train", rows), ("dev", validation)):
        directory = args.output / split
        directory.mkdir()
        for _, _, evidence in batch:
            evidence["split"] = split
        for name, values in zip(("chosen", "rejected", "evidence"), zip(*batch, strict=True), strict=True):
            write_rows(directory / f"{name}.jsonl", values)
        print(f"{split}: {len(batch)} independently evaluated integer preferences")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train-programs", type=int, default=480)
    parser.add_argument("--dev-programs", type=int, default=64)
    parser.add_argument("--integer-preferences", action="store_true",
                        help="Pair correct answers with the result for a different input to the same function")
    parser.add_argument("--tokenizer", type=Path, default=Path("build/qwen3-1.7b-train-base"))
    parser.add_argument("--instructions-file", type=Path,
                        default=Path(__file__).with_name("local_agent_instructions_8b.md"))
    args = parser.parse_args()
    if min(args.train_programs, args.dev_programs) < 1 or args.output.exists():
        parser.error("Use a new output directory and positive program counts.")
    if args.integer_preferences:
        write_integer_preferences(args)
        return
    args.output.mkdir()
    write_rows(args.output / "train.jsonl", documents("train", 208233, args.train_programs))
    write_rows(args.output / "dev.jsonl", documents("dev", 208234, args.dev_programs))
    print(f"Verified {args.train_programs + args.dev_programs} native programs with two distinct outputs per program.")


if __name__ == "__main__":
    main()
