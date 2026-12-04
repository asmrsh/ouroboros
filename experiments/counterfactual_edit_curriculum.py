"""Train one-instruction repairs where identical source has different contracts."""

import argparse
from dataclasses import asdict
import json
import operator
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from benchmark_native_repair import MASK, Repair, STACK_NOTE, edited, execute
from local_agent_cases import SYSTEM, TOOL_ARGV_ONLY, write_rows
from native_repair_curriculum import codex_workspace_example


def fixtures(kind, symbol, immediate):
    boundary = (-1, -(1 << 63), 0, immediate - 1, immediate, immediate + 1, 31)
    if kind in ("signed", "unsigned"):
        broken = "sete %al"
        body = f"    xorl %eax, %eax\n    cmpq ${immediate}, %rdi\n    {broken}\n"
        equal = lambda value: int(value == immediate)
        if kind == "signed":
            variants = (
                ("setg %al", lambda value: int(value > immediate), f"signed x > {immediate}", f"有符号 x > {immediate}"),
                ("setle %al", lambda value: int(value <= immediate), f"signed x <= {immediate}", f"有符号 x <= {immediate}"),
            )
        else:
            variants = (
                ("seta %al", lambda value: int((value & MASK) > immediate),
                 f"unsigned x > {immediate}", f"无符号 x > {immediate}"),
                ("setbe %al", lambda value: int((value & MASK) <= immediate),
                 f"unsigned x <= {immediate}", f"无符号 x <= {immediate}"),
            )
    else:
        broken = f"orq ${immediate}, %rax"
        body = f"    movq %rdi, %rax\n    {broken}\n"
        equal = lambda value: value | immediate
        variants = (
            (f"andq ${immediate}, %rax", lambda value: value & immediate,
             f"x & {immediate} (keep only the masked bits)", f"x & {immediate}，只保留掩码选中的位"),
            (f"xorq ${immediate}, %rax", lambda value: value ^ immediate,
             f"x XOR {immediate} (toggle only the masked bits)", f"x XOR {immediate}，只翻转掩码选中的位"),
        )
    source = f".text\n.globl {symbol}\n{symbol}:\n{body}    ret\n" + STACK_NOTE
    for replacement, expected, en, zh in variants:
        vectors = tuple((value, 0, 0, expected(value)) for value in boundary)
        witness = next(vector for vector in vectors if equal(vector[0]) != vector[-1])
        if kind in ("signed", "unsigned"):
            requirements = (f"当 {zh} 时返回 1，否则返回 0。", f"Return 1 for {en} and 0 otherwise.")
        else:
            requirements = (f"返回 {zh}。", f"Return {en}.")
        yield source, Repair(kind, symbol, "", replacement, broken, requirements[1], (witness,), vectors), requirements


def episodes(split, seed, count):
    rng = random.Random(seed)
    for index in range(count):
        fixture_seed = rng.getrandbits(48)
        symbol = f"calc_{fixture_seed:012x}"
        immediate = rng.randrange(3, 22)
        kind = ("signed", "mask")[index % 2] if split == "train" else "unsigned"
        for fixture in fixtures(kind, symbol, immediate):
            with TemporaryDirectory(prefix="ouroboros-edit-pair-") as directory:
                row, _, case = codex_workspace_example(Path(directory), kind, random.Random(fixture_seed),
                                                       english=index % 2 == 0, fixture=fixture)
            for position in (2, 4):
                row["messages"][position]["train"] = False
            yield {**row, "case": asdict(case), "group": symbol,
                   "target_path": row["messages"][4]["tool_calls"][0]["function"]["arguments"]["argv"][-1]}


def evaluate(model_path, data, threads):
    from benchmark_native_repair import Repair
    from benchmark_repair_stages import chosen_argv, grade_patch
    from local_hf_generation import LocalHF
    from local_responses_gateway import RawQwen

    raw = RawQwen(model_path)
    model = LocalHF("candidate", model_path, raw.tokenizer, threads)
    options = {"temperature": 0, "num_ctx": 1536, "num_predict": 110}
    rows = []
    for line in data.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        messages = row["messages"]
        read_output = [index for index, message in enumerate(messages) if message["role"] == "tool"][1]
        request = raw.payload(model.name, messages[:read_output + 1], [TOOL_ARGV_ONLY], options,
                              nonthinking_tools=True)
        reply = model.request("/api/generate", request)["response"].strip()
        argv = chosen_argv(raw, reply)
        case = Repair(**row["case"])
        native = grade_patch(case, argv, messages[read_output]["content"], row["target_path"], 0)
        passed = native is not None and (native["phase"], native["exit"]) == ("test", 0)
        rows.append({"group": row["group"], "expected": case.reference, "argv": argv, "passed": passed, "native": native})
    pairs = {}
    for row in rows:
        pairs.setdefault(row["group"], []).append(row["passed"])
    return {"model": str(model_path), "cases": len(rows), "valid_edits": sum(row["native"] is not None for row in rows),
            "passed": sum(row["passed"] for row in rows), "pairs_correct": sum(map(all, pairs.values())),
            "details": rows}


def direct_examples(data):
    for line in data.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        case = Repair(**row["case"])
        _, source, *_ = (message["content"] for message in row["messages"] if message["role"] == "tool")
        yield verified_direct_example(case, source, row["group"])


def patch_line(case, source):
    (position,) = (number for number, instruction in enumerate(source.splitlines(), 1)
                   if instruction.partition("#")[0].strip() == case.broken)
    return position


def verified_direct_example(case, source, group):
    from benchmark_repair_stages import direct_patch_prompt

    position = patch_line(case, source)
    proposal = {"line": position, "replacement": case.reference}
    broken = execute(case, source)
    repaired = execute(case, edited(source, proposal))
    results = ((broken["phase"], broken["exit"]), (repaired["phase"], repaired["exit"]))
    if results != (("test", 10), ("test", 0)):
        raise ValueError(f"Unverified patch for {group}: {results}")
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": direct_patch_prompt(case, source)},
        {"role": "assistant", "content": json.dumps(proposal, separators=(",", ":"))},
    ], "group": group, "kind": case.name}


def broader_fixtures(kind, symbol, amount):
    if kind == "argument":
        broken = "xorq %rax, %rax"
        body = f"    {broken}\n    ret\n"
        current = lambda first, second: 0
        choices = (("movq %rdi, %rax", "Return the first 64-bit argument unchanged.", lambda a, b: a),
                   ("movq %rsi, %rax", "Return the second 64-bit argument unchanged.", lambda a, b: b))
    elif kind == "arithmetic":
        broken = "xorq %rsi, %rax"
        body = f"    movq %rdi, %rax\n    {broken}\n    ret\n"
        current = operator.xor
        choices = (("addq %rsi, %rax", "Return the sum of the first and second arguments modulo 2^64.", operator.add),
                   ("subq %rsi, %rax", "Return the first argument minus the second modulo 2^64.", operator.sub))
    elif kind == "branch":
        broken = "je .Lsecond"
        body = f"    movq %rdi, %rax\n    cmpq %rsi, %rdi\n    {broken}\n    ret\n.Lsecond:\n    movq %rsi, %rax\n    ret\n"
        current = lambda first, second: first
        choices = (("jg .Lsecond", "Return the smaller of the two signed 64-bit arguments.", min),
                   ("jl .Lsecond", "Return the larger of the two signed 64-bit arguments.", max))
    elif kind == "shift":
        broken = "shlq $1, %rax"
        body = f"    movq %rdi, %rax\n    {broken}\n    ret\n"
        current = lambda first, second: first << 1
        choices = tuple((f"shlq ${bits}, %rax", f"Multiply the first argument by {1 << bits} modulo 2^64.",
                         lambda first, second, bits=bits: first << bits)
                        for bits in (2 + amount % 3, 3 + amount % 3))
    else:
        raise ValueError(f"Unknown native patch family: {kind}")
    source = f".text\n.globl {symbol}\n{symbol}:\n{body}" + STACK_NOTE
    inputs = ((amount, amount + 1), (amount + 1, amount), (0, amount), (amount, 0),
              (-1, 1), (1, -1), (-(1 << 63), (1 << 63) - 1), (amount, amount))
    for replacement, requirement, expected in choices:
        vectors = tuple((first, second, 0, expected(first, second) & MASK) for first, second in inputs)
        witness = next(vector for vector in vectors if current(*vector[:2]) & MASK != vector[-1])
        yield Repair(kind, symbol, "", replacement, broken, requirement, (witness,), vectors), source


def vary_patch_layout(source, rng):
    lines = []
    for line in source.splitlines():
        if line.startswith("    "):
            lines.extend(rng.choices(("", "    nop", "    # Continue with the next instruction."), k=rng.randrange(3)))
        lines.append(line)
    return "\n".join(lines) + "\n"


def broader_examples(seed, groups_per_family, vary_layout=False):
    rng = random.Random(seed)
    for kind in ("argument", "arithmetic", "branch", "shift"):
        for _ in range(groups_per_family):
            group = f"patch_{rng.getrandbits(48):012x}"
            for case, source in broader_fixtures(kind, group, rng.randrange(3, 63)):
                if vary_layout:
                    source = vary_patch_layout(source, random.Random(group))
                yield {**verified_direct_example(case, source, group), "case": asdict(case), "source": source}


def layout_diagnostic(data):
    original, relocated = [], []
    with data.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            case = Repair(**row["case"])
            if case.name not in {"argument", "branch"}:
                continue
            group, source = row["group"], row["source"]
            position = patch_line(case, source)
            lines = source.splitlines()
            if position == 4:
                lines.insert(position - 1, "")
            elif position == 6 and lines[0] == ".text" and lines[1].startswith(".globl "):
                lines[:2] = [f"{lines[0]}; {lines[1]}"]
            else:
                raise ValueError(f"Cannot move the changed instruction for {group} from line {position} to line 5.")
            candidate = "\n".join(lines) + "\n"
            if patch_line(case, candidate) != 5:
                raise ValueError(f"The changed instruction for {group} was not moved to line 5.")
            verified = verified_direct_example(case, candidate, group)
            original.append(row)
            relocated.append({**verified, "source": candidate, "case": row["case"]})
    if not original:
        raise ValueError("No argument or branch patches were available for the layout comparison.")
    return original, relocated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    build = modes.add_parser("data")
    build.add_argument("output", type=Path)
    direct = modes.add_parser("direct-data", help="Build direct patch examples verified with native regression tests")
    direct.add_argument("data", type=Path, help="Directory containing the counterfactual train and dev splits")
    direct.add_argument("output", type=Path)
    broad = modes.add_parser("broader-direct-data", help="Build verified argument, arithmetic, branch, and shift pairs")
    broad.add_argument("output", type=Path)
    broad.add_argument("--vary-layout", action="store_true", help="Vary instruction positions without changing behavior")
    layout = modes.add_parser("layout-diagnostic-data", help="Move the defective instruction to line 5 in matched fixtures")
    layout.add_argument("data", type=Path)
    layout.add_argument("output", type=Path)
    probe = modes.add_parser("evaluate")
    probe.add_argument("model", type=Path)
    probe.add_argument("data", type=Path)
    probe.add_argument("output", type=Path)
    probe.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path.")
    if args.mode == "data":
        args.output.mkdir()
        write_rows(args.output / "train.jsonl", episodes("train", 208270, 88))
        write_rows(args.output / "dev.jsonl", episodes("dev", 208271, 16))
    elif args.mode == "direct-data":
        splits = {name: list(direct_examples(args.data / f"{name}.jsonl")) for name in ("train", "dev")}
        args.output.mkdir()
        for name, rows in splits.items():
            write_rows(args.output / f"{name}.jsonl", rows)
            print(f"{name}: {len(rows)} execution-verified edits")
    elif args.mode == "broader-direct-data":
        train_seed, dev_seed = (230397, 230398) if args.vary_layout else (229795, 229796)
        splits = {"train": list(broader_examples(train_seed, 16, args.vary_layout)),
                  "dev": list(broader_examples(dev_seed, 8, args.vary_layout))}
        args.output.mkdir()
        for name, rows in splits.items():
            write_rows(args.output / f"{name}.jsonl", rows)
            print(f"{name}: {len(rows)} execution-verified edits")
    elif args.mode == "layout-diagnostic-data":
        original, relocated = layout_diagnostic(args.data)
        args.output.mkdir()
        write_rows(args.output / "original.jsonl", original)
        write_rows(args.output / "relocated.jsonl", relocated)
        print(f"{len(original)} matched layout cases")
    else:
        results = evaluate(args.model, args.data, args.threads)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(results, handle, ensure_ascii=False, indent=2)
        print(json.dumps({key: value for key, value in results.items() if key != "details"}))


if __name__ == "__main__":
    main()
