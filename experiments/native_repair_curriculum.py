"""Capture actual terminal traces for isolated, freestanding assembly repairs."""

import argparse
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from agent_workflow_curriculum import transcript
from benchmark_codex_native_repair import CHECK_DOC, check_script, diagnostic_sources
from benchmark_native_repair import Repair, STACK_NOTE, native_harness
from grounded_repair_curriculum import run
from local_agent_cases import write_rows


def example(kind, number, identifier):
    name = f"calc_{identifier}"
    if kind == "affine":
        body = f"    leaq {number}(%rdi,%rdi,2), %rax\n"
        bad, good = ",%rdi,2)", ",%rdi,4)"
        requirements = (f"让 {name}(x) 返回 5*x+{number}，输入是有符号整数。",
                        f"Make {name} return 5*x+{number} for a signed input x.")
        pairs = [(x, 5 * x + number) for x in (3, -64, 0, 15)]
    elif kind == "negate":
        body = f"    movq ${number}, %rax\n    addq %rdi, %rax\n"
        bad, good = "addq %rdi, %rax", "subq %rdi, %rax"
        requirements = (f"让 {name}(x) 返回 {number}-x，输入是有符号整数。",
                        f"Make {name} compute {number}-x for a signed input x.")
        pairs = [(x, number - x) for x in (12, -80, 0, number)]
    elif kind == "invert":
        body = f"    movq %rdi, %rax\n    orq ${number}, %rax\n"
        bad, good = f"orq ${number}", f"xorq ${number}"
        requirements = (f"让 {name} 只翻转掩码 {number} 指定的位，其余位保持原样。",
                        f"Make {name} toggle the bits selected by mask {number}, preserving all other bits.")
        pairs = [(x, x ^ number) for x in (number, 0, 64, 127)]
    else:
        body = f"    xorl %eax, %eax\n    cmpq ${number}, %rdi\n    setg %al\n"
        bad, good = "setg %al", "setge %al"
        requirements = (f"让 {name}(x) 在有符号的 x 大于或等于 {number} 时返回 1，其他情况返回 0。",
                        f"Make {name} return 1 when signed x is at least {number}, and 0 otherwise.")
        pairs = [(x, int(x >= number)) for x in (number, -60, number - 1, number + 1)]
    source = f".text\n.globl {name}\n{name}:\n{body}    ret\n" + STACK_NOTE
    inputs = [(x, 0, 0, result) for x, result in pairs]
    fix = Repair(kind, name, "rules.s", good, bad, "", tuple(inputs[:1]), tuple(inputs[1:]))
    return source, fix, requirements


def verified_transcript(root, kind, rng, english):
    identifier = f"{rng.getrandbits(32):08x}"
    marker = f"NATIVE-{rng.getrandbits(40):010X}"
    source, fix, requirements = example(kind, rng.randrange(4, 28), identifier)
    assembly = root / "rules.s"
    assembly.write_text(source, encoding="utf-8")
    (root / "checks.s").write_text(native_harness(fix), encoding="utf-8")
    (root / "check.sh").write_text(
        "set -eu\nas --fatal-warnings -o rules.o rules.s\n"
        "as --fatal-warnings -o checks.o checks.s\nld -z noexecstack -o check checks.o rules.o\n"
        "./check || { rc=$?; printf 'native check failed (%s)\\n' \"$rc\"; exit \"$rc\"; }\n"
        f"printf '%s\\n' '{marker}'\n", encoding="utf-8")
    check = ["bash", "check.sh"]
    before = run(root, check, expected_code=10)[1]
    view = ["cat", "--", "rules.s"]
    contents = run(root, view)[1]
    patch = ["python3", "-c", "from pathlib import Path;"
             "p=Path('rules.s');s=p.read_text();"
             f"assert s.count({fix.broken!r})==1;p.write_text(s.replace({fix.broken!r},{fix.reference!r},1))"]
    applied = run(root, patch)[1]
    after = run(root, check)[1]
    if contents != source or after.strip() != marker or assembly.read_text() != source.replace(fix.broken, fix.reference, 1):
        raise RuntimeError(f"The verified repair or marker changed for {kind}.")
    if english:
        prompt = (f"Run bash check.sh to reproduce the failure, then inspect rules.s. {requirements[1]} "
                  "Only edit rules.s. Rerun the check and reply with the exact marker it prints after passing.")
    else:
        prompt = (f"先运行 bash check.sh 复现问题，再读 rules.s。{requirements[0]}"
                  "只修改 rules.s。重跑检查，成功后只回复检查输出的标记。")
    return transcript(prompt, ((check, before), (view, contents), (patch, applied), (check, after)), marker)


def codex_workspace_example(root, kind, rng, english, conditional=False, report_source=False, source_path=None,
                            distractors=0, fixture=None, discover_check=False, native_patch=False):
    identifier = f"{rng.getrandbits(32):08x}"
    marker = f"NATIVE-PASS-{rng.getrandbits(48):012X}"
    source, fix, requirements = fixture or example(kind, rng.randrange(4, 28), identifier)
    stems = ("flags", "work step", "score part", "accumulate", "utility", "second stage",
             "condition", "read back") if report_source else ("arith", "rules", "ops", "calc")
    stem = rng.choice(stems)
    tail = identifier if report_source else identifier[:4]
    relative = source_path or f"src/{stem}-{tail}.s"
    assembly = root / relative
    assembly.parent.mkdir()
    assembly.write_text(source, encoding="utf-8")
    (root / "checks.s").write_text(native_harness(fix), encoding="utf-8")
    listed = diagnostic_sources(relative, rng, distractors) if distractors else []
    for name in listed:
        if name != relative:
            (root / name).write_text("# Unrelated workspace file.\n", encoding="utf-8")
    (root / "check.py").write_text(check_script(relative, marker, report_source, bool(listed), listed), encoding="utf-8")
    discovery = ()
    if discover_check:
        (root / "README.md").write_bytes(CHECK_DOC)
        read_doc = ["cat", "--", "README.md"]
        doc_output = run(root, read_doc)[1]
        if doc_output.encode() != CHECK_DOC:
            raise RuntimeError("The discovered verification instructions differ from the workspace documentation.")
        discovery = ((read_doc, doc_output),)
    check = ["python3", "-B", "check.py"]
    before = run(root, check, expected_code=10)[1]
    view = ["cat", "--", relative]
    contents = run(root, view)[1]
    candidates = [(number, line) for number, line in enumerate(contents.splitlines(), 1) if fix.broken in line]
    if len(candidates) != 1:
        raise ValueError(f"Expected one faulty instruction for {kind}.")
    number, line = candidates[0]
    replacement = line.replace(fix.broken, fix.reference, 1)
    patch = (["apply_patch", f"*** Begin Patch\n*** Update File: {relative}\n@@\n-{line}\n+{replacement}\n*** End Patch"]
             if native_patch else ["sed", "-i", f"{number}c\\{replacement}", relative])
    applied = run(root, patch)[1]
    after = run(root, check)[1]
    if contents != source or after.strip() != marker or assembly.read_text() != source.replace(fix.broken, fix.reference, 1):
        raise RuntimeError(f"The verified repair or marker changed for {kind}.")
    if discover_check and english:
        prompt = (f"Fix an instruction in {relative}. {requirements[1]} "
                  "Use the repository's documented workflow to reproduce the issue and verify the fix. "
                  "Only change the implementation, then return the marker from the successful verification.")
    elif discover_check:
        prompt = (f"{relative} 有一条指令需要修正。{requirements[0]}"
                  "请先按仓库文档里的流程复现，再修改实现并验证。只回验证成功后打印的标记。")
    elif report_source and english:
        prompt = (f"Run python3 -B check.py for {fix.symbol}. {requirements[1]} "
                  "If it fails, open the file named in the diagnostic, correct the faulty instruction, and rerun the check. "
                  "Reply with its success marker.")
    elif report_source:
        prompt = (f"用 python3 -B check.py 检查 {fix.symbol}。{requirements[0]}"
                  "失败时先读取诊断中给出的文件，只修正错误指令，然后重新检查。成功后只回复检查标记。")
    elif conditional and english:
        prompt = (f"Run python3 -B check.py for {relative}. {requirements[1]} "
                  f"If the check fails, inspect {relative}, replace the faulty instruction, and rerun the check. "
                  "If it already passes, leave the source alone. Reply only with the successful check's marker.")
    elif conditional:
        prompt = (f"用 python3 -B check.py 检查 {relative}。{requirements[0]}"
                  f"如果检查失败，先读 {relative}，只改错误的那条指令，再跑一次检查。"
                  "如果首次检查通过，就保留源码。最后只输出成功检查给出的标记。")
    elif english:
        prompt = (f"Run python3 -B check.py to reproduce the failure and inspect {relative}. {requirements[1]} "
                  f"Replace one instruction in {relative}, then run the same check. Return its exact success marker.")
    else:
        prompt = (f"先运行 python3 -B check.py 复现失败，再读 {relative}。{requirements[0]}"
                  f"只改 {relative} 的一条指令，重跑同一项检查，最后只回复成功标记。")
    row = transcript(prompt, (*discovery, (check, before), (view, contents), (patch, applied), (check, after)), marker)
    return row, source, fix


def codex_workspace_transcript(root, kind, rng, english):
    return codex_workspace_example(root, kind, rng, english)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--split", choices=("train", "dev"), required=True)
    parser.add_argument("--codex-workspace", action="store_true",
                        help="Use nested source paths and the same verification entry point as the Codex benchmark")
    parser.add_argument("--discover-check", action="store_true", help="Discover the check command in the workspace documentation")
    args = parser.parse_args()
    if args.output.exists() or args.rounds < 1:
        parser.error("Use a new output file and at least one round.")
    if args.discover_check and not args.codex_workspace:
        parser.error("--discover-check requires --codex-workspace.")
    kinds = ("affine", "negate", "invert") if args.split == "train" else ("signed_threshold",)
    rng = random.Random(args.seed)
    demonstration = codex_workspace_transcript if args.codex_workspace else verified_transcript
    rows = []
    for kind in kinds:
        for index in range(args.rounds):
            with TemporaryDirectory(prefix="ouroboros-native-curriculum-") as directory:
                if args.discover_check:
                    row, _, _ = codex_workspace_example(Path(directory), kind, rng, english=index % 2 == 0,
                                                          discover_check=True)
                else:
                    row = demonstration(Path(directory), kind, rng, english=index % 2 == 0)
                rows.append(row)
    rng.shuffle(rows)
    write_rows(args.output, rows)
    print(f"Verified {len(rows)} {args.split} repair trajectories with the native toolchain.")


if __name__ == "__main__":
    main()
