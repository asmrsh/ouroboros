"""Grade instruction repairs on isolated copies of actual Ouroboros routines."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from secrets import token_bytes
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile


ROOT = Path(__file__).resolve().parents[1]
MASK = (1 << 64) - 1
STACK_NOTE = '.section .note.GNU-stack,"",@progbits\n'


@dataclass(frozen=True)
class Repair:
    name: str
    symbol: str
    file: str
    reference: str
    broken: str
    requirement: str
    visible: tuple
    regression: tuple


def routine(path, symbol):
    source = (ROOT / "src" / path).read_text(encoding="utf-8")
    match = re.search(rf"(?m)^{re.escape(symbol)}:\n", source)
    if match is None:
        raise ValueError(f"Missing {symbol} in {path}")
    # The next top-level comment or declaration ends each of these standalone routines.
    tail = re.split(r"(?m)^(?:#|\.(?:globl|section|p2align|balign)\b)", source[match.end():], maxsplit=1)[0]
    return f"{symbol}:\n{tail.rstrip()}\n"


def repairs():
    chars = "ouro_char_to_tok"
    score = "ouro_mdl_score"
    solver = "ouro_active_solver"
    char_rule = "Map A–Z and a–z to 1–26, digits to 27–36, and space, =, :, and . to 37–40. Other bytes map to 37."
    score_rule = "Return max(0, capability - 2 * quine_loss - description_bytes) using unsigned comparisons."
    char_vectors = []
    for value in range(256):
        character = chr(value)
        if "a" <= character.lower() <= "z" and value < 128:
            expected = ord(character.lower()) - ord("a") + 1
        elif "0" <= character <= "9":
            expected = value - ord("0") + 27
        else:
            expected = {"=": 38, ":": 39, ".": 40}.get(character, 37)
        char_vectors.append((value, 0, 0, expected))
    score_vectors = tuple((capability, description, quine, max(0, capability - description - 2 * quine))
                          for capability in (0, 5, 10, 300, (1 << 63) + 25)
                          for description in (0, 1, 3, 17) for quine in (0, 2, 8))
    return (
        Repair("solver_argument", solver, "ouroboros.s", "movq  %rdi, %rax", "xorq  %rax, %rax",
               "Before any solver is installed, return the supplied 64-bit input unchanged.",
               ((12, 0, 0, 12),), tuple((value, 0, 0, value) for value in (0, 1, -1, 1 << 63, MASK))),
        Repair("token_upper_bound", chars, "agent_mind.s", "ja    .Lct_lo", "jae   .Lct_lo", char_rule,
               (char_vectors[ord("Z")],), tuple(char_vectors)),
        Repair("token_digit_offset", chars, "agent_mind.s", "addq  $27, %rax", "addq  $26, %rax", char_rule,
               (char_vectors[ord("0")],), tuple(char_vectors)),
        Repair("token_digit_bound", chars, "agent_mind.s", "ja    .Lct_pun", "jae   .Lct_pun", char_rule,
               (char_vectors[ord("9")],), tuple(char_vectors)),
        Repair("token_period", chars, "agent_mind.s", "movq  $40, %rax", "movq  $39, %rax", char_rule,
               (char_vectors[ord(".")],), tuple(char_vectors)),
        Repair("mdl_quine_weight", score, "agent_mind.s", "shlq  $1, %rcx", "shlq  $0, %rcx", score_rule,
               ((10, 3, 2, 3),), score_vectors),
        Repair("mdl_description_cost", score, "agent_mind.s", "addq  %rsi, %rcx", "subq  %rsi, %rcx", score_rule,
               ((10, 3, 2, 3),), score_vectors),
        Repair("mdl_floor", score, "agent_mind.s", "jbe   .Loms_z", "jae   .Loms_z", score_rule,
               ((5, 3, 2, 0),), score_vectors),
    )


def native_harness(case, include_regression=True, completion=None, witness=None):
    lines = [".data", ".balign 8", ".globl ouro_quine_loss_pct", "ouro_quine_loss_pct: .quad 0",
             ".text", ".globl _start", "_start:"]
    for vectors, fail in ((case.visible, 10), (case.regression if include_regression else (), 11)):
        for index, (first, second, quine, expected) in enumerate(vectors):
            lines.extend((f"    movabsq ${first & MASK}, %rdi", f"    movabsq ${second & MASK}, %rsi",
                          f"    movq ${quine}, ouro_quine_loss_pct(%rip)", f"    call {case.symbol}",
                          f"    movabsq ${expected & MASK}, %rdx", "    cmpq %rdx, %rax"))
            if witness is not None and fail == 10:
                lines.append(f"    movq ${index}, %r8")
            lines.append(f"    jne .Lfail{fail}")
    if completion is not None:
        lines.extend(("    movl $1, %eax", "    movl $1, %edi", "    leaq .Lcompleted(%rip), %rsi",
                      f"    movl ${len(completion)}, %edx", "    syscall"))
    lines.extend(("    xorq %rdi, %rdi", "    jmp .Lexit", ".Lfail10:"))
    if witness is not None:
        lines.extend(("    movq %r8, .Lwitness_index(%rip)", "    movq %rax, .Lwitness_actual(%rip)",
                      "    movl $1, %eax", "    movl $1, %edi", "    leaq .Lwitness(%rip), %rsi",
                      f"    movl ${len(witness) + 16}, %edx", "    syscall"))
    lines.extend(("    movq $10, %rdi", "    jmp .Lexit",
                  ".Lfail11:", "    movq $11, %rdi", ".Lexit:", "    movq $60, %rax", "    syscall"))
    if completion is not None:
        lines.extend((".section .rodata", ".Lcompleted:", ".byte " + ", ".join(map(str, completion))))
    if witness is not None:
        lines.extend((".data", ".balign 8", ".Lwitness:", ".byte " + ", ".join(map(str, witness)),
                      ".Lwitness_index:", ".quad 0", ".Lwitness_actual:", ".quad 0"))
    return "\n".join(lines) + "\n" + STACK_NOTE


def visible_failure(payload, tag, vectors):
    if len(payload) != len(tag) + 16 or not payload.startswith(tag):
        return None
    index = int.from_bytes(payload[len(tag):-8], "little")
    if index >= len(vectors):
        return None
    first, second, quine, expected = vectors[index]
    actual = int.from_bytes(payload[-8:], "little")
    expected &= (1 << 64) - 1
    if actual == expected:
        return None
    return {"rdi": first, "rsi": second, "quine_loss": quine, "expected_rax": expected, "actual_rax": actual}


def format_visible_failure(failure):
    return (f"Visible case: rdi={failure['rdi']}, rsi={failure['rsi']}, "
            f"ouro_quine_loss_pct={failure['quine_loss']}. "
            f"Expected rax={failure['expected_rax']}; actual rax={failure['actual_rax']}.\n")


def fixture_prefix(case):
    mode = ".set OURO_MIND_CODE, 0\n" if case.symbol == "ouro_char_to_tok" else ""
    return f"{mode}.text\n.globl {case.symbol}\n"


def execute(case, source, *, report_witness=False):
    with TemporaryDirectory(prefix="ouroboros-native-repair-") as directory:
        root = Path(directory)
        completion = token_bytes(16)
        witness = token_bytes(16) if report_witness else None
        body = source.removesuffix(STACK_NOTE).rstrip("\n")
        (root / "candidate.s").write_text(f"{fixture_prefix(case)}{body}\n{STACK_NOTE}", encoding="utf-8")
        (root / "harness.s").write_text(native_harness(case, completion=completion, witness=witness), encoding="utf-8")
        common = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
                  "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
                  "--symlink", "usr/lib", "/lib64"]
        build = [*common, "--bind", directory, "/case", "--chdir", "/case"]
        commands = (("assemble", ["/usr/bin/as", "--fatal-warnings", "-o", "candidate.o", "candidate.s"]),
                    ("harness", ["/usr/bin/as", "--fatal-warnings", "-o", "harness.o", "harness.s"]),
                    ("link", ["/usr/bin/ld", "-z", "noexecstack", "-o", "candidate", "candidate.o", "harness.o"]))
        for phase, argv in commands:
            try:
                result = subprocess.run([*build, *argv], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                        timeout=5, check=False)
            except subprocess.TimeoutExpired:
                return {"phase": phase, "exit": None, "cause": "timeout"}
            if result.returncode:
                detail = result.stderr.decode(errors="replace")[:1000].strip()
                return {"phase": phase, "exit": result.returncode, "cause": detail}
        with TemporaryFile() as output:
            execute_argv = [*common, "--ro-bind", str(root / "candidate"), "/verify",
                            "--chdir", "/", "/usr/bin/prlimit", "--fsize=4096:4096", "--", "/verify"]
            try:
                result = subprocess.run(execute_argv, stdout=output, stderr=subprocess.DEVNULL, timeout=5, check=False)
            except subprocess.TimeoutExpired:
                return {"phase": "test", "exit": None, "cause": "timeout"}
            output.seek(0)
            if result.returncode == 0 and output.read(len(completion) + 1) != completion:
                return {"phase": "test", "exit": None, "cause": "verification did not finish"}
            if witness is not None and result.returncode == 10:
                failure = visible_failure(output.read(len(witness) + 17), witness, case.visible)
                if failure is not None:
                    return {"phase": "test", "exit": 10, "cause": "", "witness": failure}
        return {"phase": "test", "exit": result.returncode, "cause": ""}


def edited(source, proposed):
    if not isinstance(proposed, dict):
        raise ValueError("Expected an object with line and replacement fields.")
    index, replacement = proposed.get("line"), proposed.get("replacement")
    lines = source.splitlines()
    if (type(index) is not int or not 1 < index <= len(lines) or not lines[index - 1].startswith("    ")
            or not isinstance(replacement, str) or len(replacement) > 120
            or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9 \t$%_.,()+*'\-]*", replacement.strip())):
        raise ValueError("Replace one existing instruction with a single GNU assembler instruction.")
    lines[index - 1] = "    " + replacement.strip()
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--candidates", type=Path, help="JSON object mapping case names to replacement instructions")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file.")
    candidates = json.loads(args.candidates.read_text()) if args.candidates else None
    if candidates is not None and not isinstance(candidates, dict):
        parser.error("Candidates must be keyed by case name.")
    rows = []
    for case in repairs():
        original = routine(case.file, case.symbol)
        if original.count(case.reference) != 1:
            raise ValueError(f"The original instruction for {case.name} changed.")
        broken = original.replace(case.reference, case.broken, 1)
        before, reference = execute(case, broken), execute(case, original)
        if (before["phase"], before["exit"], reference["phase"], reference["exit"]) != ("test", 10, "test", 0):
            raise RuntimeError(f"{case.name} failed to validate: broken={before} original={reference}")
        row = {"name": case.name, "file": f"src/{case.file}", "symbol": case.symbol,
               "original_sha256": sha256(original.encode()).hexdigest(), "requirement": case.requirement,
               "source": broken, "visible_vectors": case.visible, "regression_count": len(case.regression),
               "broken_result": before, "reference_result": reference}
        if candidates is not None:
            proposal = candidates.get(case.name)
            try:
                result = execute(case, edited(broken, proposal))
            except ValueError as error:
                result = {"phase": "edit", "exit": None, "cause": str(error)}
            row["proposal"] = proposal
            row["candidate_result"] = result
            row["passed"] = result["phase"] == "test" and result["exit"] == 0
        rows.append(row)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(rows, output, indent=2)
    print(f"Verified {len(rows)} broken and repaired native variants.")
    if candidates is not None:
        print(f"Candidates passed: {sum(row['passed'] for row in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
