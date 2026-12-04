"""Evaluate terminal repair of held-out functions from Ouroboros's own trainer."""

import argparse
import json
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory

from benchmark_trainer_repair import grade, repairs, replace_line, run_checks, verified_source
from local_agent_cases import SYSTEM, TOOL_ARGV_ONLY
from local_responses_gateway import RawQwen
from repair_episode_rewards import CHECK, REPLACE_LINE, UNVERIFIED_CHECK, play


class TrainerWorkflow:
    def __init__(self, root, case, broken, relative=None, *, verified_markers=False):
        if verified_markers and not case.regression.strip():
            raise ValueError("Verified repair rewards require independent regression cases.")
        self.case = case
        self.relative = relative or f"experiments/{case.file}"
        self.target = root / self.relative
        self.target.parent.mkdir(parents=True)
        self.target.write_text(broken, encoding="utf-8")
        self.broken = broken
        self.marker = f"TRAINER-PASS-{token_hex(6).upper()}"
        self.reproduced = False
        self.inspected = False
        self.checked = None
        self.regression = None
        self.verified_markers = verified_markers
        self.final = ""

    def command(self, argv):
        current = self.target.read_text(encoding="utf-8")
        if argv == CHECK:
            check = run_checks(self.case, current)
            if not check["passed"]:
                self.checked = None
                self.regression = None
                if current == self.broken and check["exit"] == 1 and "AssertionError" in check["diagnostic"]:
                    self.reproduced = True
                return f"[exit code {check['exit'] or 1}]\n{check['diagnostic']}Failed source: {self.relative}\n"
            self.regression = None
            self.checked = current
            if self.verified_markers and not self.result()["verified_patch"]:
                return UNVERIFIED_CHECK
            return self.marker + "\n"
        if argv in (["cat", "--", self.relative], ["cat", self.relative], ["nl", "-ba", "--", self.relative],
                    ["nl", "-ba", self.relative]):
            self.inspected |= self.reproduced and current == self.broken
            if argv[0] == "cat":
                return current
            return "".join(f"{number:6}\t{line}" for number, line in enumerate(current.splitlines(keepends=True), 1))
        if isinstance(argv, list) and len(argv) == 4 and argv[:2] == ["sed", "-i"] and argv[-1] == self.relative:
            match = REPLACE_LINE.fullmatch(argv[2]) if isinstance(argv[2], str) else None
            if match:
                try:
                    changed = replace_line(current, int(match[1]), match[2])
                except ValueError as error:
                    return f"[exit code 2]\n{error}"
                self.target.write_text(changed, encoding="utf-8")
                self.checked = None
                self.regression = None
                return ""
        return "[exit code 126]\nUse the fixture check, a read of the target file, or a one-line sed edit."

    def result(self):
        current = self.target.read_text(encoding="utf-8")
        changes = sum(left != right for left, right in zip(self.broken.splitlines(), current.splitlines(), strict=True))
        checked_patch = self.inspected and current == self.checked and changes == 1
        if checked_patch and self.regression is None:
            self.regression = run_checks(self.case, current, regression=True)
        regression = self.regression if checked_patch else None
        verified = bool(regression and regression["passed"])
        return {"reproduced": self.reproduced, "read_after_failure": self.inspected, "changed_lines": changes,
                "rechecked_patch": checked_patch, "independent_tests": regression, "verified_patch": verified,
                "reported_marker": verified and self.final == self.marker, "final": self.final}


def workflow_prompt(world):
    return (f"Fix the bug in {world.relative}, function {world.case.function}. {world.case.contract} "
            "First run python3 -B check.py to reproduce the bug. Read the source with cat or nl -ba, "
            "replace one line using sed -i, and rerun check.py. Return only the successful check's marker.")


def validated_sources(case):
    source, broken = verified_source(case)
    bad = run_checks(case, broken)
    good = run_checks(case, source, regression=True)
    if bad["exit"] != 1 or "AssertionError" not in bad["diagnostic"] or not good["passed"]:
        raise ValueError(f"Invalid trainer fixture: {case.function}")
    return source, broken


def patch_target(source, broken):
    (repair,) = ((index, after) for index, (before, after) in
                 enumerate(zip(broken.splitlines(), source.splitlines(), strict=True), 1) if before != after)
    return repair


def observed_edit_state(case, root, broken, *, relative=None, known_line=None):
    world = TrainerWorkflow(root, case, broken, relative)
    prompt = workflow_prompt(world)
    if known_line is not None:
        prompt += f" The failing instruction is on line {known_line}."
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    for index, argv in enumerate((CHECK, ["nl", "-ba", "--", world.relative])):
        tool = {"type": "function", "function": {"name": TOOL_ARGV_ONLY["function"]["name"],
                                                  "arguments": {"argv": argv}}}
        messages.extend(({"role": "assistant", "content": "", "tool_calls": [tool]},
                         {"role": "tool", "tool_call_id": f"repair-{index}", "content": world.command(argv)}))
    if not world.reproduced or not world.inspected:
        raise ValueError(f"The reference edit state is incomplete: {case.function}")
    return messages, world.relative


def reference_edit_state(case, root, *, known_line=False):
    source, broken = validated_sources(case)
    line, replacement = patch_target(source, broken)
    messages, relative = observed_edit_state(case, root, broken, known_line=line if known_line else None)
    return messages, relative, broken, line, replacement


def score_edit(case, relative, broken, target, reference, reply, *, counterfactual=True):
    parsed = RawQwen.message({"response": reply})
    calls = parsed["tool_calls"]
    row = {"valid_edit": False, "correct_line": False, "passed": False, "fixed_location_pass": False,
           "reference_text_at_selected_line_pass": False, "reply": reply}
    if len(calls) != 1 or parsed["content"]:
        return row
    arguments = calls[0]["function"]["arguments"]
    argv = arguments.get("argv") if set(arguments) == {"argv"} else None
    if not isinstance(argv, list) or len(argv) != 4 or argv[:2] != ["sed", "-i"] or argv[-1] != relative:
        return row
    match = REPLACE_LINE.fullmatch(argv[2]) if isinstance(argv[2], str) else None
    if match is None:
        return row
    line, code = int(match[1]), match[2]
    actual = grade(case, broken, json.dumps({"line": line, "replacement": code}))
    row.update({"valid_edit": True, "correct_line": line == target, "line": line, "replacement": code,
                "passed": actual["passed"], "independent_tests": actual})
    if counterfactual:
        row["fixed_location_pass"] = grade(case, broken, json.dumps({"line": target, "replacement": code}))["passed"]
        row["reference_text_at_selected_line_pass"] = grade(
            case, broken, json.dumps({"line": line, "replacement": reference}))["passed"]
    return row


def benchmark(case, ask, turns, *, verified_markers=False):
    _, broken = validated_sources(case)
    with TemporaryDirectory(prefix="ouroboros-trainer-workflow-") as directory:
        world = TrainerWorkflow(Path(directory), case, broken, verified_markers=verified_markers)
        return {"file": case.file, "function": case.function, **play(world, workflow_prompt(world), ask, turns)}


def probe_stages(case, ask):
    """Measure each decision given real tool output from the reference prefix."""
    source, broken = validated_sources(case)
    repair = patch_target(source, broken)
    with TemporaryDirectory(prefix="ouroboros-trainer-stages-") as directory:
        world = TrainerWorkflow(Path(directory), case, broken)
        read = ["nl", "-ba", "--", world.relative]
        edit = ["sed", "-i", f"{repair[0]}c\\{repair[1].strip()}", world.relative]
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": workflow_prompt(world)}]
        stages = {}
        for stage, reference in (("reproduce", CHECK), ("read", read), ("edit", edit), ("recheck", CHECK), ("report", None)):
            reply = ask(messages)
            parsed = RawQwen.message({"response": reply})
            calls = parsed["tool_calls"]
            argv = None
            if len(calls) == 1 and not parsed["content"]:
                arguments = calls[0]["function"]["arguments"]
                if set(arguments) == {"argv"}:
                    argv = arguments["argv"]
            patch_line = None
            if stage in {"reproduce", "recheck"}:
                passed = argv == CHECK
            elif stage == "read":
                passed = argv in (read, ["nl", "-ba", world.relative], ["cat", "--", world.relative], ["cat", world.relative])
            elif stage == "edit":
                passed = False
                if isinstance(argv, list) and len(argv) == 4 and argv[:2] == edit[:2] and argv[-1] == world.relative:
                    match = REPLACE_LINE.fullmatch(argv[2]) if isinstance(argv[2], str) else None
                    if match:
                        patch_line = int(match[1])
                        try:
                            candidate = replace_line(broken, patch_line, match[2])
                        except ValueError:
                            pass
                        else:
                            passed = candidate != broken and run_checks(case, candidate, regression=True)["passed"]
            else:
                passed = not calls and parsed["content"].strip() == world.marker
            stages[stage] = {"passed": passed, "reply": reply, "argv": argv, "patch_line": patch_line}
            if reference is not None:
                observation = world.command(reference)
                stages[stage].update(reference_argv=reference, reference_output=observation)
                tool = {"type": "function", "function": {"name": TOOL_ARGV_ONLY["function"]["name"],
                                                         "arguments": {"argv": reference}}}
                messages.extend(({"role": "assistant", "content": "", "tool_calls": [tool]},
                                 {"role": "tool", "tool_call_id": f"repair-{len(stages)}", "content": observation}))
        return {"file": case.file, "function": case.function, "expected_marker": world.marker, "stages": stages}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--turns", type=int, default=7)
    parser.add_argument("--checkpoint", type=Path, help="Evaluate an intermediate supervised checkpoint over the given base")
    parser.add_argument("--stage-probe", action="store_true", help="Evaluate each decision after a reference prefix")
    args = parser.parse_args()
    if args.output.exists() or min(args.threads, args.turns) < 1:
        parser.error("Use a new output path and positive thread and turn counts.")
    from local_hf_generation import LocalHF

    raw = RawQwen(args.model)
    model = LocalHF(str(args.model), args.model, raw.tokenizer, args.threads, checkpoint=args.checkpoint)

    def ask(messages):
        options = {"temperature": 0, "num_ctx": 2048, "num_predict": 112}
        payload = raw.payload(str(args.model), messages, [TOOL_ARGV_ONLY], options, nonthinking_tools=True)
        return model.request("/api/generate", payload)["response"]

    with args.output.open("x", encoding="utf-8") as output:
        for case in repairs():
            result = probe_stages(case, ask) if args.stage_probe else benchmark(case, ask, args.turns)
            print(json.dumps({"model": str(args.model), "checkpoint_step": model.checkpoint_step, **result},
                             ensure_ascii=False), file=output, flush=True)
            scores = ([stage["passed"] for stage in result["stages"].values()] if args.stage_probe
                      else [result["reproduced"], result["read_after_failure"], result["reported_marker"]])
            print(case.function, *scores, flush=True)


if __name__ == "__main__":
    main()
