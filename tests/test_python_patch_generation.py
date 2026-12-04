import json
from pathlib import Path
from shlex import join
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from python_patch_generation import (
    AnchorTokens, READ_FUNCTION, RESTORE_FUNCTION, anchor_prefix, delta_answer, function_patch,
    inspect_function_patch, named_function, parse, parse_full_source_edit,
    replacement_prompt, restore_line_number, source_anchors, source_view,
)
from benchmark_codex_native_repair import exact_workspace
from benchmark_trainer_repair import Repair
from benchmark_trainer_workflow import TrainerWorkflow
from collect_verified_python_trajectories import CHECK, dataset_rows, native_patch_row, patch_preference
from python_patch_choices import TRIAL_ACCEPTED, TRIAL_REJECTED, trial_argv
from python_multifile_repair import component_diagnostic, focused_request, group_trial_argv, repair_step


class PythonPatchGeneration(unittest.TestCase):
    def test_training_checker_only_reports_success_after_independent_regression(self):
        case = Repair("trainer.py", "score", "return x * 2", "return x + 1", "Double the input.", "",
                      "assert score(2) == 4\n", "assert score(3) == 6\n")
        broken = "def score(x):\n    return x + 1\n"
        with TemporaryDirectory() as directory:
            world = TrainerWorkflow(Path(directory), case, broken, verified_markers=True)
            self.assertIn("AssertionError", world.command(CHECK))
            world.command(["cat", "--", world.relative])
            world.command(["sed", "-i", "2c\\return 4", world.relative])
            self.assertIn("independent verification did not pass", world.command(CHECK))
            self.assertFalse(world.result()["verified_patch"])
            world.command(["sed", "-i", "2c\\return x * 2", world.relative])
            self.assertEqual(world.command(CHECK).strip(), world.marker)
            world.final = world.marker
            self.assertTrue(world.result()["reported_marker"])

    def test_native_restore_preserves_other_source_and_rejects_a_changed_function(self):
        original = "def report(rows):\n    return rows"
        expected = "def report(rows):\n    return list(rows)"
        prefix, suffix = "# Existing comment\n\n", "\n\nOTHER = 7\n"
        with TemporaryDirectory() as root:
            path = Path(root) / "report.py"
            command = [sys.executable, "-B", "-c", RESTORE_FUNCTION, path.name, expected, original]
            path.write_text(prefix + expected + suffix)
            result = subprocess.run(command, cwd=root, capture_output=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(path.read_text(), prefix + original + suffix)

            changed = prefix + expected.replace("list", "tuple") + suffix
            path.write_text(changed)
            result = subprocess.run(command, cwd=root, capture_output=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(path.read_text(), changed)

    def test_accepts_single_fenced_line_edit_without_surrounding_prose(self):
        source = "def report(rows):\n    return rows\n"
        reply = '```json\n{"line": 2, "replacement": "return tuple(rows)"}\n```'
        self.assertEqual(parse(reply, source), (2, "    return tuple(rows)"))
        self.assertIsNone(parse("Here is the change:\n" + reply, source))
        self.assertIsNone(parse(reply + "\n" + reply, source))

    def test_native_patch_uses_observed_signature_and_body(self):
        source = "def report(rows=()):\n    return rows\n\ndef other():\n    return 5\n"
        node = named_function(source, "Fix report() in source.py.")
        fixed = "def report(rows=()):\n    entries = list(rows)\n    return entries\n"
        self.assertEqual(function_patch(json.dumps({"source": fixed}), source, node, "source.py"),
                         "*** Begin Patch\n*** Update File: source.py\n@@\n def report(rows=()):\n"
                         "-    return rows\n+    entries = list(rows)\n+    return entries\n*** End Patch")
        self.assertIsNone(function_patch(json.dumps({"source": fixed.replace("rows=()", "rows=None")}),
                                         source, node, "source.py"))
        self.assertIsNone(function_patch(json.dumps({"source": fixed + "\nother = None"}), source, node, "source.py"))
        self.assertIsNone(function_patch(json.dumps({"source": fixed + "\n# Outside the function"}), source, node,
                                         "source.py"))
        self.assertIsNone(function_patch(json.dumps({"source": "def report(rows=()):\n    return rows  # unchanged"}),
                                         source, node, "source.py"))
        self.assertIsNone(named_function(source, "Fix report() and other()."))

    def test_native_patch_reports_stable_rejection_reasons(self):
        source = "def report(rows=()):\n    return rows\n"
        node = named_function(source, "Fix report() in source.py.")
        cases = (
            ("{", "The reply was not valid JSON."),
            (json.dumps({"source": source.replace("return rows", "return rows # comment")}),
             "The proposed function did not change executable code."),
            (json.dumps({"source": source.replace("rows=()", "rows=None")}),
             "The proposed function changed the declaration. Copy the original declaration exactly."),
            (json.dumps({"source": source + "other = 1\n"}),
             "The source must contain exactly one function and no surrounding text."),
        )
        for reply, reason in cases:
            with self.subTest(reason=reason):
                self.assertEqual(inspect_function_patch(reply, source, node, "source.py"), (None, reason))

    def test_full_source_reply_can_replace_two_existing_lines_without_touching_signature(self):
        original = "def score(values):\n    total = 1\n    for value in values:\n        total += value\n    return total\n"
        fixed = original.replace("total = 1", "total = 2").replace("total += value", "total -= value")
        expected = ((2, "    total = 2"), (4, "        total -= value"))
        self.assertIsNone(parse_full_source_edit(fixed, original))
        self.assertEqual(parse_full_source_edit(fixed, original, max_changed_lines=2), expected)
        self.assertIsNone(parse_full_source_edit(fixed, original, {expected}, max_changed_lines=2))
        self.assertIsNone(parse_full_source_edit(fixed.replace("score", "sum_values"), original, max_changed_lines=2))
        self.assertIsNone(parse_full_source_edit(fixed + "    pass\n", original, max_changed_lines=2))
        wrapped = "def score(\n    values=(),\n):\n    return 1\n"
        different_default = wrapped.replace("values=()", "values=(7,)").replace("return 1", "return 2")
        self.assertIsNone(parse_full_source_edit(different_default, wrapped, max_changed_lines=2))

    def test_two_line_group_trial_checks_all_changes_and_restores_both_sources(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            paths = ("left.py", "right.py")
            source = "def run():\n    count = 1\n    return count + 2\n"
            for path in paths:
                (root / path).write_text(source, encoding="utf-8")
            (root / "check.py").write_text("from left import run as left\nfrom right import run as right\n"
                                           "values = (left(), right())\n"
                                           "assert all(value in (7, 9) for value in values)\n"
                                           "assert sum(values) == 14\n", encoding="utf-8")
            good = ((2, "    count = 3"), (3, "    return count + 4"))
            bad = (good, ((2, "    count = 3"), (3, "    return count + 6")))
            for changes, status in ((bad, 1), ((good, good), 0)):
                attempt = subprocess.run(group_trial_argv([(name, source) for name in paths], changes, CHECK),
                                         cwd=root, capture_output=True, timeout=12)
                self.assertEqual(attempt.returncode, status, attempt.stderr)
                expected = source if status else source.replace("count = 1", "count = 3").replace("count + 2", "count + 4")
                for path in paths:
                    self.assertEqual((root / path).read_text(encoding="utf-8"), expected)

    def test_full_source_reply_yields_one_scoped_edit_and_rejects_other_changes(self):
        source = ("def collect(value):\n    first = {}\n    for key, number in value:\n"
                  "        first[key] = number\n    return first\n")
        corrected = source.replace("        first[key] = number",
                                   "        if key not in first:\n            first[key] = number")
        expected = (4, "        if key not in first: first[key] = number")
        self.assertEqual(parse_full_source_edit(corrected, source), expected)
        self.assertEqual(parse_full_source_edit("```python\n" + corrected + "```", source), expected)
        self.assertIsNone(parse_full_source_edit(corrected, source, {expected}))
        self.assertIsNone(parse_full_source_edit(corrected.replace("return first", "return None"), source))
        self.assertIsNone(parse_full_source_edit(corrected.replace("def collect", "def renamed"), source))

    def test_component_diagnostic_retains_the_matching_python_witness(self):
        first = "Traceback (most recent call last):\n    assert left(((\"tag\", 1), (\"tag\", 2)))\nAssertionError\n"
        second = "Traceback (most recent call last):\n    assert right((3, 4)) == 7\nAssertionError\n"
        diagnostic = first + second
        self.assertEqual(component_diagnostic("def left(value):\n    return value\n", diagnostic), first)
        self.assertEqual(component_diagnostic("def unrelated(value):\n    return value\n", diagnostic), diagnostic)

    def test_single_line_guard_preserves_semantics_without_accepting_an_else(self):
        source = "def update(key, value, first):\n    first[key] = value\n    return first\n"
        guard = "    if key not in first:\n        first[key] = value"
        reply = json.dumps({"line": 2, "replacement": guard})
        self.assertIsNone(parse(reply, source))
        self.assertEqual(parse(reply, source, allow_inline_guard=True),
                         (2, "    if key not in first: first[key] = value"))
        escaped = json.dumps({"line": 2, "replacement": guard.replace("\n", "\\n")})
        self.assertEqual(parse(escaped, source, allow_inline_guard=True),
                         (2, "    if key not in first: first[key] = value"))
        for extra in ("\n    else:\n        first[key] = 0", "\n        first[key] += 1"):
            self.assertIsNone(parse(json.dumps({"line": 2, "replacement": guard + extra}), source,
                                    allow_inline_guard=True))

    def test_groups_focus_the_proposal_on_its_own_explicit_clause(self):
        paths = ("src/left.py", "src path/right.py")
        request = "Repair both files. In src/left.py, retain the first key. In `src path/right.py`, double the total."
        self.assertEqual(focused_request(request, paths[0], paths),
                         "retain the first key.")
        self.assertEqual(focused_request(request, paths[1], paths),
                         "double the total.")

    def test_multifile_planner_waits_until_both_sources_have_been_read(self):
        request = ("Fix both Python implementations left.py and right.py. Run python3 -B check.py first, "
                   "then read and fix both files. Run python3 -B check.py once both fixes are in place. "
                   "Reply with its exact success marker.")
        def event(argv, status, output):
            return (("exec -- " + join(argv), None), status, output)

        sources = [(name, "def count():\n    return 0\n") for name in ("left.py", "right.py")]
        history = [event(CHECK, "1", "Both checks failed.")]
        proposals = []
        def propose(_prompt, _diagnostic, source, _attempts):
            proposals.append(source)
            return 2, "    return 1"

        ambiguous = ("Fix only left.py. Read both left.py and right.py to compare them. "
                     "Run python3 -B check.py to reproduce the error and rerun it after the fix.")
        self.assertEqual(repair_step(history, ambiguous, propose), (False, None, None))
        for name, source in sources:
            self.assertEqual(repair_step(history, request, propose), (True, ["cat", "--", name], None))
            self.assertFalse(proposals)
            history.append(event(["cat", "--", name], "0", source))
        action = group_trial_argv(sources, [(2, "    return 1")] * 2, CHECK)
        self.assertEqual(repair_step(history, request, propose), (True, action, None))
        self.assertEqual(proposals, [source for _, source in sources])
        history.append(event(action, "1", TRIAL_REJECTED + "\n"))
        def retry(prompt, _diagnostic, _source, attempts):
            self.assertTrue(attempts)
            return (2, "    return 2") if prompt.endswith("right.py.") else None

        proposed_retry = group_trial_argv(sources, [(2, "    return 1"), (2, "    return 2")], CHECK)
        self.assertEqual(repair_step(history, request, retry, retry_proposals=True), (True, proposed_retry, None))
        def rank(*_):
            return [(2, "    return 1"), (2, "    return 2")]

        fallback = group_trial_argv(sources, [(2, "    return 1"), (2, "    return 2")], CHECK)
        self.assertEqual(repair_step(history, request, propose, rank), (True, fallback, None))
        history.append(event(fallback, "0", TRIAL_ACCEPTED + "\n"))
        self.assertEqual(repair_step(history, request, propose, rank), (True, CHECK, None))
        history.append(event(CHECK, "0", "COMPONENT-1-PASS\nCOMPONENT-2-PASS\nMULTIFILE-PASS-42\n"))
        self.assertEqual(repair_step(history, request, propose, rank), (True, None, "MULTIFILE-PASS-42"))

    def test_multifile_trial_restores_both_files_when_the_combined_check_fails(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            broken = "def count():\n    return 0\n"
            paths = ["left.py", "right.py"]
            for name in paths:
                (root / name).write_text(broken, encoding="utf-8")
            script = root / "check.py"
            script.write_text(
                "from pathlib import Path\n"
                "for name in ('left.py', 'right.py'):\n"
                "    assert 'return 1' in Path(name).read_text()\n", encoding="utf-8")
            sources = [(name, broken) for name in paths]
            for number, exit_code in ((2, 1), (1, 0)):
                choices = [(2, "    return 1"), (2, f"    return {number}")]
                attempt = subprocess.run(group_trial_argv(sources, choices, CHECK), cwd=root,
                                         capture_output=True, timeout=12)
                self.assertEqual(attempt.returncode, exit_code, attempt.stderr)
                expected = broken if exit_code else broken.replace("return 0", "return 1")
                for name in paths:
                    self.assertEqual((root / name).read_text(encoding="utf-8"), expected)

    def test_public_pass_with_a_regression_becomes_a_rejected_preference(self):
        case = Repair("sample.py", "one", "return 1", "return 0", "Always return 1.", "",
                      "assert one(1) == 1\n", "assert one(2) == 1\n")
        broken = "def one(value):\n    return 0\n"
        reference = broken.replace("return 0", "return 1")
        observed = ([(CHECK, 1, "AssertionError")], [], (2, "    return value"))
        result = {"prompt": case.contract, "verified_patch": False}
        chosen, rejected, evidence = patch_preference(case, reference, result, observed, broken, {})
        self.assertEqual(chosen["messages"][:-1], rejected["messages"][:-1])
        self.assertEqual(parse(chosen["messages"][-1]["content"], broken), (2, "    return 1"))
        self.assertEqual(parse(rejected["messages"][-1]["content"], broken), (2, "    return value"))
        self.assertEqual(evidence["reason"], "public_pass_independent_fail")

    def test_exported_repair_keeps_receipt_without_training_on_the_transaction_script(self):
        path = "experiments/test_model.py"
        broken = "def count():\n    return 0\n"
        choice = 2, "    return 1"
        commands = [
            (CHECK, 1, "AssertionError\n"),
            (["cat", "--", path], 0, broken),
            (trial_argv(path, broken, choice, CHECK), 0, f"{TRIAL_ACCEPTED}\nPASS-42\n"),
            (CHECK, 0, "PASS-42\n"),
        ]
        result = {"passed": True, "verified_patch": True, "workspace_intact": True, "changed_line": 2,
                  "expected_marker": "PASS-42", "observed_successful_recheck": True,
                  "commands": [{"command": "exec -- " + join(argv), "exit_code": status,
                                "aggregated_output": output} for argv, status, output in commands]}
        terminal, patch = dataset_rows(result, "Fix count and rerun the check.", path, broken, {})
        self.assertEqual([m["tool_calls"][0]["function"]["arguments"]["argv"]
                          for m in terminal["messages"] if "tool_calls" in m],
                         [CHECK, ["cat", "--", path], CHECK])
        self.assertIn(TRIAL_ACCEPTED, terminal["messages"][-4]["content"])
        self.assertEqual(terminal["messages"][-1]["content"], "PASS-42")
        self.assertEqual(parse(patch["messages"][-1]["content"], broken), choice)
        result["verified_patch"] = False
        self.assertIsNone(dataset_rows(result, "Fix count and rerun the check.", path, broken, {}))

    def test_native_export_uses_scoped_line_numbers_and_rechecks_the_patch(self):
        path = "experiments/test_model.py"
        observed = "def count():\n    return 0\n"
        broken = "# Fixture\n" + observed
        case = Repair("test_model.py", "count", "return 1", "return 0", "Return one.", "",
                      "assert count() == 1\n", "assert type(count()) is int\n")
        commands = [(CHECK, 1, "AssertionError\n"), (["python3", "-c", READ_FUNCTION, path, "count"], 0, observed),
                    (CHECK, 0, "PASS-42\n")]
        result = {"passed": True, "verified_patch": True, "workspace_intact": True, "changed_line": 3,
                  "expected_marker": "PASS-42", "observed_successful_recheck": True,
                  "applied_replacement": "    return 1", "prompt": f"Fix count() in `{path}`.",
                  "commands": [{"command": "exec -- " + join(argv), "exit_code": status,
                                "aggregated_output": output} for argv, status, output in commands]}
        row = native_patch_row(case, result, path, broken, {})
        self.assertEqual(parse(row["messages"][-1]["content"], observed), (2, "    return 1"))
        self.assertNotIn("# Fixture", row["messages"][-2]["content"])
        result["applied_replacement"] = "    return True"
        with self.assertRaisesRegex(ValueError, "Independent replay"):
            native_patch_row(case, result, path, broken, {})

    def test_workspace_check_covers_nested_active_and_archived_sources(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "repair fixtures" / "tag" / "model.py"
            archived = root / "archived" / "tag" / "model.py"
            for path in (source, archived):
                path.parent.mkdir(parents=True)
                path.write_bytes(b"original")
            fixtures = {archived: b"original"}
            self.assertTrue(exact_workspace(root, source, fixtures))
            extra = archived.with_name("extra.py")
            extra.touch()
            self.assertFalse(exact_workspace(root, source, fixtures))
            extra.unlink()
            archived.write_bytes(b"modified")
            self.assertFalse(exact_workspace(root, source, fixtures))

    def test_delta_targets_preserve_indentation_on_insertions_and_deletions(self):
        for original, replacement in (("return stack.pop()", "return stack.pop(-1)"),
                                      ("return value.replace('a', 'b', 1)", "return value.replace('a', 'b')")):
            with self.subTest(original=original):
                source = "def f():\r\n    " + original + "\r\n"
                proposal = delta_answer(source, 2, replacement)
                self.assertEqual(parse(proposal, source, delta=True), (2, "    " + replacement))

    def test_delta_rejects_ambiguous_and_missing_source_fragments(self):
        source = "def f(x):\n    return x + x\n"
        for fragment in ("x", "missing"):
            with self.subTest(fragment=fragment):
                proposal = json.dumps({"line": 2, "from": fragment, "to": "1"})
                self.assertIsNone(parse(proposal, source, delta=True))

    def test_a_rejected_edit_is_not_reissued(self):
        source = "def f(order):\n    return order.pop(0)\n"
        proposal = delta_answer(source, 2, "return order.pop(-1)")
        rejected = {(2, "    return order.pop(-1)")}
        self.assertIsNone(parse(proposal, source, rejected, delta=True))

    def test_source_anchors_are_unique_text_on_the_selected_line(self):
        source = 'def f(x):\n    # unused hint\n    return x + x + "a"\n    \n'
        anchors = set(source_anchors(source))
        self.assertIn((3, '"a"'), anchors)
        self.assertNotIn((3, "x"), anchors)
        self.assertTrue(all(line == 3 for line, _ in anchors))
        self.assertEqual(json.loads(anchor_prefix(3, '"a"') + 'b"}'), {"line": 3, "from": '"a"', "to": "b"})

    def test_token_constraints_stop_at_the_free_replacement(self):
        vocabulary = list(range(12))
        constraint = AnchorTokens(([1, 2, 3], [1, 4, 5]), len(vocabulary))
        self.assertEqual(constraint.allowed([]), [1])
        self.assertEqual(constraint.allowed([1]), [2, 4])
        self.assertEqual(constraint.allowed([1, 2]), [3])
        self.assertEqual(constraint.allowed([1, 2, 3]), vocabulary)
        self.assertEqual(constraint.allowed([1, 2, 3, 11]), vocabulary)

    def test_source_view_remaps_the_patch_to_the_original_line(self):
        code = "def f(items):\n    return items.pop(0)\n"
        source = "# Scratch context\n\n   \n" + code
        view, offset = source_view(source)
        self.assertEqual(view, code)
        text = delta_answer(view, 2, "return items.pop(-1)")
        self.assertEqual(parse(restore_line_number(text, offset), source, delta=True), (5, "    return items.pop(-1)"))

    def test_replacement_prompt_keeps_the_focus_after_leading_comments(self):
        source = "# build context\n\ndef f(value):\n    return value + 1\n"
        text = replacement_prompt("Fix the arithmetic", "AssertionError", source, 4, [(4, "    return value + 2", "Still fails")])
        self.assertIn("Replace only source line 2: return value + 1", text)
        self.assertIn("Previous rejected edit: return value + 2", text)
        self.assertNotIn("# build context", text)
