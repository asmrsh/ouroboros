import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from benchmark_git_repairs import audit_split, read_repairs, repair_outcome, split


class GitRepairSplit(unittest.TestCase):
    def test_split_reserves_related_revisions_blobs_and_tests(self):
        def repair(name, **changes):
            row = {"path": f"{name}.py", "commit": f"{name}-fix", "parent": f"{name}-parent",
                   "old_source_sha256": f"{name}-old", "fixed_source_sha256": f"{name}-fixed",
                   "removed": "return False\n", "replacement": "return True\n",
                   "tests": [f"tests/test_{name}.py::test_case"]}
            row.update(changes)
            return row

        heldout = repair("reserved")
        related = [
            repair("revision", parent=heldout["commit"], removed=""),
            repair("blob", old_source_sha256=heldout["fixed_source_sha256"], removed=""),
            repair("test", tests=heldout["tests"], removed=""),
        ]
        clean = repair("clean", removed="")
        self.assertEqual(audit_split(related, [heldout])["overlap"], {
            "paths": [],
            "revisions": [heldout["commit"]],
            "source_blobs": [heldout["fixed_source_sha256"]],
            "tests": heldout["tests"],
        })
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, train, test = (root / name for name in ("source.jsonl", "train.jsonl", "test.jsonl"))
            source.write_text("".join(json.dumps(row) + "\n" for row in [heldout, *related, clean]),
                              encoding="utf-8")
            split([source], train, test, 1)
            self.assertEqual(read_repairs(train), [clean])
            self.assertEqual(read_repairs(test), [heldout])

    def test_regression_does_not_change_the_public_selection(self):
        selected = {"visible": True, "independent": False}
        later = {"visible": True, "independent": True}
        outcome = repair_outcome([selected, later], [], ["independent"])
        self.assertEqual(outcome["status"], "regression_failed")
        self.assertFalse(outcome["selected_independently_verified"])
        self.assertTrue(outcome["independently_verified"])

    def test_missing_regression_evidence_is_never_a_verified_repair(self):
        selected = {"visible": True, "independent": None}
        self.assertEqual(repair_outcome([selected], [], [])["status"], "regression_unavailable")
        self.assertEqual(repair_outcome([selected], [], ["independent"])["status"], "regression_inconclusive")
        self.assertEqual(repair_outcome([], [], ["independent"])["status"], "public_failed")
