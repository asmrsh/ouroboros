import ast
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from pretrain_code import batches, corpus, infill_coverage, python_function_signatures, python_overlap_report


class CodeInfill(unittest.TestCase):
    def test_pretrain_exclusion_applies_to_the_audit_and_the_training_reader(self):
        body = ("def process(values):\n    result = []\n    for value in values:\n"
                "        if value > 2:\n            result.append(value * 2)\n    return result\n")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            train, dev = root / "train", root / "dev"
            train.mkdir()
            dev.mkdir()
            reserved = train / "candidate.py"
            reserved.write_text(body)
            (dev / "holdout.py").write_text(body)
            (train / "retained.py").write_text("print('another document')\n")
            before = python_overlap_report((), (train,), (dev,), ())
            self.assertEqual(before["comparisons"]["train/dev"]["syntax"]["shared_signatures"], 1)
            after = python_overlap_report((), (train,), (dev,), (), (reserved,))
            self.assertEqual(after["comparisons"]["train/dev"]["syntax"]["shared_signatures"], 0)
            texts, info = corpus((), (train,), (reserved,), set())
            self.assertEqual(info["documents"], 1)
            self.assertEqual(texts, ["print('another document')\n"])

    def test_python_overlap_ignores_formatting_and_matches_local_renames(self):
        def signature(source):
            return python_function_signatures(ast.parse(source).body[0])

        original = signature("def floor(scores, limit):\n    result = scores + limit\n    return max(0, result)\n")
        formatted = signature("def floor(scores,limit): # comment\n    result=scores+limit\n    return max(0,result)\n")
        renamed = signature("def cap(values, threshold):\n    total = values + threshold\n    return max(0, total)\n")
        changed = signature("def cap(values, threshold):\n    total = values + threshold\n    return min(0, total)\n")
        self.assertEqual(original, formatted)
        self.assertNotEqual(original["syntax"], renamed["syntax"])
        self.assertEqual(original["renamed"], renamed["renamed"])
        self.assertNotEqual(original["renamed"], changed["renamed"])
        self.assertNotIn("renamed", signature("def f():\n    global shared\n    shared = 1\n"))
        self.assertNotEqual(signature("def f(x=x): return x")["renamed"], signature("def g(y=y): return y")["renamed"])

    def test_short_infill_trains_on_the_missing_span_and_one_end_token(self):
        first = list(range(10, 34))
        second = list(range(40, 64))
        tokens = torch.tensor(first + [0] + second + [0])
        width = 32
        self.assertEqual(infill_coverage(tokens, width, 0)["eligible_windows"], 0)
        eligible = infill_coverage(tokens, width, 0, short_infill=True)["eligible_windows"]
        self.assertEqual(eligible, 8)

        seed, size = 77, 64
        starts = torch.randint(len(tokens) - width, (size,), generator=torch.Generator().manual_seed(seed))
        markers = tuple(torch.tensor([token]) for token in (1, 2, 3))
        inputs, labels = batches(tokens, size, width, torch.Generator().manual_seed(seed),
                                 (1.0, markers, 0, torch.Generator().manual_seed(seed + 1)),
                                 infill_target_only=True, short_infill=True)

        for start, row, targets in zip(starts.tolist(), inputs.tolist(), labels.tolist()):
            if start >= eligible:
                original = tokens[start:start + width + 1].tolist()
                self.assertEqual((row, targets), (original[:-1], original[1:]))
                continue
            suffix = row.index(2)
            middle = row.index(3)
            end = row.index(0)
            missing = row[middle + 1:end]
            self.assertEqual(row[0], 1)
            self.assertEqual(row[1:suffix] + missing + row[suffix + 1:middle], first[start:])
            self.assertEqual(targets[middle:end], missing + [0])
            self.assertEqual(targets[:middle] + targets[end:], [-100] * (width - len(missing) - 1))
            self.assertEqual(row[end:], [0] * (width - end))
