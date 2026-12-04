from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from evolve_language import Engine
from train_language_stages import CONTEXT, encode, language_windows


class LanguageWindows(unittest.TestCase):
    def test_evolution_uses_matched_evaluation_seeds_despite_different_proposal_draws(self):
        adaptive = Engine(None, None, None, 42, 3)
        uniform = Engine(None, None, None, 42, 3, uniform=True)
        for generation in range(1, 8):
            for _ in range(generation * 2):
                adaptive.rng.random()
            uniform.rng.random()
            self.assertEqual(adaptive.generation_seed(generation), uniform.generation_seed(generation))
        self.assertNotEqual(adaptive.generation_seed(7), adaptive.generation_seed(8))

    def test_corpus_without_a_complete_window_is_rejected(self):
        for documents in ([], [""], ["a" * CONTEXT, "b" * CONTEXT]):
            with self.subTest(lengths=list(map(len, documents))):
                with self.assertRaises(ValueError):
                    language_windows(iter(documents))

    def test_next_token_targets_stay_within_each_document(self):
        first = "a" * CONTEXT + "b"
        second = "b" * CONTEXT + "c"
        inputs, targets = language_windows(iter([first, "short", second]))
        self.assertEqual(tuple(inputs.shape), (2, CONTEXT))
        self.assertEqual(tuple(targets.shape), (2, CONTEXT))
        self.assertEqual(inputs.tolist(), [encode(first)[:-1], encode(second)[:-1]])
        self.assertEqual(targets.tolist(), [encode(first)[1:], encode(second)[1:]])
