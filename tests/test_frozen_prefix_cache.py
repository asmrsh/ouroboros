from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from frozen_prefix_cache import load_or_compute


def entry(value):
    data = np.asarray([value], dtype=np.float32)
    return SimpleNamespace(shape=np.asarray(data.shape), data=data, tensor_type=0)


class PrefixCache(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        config = SimpleNamespace(num_hidden_layers=2, hidden_size=1, _attn_implementation="sdpa",
                                 to_dict=lambda: {"num_hidden_layers": 2, "hidden_size": 1})
        self.backbone = SimpleNamespace(config=config, release_file_pages=lambda: None,
                                        weights={"token_embd.weight": entry(1), "blk.0.q.weight": entry(2),
                                                 "blk.1.q.weight": entry(3)})
        self.computed = []

    def compute(self, backbone, records, _):
        offset = float(backbone.weights["blk.0.q.weight"].data[0])
        self.computed.extend(ids for ids, _, _ in records)
        return [torch.tensor(ids, dtype=torch.float32).reshape(1, -1, 1) + offset for ids, _, _ in records]

    def cached(self, *records, group_size=3):
        with redirect_stdout(StringIO()):
            return load_or_compute(self.backbone, records, group_size, self.directory, self.compute)

    def test_key_tracks_tokens_and_frozen_weights_only(self):
        first = ([1, 2], [1, -100], True)
        other = ([9], [9], False)
        self.cached(first, other)
        self.backbone.weights["blk.1.q.weight"] = entry(4)
        changed_labels = (first[0], [-100, 2], False)
        other_value, first_value = self.cached(other, changed_labels)
        self.assertEqual(self.computed, [[1, 2], [9]])
        self.assertEqual(other_value.flatten().tolist(), [11.0])
        self.assertEqual(first_value.flatten().tolist(), [3.0, 4.0])
        self.backbone.weights["blk.0.q.weight"] = entry(5)
        (new_value,) = self.cached(first)
        self.assertEqual(new_value.flatten().tolist(), [6.0, 7.0])
        self.cached(other, group_size=1)
        self.assertEqual(self.computed, [[1, 2], [9], [1, 2], [9]])

    def test_duplicate_ids_and_damaged_cache_files(self):
        record = ([3], [3], False)
        first, duplicate = self.cached(record, record)
        self.assertTrue(torch.equal(first, duplicate))
        self.assertEqual(self.computed, [[3]])
        (path,) = self.directory.glob("*/*.npy")
        path.write_bytes(b"")
        (restored,) = self.cached(record)
        self.assertTrue(torch.equal(first, restored))
        self.assertEqual(self.computed, [[3], [3]])


    def test_cuda_and_cpu_use_separate_cache_entries(self):
        record = ([1, 2], [1, -100], True)
        self.cached(record)
        self.backbone.device = torch.device("cuda")
        with (patch("torch.cuda.get_device_name", return_value="test device"),
              patch("torch.cuda.get_device_capability", return_value=(8, 9))):
            self.cached(record)
            self.cached(record)
        self.assertEqual(self.computed, [[1, 2], [1, 2]])


if __name__ == "__main__":
    unittest.main()
