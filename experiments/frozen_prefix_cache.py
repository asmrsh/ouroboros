"""Reuse CPU activations for unchanged Qwen3 prefix weights and token sequences."""

import hashlib
import json
import os
from tempfile import NamedTemporaryFile

import numpy as np
import torch


def prefix_identity(backbone, group_size):
    configuration = {"format": 1, "model": backbone.config.to_dict(),
                     "attention": backbone.config._attn_implementation,
                     "group_size": group_size, "torch": str(torch.__version__),
                     "threads": torch.get_num_threads(), "cpu": torch.backends.cpu.get_cpu_capability(),
                     "matmul_precision": torch.get_float32_matmul_precision()}
    device = getattr(backbone, "device", None)
    if device is not None and device.type == "cuda":
        configuration["cuda"] = {
            "device": torch.cuda.get_device_name(device),
            "compute_capability": torch.cuda.get_device_capability(device),
            "runtime": torch.version.cuda,
        }
    digest = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode())
    frozen_layers = backbone.config.num_hidden_layers - 1
    names = {"token_embd.weight"}
    names.update(name for name in backbone.weights
                 if name.startswith("blk.") and int(name.split(".", 2)[1]) < frozen_layers)
    for name in sorted(names):
        entry = backbone.weights[name]
        digest.update(json.dumps((name, entry.shape.tolist(), int(entry.tensor_type))).encode())
        digest.update(memoryview(entry.data).cast("B"))
    backbone.release_file_pages()
    return digest.hexdigest()


def read_activation(path, expected_shape):
    try:
        values = np.load(path, allow_pickle=False)
    except (EOFError, OSError, ValueError):
        return None
    if not isinstance(values, np.ndarray):
        values.close()
        return None
    if values.dtype == np.float32 and values.shape == expected_shape:
        return torch.from_numpy(values)
    return None


def write_activation(path, activation):
    with NamedTemporaryFile(dir=path.parent, prefix=".activation-", delete=False) as handle:
        scratch = handle.name
        try:
            np.save(handle, activation.numpy(), allow_pickle=False)
            handle.close()
            os.replace(scratch, path)
        finally:
            if os.path.exists(scratch):
                os.unlink(scratch)


def load_or_compute(backbone, records, group_size, cache_dir, compute):
    directory = cache_dir / prefix_identity(backbone, group_size)
    directory.mkdir(parents=True, exist_ok=True)
    by_path = {}
    for index, (ids, _, _) in enumerate(records):
        key = hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()
        by_path.setdefault(directory / f"{key}.npy", []).append(index)

    activated = [None] * len(records)
    missing = {}
    hits = 0
    for path, indices in by_path.items():
        expected = (1, len(records[indices[0]][0]), backbone.config.hidden_size)
        value = read_activation(path, expected)
        if value is None:
            missing[path] = indices
        else:
            hits += len(indices)
            for index in indices:
                activated[index] = value
    print(f"Frozen prefix cache: {hits}/{len(records)} examples loaded, {len(missing)} unique sequences to compute",
          flush=True)
    if missing:
        # Causal attention makes valid sequence positions independent of right padding and other batch rows.
        # Different padded batch shapes can still cause small floating-point differences.
        fresh = compute(backbone, [records[indices[0]] for indices in missing.values()], group_size)
        for (path, indices), value in zip(missing.items(), fresh, strict=True):
            write_activation(path, value)
            for index in indices:
                activated[index] = value
    return activated
