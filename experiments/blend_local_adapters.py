"""Blend the effective LoRA weight updates of two checkpoints on the same base."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch


def read_checkpoint(path):
    report = json.loads((path / "training.json").read_text(encoding="utf-8"))
    checkpoint = path / "adapter.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    rank = state["parameters"]["rank"]
    if type(rank) is not int or rank < 1 or report["rank"] != rank:
        raise ValueError(f"Invalid adapter rank in {checkpoint}")
    weights = state["weights"]
    names = {key.rsplit(".", 1)[0] for key in weights}
    if not names or set(weights) != {f"{name}.{field}" for name in names for field in ("up", "down")}:
        raise ValueError(f"Each adapter projection must have both matrices in {checkpoint}")
    return report, rank, weights, names, checkpoint


def blend(left, right, output, right_weight):
    left_report, left_rank, left_weights, left_names, left_path = read_checkpoint(left)
    right_report, right_rank, right_weights, right_names, right_path = read_checkpoint(right)
    if left_report["base"] != right_report["base"] or left_names != right_names:
        raise ValueError("Adapters must use the same base and projections.")
    weights = {}
    for name in sorted(left_names):
        up = f"{name}.up"
        down = f"{name}.down"
        left_up, left_down = left_weights[up].float(), left_weights[down].float()
        right_up, right_down = right_weights[up].float(), right_weights[down].float()
        tensors = (left_up, left_down, right_up, right_down)
        if (any(tensor.ndim != 2 or not tensor.isfinite().all() for tensor in tensors)
                or left_up.shape != (right_up.shape[0], left_rank)
                or right_up.shape[1] != right_rank or left_down.shape[0] != left_rank
                or right_down.shape != (right_rank, left_down.shape[1])):
            raise ValueError(f"Incompatible adapter matrices for {name}")
        # Concatenated factors preserve the weighted sum of the two matrix products.
        weights[up] = torch.cat(((1 - right_weight) * left_up, right_weight * right_up), dim=1)
        weights[down] = torch.cat((left_down, right_down), dim=0)
    rank = left_rank + right_rank
    output.mkdir(parents=True)
    torch.save({"parameters": {"rank": rank, "steps": 0}, "weights": weights}, output / "adapter.pt")
    report = {"base": left_report["base"], "rank": rank, "steps": 0, "operation": "weighted_lora_update",
              "sources": [{"adapter": str(path.resolve()), "sha256": sha256(path.read_bytes()).hexdigest(),
                           "weight": weight} for path, weight in ((left_path, 1 - right_weight), (right_path, right_weight))]}
    (output / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--right-weight", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.right_weight < 1 or args.output.exists():
        parser.error("Use a weight strictly between zero and one and a new output directory.")
    blend(args.left, args.right, args.output, args.right_weight)


if __name__ == "__main__":
    main()
