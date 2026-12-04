"""Apply an exported low-rank adapter only during response generation."""

from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

def residual(module, inputs, output, *, down, up, scale):
    return output + scale * F.linear(F.linear(inputs[0], down), up)


class ResponseLoRA:
    def __init__(self, model, model_path, path):
        from sft_code_agent import identity

        state = torch.load(path, map_location="cpu", weights_only=True)
        parameters, weights = state["parameters"], state["weights"]
        rank = parameters["rank"]
        if (type(rank) is not int or rank <= 0 or not weights
                or state["base_sha256"] != identity(Path(model_path) / "model.safetensors")
                or state["tokenizer_sha256"] != identity(Path(model_path) / "tokenizer.json")):
            raise ValueError("The response adapter must match its base checkpoint and tokenizer.")
        names = {name.rsplit(".", 1)[0] for name in weights}
        if set(weights) != {f"{name}.{field}" for name in names for field in ("up", "down")}:
            raise ValueError("Each response adapter projection requires both low-rank matrices.")
        self.projections = []
        for name in sorted(names):
            module = model.get_submodule(name)
            down, up = weights[f"{name}.down"], weights[f"{name}.up"]
            if (not isinstance(module, torch.nn.Linear) or down.shape != (rank, module.in_features)
                    or up.shape != (module.out_features, rank)
                    or not torch.isfinite(down).all() or not torch.isfinite(up).all()):
                raise ValueError(f"Invalid response adapter matrices for {name}.")
            hook = partial(residual, down=down.to(module.weight), up=up.to(module.weight), scale=2.0)
            self.projections.append((module, hook))

    @contextmanager
    def active(self):
        with ExitStack() as stack:
            for module, hook in self.projections:
                stack.callback(module.register_forward_hook(hook).remove)
            yield
