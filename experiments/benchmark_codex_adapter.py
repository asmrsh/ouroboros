"""Run real Codex scenarios on an adapter attached to its training base."""

import argparse
import asyncio
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import torch

from benchmark_codex_session import LOOKUP_TOOL, run
from local_responses_gateway import Gateway
from train_local_agent import install_adapters


def load_adapter(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    adapters = install_adapters(model, checkpoint["parameters"]["rank"])
    weights = checkpoint["weights"]
    names = {f"{name}.{matrix}" for name in adapters for matrix in ("down", "up")}
    if set(weights) != names:
        raise ValueError("The adapter's layers do not match the base model.")
    with torch.no_grad():
        for name, adapter in adapters.items():
            for matrix in ("down", "up"):
                destination = getattr(adapter, matrix)
                source = weights[f"{name}.{matrix}"]
                if destination.shape != source.shape or not source.isfinite().all():
                    raise ValueError(f"Invalid adapter matrix {name}.{matrix}")
                destination.copy_(source)
    model.to("cuda").eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", nargs=2, metavar=("SCENARIO", "SEED"), action="append", required=True)
    args = parser.parse_args()
    cases = [(scenario, int(seed)) for scenario, seed in args.case]
    args.output.mkdir(parents=True)
    model = "ouroboros-0.4.0"
    config = SimpleNamespace(
        port=0, ollama_url="http://127.0.0.1:1", context=16384, threads=2,
        cpu_only=False, trace=False, compact_codex=False, stop_repeated_exec=True,
        forward_tool=[LOOKUP_TOOL], exec_argv=True, exec_argv_only=True,
        raw_model=[model], multi_step_model=[model], nonthinking_tool_model=[model], reasoning_model=[],
        reasoning_budget=0, output_tokens=160, qwen_template=str(args.base), chat_template=None,
        hf_model_path=args.base, hf_device="cuda", advertise_model=[model],
    )
    with Gateway(config) as server:
        load_adapter(server.local_hf.model, args.adapter)
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            for scenario, seed in cases:
                print(f"{scenario}, seed {seed}", flush=True)
                asyncio.run(run(SimpleNamespace(
                    scenario=scenario, seed=seed, model=model,
                    base_url=f"http://127.0.0.1:{server.server_port}/v1",
                    timeout=12, startup_timeout=12, lookup_alias=LOOKUP_TOOL,
                    lookup_parameter="key", lookup_english=True,
                    output=args.output / f"{scenario}-{seed}.jsonl", training_instructions=False,
                )))
        finally:
            server.shutdown()
            worker.join()


if __name__ == "__main__":
    main()
