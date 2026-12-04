"""Merge a local LoRA into its training base and verify the Ollama import."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def definition(model):
    return subprocess.check_output(["ollama", "show", "--modelfile", model], text=True)


def model_blob(modelfile):
    lines = [line.split(maxsplit=1)[1] for line in modelfile.splitlines() if line.startswith("FROM ")]
    if len(lines) != 1:
        raise ValueError("Expected one FROM directive in the Ollama Modelfile")
    path = Path(lines[0])
    if not path.is_absolute() or not path.is_file():
        raise ValueError(f"Ollama did not return a readable model blob: {path}")
    return path


def with_blob(modelfile, blob):
    return "\n".join(f"FROM {blob}" if line.startswith("FROM ") else line for line in modelfile.splitlines()) + "\n"


def verify_space(run_dir, store, estimate):
    for path in (run_dir, store):
        subprocess.run(["findmnt", "-T", str(path), "-no", "TARGET,SOURCE,FSTYPE"], check=True)
    subprocess.run(["df", "-h", str(run_dir), str(store)], check=True)
    shared = run_dir.stat().st_dev == store.stat().st_dev
    if shared and shutil.disk_usage(run_dir).free < 2 * estimate:
        raise ValueError("Insufficient shared space for the temporary GGUF and Ollama import")
    if not shared and any(shutil.disk_usage(path).free < estimate for path in (run_dir, store)):
        raise ValueError("Insufficient space for the GGUF export or Ollama import")


def import_model(model, run_dir, base, template):
    weights = run_dir / "adapter.pt"
    report = json.loads((run_dir / "training.json").read_text())
    checkpoint = model_blob(definition(base))
    if not weights.is_file() or report["base"] != checkpoint.name:
        raise ValueError("The adapter and its recorded base must match the supplied Ollama base")
    destination = run_dir / "Modelfile"
    create_log = run_dir / "ollama-create.log"
    exists = subprocess.run(["ollama", "show", model], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if destination.exists() or exists.returncode == 0:
        raise ValueError("Use an unused model tag and a run directory without an installed Modelfile")
    layout = definition(template)
    estimate = checkpoint.stat().st_size + 128 * 1024 * 1024
    verify_space(run_dir, checkpoint.parent, estimate)
    exporter = Path(__file__).with_name("export_local_agent_gguf.py")
    with TemporaryDirectory(prefix="ollama-import-", dir=run_dir) as directory:
        scratch = Path(directory)
        merged = scratch / "model.gguf"
        subprocess.run([sys.executable, "-B", str(exporter), "--base", str(checkpoint), "--adapter", str(weights),
                        "--output", str(merged)], check=True)
        definition_file = scratch / "Modelfile"
        definition_file.write_text(with_blob(layout, merged))
        with create_log.open("a") as log:
            subprocess.run(["ollama", "create", model, "-f", str(definition_file)], check=True, stdout=log, stderr=log)
        installed = model_blob(definition(model))
        subprocess.run(["cmp", "--silent", str(merged), str(installed)], check=True)
        with destination.open("x") as manifest:
            manifest.write(with_blob(layout, installed))
    print(f"Verified {model}: {installed.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--base-model", default="qwen3:8b")
    parser.add_argument("--template-model")
    args = parser.parse_args()
    import_model(args.model, args.run_dir.resolve(), args.base_model, args.template_model or args.base_model)


if __name__ == "__main__":
    main()
