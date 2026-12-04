"""Export a local Qwen3 checkpoint for native assembly inference."""

import argparse
import importlib.util
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory


SHARED = ("syscalls", "math", "matmul", "threads", "tokenizer", "pretok", "transformer")
SPECIAL = {"ENDOFTEXT": "<|endoftext|>", "IM_START": "<|im_start|>", "IM_END": "<|im_end|>",
           "THINK_START": "<think>", "THINK_END": "</think>"}
ORDINARY = {"USER": "user", "ASSISTANT": "assistant", "NL": "Ċ", "NL2": "ĊĊ"}


def token_ids(model_dir, vocab_size):
    tokenizer = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    model = tokenizer["model"]
    if model["type"] != "BPE":
        raise ValueError("The native export requires a byte-level BPE tokenizer.")
    # Stock Qwen3 registers the thinking delimiters as ordinary added tokens.
    added = {token["content"]: token["id"] for token in tokenizer["added_tokens"]}
    ids = {name: added[text] for name, text in SPECIAL.items()}
    ids.update({name: model["vocab"][text] for name, text in ORDINARY.items()})
    if any(not 0 <= token < vocab_size for token in ids.values()):
        raise ValueError("A chat token is outside the model vocabulary.")
    return ids


def export_weights(model_dir, export_script, work, output, ids, config, context):
    spec = importlib.util.spec_from_file_location("llm_asm_export_weights", export_script)
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)

    # The upstream guard defaults to Qwen3's stock token IDs. The companion
    # engine below is assembled with the actual vocabulary for this model.
    exporter.TOK_THINK_END = max(ids.values())
    staged = work / "model"
    staged.mkdir()
    for path in model_dir.iterdir():
        if path.name in {"tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"} or path.suffix == ".safetensors":
            (staged / path.name).symlink_to(path)
    (staged / "config.json").write_text(json.dumps(config), encoding="utf-8")
    exporter.export_model(str(staged), str(output), max_seq_len=context, scale_dtype="fp16")
    with output.open("r+b") as weights:
        if weights.read(8) != b"ASML\x02\0\0\0":
            raise ValueError("Expected an ASML version 2 export.")
        weights.seek(48)  # HDR_EOS_1 and HDR_EOS_2 in ASML v2.
        weights.write(struct.pack("<II", ids["IM_END"], ids["ENDOFTEXT"]))


def build_engine(source, work, output, ids, context, assembler, linker):
    shared = source / "shared"
    constants = (shared / "constants.inc").read_text(encoding="utf-8")
    for name, token in ids.items():
        field = rf"(?m)^(%define[ \t]+TOK_{name}[ \t]+)[0-9]+([ \t]*)$"
        constants, count = re.subn(field, rf"\g<1>{token}\g<2>", constants)
        if count != 1:
            raise ValueError(f"The supplied llm.asm source does not expose TOK_{name} as expected.")
    constants, count = re.subn(r"(?m)^(%define[ \t]+MAX_PROMPT_TOKENS[ \t]+)[0-9]+",
                               lambda match: match[1] + str(context), constants)
    if count != 1:
        raise ValueError("The supplied llm.asm source does not expose MAX_PROMPT_TOKENS.")
    (work / "constants.inc").write_text(constants, encoding="utf-8")
    sources = [shared / f"{name}.asm" for name in SHARED] + [source / "01-qwen3-inference/main.asm"]
    objects = []
    for path in sources:
        obj = work / f"{path.stem}.o"
        subprocess.run([assembler, "-f", "elf64", f"-I{work}/", f"-I{shared}/", "-DFAST_Q8=1", "-DAVX1=0",
                        path, "-o", obj], cwd=work, check=True)
        objects.append(obj)
    subprocess.run([linker, "--gc-sections", "-s", "-z", "noexecstack", "-z", "noseparate-code",
                    *objects, "-o", output], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local Qwen3 safetensors and tokenizer directory")
    parser.add_argument("--llm-asm", type=Path, required=True, help="Local llm.asm source checkout")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the executable and weights")
    parser.add_argument("--context", type=int, help="Cap the exported context length")
    parser.add_argument("--nasm", default="nasm")
    parser.add_argument("--ld", default="ld")
    args = parser.parse_args()
    model, source, output = (path.resolve() for path in (args.model, args.llm_asm, args.output))
    if output.exists():
        parser.error("The output directory already exists.")
    assembler, linker = shutil.which(args.nasm), shutil.which(args.ld)
    if assembler is None or linker is None:
        parser.error("Both NASM and the linker must be executable.")

    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    rope = config.get("rope_parameters") or {}
    if rope.get("rope_type", "default") != "default":
        parser.error("This native experiment requires plain RoPE.")
    config.setdefault("rope_theta", rope.get("rope_theta", 10000.0))
    vocab_size = int(config["vocab_size"])
    ids = token_ids(model, vocab_size)
    context = int(config["max_position_embeddings"])
    if args.context is not None:
        if not 2 <= args.context <= context:
            parser.error(f"Context length must be between 2 and {context}.")
        context = args.context

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="native-transformer-", dir=output.parent) as temp:
        work = Path(temp)
        package = work / "package"
        package.mkdir()
        build_engine(source, work, package / "asm-llm", ids, context, str(Path(assembler).resolve()), linker)
        export_weights(model, source / "scripts/export_weights.py", work, package / "model.asmbin",
                       ids, config, context)
        package.rename(output)
    print(output)


if __name__ == "__main__":
    main()
