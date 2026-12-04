"""Merge Qwen3 adapters into their original GGUF, retaining all untouched tensors."""

import argparse
import re
from pathlib import Path

import gguf
import numpy as np
import torch
from safetensors import safe_open


PROJECTIONS = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}
ADAPTER = re.compile(r"model\.layers\.(\d+)\.([^ ]+)\.up")


def read_deltas(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    tensors = checkpoint["weights"]
    result = {}
    for name, value in tensors.items():
        match = ADAPTER.fullmatch(name)
        if match is not None:
            index, projection = match.groups()
            if projection not in PROJECTIONS:
                raise ValueError(f"Unsupported adapter projection: {projection}")
            down = tensors[name.removesuffix(".up") + ".down"]
            result[f"blk.{index}.{PROJECTIONS[projection]}.weight"] = (value, down, name.removesuffix(".up") + ".weight")
    if not result or len(result) * 2 != len(tensors):
        raise ValueError("Unexpected adapter tensor names")
    return result


def write_model(base, adapter, output, reference=None):
    reader = gguf.GGUFReader(base)
    architecture = reader.get_field("general.architecture").contents()
    if architecture != "qwen3":
        raise ValueError(f"Expected Qwen3 architecture, got {architecture!r}")
    deltas = read_deltas(adapter)
    found = {tensor.name for tensor in reader.tensors} & deltas.keys()
    if found != deltas.keys():
        raise ValueError(f"Missing base tensors: {sorted(deltas.keys() - found)}")
    writer = gguf.GGUFWriter(output, arch=architecture, endianess=reader.endianess)
    alignment = reader.get_field("general.alignment")
    if alignment is not None:
        writer.data_alignment = alignment.contents()
    for field in reader.fields.values():
        if field.name == "general.architecture" or field.name.startswith("GGUF."):
            continue
        value = field.contents()
        if value is not None:
            sub_type = field.types[-1] if field.types[0] == gguf.GGUFValueType.ARRAY else None
            writer.add_key_value(field.name, value, field.types[0], sub_type=sub_type)

    for tensor in reader.tensors:
        if tensor.name in deltas:
            shape = tuple(int(dimension) for dimension in tensor.shape[::-1])
            writer.add_tensor_info(tensor.name, shape, np.dtype("float16"), math_bytes(shape))
        else:
            writer.add_tensor_info(tensor.name, tensor.data.shape, tensor.data.dtype, tensor.data.nbytes,
                                   tensor.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    try:
        for tensor in reader.tensors:
            if tensor.name not in deltas:
                writer.write_tensor_data(tensor.data, tensor_endianess=reader.endianess)
                continue
            up, down, torch_name = deltas[tensor.name]
            base_weight = torch.from_numpy(gguf.dequantize(tensor.data, tensor.tensor_type))
            merged = base_weight + 2 * (up @ down)
            if reference is not None:
                torch.testing.assert_close(merged.bfloat16(), reference.get_tensor(torch_name), rtol=0, atol=0)
            writer.write_tensor_data(merged.half().numpy())
    finally:
        writer.close()
    print(f"Wrote {len(deltas)} trained projections to {output}", flush=True)


def math_bytes(shape):
    return int(np.prod(shape)) * 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use an unused output path.")
    torch.set_num_threads(4)
    temp = args.output.with_suffix(".tmp.gguf")
    if temp.exists():
        parser.error(f"Temporary path already exists: {temp}")
    try:
        if args.reference:
            with safe_open(args.reference, framework="pt", device="cpu") as reference:
                write_model(args.base, args.adapter, temp, reference)
        else:
            write_model(args.base, args.adapter, temp)
        temp.rename(args.output)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
