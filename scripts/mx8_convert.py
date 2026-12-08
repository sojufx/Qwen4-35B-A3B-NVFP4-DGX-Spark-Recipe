#!/usr/bin/env python3
import argparse
from collections import defaultdict
from fnmatch import fnmatchcase
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import struct
import tempfile

import ml_dtypes
import numpy as np
from safetensors import safe_open


INDEX = "model.safetensors.index.json"
STAGE_A = {
    "shared_expert": ("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"),
    "attention_output": ("self_attn.o_proj", "linear_attn.out_proj"),
}
STAGE_B = {
    "attention_input": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "gdn_input": ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"),
}
PACKED = {
    "gate_up_proj": ("gate_proj", "up_proj"),
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "in_proj_qkvz": ("in_proj_qkv", "in_proj_z"),
    "in_proj_ba": ("in_proj_b", "in_proj_a"),
}
LAYER_WEIGHT = re.compile(r"(model\.language_model\.layers\.\d+\.)(.+)\.weight")
BLOCK = 32
ROWS = 128
BUF = 8 << 20


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_pairs)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inventory(directory):
    index = read_json(directory / INDEX)
    actual = {}
    headers = {}
    total = 0
    for shard in sorted(directory.glob("*.safetensors")):
        with shard.open("rb") as stream, safe_open(shard, framework="numpy") as tensors:
            header_size = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(header_size), object_pairs_hook=unique_pairs)
            metadata = header.pop("__metadata__", None)
            require(set(header) == set(tensors.keys()), f"Header mismatch: {shard}")
            for key, spec in header.items():
                require(key not in actual, f"Duplicate tensor: {key}")
                actual[key] = shard.name
                total += size(spec)
            headers[shard.name] = (8 + header_size, header, metadata)
    require(actual == index["weight_map"], f"Index does not exactly cover on-disk tensors: {directory}")
    require(index["metadata"]["total_size"] == total, f"Index payload size mismatch: {directory}")
    return index, headers


def size(spec):
    begin, end = spec["data_offsets"]
    return end - begin


def scale_key(key):
    return key.removesuffix(".weight") + ".weight_scale_inv"


def select(index, headers, stage, patterns):
    if stage == "C":
        key = "lm_head.weight"
        require(not patterns or all(fnmatchcase(key, pattern) for pattern in patterns),
                "Stage C only supports lm_head.weight")
        shard = index["weight_map"][key]
        spec = headers[shard][1][key]
        require(spec["dtype"] == "BF16" and spec["shape"] == [248320, 2048],
                "Expected a BF16 [248320, 2048] Qwen4 output head")
        require(scale_key(key) not in index["weight_map"], "Output head already has a scale")
        return {key: "lm_head"}
    categories = STAGE_A | (STAGE_B if stage == "B" else {})
    lookup = {suffix: category for category, suffixes in categories.items() for suffix in suffixes}
    selected = {}
    matched = set()
    for key, shard in index["weight_map"].items():
        match = LAYER_WEIGHT.fullmatch(key)
        if not match or match[2] not in lookup:
            continue
        hits = {pattern for pattern in patterns if fnmatchcase(key, pattern)}
        if patterns and not hits:
            continue
        matched.update(hits)
        spec = headers[shard][1][key]
        require(spec["dtype"] == "BF16" and len(spec["shape"]) == 2 and spec["shape"][1] % BLOCK == 0,
                f"Not a supported BF16 matrix: {key}")
        require(scale_key(key) not in index["weight_map"], f"Scale already exists: {key}")
        selected[key] = lookup[match[2]]
    require(selected and matched == set(patterns), f"Empty selection or unmatched allowlist: {set(patterns) - matched}")
    for key in selected:
        stem, projection, _ = key.rsplit(".", 2)
        for members in PACKED.values():
            if projection in members:
                require(all(f"{stem}.{member}.weight" in selected for member in members),
                        f"Incomplete packed group at {stem}: {members}")
    return selected


def update_config(config, exclusions, selected, original_keys):
    require(config["quant_algo"] == "MIXED_PRECISION", "Expected ModelOpt MIXED_PRECISION")
    modules = {key.removesuffix(".weight") for key in selected}
    require(not modules.intersection(config["quantized_layers"]), "Manifest already quantizes a selected module")
    tensor_parents = {key.rsplit(".", 1)[0] for key in original_keys}
    retained = set()
    for pattern in config[exclusions]:
        if any(fnmatchcase(module, pattern) for module in modules):
            if pattern in modules:
                continue
            require(pattern.endswith("*") and pattern.count("*") == 1, f"Unsupported exclusion: {pattern}")
            retained.update(parent for parent in tensor_parents - modules if fnmatchcase(parent, pattern)
                            and not any(module.startswith(parent + ".") for module in modules))
        else:
            retained.add(pattern)
    config[exclusions] = sorted(retained)
    config["quantized_layers"].update({module: {"quant_algo": "MXFP8", "group_size": BLOCK} for module in modules})


def quantize(original):
    blocks = original.reshape(original.shape[0], -1, BLOCK)
    require(np.isfinite(blocks).all(), "Nonfinite BF16 weight")
    scale = np.max(np.abs(blocks), axis=2) / np.float32(448)
    bits = scale.view(np.uint32)
    codes = (((bits + np.uint32(0x007FFFFF)) & np.uint32(0x7F800000)) >> 23).astype(np.uint8)
    factors = (codes.astype(np.uint32) << 23).view(np.float32)
    scaled = np.divide(blocks, factors[..., None], out=np.zeros_like(blocks), where=factors[..., None] != 0)
    weight = scaled.clip(-448, 448).astype(ml_dtypes.float8_e4m3fn).reshape(original.shape)
    return weight, codes


def read_bf16(stream, row_count, columns):
    raw = stream.read(row_count * columns * 2)
    require(len(raw) == row_count * columns * 2, "Truncated BF16 matrix")
    return (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32).reshape(row_count, columns)


def rewrite(source, output, layout, selected):
    source_base, original, metadata = layout
    header = {}
    offset = 0
    for key, spec in original.items():
        if key not in selected:
            header[key] = dict(spec, data_offsets=[offset, offset + size(spec)])
            offset += size(spec)
            continue
        rows, columns = spec["shape"]
        header[key] = dict(dtype="F8_E4M3", shape=[rows, columns], data_offsets=[offset, offset + rows * columns])
        offset += rows * columns
        count = rows * (columns // BLOCK)
        header[scale_key(key)] = dict(dtype="U8", shape=[rows, columns // BLOCK], data_offsets=[offset, offset + count])
        offset += count
    encoded = json.dumps(header | ({"__metadata__": metadata} if metadata is not None else {}), separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    with source.open("rb") as src, output.open("xb") as dst:
        dst.write(struct.pack("<Q", len(encoded)))
        dst.write(encoded)
        for key, spec in original.items():
            src.seek(source_base + spec["data_offsets"][0])
            if key not in selected:
                remaining = size(spec)
                while remaining:
                    chunk = src.read(min(remaining, BUF))
                    require(chunk, f"Truncated tensor: {key}")
                    dst.write(chunk)
                    remaining -= len(chunk)
                continue
            rows, columns = spec["shape"]
            scales = bytearray()
            for start in range(0, rows, ROWS):
                original_chunk = read_bf16(src, min(ROWS, rows - start), columns)
                weight, codes = quantize(original_chunk)
                dst.write(weight.tobytes())
                scales.extend(codes.tobytes())
            dst.write(scales)


def compare_tensor(src, dst, original_spec, output_spec, scale_spec, src_base, dst_base):
    src.seek(src_base + original_spec["data_offsets"][0])
    dst.seek(dst_base + output_spec["data_offsets"][0])
    rows, columns = original_spec["shape"]
    scale_offset = dst_base + scale_spec["data_offsets"][0]
    signal = squared_error = max_abs_error = 0.0
    for start in range(0, rows, ROWS):
        row_count = min(ROWS, rows - start)
        original = read_bf16(src, row_count, columns)
        quantized = np.frombuffer(dst.read(row_count * columns), dtype=ml_dtypes.float8_e4m3fn)
        next_weight = dst.tell()
        dst.seek(scale_offset + start * (columns // BLOCK))
        codes = np.frombuffer(dst.read(row_count * (columns // BLOCK)), dtype=np.uint8)
        dst.seek(next_weight)
        factors = (codes.astype(np.uint32) << 23).view(np.float32)
        restored = quantized.astype(np.float32).reshape(-1, BLOCK) * factors[:, None]
        diff = restored.reshape(original.shape).astype(np.float64) - original
        signal += float(np.sum(original.astype(np.float64) ** 2))
        squared_error += float(np.sum(diff ** 2))
        max_abs_error = max(max_abs_error, float(np.max(np.abs(diff))))
    relative_l2 = (squared_error / signal) ** 0.5 if signal else 0.0
    require(np.isfinite(relative_l2) and relative_l2 <= 0.05, f"Unexpected quantization error: {relative_l2}")
    return relative_l2, max_abs_error


def validate(source, directory, index, source_headers, selected, stage):
    candidate, headers = inventory(directory)
    expected_map = index["weight_map"] | {scale_key(key): index["weight_map"][key] for key in selected}
    require(candidate["weight_map"] == expected_map, "Unexpected candidate weight-map changes")
    categories = defaultdict(lambda: dict(tensors=0, bf16_removed=0, fp8_added=0, scales_added=0, net_saved=0))
    results = {}
    identical = 0
    shard_modes = {}
    for shard, (src_base, original, _) in source_headers.items():
        dst_base, rewritten, _ = headers[shard]
        same_inode = (source / shard).samefile(directory / shard)
        shard_modes[shard] = "hardlinked" if same_inode else "rewritten"
        with (source / shard).open("rb") as src, (directory / shard).open("rb") as dst:
            for key, spec in original.items():
                entry = rewritten[key]
                if key not in selected:
                    require((entry["dtype"], entry["shape"], size(entry)) == (spec["dtype"], spec["shape"], size(spec)),
                            f"Unexpected tensor schema change: {key}")
                    if not same_inode:
                        src.seek(src_base + spec["data_offsets"][0])
                        dst.seek(dst_base + entry["data_offsets"][0])
                        remaining = size(spec)
                        while remaining:
                            length = min(remaining, BUF)
                            require(src.read(length) == dst.read(length), f"Unexpected tensor data change: {key}")
                            remaining -= length
                    identical += 1
                    continue
                scale = rewritten[scale_key(key)]
                rows, columns = spec["shape"]
                require(entry["dtype"] == "F8_E4M3" and entry["shape"] == spec["shape"]
                        and scale["dtype"] == "U8" and scale["shape"] == [rows, columns // BLOCK], key)
                relative_l2, max_abs = compare_tensor(src, dst, spec, entry, scale, src_base, dst_base)
                category = selected[key]
                counts = dict(tensors=1, bf16_removed=size(spec), fp8_added=size(entry), scales_added=size(scale),
                              net_saved=size(spec) - size(entry) - size(scale))
                for name, count in counts.items():
                    categories[category][name] += count
                results[key] = dict(category=category, shape=spec["shape"], relative_l2=relative_l2, max_abs_error=max_abs)
    return dict(stage=stage, source_index_sha256=hashlib.sha256((source / INDEX).read_bytes()).hexdigest(),
                input_payload_bytes=index["metadata"]["total_size"], output_payload_bytes=candidate["metadata"]["total_size"],
                categories=categories, tensors=results, untouched_tensors=identical,
                output_tensor_count=len(expected_map), shards=shard_modes)


def build(source, output, stage, patterns):
    require(source.is_dir() and not output.exists() and source not in output.parents and source != output,
            "Source must exist; output must be new and outside it")
    require(output.parent.stat().st_dev == source.stat().st_dev, "Output and source must share a filesystem")
    index, headers = inventory(source)
    selected = select(index, headers, stage, patterns)
    changed_shards = {index["weight_map"][key] for key in selected}
    require(shutil.disk_usage(output.parent).free > sum((source / shard).stat().st_size for shard in changed_shards) + (1 << 30),
            "Not enough free space for rewritten shards plus 1 GiB headroom")
    main_config = read_json(source / "config.json")
    hf_config = read_json(source / "hf_quant_config.json")
    flat, nested = main_config["quantization_config"], hf_config["quantization"]
    require(flat["quantized_layers"] == nested["quantized_layers"], "Source manifest mismatch")
    if stage == "C":
        require(read_json(source / "mx8-validation.json")["stage"] == "B",
                "Stage C requires a validated stage B source")
    update_config(flat, "ignore", selected, index["weight_map"])
    update_config(nested, "exclude_modules", selected, index["weight_map"])
    flat["kv_cache_quant_algo"] = nested["kv_cache_quant_algo"]
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as work:
        directory = Path(work) / "checkpoint"
        directory.mkdir()
        for entry in source.iterdir():
            if entry.name in {INDEX, "config.json", "hf_quant_config.json", ".cache",
                              "mx8-validation.json", "mx8-loader-validation.json"}:
                continue
            target = directory / entry.name
            if entry.name in changed_shards:
                rewrite(entry, target, headers[entry.name], selected)
            elif entry.name in headers:
                os.link(entry, target)
            elif entry.is_dir():
                shutil.copytree(entry, target)
            elif entry.is_file():
                shutil.copy2(entry, target)
        updated_index = read_json(source / INDEX)
        for key in selected:
            shard = index["weight_map"][key]
            updated_index["weight_map"][scale_key(key)] = shard
            rows, columns = headers[shard][1][key]["shape"]
            updated_index["metadata"]["total_size"] -= rows * (columns - columns // BLOCK)
        write_json(directory / INDEX, updated_index)
        write_json(directory / "config.json", main_config)
        write_json(directory / "hf_quant_config.json", hf_config)
        report = validate(source, directory, index, headers, selected, stage)
        report["peak_rss_kib_linux"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write_json(directory / "mx8-validation.json", report)
        require(not output.exists(), f"Output appeared during conversion: {output}")
        directory.rename(output)
    print(json.dumps({"output": str(output), "peak_rss_kib_linux": report["peak_rss_kib_linux"],
                      "categories": report["categories"]}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Build and validate a separate Qwen4 ModelOpt MXFP8 checkpoint on CPU")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("A", "B", "C"), default="A")
    parser.add_argument("--allow", action="append", default=[], metavar="WEIGHT_GLOB",
                        help="Repeatable narrowing filter within the selected stage's supported weights")
    args = parser.parse_args()
    build(args.source.resolve(), args.output.resolve(), args.stage, args.allow)


if __name__ == "__main__":
    main()
