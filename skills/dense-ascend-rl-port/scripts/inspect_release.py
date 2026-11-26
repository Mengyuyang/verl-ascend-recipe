"""Inventory an HF release without importing model code or loading tensor data."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


def verify_qwen3_8b(config, tensors):
    expected = dict(model_type="qwen3", num_hidden_layers=36, hidden_size=4096,
                    intermediate_size=12288, num_attention_heads=32, num_key_value_heads=8,
                    head_dim=128, vocab_size=151936, tie_word_embeddings=False)
    for name, value in expected.items():
        if config.get(name) != value:
            raise ValueError(f"Qwen3-8B Dense config mismatch: {name}")
    base = {"model.embed_tokens.weight": [151936,4096], "lm_head.weight": [151936,4096],
            "model.norm.weight": [4096]}
    per_layer = {"self_attn.q_proj": [4096,4096], "self_attn.k_proj": [1024,4096],
                 "self_attn.v_proj": [1024,4096], "self_attn.o_proj": [4096,4096],
                 "self_attn.q_norm": [128], "self_attn.k_norm": [128],
                 "mlp.gate_proj": [12288,4096], "mlp.up_proj": [12288,4096],
                 "mlp.down_proj": [4096,12288], "input_layernorm": [4096],
                 "post_attention_layernorm": [4096]}
    for layer in range(36):
        for name, shape in per_layer.items():
            base[f"model.layers.{layer}.{name}.weight"] = shape
    for name, shape in base.items():
        if tensors.get(name, {}).get("shape") != shape:
            raise ValueError(f"missing or incorrect shape: {name}, expected {shape}")
    return dict(verified=len(base), extra_keys=sorted(tensors.keys() - base.keys()))


def inspect(root, verify=False):
    config_file = root / "config.json"
    config = json.loads(config_file.read_bytes())
    index = root / "model.safetensors.index.json"
    mapping = json.loads(index.read_bytes())["weight_map"] if index.exists() else {}
    names = sorted(set(mapping.values())) if mapping else ["model.safetensors"]
    tensors = {}
    for name in names:
        shard = (root / name).resolve()
        shard.relative_to(root.resolve())
        with shard.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if not 2 <= size <= min(100_000_000, shard.stat().st_size - 8):
                raise ValueError(f"invalid header: {name}")
            header = json.loads(stream.read(size))
            header.pop("__metadata__", None)
            for key, entry in header.items():
                begin, end = entry["data_offsets"]
                if not 0 <= begin <= end <= shard.stat().st_size - 8 - size:
                    raise ValueError(f"invalid offsets: {key}")
                if key in tensors or (mapping and mapping.get(key) != name):
                    raise ValueError(f"duplicate or misindexed key: {key}")
                tensors[key] = {"shape": entry["shape"], "dtype": entry["dtype"]}
    if mapping and tensors.keys() != mapping.keys():
        raise ValueError("shard index and headers disagree")
    # Group indexed layer/expert families but keep all distinct shapes and dtypes.
    groups = Counter((re.sub(r"(?<=\.)\d+(?=\.)", "*", key), tuple(v["shape"]), v["dtype"])
                     for key, v in tensors.items())
    fields = ("architectures", "model_type", "hidden_size", "intermediate_size", "num_hidden_layers",
              "num_attention_heads", "num_key_value_heads", "head_dim", "vocab_size", "tie_word_embeddings",
              "hidden_act", "rms_norm_eps", "rope_theta", "rope_scaling", "rope_parameters",
              "max_position_embeddings", "torch_dtype", "dtype")
    contract = {"qwen3_8b_contract": verify_qwen3_8b(config, tensors)} if verify else {}
    return {**contract, "config": {k:config[k] for k in fields if k in config}, "config_sha256": hashlib.sha256(config_file.read_bytes()).hexdigest(),
            "shards": names, "tensor_count": len(tensors),
            "weight_families": [dict(key=k, shape=s, dtype=d, count=n)
                                for (k, s, d), n in sorted(groups.items())]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--qwen3-8b", action="store_true", help="verify the 399 standard HF tensor names and shapes")
    args = p.parse_args()
    print(json.dumps(inspect(args.model, args.qwen3_8b), indent=2, ensure_ascii=False))
