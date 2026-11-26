"""Compare a candidate dense Qwen3 GQA layout with the installed bridge on real weights."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import mindspeed.megatron_adaptor  # apply the Ascend patches before loading MCore
from safetensors import safe_open
from megatron.bridge.models.conversion.param_mapping import merge_qkv_weights


def main(root, tp):
    cfg = json.loads((root / "config.json").read_bytes())
    if (cfg.get("model_type"), cfg.get("hidden_size"), cfg.get("num_hidden_layers"), cfg.get("num_attention_heads"), cfg.get("num_key_value_heads"), cfg.get("head_dim")) != ("qwen3", 4096, 36, 32, 8, 128):
        raise ValueError("Expected Qwen3-8B dense checkpoint.")
    h, kv, dim, width = (cfg[k] for k in ("num_attention_heads", "num_key_value_heads",
                                           "head_dim", "hidden_size"))
    if tp < 1 or h % kv or kv % tp:
        raise ValueError("expected complete GQA groups on every TP rank")
    spec = SimpleNamespace(num_attention_heads=h, num_query_groups=kv, kv_channels=dim,
                           hidden_size=width)
    index = root / "model.safetensors.index.json"
    shard_for = json.loads(index.read_bytes())["weight_map"] if index.exists() else {}
    count = 0
    for layer in range(cfg["num_hidden_layers"]):
        projections = []
        for proj in ("q", "k", "v"):
            key = f"model.layers.{layer}.self_attn.{proj}_proj.weight"
            with safe_open(root / shard_for.get(key, "model.safetensors"), framework="pt") as sf:
                projections.append(sf.get_tensor(key))
        q, k, v = projections
        candidate = torch.cat([t.reshape(kv, -1, dim, width) for t in projections], dim=1)
        oracle = merge_qkv_weights(spec, q, k, v)
        candidate = candidate.reshape(-1, width)
        if candidate.shape != oracle.shape or candidate.dtype != oracle.dtype:
            raise ValueError(f"shape or dtype differs at layer {layer}")
        for rank, (actual, expected) in enumerate(zip(candidate.chunk(tp), oracle.chunk(tp))):
            if not torch.equal(actual, expected):
                row = int((actual != expected).any(1).int().argmax())
                col = int((actual[row] != expected[row]).int().argmax())
                raise ValueError(f"mapping disagreement at layer={layer}, tp_rank={rank}, local_row={row}, col={col}")
        if torch.equal(torch.cat(projections), oracle):
            raise ValueError(f"negative control indistinguishable at layer {layer}")
        count += 1
    print(json.dumps(dict(layers=count, tp=tp, shards_compared=count*tp,
                          equal=True, naive_concat_rejected=count)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument('--tp', type=int, default=4)
    args = p.parse_args()
    main(args.model, args.tp)
