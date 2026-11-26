"""Check the instantiated Megatron provider against this local Qwen3-8B HF config."""
import argparse
import json
from pathlib import Path

import mindspeed.megatron_adaptor
from megatron.bridge import AutoBridge


def main(root):
    cfg = json.loads((root / "config.json").read_bytes())
    if (cfg["model_type"], cfg["hidden_size"], cfg["num_hidden_layers"]) != ("qwen3", 4096, 36):
        raise ValueError("expected dense Qwen3-8B")
    bridge = AutoBridge.from_hf_pretrained(str(root))
    provider = bridge.to_megatron_provider(load_weights=False)
    expected = dict(num_layers=36, hidden_size=4096, num_attention_heads=32, num_query_groups=8,
                    kv_channels=128, ffn_hidden_size=12288, qk_layernorm=True,
                    share_embeddings_and_output_weights=cfg["tie_word_embeddings"],
                    rotary_base=cfg.get("rope_theta"))
    rope = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
    if any(isinstance(v, dict) for v in rope.values()):
        raise ValueError("per-layer RoPE schema requires an explicit mapping")
    expected["rotary_base"] = rope.get("rope_theta", cfg.get("rope_theta"))
    if expected["rotary_base"] is None:
        raise ValueError("missing rope theta")
    kind = rope.get("rope_type", rope.get("type", "default"))
    if kind not in ("default", "yarn"):
        raise ValueError(f"extend this probe for {kind}")
    expected["position_embedding_type"] = "yarn" if kind == "yarn" else "rope"
    if kind == "yarn":
        fields = {"factor": "rotary_scaling_factor", "original_max_position_embeddings": "original_max_position_embeddings",
                  "beta_fast": "beta_fast", "beta_slow": "beta_slow", "mscale": "mscale",
                  "mscale_all_dim": "mscale_all_dim"}
        expected.update({"yarn_" + dst: rope[src] for src, dst in fields.items() if src in rope})
    observed = {key: getattr(provider, key, None) for key in expected}
    differences = {key: [expected[key], observed[key]] for key in expected if expected[key] != observed[key]}
    print(json.dumps(dict(expected=expected, observed=observed, differences=differences)))
    if differences:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    main(parser.parse_args().model)
