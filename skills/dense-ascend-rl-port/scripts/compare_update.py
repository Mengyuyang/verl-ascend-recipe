"""Compare a named tensor in source and exported Hugging Face checkpoints, on CPU."""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open


def load(root, key):
    index = root / "model.safetensors.index.json"
    name = json.loads(index.read_bytes())["weight_map"][key] if index.exists() else "model.safetensors"
    path = (root / name).resolve()
    path.relative_to(root.resolve())
    with safe_open(path, framework="pt", device="cpu") as file:
        return file.get_tensor(key)


def compare(before, after, key):
    old, new = load(before, key), load(after, key)
    if old.shape != new.shape or old.dtype != new.dtype or not old.is_floating_point():
        raise ValueError("expected comparable floating point tensors in the same export format")
    changed, peak = 0, 0.0
    for a, b in zip(old.flatten().split(262144), new.flatten().split(262144)):
        delta = (a.float() - b.float()).abs()
        if not delta.isfinite().all():
            raise ValueError("nonfinite checkpoint difference")
        changed += int((a != b).sum())
        peak = max(peak, delta.max().item())
    return dict(key=key, shape=list(old.shape), dtype=str(old.dtype),
                total=old.numel(), changed=changed, max_abs=peak)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("--key", required=True, help="logical HF key for the selected model")
    p.add_argument("--require-change", action="store_true", help="exit nonzero if the selected tensor is unchanged")
    args = p.parse_args()
    result = compare(args.before, args.after, args.key)
    print(json.dumps(result))
    raise SystemExit(1 if args.require_change and not result["changed"] else 0)
