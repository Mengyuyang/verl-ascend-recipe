"""Check a Qwen3 Q/K RMSNorm adapter (x, weight, eps) against an FP32 reference."""
import argparse
import importlib
import json
import math

import torch


def reference(x, weight, eps):
    v = x.float()
    return (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps)).to(x.dtype) * weight


def evaluate(fn, data, weight, upstream, eps):
    x = data.detach().clone().requires_grad_(True)
    w = weight.detach().clone().requires_grad_(True)
    out = fn(x, w, eps)
    if out.shape != x.shape or out.dtype != x.dtype:
        raise ValueError("candidate changed shape or dtype")
    dx, dw = torch.autograd.grad(out, (x, w), upstream)
    return [t.detach().float().cpu() for t in (out, dx, dw)]


def probe(fn, device, dtype, atol, rtol):
    if not all(math.isfinite(v) and v >= 0 for v in (atol, rtol)):
        raise ValueError("invalid tolerances")
    gen = torch.Generator().manual_seed(319)
    results = []
    for heads in (32, 8):
        for length in (1, 7):
            shape = (2, length, heads, 128)
            x = torch.randn(shape, generator=gen) * torch.linspace(0.2, 2.0, heads).view(1, 1, heads, 1)
            w = torch.randn(128, generator=gen)
            grad = torch.randn(shape, generator=gen)
            expected = evaluate(reference, x.to(dtype), w.to(dtype), grad.to(dtype), 1e-6)
            actual = evaluate(fn, x.to(device, dtype), w.to(device, dtype), grad.to(device, dtype), 1e-6)
            for label, a, b in zip(("output", "input_grad", "weight_grad"), actual, expected):
                finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
                results.append(dict(heads=heads, length=length, quantity=label,
                                    max_abs=(a-b).abs().max().item() if finite else None,
                                    passed=finite and torch.allclose(a, b, atol=atol, rtol=rtol)))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", required=True, help="importable module:function")
    p.add_argument("--device", choices=["cpu","npu","cuda"], required=True)
    p.add_argument("--dtype", choices=["float32","bfloat16"], required=True)
    p.add_argument("--atol", type=float, required=True)
    p.add_argument("--rtol", type=float, required=True)
    a = p.parse_args()
    if a.device == "npu":
        import torch_npu
    module, name = a.candidate.split(":", 1)
    result = probe(getattr(importlib.import_module(module), name), a.device,
                   getattr(torch, a.dtype), a.atol, a.rtol)
    print(json.dumps(result, allow_nan=False))
    raise SystemExit(0 if all(row["passed"] for row in result) else 1)
