"""Run CPU positive and negative controls for the norm, GRPO-group and policy-trace checks."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from check_trace import compare
from group_signal import summarize
from qwen3_8b_qknorm_probe import probe, reference


def across_heads(x, weight, eps):
    v = x.float()
    return (v * torch.rsqrt(v.square().mean((-1, -2), keepdim=True) + eps)).to(x.dtype) * weight


def main():
    correct = probe(reference, "cpu", torch.float32, 1e-5, 1e-5)
    wrong = probe(across_heads, "cpu", torch.float32, 1e-5, 1e-5)
    rows = [dict(group_id=g, sample_id=str(i), reward=float(i), response_mask=[1,0],
                 advantage=[float(2*i-1),0]) for g in ("a","b") for i in (0,1)]
    uniform = copy.deepcopy(rows)
    for row in uniform:
        row.update(reward=float(row["group_id"] == "b"), advantage=[0,0])
    padded = copy.deepcopy(rows)
    for row in padded:
        row["advantage"] = [0,1]
    base = dict(fixture_id="fixed", policy_version="v1", distribution="raw_log_softmax",
                cases=[dict(id="case", input_ids=[10,11,12], response_start=1, logp=[-2.,-1.])])
    with TemporaryDirectory() as temp:
        a,b = (Path(temp)/name for name in ("a","b"))
        a.write_text(json.dumps(base), encoding="utf-8")
        b.write_text(json.dumps(base), encoding="utf-8")
        match = compare(a,b,0.001)["passed"]
        base["cases"][0]["logp"][1] = -1.2
        b.write_text(json.dumps(base), encoding="utf-8")
        stale = compare(a,b,0.001)
    counters = dict(norm_quantities=len(correct), cross_head_failures=sum(not t["passed"] for t in wrong))
    checks = dict(correct_norm=all(t["passed"] for t in correct), rejects_cross_head=counters["cross_head_failures"] == len(wrong),
                  has_group_signal=summarize(rows,2)["has_group_signal"],
                  rejects_between_group_spread=not summarize(uniform,2)["has_group_signal"],
                  rejects_padding_only=not summarize(padded,2)["has_group_signal"],
                  same_trace=match, rejects_stale_values=not stale["passed"] and stale["worst"]["position"]==2)
    print(json.dumps(dict(backend="CPU", fixtures="constructed", checks=checks, **counters), indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
