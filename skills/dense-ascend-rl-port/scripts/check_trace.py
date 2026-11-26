"""Compare fixed, teacher-forced response-token log-probs exported from real workers."""
import argparse
import json
import math
from pathlib import Path


def integer(value, lower):
    return type(value) is int and value >= lower


def load(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["distribution"] != "raw_log_softmax" or not isinstance(data["policy_version"], str) or not data["policy_version"]:
        raise ValueError("expected raw, unfiltered log-probs and a policy version")
    if not isinstance(data["fixture_id"], str) or not data["fixture_id"]:
        raise ValueError("missing fixture identity")
    rows = {}
    for case in data["cases"]:
        ids, start = case["input_ids"], case["response_start"]
        if not isinstance(case["id"], str) or not case["id"] or case["id"] in rows:
            raise ValueError("duplicate or empty case ID")
        if not all(integer(i, 0) for i in ids) or not integer(start, 1) or start >= len(ids):
            raise ValueError("invalid token sequence or response boundary")
        values = case["logp"]
        if len(values) != len(ids) - start or not all(type(x) in (int, float) and math.isfinite(x) and x <= 1e-6 for x in values):
            raise ValueError("expected one finite log-prob per response token")
        rows[case["id"]] = (ids, start, values)
    if not rows:
        raise ValueError("empty trace")
    return data, rows


def compare(left, right, atol):
    if not math.isfinite(atol) or atol < 0:
        raise ValueError("invalid absolute tolerance")
    a, x = load(left)
    b, y = load(right)
    if (a["fixture_id"], a["policy_version"], x.keys()) != (b["fixture_id"], b["policy_version"], y.keys()):
        raise ValueError("fixture, policy version or case IDs differ")
    worst = None
    count = 0
    for name, (ids, start, values) in x.items():
        target_ids, target_start, target = y[name]
        if ids != target_ids or start != target_start:
            raise ValueError(f"token IDs or response boundary differ for {name}")
        for pos, (reference, observed) in enumerate(zip(values, target), start):
            delta = abs(reference - observed)
            if worst is None or delta > worst["abs_error"]:
                worst = dict(case=name, position=pos, token=ids[pos], abs_error=delta,
                             reference=reference, observed=observed)
            count += 1
    return dict(tokens=count, worst=worst, atol=atol, passed=worst["abs_error"] <= atol)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--atol", type=float, required=True)
    a = p.parse_args()
    report = compare(a.reference, a.candidate, a.atol)
    print(json.dumps(report))
    raise SystemExit(0 if report["passed"] else 1)
