"""Read a verl console step without treating a saved checkpoint as a learning signal."""
import argparse
import json
import math
import re
from pathlib import Path


def summarize(path, step):
    wanted = {
        "actor/pg_loss", "actor/kl_loss", "actor/grad_norm", "critic/rewards/mean",
        "critic/rewards/min", "critic/rewards/max", "critic/score/mean",
        "response_length/mean", "response_length/clip_ratio", "timing_s/step",
    }
    record = None
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            line = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", line)
            if not re.search(rf"\bstep:\s*{step}\s+-\s", line):
                continue
            values = {}
            for item in line.split(" - ")[1:]:
                name, _, number = item.strip().partition(":")
                if name in wanted:
                    values[name] = float(number)
            record = values
    if not record:
        raise ValueError(f"no supported console metrics found for step {step}")
    finite = all(math.isfinite(v) for v in record.values())
    grad = record.get("actor/grad_norm")
    return dict(step=step, finite_metrics=finite,
                nonzero_grad=None if grad is None or not math.isfinite(grad) else grad > 0,
                fully_clipped=record.get("response_length/clip_ratio") == 1 if "response_length/clip_ratio" in record else None,
                metrics={k: v if math.isfinite(v) else str(v) for k, v in record.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    p.add_argument("--step", type=int, default=1)
    args = p.parse_args()
    print(json.dumps(summarize(args.log, args.step), indent=2, allow_nan=False))
