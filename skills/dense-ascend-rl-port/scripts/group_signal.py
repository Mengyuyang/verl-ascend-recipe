"""Inspect complete GRPO groups from the batch actually passed to the actor."""
import argparse
import json
import math
from pathlib import Path


def summarize(rows, n):
    if n < 2 or not rows:
        raise ValueError("expected complete GRPO groups with n >= 2")
    groups = {}
    for row in rows:
        group, sample = row["group_id"], row["sample_id"]
        if not all(isinstance(x, str) and x for x in (group, sample)):
            raise ValueError("group_id and sample_id must be nonempty strings")
        members = groups.setdefault(group, {})
        if sample in members:
            raise ValueError("duplicate sample in group")
        mask, adv, reward = row["response_mask"], row["advantage"], row["reward"]
        if not mask or len(adv) != len(mask) or any(v not in (0, 1) for v in mask):
            raise ValueError("expected aligned per-token response_mask and advantage")
        if not math.isfinite(reward) or not all(math.isfinite(v) for v in adv):
            raise ValueError("nonfinite reward or advantage")
        members[sample] = (reward, sum(mask), any(m and v != 0 for m,v in zip(mask,adv)))
    active = uniform = empty = 0
    for members in groups.values():
        if len(members) != n:
            raise ValueError("missing or surplus samples in group")
        rewards = {v[0] for v in members.values()}
        empty += sum(v[1] == 0 for v in members.values())
        uniform += len(rewards) == 1
        active += len(rewards) > 1 and any(v[2] for v in members.values())
    return dict(groups=len(groups), uniform_reward_groups=uniform, active_groups=active,
                fully_masked_samples=empty, has_group_signal=active > 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch", type=Path, help="one JSON object per sampled response, one batch")
    p.add_argument("--n", type=int, required=True)
    a = p.parse_args()
    rows = [json.loads(s) for s in a.batch.read_text(encoding="utf-8").splitlines() if s.strip()]
    result = summarize(rows, a.n)
    print(json.dumps(result))
    raise SystemExit(0 if result["has_group_signal"] else 1)
