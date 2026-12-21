#!/usr/bin/env python3
"""Per-window means of a run's training metrics (metrics.jsonl), to see what moved while a
stage got worse -- e.g. the curriculum's 16M -> 20M (3 laps 79.5% -> 61.5%,
FINETUNE_PLAN.md 1-5) or the real-flight fine-tune while it runs.

Prints, for every `--every` steps between `--from` and `--to`, the mean of each logged key
that matches `--keys` (a regex; default: episode score/length, policy entropy, the
smoothness loss and its share of the policy loss, world-model and value losses, the
episode diagnostics).  Keys a run did not log (its logger filter) are simply absent.

    python evaluation/summarize_metrics.py <run dir> [--from 14e6] [--to 20e6] [--every 5e5]
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re

DEFAULT_KEYS = (r"episode/score|episode/length|/ent|actsmooth|policy_return_absmean|train/loss/(dyn|rep|rew|con|"
                r"value|policy|dec)|epstats/log/(hit_gate|hit_ground|speed|shaping|air_gain)/avg")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=pathlib.Path)
    ap.add_argument("--from", dest="lo", type=float, default=0.0)
    ap.add_argument("--to", dest="hi", type=float, default=1e12)
    ap.add_argument("--every", type=float, default=5e5)
    ap.add_argument("--keys", default=DEFAULT_KEYS)
    args = ap.parse_args()
    pat = re.compile(args.keys)
    sums = collections.defaultdict(lambda: collections.defaultdict(list))
    with open(args.run / "metrics.jsonl") as f:
        for line in f:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            step = float(d.get("step", 0))
            if not args.lo <= step < args.hi:
                continue
            w = int(step // args.every)
            for k, v in d.items():
                if isinstance(v, (int, float)) and pat.search(k):
                    sums[k][w].append(float(v))
    if not sums:
        print("no matching keys in that window"); return 1
    wins = sorted({w for k in sums for w in sums[k]})
    head = "key".ljust(44) + "".join(f"{w * args.every / 1e6:>9.1f}M" for w in wins)
    print(head)
    for k in sorted(sums):
        row = k[:43].ljust(44)
        for w in wins:
            v = sums[k].get(w)
            row += f"{sum(v) / len(v):>10.4g}" if v else " " * 10
        print(row)
    ratio_a = sums.get("train/actsmooth_absmean") or sums.get("train/loss/actsmooth_absmean")
    ratio_b = sums.get("train/policy_return_absmean") or sums.get("train/loss/policy_return_absmean")
    if ratio_a and ratio_b:
        print("\nactsmooth_absmean / policy_return_absmean (FINETUNE_PLAN.md target 0.2-0.3):")
        mean = lambda v: sum(v) / len(v)  # noqa: E731
        print("".join(f"{w * args.every / 1e6:>6.1f}M {mean(ratio_a[w]) / max(mean(ratio_b[w]), 1e-12):.2f}  "
                      for w in wins if ratio_a.get(w) and ratio_b.get(w)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
