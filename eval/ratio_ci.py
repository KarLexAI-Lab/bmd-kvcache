#!/usr/bin/env python
# Copyright 2026 KarLex AI, Inc. Licensed under the Apache License, Version 2.0.
"""Paired ratio-of-means bootstrap interval for result files written by sealkv_kl_bmd.py.

For each result JSON and each mode other than "off": rel = mean(x) / mean(y) - 1 over chunks, with x the mode's
per-chunk KL and y the per-chunk KL of "off" in the same file (results.off, or results.off_from_file). The 95%
interval comes from 10,000 paired resamples of chunk indices (numpy default_rng, seed 0); each resample gives
mean(x*) / mean(y*) - 1 with both means over the same resampled chunks, and the interval is the (2.5, 97.5)
percentile range. The mean-difference interval stored in the file (field vs_off) is printed beside it.
Usage: python eval/ratio_ci.py <out.json> <result.json> [...]
"""
import json
import sys

import numpy as np


def ratio_ci(x, y, B=10000, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    r = x[idx].mean(1) / y[idx].mean(1) - 1.0
    return float(x.mean() / y.mean() - 1.0), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def main():
    out = {"function": "ratio_ci (paired ratio of means, 10,000 resamples, numpy default_rng seed 0)",
           "rows": {}}
    for f in sys.argv[2:]:
        d = json.load(open(f))["results"]
        y = d["off"]["kl_chunk"] if "off" in d else d["off_from_file"]["kl_chunk"]
        for m, r in d.items():
            if m in ("off", "off_from_file", "reproduction_status") or not isinstance(r, dict) or "kl_chunk" not in r:
                continue
            est, lo, hi = ratio_ci(r["kl_chunk"], y)
            md = r.get("vs_off", {})
            key = f"{f.split('/')[-1]}:{m}"
            out["rows"][key] = {"rel": est, "lo": lo, "hi": hi,
                                "mean_diff_rel": md.get("rel"), "mean_diff_lo": md.get("rel_lo"),
                                "mean_diff_hi": md.get("rel_hi"), "n_chunks": len(y)}
            print(f"{key:40s} rel {100 * est:+.2f}%  ratio of means [{100 * lo:+.2f}, {100 * hi:+.2f}]  "
                  f"mean difference [{100 * md.get('rel_lo', float('nan')):+.2f}, "
                  f"{100 * md.get('rel_hi', float('nan')):+.2f}]")
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    print("wrote", sys.argv[1])


if __name__ == "__main__":
    main()
