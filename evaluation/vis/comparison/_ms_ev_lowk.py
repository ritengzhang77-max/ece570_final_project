#!/usr/bin/env python3
"""Per-arch MS + EV deltas, filtered to tight-sparsity regime (L0 in [0,100])."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, "/home/gavin/sae_aiu_post")
sys.path.insert(0, "/home/gavin/sae_aiu_post/SAELens-main")

from evaluation.metrics.shared import discover_checkpoints
from evaluation.vis.comparison.compare_shared import (
    _config_key,
    base_arch,
    parse_combo_id,
)


def load_rows(base_dir):
    rows = []
    for c in discover_checkpoints(Path(base_dir)):
        ms_path = c["path"] / "ms_score_llm.json"
        fm_path = c["path"] / "final_metrics.json"
        if not ms_path.exists() or not fm_path.exists():
            continue
        ms = json.load(open(ms_path))
        fm = json.load(open(fm_path))
        bw = ms.get("summary", {}).get("best_window", {})
        if bw.get("mean") is None:
            continue
        l0 = fm.get("l0")
        ev = fm.get("explained_variance")
        if l0 is None or ev is None:
            continue
        p = parse_combo_id(c["combo_id"])
        rows.append(
            {
                "combo_id": c["combo_id"],
                "config_key": _config_key(c["combo_id"]),
                "arch": base_arch(p["arch"]),
                "ms": bw["mean"],
                "ev": ev,
                "l0": l0,
            }
        )
    return rows


lin = load_rows("/data/gavin/sae_aiu_post/training_results/gpt2/linear")
res = load_rows("/data/gavin/sae_aiu_post/training_results/gpt2/resnet")

lin_by_key = defaultdict(list)
for r in lin:
    lin_by_key[r["config_key"]].append(r)

by_arch = defaultdict(list)
for rb in res:
    for ra in lin_by_key.get(rb["config_key"], []):
        # Use the min of the pair's L0 as the "tightness" — if either side is sparse, include it.
        # Actually use the AVG, so we filter on the config's intended regime.
        avg_l0 = (ra["l0"] + rb["l0"]) / 2
        by_arch[rb["arch"]].append(
            {
                "combo": ra["combo_id"],
                "lin_ms": ra["ms"],
                "res_ms": rb["ms"],
                "lin_ev": ra["ev"],
                "res_ev": rb["ev"],
                "lin_l0": ra["l0"],
                "res_l0": rb["l0"],
                "avg_l0": avg_l0,
            }
        )


def summarize(pairs, title):
    if not pairs:
        print(f"  {title}: no pairs")
        return
    lm = np.array([p["lin_ms"] for p in pairs])
    rm = np.array([p["res_ms"] for p in pairs])
    le = np.array([p["lin_ev"] for p in pairs])
    re_ = np.array([p["res_ev"] for p in pairs])
    d_ms = rm - lm
    d_ev = re_ - le
    try:
        _, p_ms = stats.wilcoxon(d_ms[d_ms != 0])
    except ValueError:
        p_ms = float("nan")
    try:
        _, p_ev = stats.wilcoxon(d_ev[d_ev != 0])
    except ValueError:
        p_ev = float("nan")
    print(f"  {title} (N={len(pairs)}):")
    print(
        f"    MS : lin={lm.mean():.4f}  res={rm.mean():.4f}  Δ={d_ms.mean():+.4f}  ({100 * d_ms.mean() / lm.mean():+.2f}%)  p={p_ms:.2e}"
    )
    print(
        f"    EV : lin={le.mean():.4f}  res={re_.mean():.4f}  Δ={d_ev.mean():+.4f}  ({100 * d_ev.mean() / le.mean():+.2f}%)  p={p_ev:.2e}"
    )
    print(
        f"    L0 : lin={np.mean([p['lin_l0'] for p in pairs]):.1f}  res={np.mean([p['res_l0'] for p in pairs]):.1f}"
    )


for l0_cap in (100, 200):
    print("=" * 78)
    print(f"TIGHT-SPARSITY REGIME: pairs where avg(L0) ≤ {l0_cap}")
    print("=" * 78)
    for arch in sorted(by_arch.keys()):
        tight = [p for p in by_arch[arch] if p["avg_l0"] <= l0_cap]
        print(f"\n[{arch}]")
        summarize(tight, f"avg L0 ≤ {l0_cap}")
    print()

# Full range for reference
print("=" * 78)
print("ALL SPARSITY LEVELS (reference)")
print("=" * 78)
for arch in sorted(by_arch.keys()):
    print(f"\n[{arch}]")
    summarize(by_arch[arch], "all")
