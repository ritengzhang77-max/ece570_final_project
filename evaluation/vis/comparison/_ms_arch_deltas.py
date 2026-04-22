#!/usr/bin/env python3
"""Per-arch MS score deltas: how much better is resnet on topk/standard?"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, "/home/gavin/sae_aiu_post")
sys.path.insert(0, "/home/gavin/sae_aiu_post/SAELens-main")

from evaluation.metrics.shared import discover_checkpoints
from evaluation.vis.comparison.compare_shared import _config_key, base_arch, parse_combo_id


def load_rows(base_dir):
    rows = []
    for c in discover_checkpoints(Path(base_dir)):
        ms = c["path"] / "ms_score_llm.json"
        if not ms.exists():
            continue
        d = json.load(open(ms))
        p = parse_combo_id(c["combo_id"])
        bw = d.get("summary", {}).get("best_window", {})
        if bw.get("mean") is None:
            continue
        rows.append({
            "combo_id": c["combo_id"],
            "config_key": _config_key(c["combo_id"]),
            "arch": base_arch(p["arch"]),
            "ms": bw["mean"],
        })
    return rows


lin = load_rows("/data/gavin/sae_aiu_post/training_results/gpt2/linear")
res = load_rows("/data/gavin/sae_aiu_post/training_results/gpt2/resnet")

lin_by_key = defaultdict(list)
for r in lin:
    lin_by_key[r["config_key"]].append(r)

by_arch = defaultdict(list)  # arch -> list of (linear_ms, resnet_ms)
for rb in res:
    for ra in lin_by_key.get(rb["config_key"], []):
        by_arch[rb["arch"]].append((ra["ms"], rb["ms"]))

print(f"{'arch':>18s}  {'N':>3s}  {'lin mean':>9s}  {'res mean':>9s}  {'res-lin':>9s}  {'% rel':>7s}  {'Wilcoxon p':>11s}")
print("-" * 75)
for arch in sorted(by_arch.keys()):
    pairs = by_arch[arch]
    lv = np.array([p[0] for p in pairs])
    rv = np.array([p[1] for p in pairs])
    diff = rv - lv
    pct = 100 * diff.mean() / lv.mean()
    try:
        _, pval = stats.wilcoxon(diff[diff != 0])
    except ValueError:
        pval = float("nan")
    print(f"{arch:>18s}  {len(pairs):3d}  {lv.mean():9.4f}  {rv.mean():9.4f}  {diff.mean():+9.4f}  {pct:+6.2f}%  {pval:11.2e}")

print("\n--- Per-sparsity breakdown (topk only) ---")
topk_pairs_by_k = defaultdict(list)
for rb in res:
    if rb["arch"] != "topk":
        continue
    for ra in lin_by_key.get(rb["config_key"], []):
        k = rb["config_key"].split("_")[-1]  # sparsity part
        topk_pairs_by_k[k].append((ra["ms"], rb["ms"]))

print(f"{'k':>10s}  {'N':>3s}  {'lin':>7s}  {'res':>7s}  {'res-lin':>9s}")
for k in sorted(topk_pairs_by_k.keys(), key=lambda s: int(s[1:]) if s.startswith("k") else 0):
    pairs = topk_pairs_by_k[k]
    lv = np.mean([p[0] for p in pairs])
    rv = np.mean([p[1] for p in pairs])
    print(f"{k:>10s}  {len(pairs):3d}  {lv:7.4f}  {rv:7.4f}  {rv-lv:+9.4f}")
