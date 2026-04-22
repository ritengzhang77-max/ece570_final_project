#!/usr/bin/env python3
"""Win-rate and top-N analysis of MS scores (unweighted + freq-weighted)."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, "/home/gavin/sae_aiu_post")
sys.path.insert(0, "/home/gavin/sae_aiu_post/SAELens-main")

from evaluation.metrics.shared import discover_checkpoints
from evaluation.vis.comparison.compare_shared import (
    _config_key,
    base_arch,
    parse_combo_id,
)

DIRS = {
    "linear": "/data/gavin/sae_aiu_post/training_results/gpt2/linear",
    "resnet": "/data/gavin/sae_aiu_post/training_results/gpt2/resnet",
}


def load_rows(base_dir, family):
    ckpts = discover_checkpoints(Path(base_dir))
    rows = []
    for c in ckpts:
        ms_path = c["path"] / "ms_score_llm.json"
        if not ms_path.exists():
            continue
        with open(ms_path) as f:
            d = json.load(f)
        p = parse_combo_id(c["combo_id"])
        bw = d.get("summary", {}).get("best_window", {})
        rows.append(
            {
                "family": family,
                "combo_id": c["combo_id"],
                "arch": base_arch(p["arch"]),
                "ms_mean": bw.get("mean"),
                "ms_weighted": bw.get("weighted_mean"),
                "ms_top25": bw.get("top25_mean"),
            }
        )
    return rows


linear = load_rows(DIRS["linear"], "linear")
resnet = load_rows(DIRS["resnet"], "resnet")


def summarize(score_key, label):
    all_rows = [r for r in linear + resnet if r.get(score_key) is not None]
    print(f"\n{'=' * 70}")
    print(f"METRIC: {label}   (key={score_key})")
    print(
        f"  usable rows: linear={sum(r['family'] == 'linear' for r in all_rows)}, "
        f"resnet={sum(r['family'] == 'resnet' for r in all_rows)}"
    )
    print(f"{'=' * 70}")

    for N in (10, 50, 100):
        top = sorted(all_rows, key=lambda r: r[score_key], reverse=True)[:N]
        fc = Counter(r["family"] for r in top)
        arch_lin = Counter(r["arch"] for r in top if r["family"] == "linear")
        arch_res = Counter(r["arch"] for r in top if r["family"] == "resnet")
        print(f"\n  TOP {N} HIGHEST (best monosemanticity):")
        print(f"    linear: {fc['linear']:3d}   archs: {dict(arch_lin)}")
        print(f"    resnet: {fc['resnet']:3d}   archs: {dict(arch_res)}")

    for N in (10, 50, 100):
        bot = sorted(all_rows, key=lambda r: r[score_key])[:N]
        fc = Counter(r["family"] for r in bot)
        arch_lin = Counter(r["arch"] for r in bot if r["family"] == "linear")
        arch_res = Counter(r["arch"] for r in bot if r["family"] == "resnet")
        print(f"\n  BOTTOM {N} (worst monosemanticity):")
        print(f"    linear: {fc['linear']:3d}   archs: {dict(arch_lin)}")
        print(f"    resnet: {fc['resnet']:3d}   archs: {dict(arch_res)}")


summarize("ms_mean", "Unweighted mean")
summarize("ms_weighted", "Frequency-weighted mean")
summarize("ms_top25", "Top-25% most-frequent features")

# Full top-100 listing (unweighted) so user can see the runs
print("\n" + "=" * 70)
print("FULL TOP-100 LIST — unweighted mean MS")
print("=" * 70)
all_rows = [r for r in linear + resnet if r["ms_mean"] is not None]
top100 = sorted(all_rows, key=lambda r: r["ms_mean"], reverse=True)[:100]
for i, r in enumerate(top100, 1):
    print(
        f"{i:4d}  {r['family']:>7s}  {r['arch']:>17s}  {r['ms_mean']:.4f}  {r['combo_id']}"
    )
