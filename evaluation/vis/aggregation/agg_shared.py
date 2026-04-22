"""
Shared utilities for vis/aggregation scripts.

Each agg_N_*.py script takes a single training group base dir and produces
per-group summary visualizations (bar charts, distributions, heatmaps).

Output convention:
    vis_results/{group_label}/{metric_name}/*.png
    e.g. vis_results/gpt2_linear/m6_fp_fn/bar_by_arch.png
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

VIS_RESULTS_ROOT = Path("/home/gavin/sae_aiu_post/vis_results")

METRIC_FOLDERS = [
    "m1_completeness",
    "m2_sparsity",
    "m3_dead_features",
    "m4_monosemanticity",
    "m5_redundancy",
    "m6_fp_fn",
    "m7_activation_geometry",
    "m8_angular_distance",
    "m9_mean_direction",
    "m10_absorption_splitting",
    "m11_composition",
]

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "SAELens-main"))

from evaluation.metrics.shared import discover_checkpoints


def group_label(base_dir: str) -> str:
    """Derive a group folder name from a base dir. e.g. 'gpt2_linear'."""
    parts = Path(base_dir).parts
    try:
        idx = parts.index("training_results")
        return "_".join(parts[idx + 1 :])
    except ValueError:
        return Path(base_dir).name


def get_group_dir(base_dir: str) -> Path:
    """Return (and create) the vis_results group directory with all metric subfolders."""
    gdir = VIS_RESULTS_ROOT / group_label(base_dir)
    gdir.mkdir(parents=True, exist_ok=True)
    for mf in METRIC_FOLDERS:
        (gdir / mf).mkdir(exist_ok=True)
    return gdir


def get_group_metric_dir(base_dir: str, metric_name: str) -> Path:
    """Return the metric subfolder inside the group directory."""
    gdir = get_group_dir(base_dir)
    mdir = gdir / metric_name
    mdir.mkdir(exist_ok=True)
    return mdir


def load_metric_json(checkpoint_path: Path, filename: str) -> dict:
    """Load a JSON metric file from a checkpoint folder. Returns {} if missing."""
    p = checkpoint_path / filename
    if not p.exists():
        return {}
    with open(p) as f:
        return json.load(f)


def collect_metric(base_dir: str, json_filename: str) -> List[dict]:
    """Collect metric JSON from all checkpoints, enriched with combo_id/width/arch."""
    records = []
    for ckpt in discover_checkpoints(Path(base_dir)):
        data = load_metric_json(ckpt["path"], json_filename)
        if not data:
            continue
        combo_id = ckpt["combo_id"]
        width = ckpt["path"].parent.parent.name
        arch = re.sub(r"_L\d+_.*", "", combo_id)
        records.append(
            {
                "combo_id": combo_id,
                "width": width,
                "arch": arch,
                **data,
            }
        )
    return records


def short_arch(arch: str) -> str:
    """Shorten architecture name for plot labels."""
    return (
        arch.replace("nonlinear_resnet_", "res_")
        .replace("nonlinear_", "nl_")
        .replace("matryoshka_", "mat_")
    )


def save_agg_plot(fig, base_dir: str, metric_name: str, filename: str):
    """Save an aggregation plot to vis_results/{group}/{metric}/."""
    mdir = get_group_metric_dir(base_dir, metric_name)
    out_path = mdir / filename
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def bar_by_arch(records, field, base_dir, metric_name, ylabel, title_suffix=""):
    """Standard bar chart of mean field by architecture."""
    arch_vals = defaultdict(list)
    for r in records:
        v = r.get(field)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            arch_vals[r["arch"]].append(v)

    if not arch_vals:
        return

    archs = sorted(arch_vals.keys())
    means = [np.mean(arch_vals[a]) for a in archs]
    stds = [np.std(arch_vals[a]) for a in archs]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(archs))
    ax.bar(x, means, yerr=stds, capsize=3, alpha=0.8, edgecolor="k", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [short_arch(a) for a in archs], rotation=30, ha="right", fontsize=8
    )
    ax.set_ylabel(ylabel)
    label = group_label(base_dir)
    ax.set_title(f"{ylabel} by Architecture — {label}{title_suffix}")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    save_agg_plot(fig, base_dir, metric_name, f"bar_{field}.png")


def dist_plot(records, field, base_dir, metric_name, xlabel, color="#1f77b4"):
    """Histogram distribution of a single field."""
    vals = [
        r[field]
        for r in records
        if field in r
        and r[field] is not None
        and not (isinstance(r[field], float) and np.isnan(r[field]))
    ]
    if not vals:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(vals, bins=30, color=color, alpha=0.7, edgecolor="k", linewidth=0.5)
    ax.axvline(
        np.mean(vals), color="k", linestyle="--", label=f"mean={np.mean(vals):.4f}"
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    label = group_label(base_dir)
    ax.set_title(f"{xlabel} Distribution — {label}")
    ax.legend()
    fig.tight_layout()
    save_agg_plot(fig, base_dir, metric_name, f"dist_{field}.png")
