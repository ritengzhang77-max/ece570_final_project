#!/usr/bin/env python3
"""Compare feature-distribution metrics (m2_3) between two groups.

Sources data from core.json['firing_distribution'] with fallback to
feature_distribution.json. Full firing_freq arrays (needed for the
histogram panel) are read from feature_distribution.json only.

Produces:
  - firing_gini_by_arch.png       : firing-frequency Gini by arch
  - magnitude_gini_by_arch.png    : magnitude Gini by arch
  - n_rare_by_l0.png              : #rare (<0.1%) features binned by L0
  - n_hyperactive_by_l0.png       : #hyperactive (>50%) features binned by L0
  - top_mass_share_by_arch.png    : top-1% mass share by arch
  - firing_freq_hist.png          : log-scale histogram of firing_freq, aggregated

Usage:
    python compare_2_3_feature_distribution.py \
        --dir-a /data/.../training_results/clip/linear \
        --dir-b /data/.../training_results/clip/resnet
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from compare_shared import (
    _load_reconstruction,
    arch_bar,
    base_arch,
    binned_bar,
    discover_checkpoints,
    label_from_dir,
    parse_combo_id,
    save_comparison_plot,
)

FIRING_FIELDS = [
    "firing_freq_gini",
    "magnitude_gini",
    "firing_freq_entropy",
    "n_dead",
    "n_rare",
    "n_hyperactive",
    "top_feature_mass_share",
]


def _load_firing_summary(ckpt_path: Path) -> dict:
    """Prefer core.json['firing_distribution'], fall back to feature_distribution.json."""
    core = ckpt_path / "core.json"
    if core.exists():
        with open(core) as f:
            blob = json.load(f)
        fd = blob.get("firing_distribution") or {}
        if fd:
            return fd
    fd_path = ckpt_path / "feature_distribution.json"
    if not fd_path.exists():
        return {}
    with open(fd_path) as f:
        return json.load(f)


def load_firing_rows(base_dir: str) -> list:
    """Returns list of dicts: combo_id, arch, width, l0, ev, + firing fields."""
    rows = []
    for c in discover_checkpoints(Path(base_dir)):
        recon = _load_reconstruction(c["path"])
        if not recon:
            continue
        l0 = recon.get("l0")
        ev = recon.get("explained_variance")
        if l0 is None or ev is None:
            continue
        fd = _load_firing_summary(c["path"])
        if not fd:
            continue
        p = parse_combo_id(c["combo_id"])
        row = {
            "combo_id": c["combo_id"],
            "arch": base_arch(p["arch"]),
            "width": p["width"],
            "l0": l0,
            "ev": ev,
        }
        for k in FIRING_FIELDS:
            row[k] = fd.get(k)
        row["_path"] = c["path"]
        rows.append(row)
    return rows


def _load_firing_freq_array(ckpt_path: Path) -> np.ndarray:
    """Load raw firing_freq array from feature_distribution.json (not in core.json)."""
    fd_path = ckpt_path / "feature_distribution.json"
    if not fd_path.exists():
        return np.array([])
    with open(fd_path) as f:
        fd = json.load(f)
    arr = fd.get("firing_freq")
    if arr is None:
        return np.array([])
    return np.asarray(arr, dtype=np.float64)


def _filter_field(rows, field):
    return [r for r in rows if r.get(field) is not None]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir-a", required=True)
    parser.add_argument("--dir-b", required=True)
    args = parser.parse_args()

    label_a = label_from_dir(args.dir_a)
    label_b = label_from_dir(args.dir_b)

    rows_a = load_firing_rows(args.dir_a)
    rows_b = load_firing_rows(args.dir_b)
    print(f"Loaded: {label_a}={len(rows_a)}, {label_b}={len(rows_b)}")

    if not rows_a or not rows_b:
        print("Not enough data.")
        return

    # ── Gini by architecture (firing freq) ────────────────────────────────
    ra = _filter_field(rows_a, "firing_freq_gini")
    rb = _filter_field(rows_b, "firing_freq_gini")
    if ra and rb:
        fig, ax = plt.subplots(figsize=(10, 6))
        arch_bar(
            ra, rb, label_a, label_b, "firing_freq_gini", "Firing Freq Gini", ax=ax
        )
        fig.suptitle(
            f"Firing-Frequency Gini by Arch: {label_a} vs {label_b}", fontsize=14
        )
        fig.tight_layout()
        save_comparison_plot(
            fig,
            args.dir_a,
            args.dir_b,
            "m2_3_feature_distribution",
            filename="firing_gini_by_arch.png",
        )

    # ── Magnitude Gini by architecture ───────────────────────────────────
    ra = _filter_field(rows_a, "magnitude_gini")
    rb = _filter_field(rows_b, "magnitude_gini")
    if ra and rb:
        fig, ax = plt.subplots(figsize=(10, 6))
        arch_bar(ra, rb, label_a, label_b, "magnitude_gini", "Magnitude Gini", ax=ax)
        fig.suptitle(f"Magnitude Gini by Arch: {label_a} vs {label_b}", fontsize=14)
        fig.tight_layout()
        save_comparison_plot(
            fig,
            args.dir_a,
            args.dir_b,
            "m2_3_feature_distribution",
            filename="magnitude_gini_by_arch.png",
        )

    # ── n_rare binned by L0 ──────────────────────────────────────────────
    ra = _filter_field(rows_a, "n_rare")
    rb = _filter_field(rows_b, "n_rare")
    if ra and rb:
        fig, axes = plt.subplots(1, 2, figsize=(18, 6))
        binned_bar(
            ra,
            rb,
            label_a,
            label_b,
            "n_rare",
            "# Rare Features (<0.1%)",
            bin_by="l0",
            ax=axes[0],
        )
        binned_bar(
            ra,
            rb,
            label_a,
            label_b,
            "n_rare",
            "# Rare Features (<0.1%)",
            bin_by="ev",
            ax=axes[1],
        )
        fig.suptitle(f"Rare Features: {label_a} vs {label_b}", fontsize=14)
        fig.tight_layout()
        save_comparison_plot(
            fig,
            args.dir_a,
            args.dir_b,
            "m2_3_feature_distribution",
            filename="n_rare_by_l0_and_ev.png",
        )

    # ── n_hyperactive binned by L0 ───────────────────────────────────────
    ra = _filter_field(rows_a, "n_hyperactive")
    rb = _filter_field(rows_b, "n_hyperactive")
    if ra and rb:
        fig, axes = plt.subplots(1, 2, figsize=(18, 6))
        binned_bar(
            ra,
            rb,
            label_a,
            label_b,
            "n_hyperactive",
            "# Hyperactive (>50%)",
            bin_by="l0",
            ax=axes[0],
        )
        binned_bar(
            ra,
            rb,
            label_a,
            label_b,
            "n_hyperactive",
            "# Hyperactive (>50%)",
            bin_by="ev",
            ax=axes[1],
        )
        fig.suptitle(f"Hyperactive Features: {label_a} vs {label_b}", fontsize=14)
        fig.tight_layout()
        save_comparison_plot(
            fig,
            args.dir_a,
            args.dir_b,
            "m2_3_feature_distribution",
            filename="n_hyperactive_by_l0_and_ev.png",
        )

    # ── top_feature_mass_share by architecture ───────────────────────────
    ra = _filter_field(rows_a, "top_feature_mass_share")
    rb = _filter_field(rows_b, "top_feature_mass_share")
    if ra and rb:
        fig, ax = plt.subplots(figsize=(10, 6))
        arch_bar(
            ra,
            rb,
            label_a,
            label_b,
            "top_feature_mass_share",
            "Top-1% Mass Share",
            ax=ax,
        )
        fig.suptitle(f"Top-1% Mass Share by Arch: {label_a} vs {label_b}", fontsize=14)
        fig.tight_layout()
        save_comparison_plot(
            fig,
            args.dir_a,
            args.dir_b,
            "m2_3_feature_distribution",
            filename="top_mass_share_by_arch.png",
        )

    # ── Firing-freq histogram (aggregated, per arch) ────────────────────
    # Concatenate firing_freq arrays by arch to see the tail.
    def _collect_freqs(rows):
        by_arch = {}
        for r in rows:
            arr = _load_firing_freq_array(r["_path"])
            if arr.size == 0:
                continue
            by_arch.setdefault(r["arch"], []).append(arr)
        return {a: np.concatenate(xs) for a, xs in by_arch.items()}

    freqs_a = _collect_freqs(rows_a)
    freqs_b = _collect_freqs(rows_b)
    archs = sorted(set(freqs_a) | set(freqs_b))
    if archs:
        n = len(archs)
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), squeeze=False)
        bins = np.logspace(-6, 0, 40)
        for i, arch in enumerate(archs):
            ax = axes[0][i]
            if arch in freqs_a:
                ax.hist(
                    np.clip(freqs_a[arch], 1e-6, 1.0),
                    bins=bins,
                    alpha=0.5,
                    label=label_a,
                    color="#1f77b4",
                )
            if arch in freqs_b:
                ax.hist(
                    np.clip(freqs_b[arch], 1e-6, 1.0),
                    bins=bins,
                    alpha=0.5,
                    label=label_b,
                    color="#d62728",
                )
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("Firing frequency")
            ax.set_ylabel("# features")
            ax.set_title(arch)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
        fig.suptitle(
            f"Firing-Frequency Histogram (log-log): {label_a} vs {label_b}",
            fontsize=14,
        )
        fig.tight_layout()
        save_comparison_plot(
            fig,
            args.dir_a,
            args.dir_b,
            "m2_3_feature_distribution",
            filename="firing_freq_hist.png",
        )


if __name__ == "__main__":
    main()
