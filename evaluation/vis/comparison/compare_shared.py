"""
Shared utilities for vis/ comparison scripts.

Each compare_N_*.py script takes two systematic training group base dirs
and compares one metric across all matching SAEs.

Two matching modes:
  --match exact   : match by base architecture + width + sparsity value
  --match l0      : match by closest true L0 sparsity (from final_metrics.json)

Output convention:
    vis_results/{pair_name}/{metric_name}/*.png
    e.g. vis_results/gpt2_linear_vs_gpt2_resnet/m6_fp_fn/scatter.png
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

VIS_RESULTS_ROOT = Path("/home/gavin/sae_aiu_post/vis_results")

# All metric folder names — auto-created when a pair is initialized
METRIC_FOLDERS = [
    "m1_m2",
    "m2_3_feature_distribution",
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

# ── Architecture normalisation ──────────────────────────────────────────
# Maps resnet/nonlinear arch prefixes to their linear base arch
_ARCH_ALIASES = {
    # GPT-2 resnet naming
    "nonlinear_resnet_standard": "standard",
    "nonlinear_resnet_gated": "gated",
    "nonlinear_resnet_topk": "topk",
    "nonlinear_resnet_jumprelu": "jumprelu",
    "matryoshka_nonlinear_resnet_topk": "matryoshka_topk",
    # CLIP resnet naming
    "resnet_standard": "standard",
    "resnet_gated": "gated",
    "resnet_top_k": "top_k",
    "resnet_jumprelu": "jumprelu",
    "resnet_matryoshka_topk": "matryoshka_topk",
}


def base_arch(arch: str) -> str:
    """Normalise an architecture name to its linear base form."""
    return _ARCH_ALIASES.get(arch, arch)


def parse_combo_id(combo_id: str) -> dict:
    """Extract architecture, width (numeric only), and sparsity from a combo_id."""
    # Handles both "gated_L6_16k_l1_coefficient0.1"
    # and "nonlinear_resnet_gated_L6_2layer_4k_l1_coefficient0.1"
    m = re.match(r"^(.+?)_L\d+_(?:\dlayer_)?(\d+k)_(.+)$", combo_id)
    if m:
        return {"arch": m.group(1), "width": m.group(2), "sparsity": m.group(3)}
    return {"arch": "unknown", "width": "unknown", "sparsity": combo_id}


def _config_key(combo_id: str) -> str:
    """Return a normalised key: base_arch + width + sparsity."""
    p = parse_combo_id(combo_id)
    return f"{base_arch(p['arch'])}_{p['width']}_{p['sparsity']}"


def _load_reconstruction(ckpt_path: Path) -> dict:
    """Load reconstruction metrics (l0, explained_variance, mse_loss, dead_features).

    Prefers core.json['reconstruction'] (the v1 frozen eval contract).
    Falls back to final_metrics.json for checkpoints not yet assembled into
    core.json. Returns {} if neither file is present.
    """
    core = ckpt_path / "core.json"
    if core.exists():
        with open(core) as f:
            blob = json.load(f)
        recon = blob.get("reconstruction") or {}
        if recon:
            return recon
    fm = ckpt_path / "final_metrics.json"
    if not fm.exists():
        return {}
    with open(fm) as f:
        return json.load(f)


def _load_l0(ckpt_path: Path) -> float:
    """Load the true L0, preferring core.json then final_metrics.json. Returns inf if missing."""
    v = _load_reconstruction(ckpt_path).get("l0")
    return float("inf") if v is None else v


# ── Pair / directory helpers ────────────────────────────────────────────


def pair_name(dir_a: str, dir_b: str) -> str:
    """Derive a canonical pair folder name from two base dirs."""
    la = label_from_dir(dir_a).replace("/", "_")
    lb = label_from_dir(dir_b).replace("/", "_")
    return f"{la}_vs_{lb}"


def get_pair_dir(dir_a: str, dir_b: str) -> Path:
    """Return (and create) the vis_results pair directory with all metric subfolders."""
    pdir = VIS_RESULTS_ROOT / pair_name(dir_a, dir_b)
    pdir.mkdir(parents=True, exist_ok=True)
    for mf in METRIC_FOLDERS:
        (pdir / mf).mkdir(exist_ok=True)
    return pdir


def get_metric_dir(dir_a: str, dir_b: str, metric_name: str) -> Path:
    """Return the metric subfolder inside the pair directory. Creates all dirs."""
    pdir = get_pair_dir(dir_a, dir_b)
    mdir = pdir / metric_name
    mdir.mkdir(parents=True, exist_ok=True)
    return mdir


def load_metric_json(checkpoint_path: Path, filename: str) -> dict:
    """Load a JSON metric file from a checkpoint folder. Returns {} if missing."""
    p = checkpoint_path / filename
    if not p.exists():
        return {}
    with open(p) as f:
        return json.load(f)


def label_from_dir(base_dir: str) -> str:
    """Create a short label from a base dir path."""
    parts = Path(base_dir).parts
    # e.g. training_results/gpt2/linear -> "gpt2/linear"
    try:
        idx = parts.index("training_results")
        return "/".join(parts[idx + 1 :])
    except ValueError:
        return Path(base_dir).name


# ── Matching ────────────────────────────────────────────────────────────


def match_checkpoints(
    dir_a: str, dir_b: str, mode: str = "exact"
) -> List[Tuple[dict, dict]]:
    """
    Match checkpoints between two base dirs.

    mode="exact" : match by base_arch + width + sparsity value
    mode="l0"    : greedily match by closest true L0 (1-to-1, no duplicates)
    """
    ckpts_a = discover_checkpoints(Path(dir_a))
    ckpts_b = discover_checkpoints(Path(dir_b))

    if mode == "exact":
        return _match_exact(ckpts_a, ckpts_b)
    elif mode == "l0":
        return _match_l0(ckpts_a, ckpts_b)
    else:
        raise ValueError(f"Unknown match mode: {mode!r}. Use 'exact' or 'l0'.")


def _match_exact(ckpts_a, ckpts_b):
    """Match by normalised config key (base_arch + width + sparsity).

    If multiple checkpoints share the same key (e.g. 2layer and 3layer
    resnet variants both map to the same base key), all combinations
    are returned.
    """
    from collections import defaultdict

    map_a = defaultdict(list)
    map_b = defaultdict(list)
    for c in ckpts_a:
        map_a[_config_key(c["combo_id"])].append(c)
    for c in ckpts_b:
        map_b[_config_key(c["combo_id"])].append(c)
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    pairs = []
    for k in common:
        for ca in map_a[k]:
            for cb in map_b[k]:
                pairs.append((ca, cb))
    return pairs


def _match_l0(ckpts_a, ckpts_b):
    """Greedy 1-to-1 matching by closest true L0."""
    # Load L0 for all checkpoints
    for c in ckpts_a:
        c["_l0"] = _load_l0(c["path"])
    for c in ckpts_b:
        c["_l0"] = _load_l0(c["path"])

    # Filter out checkpoints with no L0
    a_valid = [c for c in ckpts_a if c["_l0"] != float("inf")]
    b_valid = [c for c in ckpts_b if c["_l0"] != float("inf")]

    # Sort both by L0
    a_sorted = sorted(a_valid, key=lambda c: c["_l0"])
    b_sorted = sorted(b_valid, key=lambda c: c["_l0"])

    # Greedy nearest-neighbor matching (1-to-1)
    pairs = []
    used_b = set()
    for ca in a_sorted:
        best_j, best_dist = -1, float("inf")
        for j, cb in enumerate(b_sorted):
            if j in used_b:
                continue
            dist = abs(ca["_l0"] - cb["_l0"])
            if dist < best_dist:
                best_dist = dist
                best_j = j
        if best_j >= 0:
            used_b.add(best_j)
            pairs.append((ca, b_sorted[best_j]))

    return pairs


def add_match_arg(parser):
    """Add the --match argument to an argparse parser."""
    parser.add_argument(
        "--match",
        choices=["exact", "l0"],
        default="exact",
        help="Matching mode: 'exact' matches by arch+width+sparsity, "
        "'l0' matches by closest true L0 sparsity",
    )


# ── Plotting helpers ────────────────────────────────────────────────────


def save_comparison_plot(
    fig, dir_a: str, dir_b: str, metric_name: str, filename: str = None
):
    """Save a comparison plot to vis_results/{pair}/{metric}/."""
    mdir = get_metric_dir(dir_a, dir_b, metric_name)
    if filename is None:
        filename = f"compare_{metric_name}.png"
    out_path = mdir / filename
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def scatter_comparison(
    values_a, values_b, label_a, label_b, metric_name, title, combo_ids=None, ax=None
):
    """Create a scatter plot comparing metric values between two groups."""
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    else:
        fig = ax.figure

    ax.scatter(values_a, values_b, alpha=0.5, s=30)

    # Diagonal reference
    all_vals = list(values_a) + list(values_b)
    lo, hi = min(all_vals), max(all_vals)
    margin = (hi - lo) * 0.05
    ax.plot([lo - margin, hi + margin], [lo - margin, hi + margin], "k--", alpha=0.3)

    ax.set_xlabel(label_a)
    ax.set_ylabel(label_b)
    ax.set_title(title)
    ax.set_aspect("equal")

    return fig


# ── Architecture bar chart ─────────────────────────────────────────────

ARCH_ORDER = ["standard", "gated", "jumprelu", "top_k", "topk", "matryoshka_topk"]
ARCH_DISPLAY = {
    "standard": "Standard",
    "gated": "Gated",
    "jumprelu": "JumpReLU",
    "top_k": "TopK",
    "topk": "TopK",
    "matryoshka_topk": "Matryoshka",
}


def arch_bar(rows_a, rows_b, label_a, label_b, metric_field, metric_label, ax=None):
    """Grouped bar chart: mean metric per architecture, one bar per group."""
    by_arch_a = defaultdict(list)
    by_arch_b = defaultdict(list)
    for r in rows_a:
        by_arch_a[r["arch"]].append(r[metric_field])
    for r in rows_b:
        by_arch_b[r["arch"]].append(r[metric_field])

    # Determine which architectures are present (in order)
    all_archs = []
    for a in ARCH_ORDER:
        if a in by_arch_a or a in by_arch_b:
            all_archs.append(a)
    for a in sorted(set(list(by_arch_a.keys()) + list(by_arch_b.keys()))):
        if a not in all_archs:
            all_archs.append(a)

    n = len(all_archs)
    means_a, stds_a, counts_a = np.zeros(n), np.zeros(n), np.zeros(n)
    means_b, stds_b, counts_b = np.zeros(n), np.zeros(n), np.zeros(n)
    for i, arch in enumerate(all_archs):
        if arch in by_arch_a:
            vals = np.array(by_arch_a[arch])
            means_a[i], stds_a[i], counts_a[i] = vals.mean(), vals.std(), len(vals)
        if arch in by_arch_b:
            vals = np.array(by_arch_b[arch])
            means_b[i], stds_b[i], counts_b[i] = vals.mean(), vals.std(), len(vals)

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    else:
        fig = ax.figure

    x = np.arange(n)
    w = 0.35
    ax.bar(
        x - w / 2,
        means_a,
        w,
        yerr=stds_a,
        label=label_a,
        capsize=3,
        alpha=0.85,
        color="#4C72B0",
    )
    ax.bar(
        x + w / 2,
        means_b,
        w,
        yerr=stds_b,
        label=label_b,
        capsize=3,
        alpha=0.85,
        color="#DD8452",
    )

    for i in range(n):
        if counts_a[i] > 0:
            ax.text(
                x[i] - w / 2,
                means_a[i] + stds_a[i] + 0.002,
                f"n={int(counts_a[i])}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
        if counts_b[i] > 0:
            ax.text(
                x[i] + w / 2,
                means_b[i] + stds_b[i] + 0.002,
                f"n={int(counts_b[i])}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    display_labels = [ARCH_DISPLAY.get(a, a) for a in all_archs]
    ax.set_xticks(x)
    ax.set_xticklabels(display_labels)
    ax.set_xlabel("Architecture")
    ax.set_ylabel(metric_label)
    ax.set_title(f"{metric_label} by Architecture")
    ax.legend()
    return fig


# ── Independent loading (no matching) ──────────────────────────────────


def load_group(
    base_dir: str, metric_file: str = None, metric_fields: list = None, extract_fn=None
) -> list:
    """Load all checkpoints from a group with L0, EV, and requested metric fields.

    Returns list of dicts with keys: combo_id, l0, ev, arch, width, + metric fields.
    Skips checkpoints missing recon metrics (core.json or final_metrics.json)
    or the requested metric file.

    If metric_file is None, only recon metrics are loaded (no satellite metric).
    If extract_fn is provided, it is called with the metric JSON dict and should
    return a flat dict of field->value (or None to skip this checkpoint).
    Otherwise, metric_fields are read as top-level keys.
    """
    import math

    ckpts = discover_checkpoints(Path(base_dir))
    rows = []
    for c in ckpts:
        recon = _load_reconstruction(c["path"])
        if not recon:
            continue
        l0 = recon.get("l0")
        ev = recon.get("explained_variance")
        if l0 is None or ev is None:
            continue
        if isinstance(l0, float) and math.isnan(l0):
            continue

        if metric_file is None and extract_fn is None and not metric_fields:
            vals = {}
        else:
            mdata = load_metric_json(c["path"], metric_file) if metric_file else {}
            if metric_file and not mdata:
                continue

            if extract_fn is not None:
                vals = extract_fn(mdata)
                if vals is None:
                    continue
            else:
                vals = {}
                skip = False
                for field in metric_fields or []:
                    v = mdata.get(field)
                    if v is None or (isinstance(v, float) and math.isnan(v)):
                        skip = True
                        break
                    vals[field] = v
                if skip:
                    continue

        p = parse_combo_id(c["combo_id"])
        row = {
            "combo_id": c["combo_id"],
            "l0": l0,
            "ev": ev,
            "arch": base_arch(p["arch"]),
            "width": p["width"],
            "dead_features": recon.get("dead_features"),
            "mse_loss": recon.get("mse_loss"),
        }
        row.update(vals)
        rows.append(row)
    return rows


# ── Binned bar chart ───────────────────────────────────────────────────

L0_BINS = [0, 20, 50, 150, 500, 1500, float("inf")]
L0_LABELS = ["0-20", "20-50", "50-150", "150-500", "500-1.5k", "1.5k+"]

EV_BINS = [0, 0.5, 0.7, 0.85, 0.95, 1.001]
EV_LABELS = ["<0.5", "0.5-0.7", "0.7-0.85", "0.85-0.95", "0.95+"]


def _assign_bins(values, bin_edges):
    """Assign each value to a bin index. Returns array of bin indices."""
    return np.digitize(values, bin_edges) - 1


def binned_bar(
    rows_a, rows_b, label_a, label_b, metric_field, metric_label, bin_by="l0", ax=None
):
    """Grouped bar chart: mean metric_field per bin, one bar per group.

    bin_by: "l0" or "ev"
    """
    if bin_by == "l0":
        edges, labels = L0_BINS, L0_LABELS
    else:
        edges, labels = EV_BINS, EV_LABELS

    vals_a = np.array([r[bin_by] for r in rows_a])
    vals_b = np.array([r[bin_by] for r in rows_b])
    met_a = np.array([r[metric_field] for r in rows_a])
    met_b = np.array([r[metric_field] for r in rows_b])

    bins_a = _assign_bins(vals_a, edges)
    bins_b = _assign_bins(vals_b, edges)

    n_bins = len(labels)
    means_a, stds_a, counts_a = np.zeros(n_bins), np.zeros(n_bins), np.zeros(n_bins)
    means_b, stds_b, counts_b = np.zeros(n_bins), np.zeros(n_bins), np.zeros(n_bins)

    for i in range(n_bins):
        mask_a = bins_a == i
        mask_b = bins_b == i
        if mask_a.sum() > 0:
            means_a[i] = met_a[mask_a].mean()
            stds_a[i] = met_a[mask_a].std()
            counts_a[i] = mask_a.sum()
        if mask_b.sum() > 0:
            means_b[i] = met_b[mask_b].mean()
            stds_b[i] = met_b[mask_b].std()
            counts_b[i] = mask_b.sum()

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    else:
        fig = ax.figure

    x = np.arange(n_bins)
    w = 0.35
    bars_a = ax.bar(
        x - w / 2,
        means_a,
        w,
        yerr=stds_a,
        label=label_a,
        capsize=3,
        alpha=0.85,
        color="#4C72B0",
    )
    bars_b = ax.bar(
        x + w / 2,
        means_b,
        w,
        yerr=stds_b,
        label=label_b,
        capsize=3,
        alpha=0.85,
        color="#DD8452",
    )

    # Annotate counts
    for i in range(n_bins):
        if counts_a[i] > 0:
            ax.text(
                x[i] - w / 2,
                means_a[i] + stds_a[i] + 0.002,
                f"n={int(counts_a[i])}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
        if counts_b[i] > 0:
            ax.text(
                x[i] + w / 2,
                means_b[i] + stds_b[i] + 0.002,
                f"n={int(counts_b[i])}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    bin_label = "L0 range" if bin_by == "l0" else "EV range"
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel(bin_label)
    ax.set_ylabel(metric_label)
    ax.set_title(f"{metric_label} by {bin_label}")
    ax.legend()

    return fig
