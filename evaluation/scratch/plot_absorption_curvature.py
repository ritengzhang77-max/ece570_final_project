"""Make two small summary plots for absorption and curvature (linear vs resnet GPT-2)."""

import glob
import json
import os
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "/data/gavin/sae_aiu_post/training_results/gpt2"
OUT = Path("/home/gavin/sae_aiu_post/vis_results/gpt2_linear_vs_gpt2_resnet/m_other")
OUT.mkdir(parents=True, exist_ok=True)


def norm(name):
    s = name.replace("nonlinear_resnet_", "").replace("resnet_", "")
    fam = None
    for f in ["matryoshka_topk", "topk", "jumprelu", "gated", "standard"]:
        if f in s:
            fam = f
            break
    mk = re.search(r"_k(\d+)", s)
    ml = re.search(r"l1_coefficient([\d.]+)", s)
    sp = f"k{mk.group(1)}" if mk else (f"l1={ml.group(1)}" if ml else "?")
    return f"{fam}|{sp}"


def collect(metric_file, field):
    rows = []
    for f in glob.glob(f"{BASE}/*/*/checkpoints/*/{metric_file}"):
        bucket = "linear" if "/linear/" in f else "resnet"
        ckpt = os.path.basename(os.path.dirname(f))
        d = json.load(open(f))
        v = d.get(field)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        rows.append(
            {"bucket": bucket, "key": norm(ckpt), "val": float(v), "ckpt": ckpt}
        )
    return rows


def matched_scatter(rows, title, xlabel, outpath, log=False):
    from collections import defaultdict

    lin = defaultdict(list)
    res = defaultdict(list)
    for r in rows:
        (lin if r["bucket"] == "linear" else res)[r["key"]].append(r["val"])
    keys = sorted(set(lin) & set(res))
    xs = [np.mean(lin[k]) for k in keys]
    ys = [np.mean(res[k]) for k in keys]

    fig, ax = plt.subplots(figsize=(5, 5))
    if log:
        ax.set_xscale("log")
        ax.set_yscale("log")
    lo = min(min(xs), min(ys)) * 0.8
    hi = max(max(xs), max(ys)) * 1.2
    ax.plot([lo, hi], [lo, hi], "--", color="gray", alpha=0.5, label="y=x")
    colors = []
    for k in keys:
        if "topk" in k and "matryoshka" in k:
            colors.append("tab:purple")
        elif "topk" in k:
            colors.append("tab:blue")
        elif "gated" in k:
            colors.append("tab:orange")
        elif "jumprelu" in k:
            colors.append("tab:green")
        else:
            colors.append("tab:red")
    ax.scatter(xs, ys, c=colors, s=55, alpha=0.8, edgecolor="black", linewidth=0.5)
    # Annotate family via custom legend
    from matplotlib.patches import Patch

    legend = [
        Patch(color="tab:blue", label="topk"),
        Patch(color="tab:purple", label="matryoshka_topk"),
        Patch(color="tab:orange", label="gated"),
        Patch(color="tab:green", label="jumprelu"),
        Patch(color="tab:red", label="standard"),
    ]
    ax.legend(handles=legend, fontsize=8, loc="best")
    ax.set_xlabel(f"{xlabel} (linear encoder)")
    ax.set_ylabel(f"{xlabel} (ResNet encoder)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {outpath}  ({len(keys)} pairs)")


abs_rows = collect("absorption_splitting.json", "absorption_score")
curv_rows = collect("boundary_curvature.json", "curvature_mean")

matched_scatter(
    abs_rows,
    title="Feature absorption: ResNet vs Linear (GPT-2, 41 matched configs)",
    xlabel="absorption score",
    outpath=OUT / "absorption_matched.png",
)
matched_scatter(
    curv_rows,
    title="Encoder boundary curvature: ResNet vs Linear (GPT-2)",
    xlabel="mean |2nd-derivative|",
    outpath=OUT / "curvature_matched.png",
    log=True,
)
