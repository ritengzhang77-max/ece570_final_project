#!/usr/bin/env python3
"""Compare gpt2 resnet_ln_relu finished runs against linear + resnet baselines (matched configs)."""

import json
from pathlib import Path

ROOT = Path("/data/gavin/sae_aiu_post/training_results/gpt2")

# Sparsity coefficients that ln_relu has trained so far
L1S = [0.1, 0.2, 0.4, 0.7, 1.0, 1.5]

# Path templates per family (standard arch, 2layer_4k / 4k)
PATHS = {
    "linear": lambda l1: (
        ROOT
        / "linear"
        / "4k"
        / "checkpoints"
        / f"standard_L6_4k_l1_coefficient{l1}"
        / "final_metrics.json"
    ),
    "resnet (baseline)": lambda l1: (
        ROOT
        / "resnet"
        / "2layer_4k"
        / "checkpoints"
        / f"nonlinear_resnet_standard_L6_2layer_4k_l1_coefficient{l1}"
        / "final_metrics.json"
    ),
    "resnet_ln_relu": lambda l1: (
        ROOT
        / "resnet_ln_relu"
        / "2layer_4k"
        / "checkpoints"
        / f"nonlinear_resnet_standard_L6_2layer_4k_l1_coefficient{l1}"
        / "final_metrics.json"
    ),
}


def load(p, d_sae=4096):
    if not p.exists():
        return None
    with open(p) as f:
        d = json.load(f)
    dead = d.get("dead_features")
    dead_frac = d.get("dead_feature_fraction")
    n_alive = d.get("n_alive_features")
    if dead_frac is None and dead is not None:
        dead_frac = dead / d_sae
    if n_alive is None and dead is not None:
        n_alive = d_sae - dead
    return {
        "l0": d.get("l0"),
        "ev": d.get("explained_variance"),
        "dead_frac": dead_frac,
        "n_alive": n_alive,
    }


rows = []
for l1 in L1S:
    for fam, tmpl in PATHS.items():
        m = load(tmpl(l1))
        rows.append((l1, fam, m))

print(
    f"{'l1':>5s}  {'family':>20s}  {'EV':>7s}  {'L0':>7s}  {'dead%':>7s}  {'alive':>7s}"
)
print("-" * 72)
for l1, fam, m in rows:
    if m is None:
        print(f"{l1:>5.2f}  {fam:>20s}   n/a")
    else:
        ev = m["ev"]
        l0 = m["l0"]
        dead = m["dead_frac"]
        alive = m["n_alive"]
        print(
            f"{l1:>5.2f}  {fam:>20s}  {ev:7.4f}  {l0:7.2f}  {100 * dead:6.2f}%  {alive:7d}"
        )
    if fam == "resnet_ln_relu":
        print()

print("\n=== summary: EV at matched L0 (who is better) ===")
print(
    f"{'l1':>5s}  {'lin EV':>8s}  {'lin L0':>7s}  |  {'res EV':>8s}  {'res L0':>7s}  |  {'ln+relu EV':>11s}  {'ln+relu L0':>11s}"
)
for l1 in L1S:
    lin = load(PATHS["linear"](l1))
    res = load(PATHS["resnet (baseline)"](l1))
    lr = load(PATHS["resnet_ln_relu"](l1))

    def fmt(m):
        if m is None:
            return "  n/a   ", "  n/a  "
        return f"{m['ev']:8.4f}", f"{m['l0']:7.2f}"

    le, ll = fmt(lin)
    re, rl = fmt(res)
    lre, lrl = fmt(lr)
    print(f"{l1:>5.2f}  {le}  {ll}  |  {re}  {rl}  |  {lre}   {lrl}")
