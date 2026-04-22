#!/usr/bin/env python3
"""For each GPT-2 RES-verdict pair on (L0, EV), print MS score side-by-side
for three aggregations at the best-window: unweighted, freq-weighted, top25."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vis" / "comparison"))

from compare_shared import (
    _load_reconstruction,
    base_arch,
    match_checkpoints,
    parse_combo_id,
)
from dominance_matched import classify

DIR_LIN = "/data/gavin/sae_aiu_post/training_results/gpt2/linear"
DIR_RES = "/data/gavin/sae_aiu_post/training_results/gpt2/resnet"

FIELDS = [
    ("mean", "MS(u)"),
    ("weighted_mean", "MS(fw)"),
    ("top25_mean", "MS(t25)"),
]


def load_ms(ckpt_path: Path):
    """Return dict of best_window aggregations (mean, weighted_mean, top25_mean)."""
    p = ckpt_path / "ms_score_llm.json"
    if not p.exists():
        return None
    with open(p) as f:
        d = json.load(f)
    bw = d.get("summary", {}).get("best_window", {})
    return {k: bw.get(k) for k, _ in FIELDS}


def tag(delta):
    if delta is None:
        return "   N/A", None
    if delta > 1e-6:
        return "   RES", "RES"
    if delta < -1e-6:
        return "   LIN", "LIN"
    return "   tie", "tie"


def main():
    pairs = match_checkpoints(DIR_LIN, DIR_RES, mode="exact")
    rows = []
    for ca, cb in pairs:
        ra = _load_reconstruction(ca["path"])
        rb = _load_reconstruction(cb["path"])
        if not ra or not rb:
            continue
        l0a, eva = ra.get("l0"), ra.get("explained_variance")
        l0b, evb = rb.get("l0"), rb.get("explained_variance")
        if None in (l0a, eva, l0b, evb):
            continue
        if classify(l0a, eva, l0b, evb) != "RES":
            continue
        msa = load_ms(ca["path"])
        msb = load_ms(cb["path"])
        if not msa or not msb:
            continue
        p = parse_combo_id(ca["combo_id"])
        rows.append(
            {
                "arch": base_arch(p["arch"]),
                "width": p["width"],
                "sparsity": p["sparsity"],
                "l0_lin": l0a,
                "l0_res": l0b,
                "ev_lin": eva,
                "ev_res": evb,
                "ms_lin": msa,
                "ms_res": msb,
            }
        )

    rows.sort(key=lambda r: (r["arch"], r["width"], r["sparsity"]))

    hdr = f"{'arch':<16} {'w':<4} {'sparsity':<24}"
    for f, lab in FIELDS:
        hdr += f"  {lab + '_lin':>9} {lab + '_res':>9} {'Δ':>8} V"
    print(
        f"\n=== GPT-2 RES-verdict pairs on (L0, EV): {len(rows)} pairs "
        f"— all three aggregations at best_window ==="
    )
    print("MS(u)=mean   MS(fw)=weighted_mean (by firing freq)   MS(t25)=top25_mean\n")
    print(hdr)
    print("-" * len(hdr))

    counts = {f: {"RES": 0, "LIN": 0, "tie": 0} for f, _ in FIELDS}
    deltas = {f: [] for f, _ in FIELDS}
    per_fam = {f: {} for f, _ in FIELDS}

    for r in rows:
        line = f"{r['arch']:<16} {r['width']:<4} {r['sparsity']:<24}"
        for f, _ in FIELDS:
            vl = r["ms_lin"].get(f)
            vr = r["ms_res"].get(f)
            if vl is None or vr is None:
                line += f"  {'--':>9} {'--':>9} {'--':>8} ?"
                continue
            d = vr - vl
            deltas[f].append(d)
            t, key = tag(d)
            if key:
                counts[f][key] += 1
                per_fam[f].setdefault(r["arch"], {"RES": 0, "LIN": 0, "tie": 0})
                per_fam[f][r["arch"]][key] += 1
            line += f"  {vl:>9.4f} {vr:>9.4f} {d:>+8.4f}{t}"
        print(line)

    import statistics as st

    print(f"\n=== Summary over {len(rows)} pairs (positive Δ = ResNet wins) ===")
    for f, lab in FIELDS:
        c = counts[f]
        d = deltas[f]
        print(
            f"  {lab:>8}: RES {c['RES']:3d}  LIN {c['LIN']:3d}  tie {c['tie']:3d}   "
            f"mean Δ = {st.mean(d):+.4f}   median = {st.median(d):+.4f}"
        )

    print("\n=== Per-family breakdown (RES / LIN / tie) ===")
    for f, lab in FIELDS:
        print(f"\n  {lab}:")
        for arch in sorted(per_fam[f].keys()):
            c = per_fam[f][arch]
            n = c["RES"] + c["LIN"] + c["tie"]
            print(
                f"    {arch:<18}  n={n:3d}   RES {c['RES']:3d}  LIN {c['LIN']:3d}  tie {c['tie']:3d}"
            )


if __name__ == "__main__":
    main()
