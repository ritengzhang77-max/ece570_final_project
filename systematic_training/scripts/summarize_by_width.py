"""Aggregate EV, L0, MSE, dead_features for CLIP linear (by width) vs resnet.

Goal: answer whether excluding linear-16k changes the linear-vs-resnet verdict.
"""

import json
import statistics as st
from pathlib import Path

ROOT = Path("/data/gavin/sae_aiu_post/training_results/clip")


def collect(root: Path):
    rows = []
    for fp in root.rglob("final_metrics.json"):
        try:
            d = json.loads(fp.read_text())
        except Exception:
            continue
        parts = fp.parts
        # ..../clip/<family>/<width>/checkpoints/<run_id>/final_metrics.json
        try:
            width = parts[-4]
            run_id = parts[-2]
        except IndexError:
            width, run_id = "?", "?"
        rows.append(
            {
                "width": width,
                "run_id": run_id,
                "ev": d.get("explained_variance"),
                "l0": d.get("l0"),
                "mse": d.get("mse_loss"),
                "dead": d.get("dead_features"),
            }
        )
    return rows


def summarize(rows, label):
    evs = [r["ev"] for r in rows if r["ev"] is not None]
    l0s = [r["l0"] for r in rows if r["l0"] is not None]
    mses = [r["mse"] for r in rows if r["mse"] is not None]
    deads = [r["dead"] for r in rows if r["dead"] is not None]
    if not evs:
        print(f"  {label}: n=0")
        return
    print(
        f"  {label}: n={len(evs):3d}  "
        f"EV med={st.median(evs):.3f} (mean {st.mean(evs):.3f})  "
        f"MSE med={st.median(mses):.4f}  "
        f"L0 med={st.median(l0s):6.1f}  "
        f"dead med={st.median(deads):.0f}"
    )


lin = collect(ROOT / "linear")
res = collect(ROOT / "resnet")

print(f"linear rows: {len(lin)}  resnet rows: {len(res)}")
print("widths in linear:", sorted(set(r["width"] for r in lin)))
print("widths in resnet:", sorted(set(r["width"] for r in res)))

print("\n-- CLIP linear (ALL widths) --")
summarize(lin, "all")
for w in sorted(set(r["width"] for r in lin)):
    summarize([r for r in lin if r["width"] == w], f"width={w}")

print("\n-- CLIP resnet (ALL widths) --")
summarize(res, "all")
for w in sorted(set(r["width"] for r in res)):
    summarize([r for r in res if r["width"] == w], f"width={w}")

# Also: pairs per-run when matched by (arch, sparsity_value) — drop linear 16k
print("\n-- pairwise linear vs resnet at matched run_id suffix (arch + k/l1) --")


def suffix(run_id):
    # e.g. linear: top_k_L23_4k_k10   resnet: resnet_top_k_L23_2layer_4k_k10
    # common tail: "top_k_L23_*_k10"
    toks = run_id.split("_")
    # remove prefix 'resnet' and width token; keep arch + L + sparsity
    return "_".join([t for t in toks if t not in ("resnet", "linear")])


def norm(r):
    rid = r["run_id"]
    # strip width piece: "4k", "16k", "2layer_4k", "2layer_8k"
    for w in ("2layer_4k", "2layer_8k", "4k", "16k"):
        rid = rid.replace(f"_{w}", "")
    return rid


for drop_16k in (False, True):
    lin_sub = [r for r in lin if not (drop_16k and r["width"] == "16k")]
    lin_map = {}
    for r in lin_sub:
        lin_map.setdefault(norm(r), []).append(r)
    matched = []
    for r in res:
        k = norm(r)
        if k in lin_map:
            for l in lin_map[k]:
                matched.append((l, r))
    print(f"\n  drop_linear_16k={drop_16k}  matched pairs={len(matched)}")
    wins_l = wins_r = ties = 0
    ev_diffs = []
    for l, r in matched:
        if l["ev"] is None or r["ev"] is None:
            continue
        d = l["ev"] - r["ev"]
        ev_diffs.append(d)
        if abs(d) < 0.001:
            ties += 1
        elif d > 0:
            wins_l += 1
        else:
            wins_r += 1
    print(
        f"    linear EV > resnet EV in {wins_l}/{len(ev_diffs)},  "
        f"resnet>linear in {wins_r}/{len(ev_diffs)},  ties {ties}"
    )
    if ev_diffs:
        print(
            f"    median (linear - resnet) EV = {st.median(ev_diffs):+.3f}  "
            f"(positive => linear better)"
        )
