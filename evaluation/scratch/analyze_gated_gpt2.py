import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/home/gavin/sae_aiu_post")
from evaluation.vis.comparison.compare_shared import _config_key


def load(bucket, ms_file):
    rows = {}
    for p in glob.glob(
        f"/data/gavin/sae_aiu_post/training_results/{bucket}/**/core.json",
        recursive=True,
    ):
        ckpt = os.path.dirname(p)
        combo = os.path.basename(ckpt)
        if "gated" not in combo.lower():
            continue
        key = _config_key(combo)
        d = json.load(open(p)).get("reconstruction", {})
        r = {
            "key": key,
            "ev": d.get("explained_variance"),
            "l0": d.get("l0"),
            "dead": d.get("dead_features"),
        }
        fp = os.path.join(ckpt, "fp_fn.json")
        if os.path.exists(fp):
            fd = json.load(open(fp))
            r["fp"] = fd.get("fp_rate")
            r["fn"] = fd.get("fn_rate")
        mp = os.path.join(ckpt, ms_file)
        if os.path.exists(mp):
            d2 = json.load(open(mp))
            if "summary" in d2:
                r["ms"] = d2["summary"].get("best_window", {}).get("mean")
            else:
                r["ms"] = d2.get("mean_score")
        rows[key] = r
    return rows


lin = load("gpt2/linear", "ms_score_llm.json")
res = load("gpt2/resnet", "ms_score_llm.json")
common = sorted(set(lin) & set(res))
print(f"GPT-2 gated matched: {len(common)}\n")

deltas = {"ev": [], "l0": [], "dead": [], "fp": [], "fn": [], "ms": []}
for k in common:
    l, r = lin[k], res[k]
    for m in deltas:
        lv, rv = l.get(m), r.get(m)
        if lv is None or rv is None:
            continue
        if isinstance(lv, float) and (np.isnan(lv) or np.isnan(rv)):
            continue
        deltas[m].append(rv - lv)

print("Delta(resnet - linear):")
for m, vals in deltas.items():
    if vals:
        wins = sum(1 for v in vals if v > 0)
        print(
            f"  d{m:4s}: mean={np.mean(vals):+.4f} median={np.median(vals):+.4f} resnet_higher={wins}/{len(vals)}"
        )

print("\nPer-pair:")
for k in common:
    l, r = lin[k], res[k]

    def _f(d, key, fmt=".3f"):
        v = d.get(key)
        return format(v, fmt) if v is not None else "  NA  "

    print(f"  {k}")
    print(
        f"    lin  ev={_f(l, 'ev')} l0={_f(l, 'l0', '.1f'):>7} dead={l['dead']:5d} fp={_f(l, 'fp', '.4f')} fn={_f(l, 'fn', '.4f')} ms={_f(l, 'ms', '.4f')}"
    )
    print(
        f"    res  ev={_f(r, 'ev')} l0={_f(r, 'l0', '.1f'):>7} dead={r['dead']:5d} fp={_f(r, 'fp', '.4f')} fn={_f(r, 'fn', '.4f')} ms={_f(r, 'ms', '.4f')}"
    )

    def _f(d, key, fmt=".3f"):
        v = d.get(key)
        return format(v, fmt) if v is not None else "  NA  "

    print(f"  {k}")
    print(
        f"    lin  ev={_f(l, 'ev')} l0={_f(l, 'l0', '.1f'):>7} dead={l['dead']:5d} fp={_f(l, 'fp', '.4f')} fn={_f(l, 'fn', '.4f')} ms={_f(l, 'ms', '.4f')}"
    )
    print(
        f"    res  ev={_f(r, 'ev')} l0={_f(r, 'l0', '.1f'):>7} dead={r['dead']:5d} fp={_f(r, 'fp', '.4f')} fn={_f(r, 'fn', '.4f')} ms={_f(r, 'ms', '.4f')}"
    )
