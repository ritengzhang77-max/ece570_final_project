"""Aggregate SAE explained_variance from SAEBench core results across base LLMs.

Which base model produces the worst SAE reconstruction quality (= best candidate
for nonlinear/resnet SAE families where the extra capacity might actually help)?
"""

import json
import re
import statistics as st
from pathlib import Path

ROOTS = [
    Path("/data/gavin/sae_aiu/sae_bench_results_0125_full/core"),
    Path("/data/gavin/sae_aiu/sae_bench_results_0125/core"),
]


def extract_model_width_family(fp: Path):
    name = fp.name
    # saebench_<model>_width-2pow<N>_date-0108_<Family>_..._trainer_<i>_eval_results.json
    m = re.match(
        r"saebench_(?P<model>[^_]+(?:-[^_]+)*?)_width-2pow(?P<w>\d+)_date-0108_(?P<fam>[A-Za-z]+)_",
        name,
    )
    if not m:
        return None
    return m.group("model"), int(m.group("w")), m.group("fam")


rows = []
seen = set()
for root in ROOTS:
    if not root.exists():
        continue
    for fp in root.rglob("*_eval_results.json"):
        parsed = extract_model_width_family(fp)
        if parsed is None:
            continue
        key = (str(fp.name),)
        if key in seen:
            continue
        seen.add(key)
        try:
            d = json.loads(fp.read_text())
        except Exception:
            continue
        recon = d.get("eval_result_metrics", {}).get("reconstruction_quality", {})
        spars = d.get("eval_result_metrics", {}).get("sparsity", {})
        ev = recon.get("explained_variance")
        mse = recon.get("mse")
        l0 = spars.get("l0")
        if ev is None:
            continue
        model, width, family = parsed
        rows.append(
            {
                "model": model,
                "width_pow2": width,
                "family": family,
                "ev": ev,
                "mse": mse,
                "l0": l0,
            }
        )

print(f"total rows: {len(rows)}")
print(f"models: {sorted(set(r['model'] for r in rows))}")
print(f"families: {sorted(set(r['family'] for r in rows))}")
print(f"widths: {sorted(set(r['width_pow2'] for r in rows))}")


def summarize(rs, label):
    evs = [r["ev"] for r in rs if r["ev"] is not None]
    mses = [r["mse"] for r in rs if r["mse"] is not None]
    l0s = [r["l0"] for r in rs if r["l0"] is not None]
    if not evs:
        print(f"  {label}: n=0")
        return
    print(
        f"  {label}: n={len(evs):3d}  "
        f"EV med={st.median(evs):.3f}  "
        f"(mean {st.mean(evs):.3f}, min {min(evs):.3f})  "
        f"MSE med={st.median(mses):.3f}  "
        f"L0 med={st.median(l0s):.1f}"
    )


print("\n── by model (worst EV = best candidate for nonlinear) ──")
for m in sorted(set(r["model"] for r in rows)):
    summarize([r for r in rows if r["model"] == m], f"  {m:35s}")

print("\n── by (model, width_pow2) ──")
for m in sorted(set(r["model"] for r in rows)):
    for w in sorted(set(r["width_pow2"] for r in rows if r["model"] == m)):
        summarize(
            [r for r in rows if r["model"] == m and r["width_pow2"] == w],
            f"  {m}  2^{w}",
        )

print("\n── by (model, family) median EV at best width ──")
for m in sorted(set(r["model"] for r in rows)):
    print(f"\n  model={m}")
    for fam in sorted(set(r["family"] for r in rows if r["model"] == m)):
        fr = [r for r in rows if r["model"] == m and r["family"] == fam]
        if not fr:
            continue
        summarize(fr, f"    {fam:20s}")
