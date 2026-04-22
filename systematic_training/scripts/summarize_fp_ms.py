"""Aggregate FP (m6), MS (m4) for CLIP + GPT-2, linear vs resnet.

Answers: does resnet actually beat linear on FP for both + MS for GPT-2?
Also splits by width to see if dropping linear-16k (CLIP) or linear-32k (GPT-2)
changes the verdict.
"""

import json
import statistics as st
from pathlib import Path

ROOT = Path("/data/gavin/sae_aiu_post/training_results")


def collect(root: Path, metric_file: str, field_extract):
    rows = []
    for fp in root.rglob(metric_file):
        try:
            d = json.loads(fp.read_text())
        except Exception:
            continue
        parts = fp.parts
        try:
            width = parts[-4]
        except IndexError:
            width = "?"
        val = field_extract(d)
        if val is not None:
            rows.append({"width": width, "val": val, "path": str(fp)})
    return rows


def summarize(rows, label):
    vals = [r["val"] for r in rows]
    if not vals:
        print(f"  {label}: n=0")
        return
    print(
        f"  {label}: n={len(vals):3d}  "
        f"median={st.median(vals):.4f}  "
        f"mean={st.mean(vals):.4f}"
    )


def run_metric(metric_file, field_extract, pretty_name, family_roots):
    print(f"\n{'=' * 70}\n  {pretty_name}  (from {metric_file})\n{'=' * 70}")
    for family_name, family_root in family_roots:
        rows = collect(family_root, metric_file, field_extract)
        widths = sorted(set(r["width"] for r in rows))
        print(f"\n  [{family_name}]  widths: {widths}  (total n={len(rows)})")
        summarize(rows, "all widths")
        for w in widths:
            summarize([r for r in rows if r["width"] == w], f"width={w}")


# ── CLIP FP ────────────────────────────────────────────────────────────
run_metric(
    "fp_fn.json",
    lambda d: d.get("fp_rate"),
    "CLIP FP rate (lower = better)",
    [
        ("CLIP linear", ROOT / "clip" / "linear"),
        ("CLIP resnet", ROOT / "clip" / "resnet"),
    ],
)

# ── CLIP FN ────────────────────────────────────────────────────────────
run_metric(
    "fp_fn.json",
    lambda d: d.get("fn_rate"),
    "CLIP FN rate (lower = better)",
    [
        ("CLIP linear", ROOT / "clip" / "linear"),
        ("CLIP resnet", ROOT / "clip" / "resnet"),
    ],
)

# ── GPT-2 FP ───────────────────────────────────────────────────────────
run_metric(
    "fp_fn.json",
    lambda d: d.get("fp_rate"),
    "GPT-2 FP rate (lower = better)",
    [
        ("GPT-2 linear", ROOT / "gpt2" / "linear"),
        ("GPT-2 resnet", ROOT / "gpt2" / "resnet"),
    ],
)

# ── GPT-2 FN ───────────────────────────────────────────────────────────
run_metric(
    "fp_fn.json",
    lambda d: d.get("fn_rate"),
    "GPT-2 FN rate (lower = better)",
    [
        ("GPT-2 linear", ROOT / "gpt2" / "linear"),
        ("GPT-2 resnet", ROOT / "gpt2" / "resnet"),
    ],
)


# ── GPT-2 MS (LLM) ─────────────────────────────────────────────────────
def _ms_mean(d):
    # Try common fields
    summary = d.get("summary", {})
    bw = summary.get("best_window", {})
    return bw.get("mean") or bw.get("weighted_mean")


run_metric(
    "ms_score_llm.json",
    _ms_mean,
    "GPT-2 MS score (higher = better; best_window mean)",
    [
        ("GPT-2 linear", ROOT / "gpt2" / "linear"),
        ("GPT-2 resnet", ROOT / "gpt2" / "resnet"),
    ],
)


def _ms_top25(d):
    summary = d.get("summary", {})
    bw = summary.get("best_window", {})
    return bw.get("top25_mean")


run_metric(
    "ms_score_llm.json",
    _ms_top25,
    "GPT-2 MS score top25 (higher = better)",
    [
        ("GPT-2 linear", ROOT / "gpt2" / "linear"),
        ("GPT-2 resnet", ROOT / "gpt2" / "resnet"),
    ],
)
