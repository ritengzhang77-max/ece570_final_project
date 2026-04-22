import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/home/gavin/sae_aiu_post")
sys.path.insert(0, "/home/gavin/sae_aiu_post/evaluation/vis/comparison")
from compare_shared import (
    _load_reconstruction,
    base_arch,
    match_checkpoints,
    parse_combo_id,
)

EPS = 1e-6


def classify(l0a, eva, l0b, evb):
    dL = l0b - l0a
    dE = evb - eva
    if abs(dL) < EPS and abs(dE) < EPS:
        return "TIE"
    if dL <= 0 and dE >= 0:
        return "RES"
    if dL >= 0 and dE <= 0:
        return "LIN"
    return "MIX"


for label, a, b in [
    (
        "CLIP",
        "/data/gavin/sae_aiu_post/training_results/clip/linear",
        "/data/gavin/sae_aiu_post/training_results/clip/resnet",
    ),
    (
        "GPT-2",
        "/data/gavin/sae_aiu_post/training_results/gpt2/linear",
        "/data/gavin/sae_aiu_post/training_results/gpt2/resnet",
    ),
]:
    print(f"\n=== {label} ===")
    pairs = match_checkpoints(a, b, mode="exact")
    by_fam = {}
    for ca, cb in pairs:
        ra = _load_reconstruction(ca["path"])
        rb = _load_reconstruction(cb["path"])
        if not ra or not rb:
            continue
        if None in (
            ra.get("l0"),
            ra.get("explained_variance"),
            rb.get("l0"),
            rb.get("explained_variance"),
        ):
            continue
        fam = base_arch(parse_combo_id(ca["combo_id"])["arch"])
        v = classify(
            ra["l0"], ra["explained_variance"], rb["l0"], rb["explained_variance"]
        )
        by_fam.setdefault(fam, Counter())[v] += 1
    print(
        f"{'family':<20} {'RES':>5} {'LIN':>5} {'MIX':>5} {'TIE':>5} {'total':>6}  winner"
    )
    for fam in sorted(by_fam):
        c = by_fam[fam]
        t = sum(c.values())
        win = (
            "RES>LIN"
            if c.get("RES", 0) > c.get("LIN", 0)
            else ("LIN>RES" if c.get("LIN", 0) > c.get("RES", 0) else "tie")
        )
        print(
            f"{fam:<20} {c.get('RES', 0):>5} {c.get('LIN', 0):>5} "
            f"{c.get('MIX', 0):>5} {c.get('TIE', 0):>5} {t:>6}  {win}"
        )
