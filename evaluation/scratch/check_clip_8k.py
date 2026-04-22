import sys
from pathlib import Path

sys.path.insert(0, "/home/gavin/sae_aiu_post")
sys.path.insert(0, "/home/gavin/sae_aiu_post/evaluation/vis/comparison")
from compare_shared import _load_reconstruction

for root in [
    Path("/data/gavin/sae_aiu_post/training_results/clip/resnet/2layer_4k/checkpoints"),
    Path("/data/gavin/sae_aiu_post/training_results/clip/resnet/2layer_8k/checkpoints"),
]:
    print(f"\n=== {root} ===")
    if not root.exists():
        print("  missing")
        continue
    rows = []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        r = _load_reconstruction(d)
        rows.append((d.name, r.get("l0"), r.get("explained_variance")))
    print(f"{'config':<55} {'L0':>10} {'EV':>8}")
    print("-" * 80)
    for n, l, e in rows:
        ls = f"{l:.2f}" if l is not None else "None"
        es = f"{e:.4f}" if e is not None else "None"
        print(f"{n:<55} {ls:>10} {es:>8}")
