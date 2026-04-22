"""Recompute final_metrics for linear + resnet baselines to apples-to-apples compare with E1/E2."""

import json
import sys
from pathlib import Path

_THIS = Path(__file__).resolve()
_ST_DIR = _THIS.parent.parent
_WORKSPACE = _ST_DIR.parent
_VLM_DIR = _WORKSPACE / "sae-for-vlm-main"
for _p in [str(_ST_DIR), str(_VLM_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
from clip_runs.clip_config import CLIP, PATHS, compute_and_save_final_metrics
from datasets.activations import ActivationsDataset

DEVICE = "cuda:0"
VAL_ACTS_DIR = (
    Path(PATHS["acts_base"]) / "activations" / f"layer_{CLIP['layer']}" / "val"
)

LINEAR_BASE = Path(
    "/data/gavin/sae_aiu_post/training_results/clip/linear/4k/checkpoints"
)
RESNET_BASE = Path(
    "/data/gavin/sae_aiu_post/training_results/clip/resnet/2layer_4k/checkpoints"
)

# only recompute configs relevant to E1/E2 comparison (top_k, standard, mat_topk)
LINEAR_NAMES = [
    "top_k_L23_4k_k10",
    "top_k_L23_4k_k20",
    "top_k_L23_4k_k50",
    "standard_L23_4k_l1_penalty0.01",
    "standard_L23_4k_l1_penalty0.05",
    "standard_L23_4k_l1_penalty0.1",
    "matryoshka_topk_L23_4k_k10",
    "matryoshka_topk_L23_4k_k20",
    "matryoshka_topk_L23_4k_k50",
]
RESNET_NAMES = ["resnet_" + n.replace("L23_4k", "L23_2layer_4k") for n in LINEAR_NAMES]


def main():
    val_ds = ActivationsDataset(str(VAL_ACTS_DIR), device="cpu")
    val_acts = torch.stack([val_ds[i] for i in range(len(val_ds))])
    print(f"val_acts: {val_acts.shape}")

    print("\n=== Recomputing linear baselines ===")
    for n in LINEAR_NAMES:
        p = LINEAR_BASE / n
        if not (p / "trainer_0" / "ae.pt").exists():
            print(f"  [{n}] MISSING checkpoint")
            continue
        print(f"  [{n}]")
        compute_and_save_final_metrics(p, val_acts, DEVICE)

    print("\n=== Recomputing resnet baselines ===")
    for n in RESNET_NAMES:
        p = RESNET_BASE / n
        if not (p / "trainer_0" / "ae.pt").exists():
            print(f"  [{n}] MISSING checkpoint")
            continue
        print(f"  [{n}]")
        compute_and_save_final_metrics(p, val_acts, DEVICE)


if __name__ == "__main__":
    main()
