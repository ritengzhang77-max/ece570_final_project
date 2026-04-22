#!/usr/bin/env python3
"""
Compute basic metrics (L0, EV, MSE, dead features) for CLIP SAEs.

Saves final_metrics.json in each checkpoint folder, matching the format
produced by SAELens for GPT-2 SAEs. This enables m1/m2/m3 comparison scripts.

Usage:
    python run_clip_basic_metrics.py --base-dir /data/gavin/sae_aiu_post/training_results/clip/linear --device cuda:2
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "SAELens-main"))
sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "others_code" / "sae-for-vlm-main")
)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sae-for-vlm-main"))

from evaluation.metrics.shared import (
    convert_to_json_serializable,
    discover_checkpoints,
    free_gpu_memory,
    save_metric,
)

# Import CLIP SAE loader from ms_score_vision (canonical location)
sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[1]
        / "m4_monosemanticity"
        / "ms_score"
        / "vision"
    ),
)
from run_ms_score_vision import load_clip_sae

DEFAULT_ACTS_DIR = "/data/gavin/sae_aiu_post/clip_training/activations/layer_23/val"
N_TOKENS = 10000  # use first 10k samples


def compute_basic_metrics(ae, activations, device):
    """Compute L0, EV, MSE, dead features for a CLIP SAE."""
    ae.eval()
    x = activations.to(device)

    # Use use_threshold=False for SAEs with threshold (avoids scale_biases bug
    # in MatryoshkaResNetBatchTopKSAE where threshold is over-scaled after save)
    encode_kwargs = {}
    if hasattr(ae, "threshold"):
        encode_kwargs["use_threshold"] = False

    with torch.no_grad():
        z = ae.encode(x, **encode_kwargs)  # (N, d_sae)
        x_recon = ae.decode(z)  # (N, d_in)

    # MSE
    mse = ((x - x_recon) ** 2).mean().item()

    # Explained variance: 1 - MSE / Var(x)
    x_var = x.var(dim=0).sum().item() / x.shape[1]  # mean variance per dim
    mse_per_dim = mse  # already mean over all
    ev = 1.0 - (mse_per_dim / x_var) if x_var > 0 else 0.0

    # L0: mean number of active features per sample
    active = (z > 0).float()
    l0 = active.sum(dim=1).mean().item()

    # Dead features: features that never activate across all samples
    ever_active = active.sum(dim=0) > 0
    n_alive = ever_active.sum().item()
    n_dead = z.shape[1] - n_alive
    dead_frac = n_dead / z.shape[1]

    return {
        "l0": l0,
        "explained_variance": ev,
        "mse_loss": mse,
        "dead_features": int(n_dead),
        "n_alive_features": int(n_alive),
        "dead_feature_fraction": dead_frac,
        "d_sae": int(z.shape[1]),
        "n_samples": int(x.shape[0]),
    }


def run(base_dir: str, device: str, acts_dir: str):
    from datasets.activations import ActivationsDataset

    checkpoints = discover_checkpoints(Path(base_dir))
    total = len(checkpoints)
    print(f"\nCLIP Basic Metrics | {total} SAEs | {base_dir}")
    print(f"Device: {device}\n")

    # Load activations once (shared across all SAEs)
    print("Loading activations...")
    act_dataset = ActivationsDataset(acts_dir, device="cpu", take_every=1)
    act_loader = DataLoader(act_dataset, batch_size=len(act_dataset), shuffle=False)
    all_acts = next(iter(act_loader))[:N_TOKENS]
    print(f"Activations: {all_acts.shape}")

    done, skipped, failed = 0, 0, 0

    for i, ckpt in enumerate(checkpoints):
        combo_id = ckpt["combo_id"]
        path = ckpt["path"]
        fm_path = path / "final_metrics.json"

        if fm_path.exists():
            print(f"  [{i + 1}/{total}] skip (exists): {combo_id}")
            skipped += 1
            continue

        t0 = time.perf_counter()
        print(f"  [{i + 1}/{total}] {combo_id}")

        try:
            ae, _ = load_clip_sae(path, device)
            results = compute_basic_metrics(ae, all_acts, device)

            with open(fm_path, "w") as f:
                json.dump(convert_to_json_serializable(results), f, indent=2)

            elapsed = time.perf_counter() - t0
            print(
                f"    done ({elapsed:.1f}s) | L0={results['l0']:.1f} EV={results['explained_variance']:.4f} MSE={results['mse_loss']:.4f} dead={results['dead_features']}"
            )
            done += 1
        except Exception as e:
            elapsed = time.perf_counter() - t0
            print(f"    FAILED ({elapsed:.1f}s): {e}")
            import traceback

            traceback.print_exc()
            failed += 1
        finally:
            try:
                del ae
            except NameError:
                pass
            gc.collect()
            free_gpu_memory(device)

    print(f"\nDone: {done}, Skipped: {skipped}, Failed: {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--acts-dir", default=DEFAULT_ACTS_DIR)
    args = parser.parse_args()
    run(args.base_dir, args.device, args.acts_dir)
