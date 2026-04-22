#!/usr/bin/env python3
"""
Metric 6: False Positive / False Negative analysis for CLIP SAEs.

Same logic as run_fp_fn.py but uses CLIP SAE loader and pre-cached activations
instead of HookedTransformer + OpenWebText.

Usage:
    python run_fp_fn_clip.py --base-dir /data/gavin/sae_aiu_post/training_results/clip/linear --device cuda:2
"""

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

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
    is_metric_done,
    save_metric,
)

# Import CLIP SAE loader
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

METRIC_NAME = "fp_fn"
DEFAULT_ACTS_DIR = "/data/gavin/sae_aiu_post/clip_training/activations/layer_23/val"
N_TOKENS = 2000


def compute_fp_fn_rates(
    sae, x, fn_sample_per_token=30, fp_max_active_per_token=200, device="cuda"
):
    """
    Compute false positive and false negative rates.
    FP: active feature zeroed -> MSE decreases (feature hurts reconstruction).
    FN: inactive feature activated at 1.0 -> MSE decreases (missing helpful feature).
    """
    sae.eval()
    x = x.to(device)
    # Use use_threshold=False to avoid scale_biases bug in MatryoshkaResNetBatchTopKSAE
    encode_kwargs = {}
    if hasattr(sae, "threshold"):
        encode_kwargs["use_threshold"] = False
    with torch.no_grad():
        z = sae.encode(x, **encode_kwargs)
        x_recon = sae.decode(z)
        base_mse = ((x - x_recon) ** 2).sum(dim=-1)

    n_tokens = x.shape[0]
    fp_count = 0
    fp_total = 0
    fn_count = 0
    fn_total = 0

    sub_batch = 64
    for start in tqdm(range(0, n_tokens, sub_batch), desc="FP/FN", leave=False):
        end = min(start + sub_batch, n_tokens)
        x_b = x[start:end]
        z_b = z[start:end]
        base_mse_b = base_mse[start:end]

        # False positives: zero each active feature
        active_mask = z_b > 0
        active_indices = active_mask.nonzero(as_tuple=True)
        if len(active_indices[0]) > 0:
            token_idx = active_indices[0]
            feat_idx = active_indices[1]
            seen = {}
            for t, f in zip(token_idx.tolist(), feat_idx.tolist()):
                if t not in seen:
                    seen[t] = []
                if len(seen[t]) < fp_max_active_per_token:
                    seen[t].append((t, f))
            for t, candidates in seen.items():
                for ti, fi in candidates:
                    z_mod = z_b.clone()
                    z_mod[ti, fi] = 0.0
                    x_recon_mod = sae.decode(z_mod)
                    mse_mod = ((x_b[ti] - x_recon_mod[ti]) ** 2).sum().item()
                    if mse_mod < base_mse_b[ti].item():
                        fp_count += 1
                    fp_total += 1

        # False negatives: sample inactive features, activate at 1.0
        for ti in range(z_b.shape[0]):
            inact = (z_b[ti] <= 0).nonzero(as_tuple=True)[0]
            if len(inact) == 0:
                continue
            n_sample = min(fn_sample_per_token, len(inact))
            perm = torch.randperm(len(inact), device=inact.device)[:n_sample]
            sampled = inact[perm]
            for fi in sampled:
                z_mod = z_b[ti : ti + 1].clone()
                z_mod[0, fi] = 1.0
                x_recon_mod = sae.decode(z_mod)
                mse_mod = ((x_b[ti] - x_recon_mod[0]) ** 2).sum().item()
                if mse_mod < base_mse_b[ti].item():
                    fn_count += 1
                fn_total += 1

    fp_rate = fp_count / fp_total if fp_total > 0 else float("nan")
    fn_rate = fn_count / fn_total if fn_total > 0 else float("nan")
    return {
        "fp_count": fp_count,
        "fp_total": fp_total,
        "fp_rate": fp_rate,
        "fn_count": fn_count,
        "fn_total": fn_total,
        "fn_rate": fn_rate,
        "fp_plus_fn_rate": (fp_count + fn_count) / (fp_total + fn_total)
        if (fp_total + fn_total) > 0
        else float("nan"),
    }


def run(base_dir: str, device: str, acts_dir: str, n_tokens: int):
    from datasets.activations import ActivationsDataset
    from torch.utils.data import DataLoader

    checkpoints = discover_checkpoints(Path(base_dir))
    total = len(checkpoints)
    print(f"\nFP/FN (CLIP) | {total} SAEs | {base_dir}")
    print(f"Device: {device} | n_tokens: {n_tokens}\n")

    # Load activations once
    print("Loading activations...")
    act_dataset = ActivationsDataset(acts_dir, device="cpu", take_every=1)
    act_loader = DataLoader(act_dataset, batch_size=len(act_dataset), shuffle=False)
    all_acts = next(iter(act_loader))[:n_tokens]
    print(f"Activations: {all_acts.shape}")

    done, skipped, failed = 0, 0, 0

    for i, ckpt in enumerate(checkpoints):
        combo_id = ckpt["combo_id"]
        path = ckpt["path"]

        if is_metric_done(path, METRIC_NAME):
            print(f"  [{i + 1}/{total}] skip: {combo_id}")
            skipped += 1
            continue

        t0 = time.perf_counter()
        print(f"  [{i + 1}/{total}] {combo_id}")

        try:
            ae, _ = load_clip_sae(path, device)
            results = compute_fp_fn_rates(ae, all_acts, device=device)
            save_metric(path, METRIC_NAME, convert_to_json_serializable(results))
            elapsed = time.perf_counter() - t0
            print(
                f"    done ({elapsed:.0f}s) | FP={results['fp_rate']:.3f} FN={results['fn_rate']:.3f}"
            )
            done += 1
        except Exception as e:
            elapsed = time.perf_counter() - t0
            print(f"    FAILED ({elapsed:.0f}s): {e}")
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
    parser.add_argument("--n-tokens", type=int, default=N_TOKENS)
    args = parser.parse_args()
    run(args.base_dir, args.device, args.acts_dir, args.n_tokens)
