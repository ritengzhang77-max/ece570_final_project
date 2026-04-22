#!/usr/bin/env python3
"""
Metric 9: Mean direction divergence analysis.

Computes angular divergence of encoder and decoder weight vectors from the
mean activation direction. Measures whether learned features align with or
diverge from the natural activation geometry.

Saves mean_direction.json in each checkpoint folder.

Usage:
    python run_mean_direction.py --base-dir /data/gavin/sae_aiu_post/training_results/gpt2/linear --device cuda:0
"""

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "SAELens-main"))

from evaluation.m9_analysis5_mean_direction.mean_direction_analysis import (
    compute_angular_divergences,
    compute_mean_direction_from_activations,
)
from evaluation.metrics.shared import (
    collect_activations_batch,
    convert_to_json_serializable,
    discover_checkpoints,
    free_gpu_memory,
    get_encoder_decoder_weights,
    is_metric_done,
    load_sae_for_eval,
    save_metric,
    setup_model_and_store,
)

METRIC_NAME = "mean_direction"


def compute_mean_direction_for_sae(sae, model, store, device: str) -> dict:
    """Run mean direction divergence analysis for a single SAE."""
    W_enc, W_dec = get_encoder_decoder_weights(sae)
    if W_enc is None:
        return {"error": "No encoder weights available"}

    # Encoder needs shape (d_sae, d_in)
    if W_enc.shape[0] == sae.cfg.d_in:
        W_enc = W_enc.T

    # Collect raw activations for mean direction
    raw_acts, _ = collect_activations_batch(store, sae, device, n_batches=30)

    # Compute mean direction
    mean_direction, mean_norm = compute_mean_direction_from_activations(raw_acts)

    # Compute divergences
    divergence_results, encoder_distances, decoder_distances = (
        compute_angular_divergences(
            encoder_weights=W_enc,
            decoder_weights=W_dec,
            mean_direction=mean_direction,
        )
    )

    return convert_to_json_serializable(
        {
            "divergences": divergence_results,
            "mean_direction_norm": float(mean_norm),
        }
    )


def run(base_dir: str, device: str):
    checkpoints = discover_checkpoints(Path(base_dir))
    total = len(checkpoints)
    print(f"\nMean direction divergence | {total} SAEs | {base_dir}")
    print(f"Device: {device}\n")

    model_cache = {}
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
            sae, metadata = load_sae_for_eval(path, device)
            model, store, model_cache = setup_model_and_store(
                sae, metadata, device, model_cache
            )
            results = compute_mean_direction_for_sae(sae, model, store, device)
            save_metric(path, METRIC_NAME, results)
            elapsed = time.perf_counter() - t0
            print(f"    done ({elapsed:.0f}s)")
            done += 1
        except Exception as e:
            elapsed = time.perf_counter() - t0
            print(f"    FAILED ({elapsed:.0f}s): {e}")
            failed += 1
        finally:
            del sae
            free_gpu_memory(device)

    print(f"\nDone: {done}, Skipped: {skipped}, Failed: {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    run(args.base_dir, args.device)
