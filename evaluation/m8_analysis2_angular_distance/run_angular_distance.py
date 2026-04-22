#!/usr/bin/env python3
"""
Metric 8: Encoder-Decoder-Activation angular distance analysis.

For actually-fired features, computes angular distances between:
  - Encoder vector <-> input activation
  - Decoder vector <-> input activation
  - Encoder vector <-> decoder vector
All broken down by activation magnitude percentiles (top 25%, 50%, 75%, 100%).

Saves angular_distance.json in each checkpoint folder.

Usage:
    python run_angular_distance.py --base-dir /data/gavin/sae_aiu_post/training_results/gpt2/linear --device cuda:0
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

from evaluation.m8_analysis2_angular_distance.angular_distance_analysis import (
    analyze_activated_features_angular_distances,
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

METRIC_NAME = "angular_distance"


def compute_angular_distance_for_sae(sae, model, store, device: str) -> dict:
    """Run angular distance analysis for a single SAE."""
    W_enc, W_dec = get_encoder_decoder_weights(sae)
    if W_enc is None:
        return {"error": "No encoder weights available"}

    # Encoder needs shape (d_sae, d_in) for angular_distance_analysis
    if W_enc.shape[0] == sae.cfg.d_in:
        W_enc = W_enc.T  # (d_in, d_sae) -> (d_sae, d_in)

    # Collect raw activations
    raw_acts, _ = collect_activations_batch(store, sae, device, n_batches=15)

    sae_architecture = getattr(sae.cfg, "architecture", "standard")
    if callable(sae_architecture):
        sae_architecture = sae_architecture()

    results = analyze_activated_features_angular_distances(
        sae=sae,
        activations=raw_acts,
        encoder_vectors=W_enc,
        decoder_vectors=W_dec,
        sae_architecture=str(sae_architecture),
        n_samples=5000,
    )

    # Extract summary only (drop raw angle lists to save space)
    summary = results.get("summary", results)
    return convert_to_json_serializable({"summary": summary})


def run(base_dir: str, device: str):
    checkpoints = discover_checkpoints(Path(base_dir))
    total = len(checkpoints)
    print(f"\nAngular distance analysis | {total} SAEs | {base_dir}")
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
            results = compute_angular_distance_for_sae(sae, model, store, device)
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
