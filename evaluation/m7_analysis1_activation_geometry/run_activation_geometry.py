#!/usr/bin/env python3
"""
Metric 7: Activation geometry analysis (pairwise torus detection + within-shell uniformity).

Analyzes the geometric distribution of encoder and decoder weight vectors:
  - Pairwise angular distances (clustering vs uniform vs torus-like)
  - Surface coverage, hole indicators
  - Within-shell uniformity across distance bins

Saves activation_geometry.json in each checkpoint folder.

Usage:
    python run_activation_geometry.py --base-dir /data/gavin/sae_aiu_post/training_results/gpt2/linear --device cuda:0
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

from evaluation.m7_analysis1_activation_geometry.pairwise_torus_detection import (
    classify_geometry,
    compute_pairwise_angular_distances,
)
from evaluation.m7_analysis1_activation_geometry.within_shell_uniformity import (
    compute_pairwise_uniformity,
)
from evaluation.metrics.shared import (
    convert_to_json_serializable,
    discover_checkpoints,
    free_gpu_memory,
    get_encoder_decoder_weights,
    is_metric_done,
    load_sae_for_eval,
    save_metric,
)

METRIC_NAME = "activation_geometry"


def normalize_to_sphere(vectors: np.ndarray) -> np.ndarray:
    """Normalize vectors to unit sphere."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-10)
    return vectors / norms


def compute_geometry_for_sae(sae) -> dict:
    """Run activation geometry analysis for a single SAE (no model needed, weights only)."""
    W_enc, W_dec = get_encoder_decoder_weights(sae)

    results = {}

    # Decoder geometry
    dec_norm = normalize_to_sphere(W_dec)
    n_dec = min(10000, dec_norm.shape[0])
    if n_dec < dec_norm.shape[0]:
        idx = np.random.choice(dec_norm.shape[0], n_dec, replace=False)
        dec_sample = dec_norm[idx]
    else:
        dec_sample = dec_norm

    dec_pairwise = compute_pairwise_angular_distances(dec_sample)
    dec_class, dec_reason, dec_score = classify_geometry(dec_pairwise)
    results["decoder"] = {
        "geometry_class": dec_class,
        "geometry_reason": dec_reason,
        "geometry_score": dec_score,
        "mean_pairwise_angle": float(dec_pairwise.get("mean_pairwise_angle", 0)),
        "std_pairwise_angle": float(dec_pairwise.get("std_pairwise_angle", 0)),
        "min_pairwise_distance": float(dec_pairwise.get("min_pairwise_distance", 0)),
        "max_pairwise_distance": float(dec_pairwise.get("max_pairwise_distance", 0)),
        "hole_indicator": float(dec_pairwise.get("hole_indicator", 0)),
        "surface_coverage_90": float(dec_pairwise.get("surface_coverage_90", 0)),
        "surface_coverage_95": float(dec_pairwise.get("surface_coverage_95", 0)),
        "n_sampled": n_dec,
    }

    # Decoder within-shell uniformity
    try:
        dec_magnitudes = np.linalg.norm(W_dec, axis=1)
        dec_mean_dir = np.mean(dec_norm, axis=0)
        dec_mean_dir = dec_mean_dir / (np.linalg.norm(dec_mean_dir) + 1e-10)
        dec_angular_from_mean = np.degrees(
            np.arccos(np.clip(dec_norm @ dec_mean_dir, -1, 1))
        )
        dec_uniformity = compute_pairwise_uniformity(
            dec_sample, dec_magnitudes[:n_dec], dec_angular_from_mean[:n_dec]
        )
        results["decoder"]["uniformity_mean_angle"] = float(
            np.mean(
                [
                    s.get("mean_pairwise_angle", 0)
                    for s in dec_uniformity.get("shells", {}).values()
                ]
            )
        )
    except Exception:
        pass

    # Encoder geometry (if available)
    if W_enc is not None:
        # Ensure (d_sae, d_in)
        if W_enc.shape[0] == sae.cfg.d_in:
            W_enc = W_enc.T

        enc_norm = normalize_to_sphere(W_enc)
        n_enc = min(10000, enc_norm.shape[0])
        if n_enc < enc_norm.shape[0]:
            idx = np.random.choice(enc_norm.shape[0], n_enc, replace=False)
            enc_sample = enc_norm[idx]
        else:
            enc_sample = enc_norm

        enc_pairwise = compute_pairwise_angular_distances(enc_sample)
        enc_class, enc_reason, enc_score = classify_geometry(enc_pairwise)
        results["encoder"] = {
            "geometry_class": enc_class,
            "geometry_reason": enc_reason,
            "geometry_score": enc_score,
            "mean_pairwise_angle": float(enc_pairwise.get("mean_pairwise_angle", 0)),
            "std_pairwise_angle": float(enc_pairwise.get("std_pairwise_angle", 0)),
            "min_pairwise_distance": float(
                enc_pairwise.get("min_pairwise_distance", 0)
            ),
            "max_pairwise_distance": float(
                enc_pairwise.get("max_pairwise_distance", 0)
            ),
            "hole_indicator": float(enc_pairwise.get("hole_indicator", 0)),
            "surface_coverage_90": float(enc_pairwise.get("surface_coverage_90", 0)),
            "surface_coverage_95": float(enc_pairwise.get("surface_coverage_95", 0)),
            "n_sampled": n_enc,
        }

    return convert_to_json_serializable(results)


def run(base_dir: str, device: str):
    checkpoints = discover_checkpoints(Path(base_dir))
    total = len(checkpoints)
    print(f"\nActivation geometry analysis | {total} SAEs | {base_dir}")
    print(f"Device: {device}\n")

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
            results = compute_geometry_for_sae(sae)
            save_metric(path, METRIC_NAME, results)
            elapsed = time.perf_counter() - t0
            print(
                f"    done ({elapsed:.0f}s) | dec={results['decoder']['geometry_class']}"
            )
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
