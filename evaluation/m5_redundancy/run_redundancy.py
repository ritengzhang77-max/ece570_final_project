#!/usr/bin/env python3
"""
Metric 5: Redundancy threshold sweep for systematic training SAEs.

For each SAE, splits features into 4 dominance quantiles and counts redundant
pairs (decoder cosine similarity above threshold) at thresholds 0.1, 0.2, ..., 0.9.
Also computes frequency-quantile sweep. Saves redundancy.json in each checkpoint folder.

Adapted from analysis8_redundancy_threshold_sweep for Option A checkpoint structure.

Usage:
    python run_redundancy.py --base-dir /data/gavin/sae_aiu_post/training_results/gpt2/linear --device cuda:0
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

from evaluation.metrics.shared import (
    collect_firing_stats,
    convert_to_json_serializable,
    discover_checkpoints,
    free_gpu_memory,
    get_encoder_decoder_weights,
    is_metric_done,
    load_sae_for_eval,
    save_metric,
    setup_model_and_store,
)

METRIC_NAME = "redundancy"
THRESHOLDS = [round(t, 1) for t in np.arange(0.1, 1.0, 0.1).tolist()]


def compute_decoder_cosine_similarity(decoder_weights, feature_indices):
    """Compute pairwise cosine similarity for a subset of decoder columns."""
    weights = decoder_weights[feature_indices]
    norms = np.linalg.norm(weights, axis=1, keepdims=True) + 1e-8
    weights_norm = weights / norms
    return weights_norm @ weights_norm.T


def count_pairs_above_thresholds(sim_matrix, thresholds=THRESHOLDS):
    """Count upper-triangle pairs with similarity >= each threshold."""
    upper = np.triu(sim_matrix, k=1)
    total_pairs = upper.shape[0] * (upper.shape[0] - 1) // 2
    return {str(t): int(np.sum(upper >= t)) for t in thresholds}, total_pairs


def split_by_dominance(dominance_scores):
    """Split ALL features into 4 equal dominance quantiles. Q1=highest."""
    order = np.argsort(dominance_scores)[::-1]
    n = len(order)
    q_size = n // 4
    return {
        1: order[:q_size].tolist(),
        2: order[q_size : 2 * q_size].tolist(),
        3: order[2 * q_size : 3 * q_size].tolist(),
        4: order[3 * q_size :].tolist(),
    }


def split_by_frequency(firing_counts):
    """Split ALL features into 4 equal frequency quantiles. Q1=most frequent."""
    order = np.argsort(firing_counts)[::-1]
    n = len(order)
    q_size = n // 4
    return {
        1: order[:q_size].tolist(),
        2: order[q_size : 2 * q_size].tolist(),
        3: order[2 * q_size : 3 * q_size].tolist(),
        4: order[3 * q_size :].tolist(),
    }


def compute_dominance_scores_simple(sae, store, device, n_batches=3):
    """Compute mean dominance per feature: |f_i| / sum_j |f_j|, averaged over all inputs."""
    d_sae = sae.cfg.d_sae
    dominance_sum = np.zeros(d_sae, dtype=np.float64)
    count = 0

    for _ in range(n_batches):
        batch = store.next_batch()
        if batch is None:
            break
        with torch.no_grad():
            if batch.device != torch.device(device):
                batch = batch.to(device)
            z = sae.encode(batch)
            z_abs = torch.abs(z).cpu().numpy()

        total_per_input = z_abs.sum(axis=1, keepdims=True)
        total_per_input[total_per_input == 0] = 1.0
        dominance = z_abs / total_per_input
        dominance_sum += dominance.sum(axis=0)
        count += z_abs.shape[0]

    return dominance_sum / max(count, 1)


def run_threshold_sweep(W_dec, quantiles, firing_counts=None):
    """Run threshold sweep for all quantiles. Returns dict with per-quantile pair counts."""
    result = {
        "thresholds": [str(t) for t in THRESHOLDS],
        "quantile_n_features": {},
        "quantile_pairs": {},
    }

    for q in [1, 2, 3, 4]:
        feat_indices = quantiles[q]
        result["quantile_n_features"][str(q)] = len(feat_indices)

        if len(feat_indices) < 2:
            result["quantile_pairs"][str(q)] = {str(t): 0 for t in THRESHOLDS}
            continue

        sim = compute_decoder_cosine_similarity(W_dec, feat_indices)
        counts, total_pairs = count_pairs_above_thresholds(sim, THRESHOLDS)
        result["quantile_pairs"][str(q)] = counts
        result["quantile_pairs"][str(q)]["total_pairs"] = total_pairs

    # Dead-neuron filtered version
    if firing_counts is not None:
        result["quantile_pairs_filtered"] = {}
        for q in [1, 2, 3, 4]:
            feat_indices = quantiles[q]
            if len(feat_indices) < 2:
                result["quantile_pairs_filtered"][str(q)] = {
                    str(t): 0 for t in THRESHOLDS
                }
                continue

            sim = compute_decoder_cosine_similarity(W_dec, feat_indices)
            fc = (
                firing_counts[feat_indices]
                if isinstance(firing_counts, np.ndarray)
                else np.array(firing_counts)[feat_indices]
            )
            alive = fc > 0
            pair_valid = np.outer(alive, np.ones(len(alive), dtype=bool)) | np.outer(
                np.ones(len(alive), dtype=bool), alive
            )
            sim_filtered = sim * pair_valid
            upper = np.triu(sim_filtered, k=1)
            result["quantile_pairs_filtered"][str(q)] = {
                str(t): int(np.sum(upper >= t)) for t in THRESHOLDS
            }

    return result


def compute_redundancy_for_sae(sae, model, store, device: str) -> dict:
    """Run full redundancy threshold sweep for a single SAE."""
    W_enc, W_dec = get_encoder_decoder_weights(sae)

    # Collect firing stats
    firing_stats = collect_firing_stats(store, sae, device, n_batches=3)
    firing_counts = np.array(firing_stats["feature_firing_counts"])

    # Frequency-based quantile sweep
    freq_quantiles = split_by_frequency(firing_counts)
    freq_sweep = run_threshold_sweep(W_dec, freq_quantiles, firing_counts)

    # Dominance-based quantile sweep
    dom_sweep = {}
    try:
        # Reset store for dominance computation
        if hasattr(store, "reset_input_dataset"):
            store.reset_input_dataset()
            if hasattr(store, "iterable_sequences") and hasattr(
                store, "_iterate_tokenized_sequences"
            ):
                store.iterable_sequences = store._iterate_tokenized_sequences()

        dominance_scores = compute_dominance_scores_simple(
            sae, store, device, n_batches=3
        )
        dom_quantiles = split_by_dominance(dominance_scores)
        dom_sweep = run_threshold_sweep(W_dec, dom_quantiles, firing_counts)
    except Exception as e:
        dom_sweep = {"error": str(e)}

    return {
        "frequency_quantile_sweep": convert_to_json_serializable(freq_sweep),
        "dominance_quantile_sweep": convert_to_json_serializable(dom_sweep),
        "thresholds": [str(t) for t in THRESHOLDS],
        "firing_stats_summary": {
            "total_activations": firing_stats["total_activations"],
            "n_dead": int(np.sum(firing_counts == 0)),
            "n_alive": int(np.sum(firing_counts > 0)),
        },
    }


def run(base_dir: str, device: str):
    checkpoints = discover_checkpoints(Path(base_dir))
    total = len(checkpoints)
    print(f"\nRedundancy analysis | {total} SAEs | {base_dir}")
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
            results = compute_redundancy_for_sae(sae, model, store, device)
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
