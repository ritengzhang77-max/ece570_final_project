#!/usr/bin/env python3
"""
Metric 6: False Positive / False Negative analysis for systematic training SAEs.

For each active feature, zeros it out — if MSE decreases, it's a false positive.
For sampled inactive features, activates at 1.0 — if MSE decreases, it's a false negative.
Saves fp_fn.json in each checkpoint folder.

Usage:
    python run_fp_fn.py --base-dir /data/gavin/sae_aiu_post/training_results/gpt2/linear --device cuda:0
"""

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "SAELens-main"))

from evaluation.metrics.shared import (
    convert_to_json_serializable,
    discover_checkpoints,
    free_gpu_memory,
    is_metric_done,
    load_sae_for_eval,
    save_metric,
    setup_model_and_store,
)

METRIC_NAME = "fp_fn"


def collect_activations(
    model,
    hook_name: str,
    device: str,
    n_tokens: int = 2000,
    batch_size_prompts: int = 8,
    context_size: int = 512,
):
    """Collect raw activations from the model for FP/FN analysis."""
    from sae_lens.config import LanguageModelSAERunnerConfig
    from sae_lens.saes.standard_sae import StandardTrainingSAEConfig
    from sae_lens.training.activations_store import ActivationsStore

    dummy_sae_cfg = StandardTrainingSAEConfig(
        d_in=768, d_sae=4096, device=device, dtype="float32"
    )
    cfg = LanguageModelSAERunnerConfig(
        sae=dummy_sae_cfg,
        model_name="gpt2",
        hook_name=hook_name,
        dataset_path="apollo-research/Skylion007-openwebtext-tokenizer-gpt2",
        is_dataset_tokenized=True,
        streaming=True,
        train_batch_size_tokens=4096,
        context_size=context_size,
        n_batches_in_buffer=8,
        training_tokens=4096 * 100,
        store_batch_size_prompts=batch_size_prompts,
        device=device,
        seed=42,
        dtype="float32",
    )
    store = ActivationsStore.from_config(model, cfg)

    all_acts = []
    collected = 0
    while collected < n_tokens:
        batch = store.next_batch()
        if batch is None:
            break
        all_acts.append(batch)
        collected += batch.shape[0]

    x = torch.cat(all_acts, dim=0)[:n_tokens]
    return x


def compute_fp_fn_rates(
    sae, x, fn_sample_per_token=30, fp_max_active_per_token=200, device="cuda"
):
    """
    Compute false positive and false negative rates.
    FP: active feature zeroed → MSE decreases (feature hurts reconstruction).
    FN: inactive feature activated at 1.0 → MSE decreases (missing helpful feature).
    """
    sae.eval()
    x = x.to(device)
    with torch.no_grad():
        z = sae.encode(x)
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


def run(base_dir: str, device: str, n_tokens: int = 2000):
    checkpoints = discover_checkpoints(Path(base_dir))
    total = len(checkpoints)
    print(f"\nFP/FN analysis | {total} SAEs | {base_dir}")
    print(f"Device: {device} | n_tokens: {n_tokens}\n")

    model_cache = {}
    activations_cache = None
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
            hook_name = metadata.get("hook_name", "blocks.6.hook_mlp_out")
            model_name = metadata.get("model_name", "gpt2")

            # Cache model and activations (same for all SAEs in a group)
            from transformer_lens import HookedTransformer

            if model_name not in model_cache or model_cache[model_name] is None:
                model = HookedTransformer.from_pretrained(
                    model_name,
                    device=device,
                    cache_dir="/data/gavin/.cache/huggingface/transformers",
                )
                model_cache[model_name] = model
            else:
                model = model_cache[model_name]
                if next(model.parameters()).device.type == "cpu":
                    model = model.to(device)
                    model_cache[model_name] = model

            if activations_cache is None:
                print("    Collecting activations...")
                activations_cache = collect_activations(
                    model, hook_name, device, n_tokens=n_tokens
                )

            results = compute_fp_fn_rates(sae, activations_cache, device=device)
            save_metric(path, METRIC_NAME, convert_to_json_serializable(results))
            elapsed = time.perf_counter() - t0
            print(
                f"    done ({elapsed:.0f}s) | FP={results['fp_rate']:.3f} FN={results['fn_rate']:.3f}"
            )
            done += 1
        except Exception as e:
            elapsed = time.perf_counter() - t0
            print(f"    FAILED ({elapsed:.0f}s): {e}")
            failed += 1
        finally:
            try:
                del sae
            except NameError:
                pass
            free_gpu_memory(device)

    print(f"\nDone: {done}, Skipped: {skipped}, Failed: {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n-tokens", type=int, default=2000)
    args = parser.parse_args()
    run(args.base_dir, args.device, args.n_tokens)
