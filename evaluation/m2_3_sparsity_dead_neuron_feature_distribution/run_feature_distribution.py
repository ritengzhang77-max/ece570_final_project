#!/usr/bin/env python3
"""Metric: per-feature firing-distribution statistics.

One SAE forward pass over the held-out activation cache (per core_eval.md),
emits `feature_distribution.json` in each checkpoint directory.

Per-feature arrays (length d_sae):
  - firing_counts:          int, # of examples each feature fired on
  - firing_freq:            float in [0,1], firing_counts / n_examples
  - mean_magnitude_when_fired: avg |activation| conditional on firing
  - total_magnitude:        sum |activation| across the cache

Distribution-level scalars:
  - firing_freq_gini, magnitude_gini, firing_freq_entropy
  - n_dead, n_rare (< 0.1%), n_hyperactive (> 50%)
  - top_feature_mass_share (top 1% of features, share of total magnitude)

Usage:
    python run_feature_distribution.py --base-dir <training_results/{clip|gpt2}/{family}> --device cuda:0
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

_THIS = Path(__file__).resolve()
_ROOT = _THIS.parents[2]
# NOTE: do NOT insert sae-for-vlm-main here — its `datasets/` folder shadows
# the HuggingFace `datasets` package that GPT-2 needs. Added later only if
# modality is clip (see _prepare_modality_path).
for _p in [_ROOT, _ROOT / "SAELens-main"]:
    sp = str(_p)
    if sp not in sys.path:
        sys.path.insert(0, sp)


def _prepare_modality_path(modality: str) -> None:
    if modality == "clip":
        for _p in [_ROOT / "sae-for-vlm-main", _ROOT / "systematic_training"]:
            sp = str(_p)
            if sp not in sys.path:
                sys.path.insert(0, sp)


from evaluation.metrics.shared import (
    convert_to_json_serializable,
    discover_checkpoints,
    free_gpu_memory,
    is_metric_done,
    save_metric,
)

METRIC_NAME = "feature_distribution"

# Per core_eval.md
CLIP_ACTS_DEFAULT = "/data/gavin/sae_aiu_post/clip_training/activations/layer_23/val"

# GPT-2: load byte-identical activations from the shared on-disk cache so
# linear and resnet processes agree on every sample. Build with
# evaluation/core/build_gpt2_eval_cache.py BEFORE running this.
GPT2_CACHE_PATH = Path(
    "/data/gavin/sae_aiu_post/core_eval_cache/gpt2_layer6_mlp_out_50k_v1.pt"
)
# hook name pinned to what the SAEs were trained on (verified from cfg.json)
GPT2_HOOK_NAME = "blocks.6.hook_mlp_out"
GPT2_DATASET = "apollo-research/Skylion007-openwebtext-tokenizer-gpt2"
GPT2_CONTEXT_SIZE = 512
GPT2_N_TOKENS = 50000

ACT_THRESHOLD = 1e-5
ENCODE_BATCH_SIZE = 4096  # cap memory when d_sae is large (e.g. 16k gated)


# ── Loaders per modality ────────────────────────────────────────────────


def _load_clip_acts(acts_dir: str, device: str) -> torch.Tensor:
    from datasets.activations import ActivationsDataset
    from torch.utils.data import DataLoader

    ds = ActivationsDataset(acts_dir, device=device, take_every=1)
    loader = DataLoader(ds, batch_size=len(ds), shuffle=False)
    return next(iter(loader)).to(device)


def _load_gpt2_acts(n_tokens: int, device: str) -> torch.Tensor:
    """Load the SHARED on-disk cache so every process sees byte-identical acts.

    Build the cache once with evaluation/core/build_gpt2_eval_cache.py. Streaming
    straight from HF is not reproducible across processes (buffer perm + mixing).
    """
    if not GPT2_CACHE_PATH.exists():
        raise FileNotFoundError(
            f"GPT-2 activation cache missing: {GPT2_CACHE_PATH}\n"
            f"Build it first: python evaluation/core/build_gpt2_eval_cache.py --device {device}"
        )
    blob = torch.load(GPT2_CACHE_PATH, map_location="cpu", weights_only=False)
    x = blob["x"]
    meta = blob.get("meta", {})
    if meta.get("hook_name") != GPT2_HOOK_NAME:
        raise RuntimeError(
            f"cache hook_name={meta.get('hook_name')!r} != runner {GPT2_HOOK_NAME!r}"
        )
    if meta.get("context_size") != GPT2_CONTEXT_SIZE:
        raise RuntimeError(
            f"cache context_size={meta.get('context_size')} != runner {GPT2_CONTEXT_SIZE}"
        )
    if x.shape[0] < n_tokens:
        raise RuntimeError(
            f"cache has {x.shape[0]} tokens, runner asked for {n_tokens}"
        )
    x = x[:n_tokens].to(device)
    print(
        f"  Loaded GPT-2 cache: shape={tuple(x.shape)}, hook={meta.get('hook_name')}, "
        f"seed={meta.get('seed')}, created={meta.get('created_at')}"
    )
    return x


# ── SAE loader dispatch ─────────────────────────────────────────────────


def _load_sae(checkpoint_path: Path, modality: str, device: str):
    if modality == "clip":
        sys.path.insert(
            0,
            str(_ROOT / "systematic_training"),
        )
        from clip_runs.clip_config import load_clip_sae as canonical

        return canonical(checkpoint_path, device)
    elif modality == "gpt2":
        from evaluation.metrics.shared import load_sae_for_eval

        return load_sae_for_eval(checkpoint_path, device)
    raise ValueError(f"unknown modality {modality}")


def _sae_encode(ae, x: torch.Tensor, modality: str) -> torch.Tensor:
    # Returns (N, d_sae) activations. Use the checkpoint's native encode.
    if modality == "clip":
        # sae-for-vlm ae has .encode()
        return ae.encode(x)
    elif modality == "gpt2":
        # SAELens sae has .encode()
        return ae.encode(x)
    raise ValueError(modality)


# ── Distribution stats ──────────────────────────────────────────────────


def _gini(x: np.ndarray) -> float:
    """Gini coef of non-negative 1-D array. 0 = uniform, 1 = one element has all mass."""
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0 or x.sum() == 0:
        return 0.0
    x = np.sort(x)
    n = x.size
    idx = np.arange(1, n + 1)
    return float((2.0 * (idx * x).sum() - (n + 1) * x.sum()) / (n * x.sum()))


def _entropy_normalized(p: np.ndarray) -> float:
    """Shannon entropy in nats, normalized to [0,1] by log(n_nonzero)."""
    p = p[p > 0]
    if p.size <= 1:
        return 0.0
    p = p / p.sum()
    h = -(p * np.log(p)).sum()
    return float(h / np.log(p.size))


def compute_feature_distribution_streaming(
    ae,
    x: torch.Tensor,
    modality: str,
    batch_size: int = ENCODE_BATCH_SIZE,
    threshold: float = ACT_THRESHOLD,
) -> dict:
    """Batched encode + on-the-fly accumulation of per-feature stats.

    Avoids materializing the full (N, d_sae) activation tensor, which OOMs
    for wide SAEs (e.g. gated 16k: (50k, 16k) fp32 = 3GB per code tensor).
    """
    n_examples = int(x.shape[0])
    device = x.device
    firing_counts_t = None
    total_mag_t = None
    mag_when_fired_t = None

    with torch.no_grad():
        for start in range(0, n_examples, batch_size):
            end = min(start + batch_size, n_examples)
            batch = x[start:end]
            z = _sae_encode(ae, batch, modality)  # (b, d_sae)
            abs_z = z.abs()
            fired = abs_z > threshold
            if firing_counts_t is None:
                d_sae = z.shape[1]
                firing_counts_t = torch.zeros(d_sae, dtype=torch.long, device=device)
                total_mag_t = torch.zeros(d_sae, dtype=torch.float64, device=device)
                mag_when_fired_t = torch.zeros(
                    d_sae, dtype=torch.float64, device=device
                )
            firing_counts_t += fired.sum(dim=0)
            total_mag_t += abs_z.sum(dim=0).to(torch.float64)
            mag_when_fired_t += (abs_z * fired).sum(dim=0).to(torch.float64)
            del z, abs_z, fired

    firing_counts = firing_counts_t.cpu().numpy()
    total_mag = total_mag_t.cpu().numpy()
    mag_when_fired = mag_when_fired_t.cpu().numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_mag_when_fired = np.where(
            firing_counts > 0, mag_when_fired / np.maximum(firing_counts, 1), 0.0
        )
    d_sae = int(firing_counts.shape[0])
    firing_freq = firing_counts.astype(np.float64) / max(n_examples, 1)

    # Distribution scalars
    firing_freq_gini = _gini(firing_counts)
    magnitude_gini = _gini(total_mag)
    firing_freq_entropy = _entropy_normalized(firing_counts.astype(np.float64))

    n_dead = int((firing_counts == 0).sum())
    n_rare = int((firing_freq < 0.001).sum())  # < 0.1%
    n_hyperactive = int((firing_freq > 0.5).sum())  # > 50%

    # Top-1% features' share of total magnitude
    top_k = max(1, d_sae // 100)
    if total_mag.sum() > 0:
        top_feature_mass_share = float(
            np.sort(total_mag)[-top_k:].sum() / total_mag.sum()
        )
    else:
        top_feature_mass_share = 0.0

    return {
        "n_examples": n_examples,
        "d_sae": d_sae,
        "threshold": float(threshold),
        "firing_counts": firing_counts.tolist(),
        "firing_freq": firing_freq.tolist(),
        "mean_magnitude_when_fired": mean_mag_when_fired.tolist(),
        "total_magnitude": total_mag.tolist(),
        "firing_freq_gini": firing_freq_gini,
        "magnitude_gini": magnitude_gini,
        "firing_freq_entropy": firing_freq_entropy,
        "n_dead": n_dead,
        "n_rare": n_rare,
        "n_hyperactive": n_hyperactive,
        "top_feature_mass_share": top_feature_mass_share,
    }


# ── Main ────────────────────────────────────────────────────────────────


def _infer_modality(base_dir: str) -> str:
    if "/clip/" in base_dir or base_dir.rstrip("/").split("/")[-2] == "clip":
        return "clip"
    if "/gpt2/" in base_dir or base_dir.rstrip("/").split("/")[-2] == "gpt2":
        return "gpt2"
    raise ValueError(f"cannot infer modality from {base_dir}")


def run(base_dir: str, device: str, n_tokens: int):
    modality = _infer_modality(base_dir)
    _prepare_modality_path(modality)
    checkpoints = discover_checkpoints(Path(base_dir))
    total = len(checkpoints)
    print(f"\nFeature Distribution | {total} SAEs | {base_dir}")
    print(f"Device: {device} | modality: {modality}\n")

    # Load activation cache ONCE
    if modality == "clip":
        acts_x = _load_clip_acts(CLIP_ACTS_DEFAULT, device)
    else:
        acts_x = _load_gpt2_acts(n_tokens, device)
    print(f"  Held-out activations shape: {tuple(acts_x.shape)}")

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
            ae, _ = _load_sae(path, modality, device)
            results = compute_feature_distribution_streaming(
                ae, acts_x, modality, batch_size=ENCODE_BATCH_SIZE
            )
            elapsed = time.perf_counter() - t0
            results["timing"] = {
                "total_seconds": float(elapsed),
                "device": device,
            }
            save_metric(path, METRIC_NAME, convert_to_json_serializable(results))
            print(
                f"    done ({elapsed:.0f}s) "
                f"gini_freq={results['firing_freq_gini']:.3f} "
                f"n_dead={results['n_dead']} "
                f"top1%={results['top_feature_mass_share']:.3f}"
            )
            done += 1
        except Exception as e:
            elapsed = time.perf_counter() - t0
            print(f"    FAILED ({elapsed:.0f}s): {e}")
            import traceback

            traceback.print_exc()
            failed += 1
        finally:
            gc.collect()
            free_gpu_memory(device)

    print(f"\nDone: {done}, Skipped: {skipped}, Failed: {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--n-tokens",
        type=int,
        default=GPT2_N_TOKENS,
        help="# activations to collect for GPT-2 (ignored for CLIP)",
    )
    args = parser.parse_args()
    run(args.base_dir, args.device, args.n_tokens)
