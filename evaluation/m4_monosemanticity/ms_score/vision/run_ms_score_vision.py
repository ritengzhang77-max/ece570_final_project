#!/usr/bin/env python3
"""
Metric 4c: Monosemanticity Score (Vision version) for systematic training CLIP SAEs.

Weighted pairwise cosine similarity of DINO embeddings, weighted by SAE activations.
Adapted from sae-for-vlm-main/metric.py for the Option A checkpoint structure.

For each CLIP SAE checkpoint:
  1. Load pre-cached DINO embeddings and SAE activations.
  2. For each feature, compute weighted average embedding similarity across image pairs.
  3. Save ms_score_vision.json in each checkpoint folder.

Usage:
    python run_ms_score_vision.py --base-dir /data/gavin/sae_aiu_post/training_results/clip/linear --device cuda:0
    python run_ms_score_vision.py --base-dir /data/gavin/sae_aiu_post/training_results/clip/resnet --device cuda:0
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "SAELens-main"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "sae-for-vlm-main"))

from evaluation.metrics.shared import (
    convert_to_json_serializable,
    discover_checkpoints,
    free_gpu_memory,
    is_metric_done,
    save_metric,
)

METRIC_NAME = "ms_score_vision"

# Default DINO embeddings path (pre-cached from sae-for-vlm pipeline)
DEFAULT_EMBEDDINGS = "/data/gavin/sae_aiu_post/clip_training/dino_embeddings/val.pt"
# Default activations base (layer 23)
DEFAULT_ACTS_BASE = "/data/gavin/sae_aiu_post/clip_training/activations/layer_23/val"

PAIR_BATCH_SIZE = 100


def load_clip_sae(checkpoint_path: Path, device: str):
    """Load a CLIP SAE (dictionary_learning format)."""
    trainer_dir = checkpoint_path / "trainer_0"
    ae_path = trainer_dir / "ae.pt"
    config_path = trainer_dir / "config.json"

    if not ae_path.exists():
        raise FileNotFoundError(f"No ae.pt in {trainer_dir}")

    with open(config_path) as f:
        config = json.load(f)

    trainer_cfg = config.get("trainer", {})
    dict_class = trainer_cfg.get("dict_class", "AutoEncoder")
    activation_dim = trainer_cfg.get("activation_dim", 1024)
    dict_size = trainer_cfg.get("dict_size", 4096)

    # Import from dictionary_learning
    from dictionary_learning import (
        AutoEncoder,
        GatedAutoEncoder,
        JumpReluAutoEncoder,
        ResNetAutoEncoder,
        ResNetAutoEncoderTopK,
        ResNetGatedAutoEncoder,
        ResNetJumpReluAutoEncoder,
    )
    from dictionary_learning.trainers.matroyshka_batch_top_k import (
        MatroyshkaBatchTopKSAE,
    )
    from dictionary_learning.trainers.matroyshka_nonlinear import (
        MatryoshkaResNetBatchTopKSAE,
    )
    from dictionary_learning.trainers.top_k import AutoEncoderTopK

    # Extra constructor args from config
    k = trainer_cfg.get("k", 10)
    num_layers = trainer_cfg.get("num_layers", 3)
    dropout = trainer_cfg.get("encoder_dropout", 0.1)

    # Map dict_class -> (class, kwargs)
    cls_map = {
        "AutoEncoder": (
            AutoEncoder,
            {"activation_dim": activation_dim, "dict_size": dict_size},
        ),
        "GatedAutoEncoder": (
            GatedAutoEncoder,
            {"activation_dim": activation_dim, "dict_size": dict_size},
        ),
        "AutoEncoderTopK": (
            AutoEncoderTopK,
            {"activation_dim": activation_dim, "dict_size": dict_size, "k": k},
        ),
        "JumpReluAutoEncoder": (
            JumpReluAutoEncoder,
            {"activation_dim": activation_dim, "dict_size": dict_size},
        ),
        "ResNetAutoEncoder": (
            ResNetAutoEncoder,
            {
                "activation_dim": activation_dim,
                "dict_size": dict_size,
                "num_layers": num_layers,
                "dropout": dropout,
            },
        ),
        "ResNetAutoEncoderTopK": (
            ResNetAutoEncoderTopK,
            {
                "activation_dim": activation_dim,
                "dict_size": dict_size,
                "k": k,
                "num_layers": num_layers,
            },
        ),
        "ResNetGatedAutoEncoder": (
            ResNetGatedAutoEncoder,
            {
                "activation_dim": activation_dim,
                "dict_size": dict_size,
                "num_layers": num_layers,
                "dropout": dropout,
            },
        ),
        "ResNetJumpReluAutoEncoder": (
            ResNetJumpReluAutoEncoder,
            {
                "activation_dim": activation_dim,
                "dict_size": dict_size,
                "num_layers": num_layers,
                "dropout": dropout,
            },
        ),
        "MatroyshkaBatchTopKSAE": (
            MatroyshkaBatchTopKSAE,
            {
                "activation_dim": activation_dim,
                "dict_size": dict_size,
                "k": k,
                "group_sizes": trainer_cfg.get("group_sizes", [dict_size]),
            },
        ),
        "MatryoshkaResNetBatchTopKSAE": (
            MatryoshkaResNetBatchTopKSAE,
            {
                "activation_dim": activation_dim,
                "dict_size": dict_size,
                "k": k,
                "group_sizes": trainer_cfg.get("group_sizes", [dict_size]),
                "num_layers": num_layers,
                "dropout": dropout,
            },
        ),
    }

    if dict_class not in cls_map:
        raise ValueError(f"Unknown dict_class: {dict_class}")

    # Infer encoder_layer_dims from state dict for ResNet classes
    state = torch.load(ae_path, map_location=device)
    if dict_class.startswith("ResNet") or dict_class.startswith("Matryoshka"):
        # Gated uses gate_layers, others use encoder_layers
        layer_prefix = (
            "gate_layers" if "gate_layers.0.weight" in state else "encoder_layers"
        )
        enc_dims = []
        for i in range(10):
            key = f"{layer_prefix}.{i}.weight"
            if key in state:
                enc_dims.append(state[key].shape[0])
            else:
                break
        # enc_dims has [h1, h2, ...] including final dict_size, remove last
        if enc_dims and enc_dims[-1] == dict_size:
            enc_dims = enc_dims[:-1]
        cls_map[dict_class][1]["encoder_layer_dims"] = enc_dims
        cls_map[dict_class][1]["num_layers"] = len(enc_dims) + 1

    cls, kwargs = cls_map[dict_class]
    ae = cls(**kwargs)
    ae.load_state_dict(state)
    ae = ae.to(device)
    ae.eval()
    return ae, trainer_cfg


def compute_ms_score_vision(ae, embeddings, activations_dir, device):
    """
    Compute monosemanticity score using DINO embeddings + SAE activations.
    Returns per-feature scores and summary statistics.

    Vectorised: precompute N×N cosine sim matrix on GPU, then for each
    feature chunk compute  diag(act_chunk.T @ cos @ act_chunk)  and
    diag(act_chunk.T @ ones @ act_chunk)  without materialising d×d matrices.
    """
    from datasets.activations import ActivationsDataset
    from torch.utils.data import DataLoader

    # Load activations
    act_dataset = ActivationsDataset(str(activations_dir), device=device, take_every=1)
    act_loader = DataLoader(act_dataset, batch_size=len(act_dataset), shuffle=False)
    raw_activations = next(iter(act_loader))  # (N_act, d_in)

    # Truncate activations to match embeddings count (embeddings may be a subset)
    num_images = embeddings.shape[0]
    if raw_activations.shape[0] > num_images:
        print(
            f"      Truncating activations {raw_activations.shape[0]} -> {num_images} to match embeddings"
        )
        raw_activations = raw_activations[:num_images]

    # Encode through SAE
    # use_threshold=False for MatryoshkaResNetBatchTopKSAE (scale_biases bug)
    encode_kwargs = {}
    if hasattr(ae, "threshold"):
        encode_kwargs["use_threshold"] = False
    with torch.no_grad():
        sae_activations = ae.encode(raw_activations, **encode_kwargs)  # (N, d_sae)

    # Compute per-feature frequency (number of images activating each feature)
    freq = (sae_activations > 0).sum(dim=0).float()  # (d_sae,)

    # Scale activations to 0-1 per neuron
    min_vals = sae_activations.min(dim=0, keepdim=True)[0]
    max_vals = sae_activations.max(dim=0, keepdim=True)[0]
    range_vals = max_vals - min_vals
    range_vals[range_vals == 0] = 1.0
    activations = (sae_activations - min_vals) / range_vals  # (N, d)

    num_neurons = activations.shape[1]

    # Precompute full cosine similarity matrix on GPU  (N×N, ~0.4 GB for N=10k)
    emb = F.normalize(embeddings.to(device), dim=1)  # (N, emb_dim)
    cos_matrix = emb @ emb.T  # (N, N)
    del emb

    # Zero the diagonal so we only count i≠j pairs
    cos_matrix.fill_diagonal_(0.0)

    # For the weight denominator we need sum of act_i * act_j over all i≠j pairs.
    # That equals (sum_i act_i)^2 - sum_i act_i^2, per feature.
    # But we compute it via matrix multiply to stay consistent.

    weighted_cosine_sum = torch.zeros(num_neurons, device=device)
    weight_sum = torch.zeros(num_neurons, device=device)

    # Process features in chunks to avoid d×d matrices
    CHUNK = 1024
    for c_start in range(0, num_neurons, CHUNK):
        c_end = min(c_start + CHUNK, num_neurons)
        act_chunk = activations[:, c_start:c_end]  # (N, chunk)

        # cos_matrix @ act_chunk -> (N, chunk): for each image i, sum_j cos(i,j)*act_j[k]
        cos_act = cos_matrix @ act_chunk  # (N, chunk)

        # weighted cosine: sum_i act_i[k] * (sum_j cos(i,j)*act_j[k])
        weighted_cosine_sum[c_start:c_end] = (act_chunk * cos_act).sum(dim=0)

        # weight: sum_i act_i[k] * (sum_j act_j[k])  with diagonal excluded
        # = (sum act_k)^2 - sum(act_k^2)
        col_sum = act_chunk.sum(dim=0)  # (chunk,)
        col_sq_sum = (act_chunk**2).sum(dim=0)  # (chunk,)
        weight_sum[c_start:c_end] = col_sum**2 - col_sq_sum

        del cos_act, act_chunk
        if c_start % (CHUNK * 4) == 0 and c_start > 0:
            print(f"      Features {c_start}/{num_neurons}")

    # Each pair (i,j) is counted twice (once as i,j and once as j,i) — same factor
    # in numerator and denominator, so the ratio is correct.

    monosemanticity = torch.where(
        weight_sum != 0,
        weighted_cosine_sum / weight_sum,
        torch.tensor(float("nan"), device=device),
    )

    is_nan = torch.isnan(monosemanticity)
    valid = monosemanticity[~is_nan]

    # Compute frequency-weighted mean
    scores_cpu = monosemanticity.cpu()
    freq_cpu = freq.cpu()
    valid_mask = ~torch.isnan(scores_cpu)
    if valid_mask.sum() > 0:
        w_scores = scores_cpu[valid_mask] * freq_cpu[valid_mask]
        weighted_mean = float(w_scores.sum() / freq_cpu[valid_mask].sum())
    else:
        weighted_mean = None

    # Compute top-25% frequency mean (top 25% among ALL features by freq)
    top25_cutoff = torch.quantile(freq_cpu.float(), 0.75)
    top25_mask = freq_cpu >= top25_cutoff
    top25_valid = top25_mask & valid_mask
    if top25_valid.sum() > 0:
        top25_mean = float(scores_cpu[top25_valid].mean())
        top25_n = int(top25_valid.sum())
    else:
        top25_mean = None
        top25_n = 0

    del cos_matrix, activations
    torch.cuda.empty_cache()

    return {
        "per_feature_scores": monosemanticity.cpu().tolist(),
        "mean_score": float(valid.mean()) if len(valid) > 0 else None,
        "weighted_mean_score": weighted_mean,
        "top25_mean_score": top25_mean,
        "top25_n": top25_n,
        "std_score": float(valid.std()) if len(valid) > 0 else None,
        "median_score": float(valid.median()) if len(valid) > 0 else None,
        "n_dead": int(is_nan.sum()),
        "n_features": num_neurons,
        "n_images": num_images,
        "per_feature_frequency": freq_cpu.tolist(),
        "hyperparameters": {
            "n_images": int(num_images),
            "embed_model": "DINOv2",
            "pair_batch_size": PAIR_BATCH_SIZE,
            "feature_chunk_size": 1024,
            "activation_normalization": "min_max_per_feature",
        },
    }


def run(base_dir: str, device: str, embeddings_path: str, activations_dir: str):
    checkpoints = discover_checkpoints(Path(base_dir))
    total = len(checkpoints)
    print(f"\nMS Score (Vision) | {total} SAEs | {base_dir}")
    print(f"Device: {device}\n")

    # Load DINO embeddings once
    print(f"  Loading DINO embeddings from {embeddings_path}...")
    embeddings = torch.load(embeddings_path, map_location=device)
    print(f"  Embeddings shape: {embeddings.shape}")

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
            ae, config = load_clip_sae(path, device)
            t_compute_start = time.perf_counter()
            results = compute_ms_score_vision(ae, embeddings, activations_dir, device)
            t_compute = time.perf_counter() - t_compute_start
            elapsed = time.perf_counter() - t0
            results["timing"] = {
                "total_seconds": float(elapsed),
                "compute_seconds": float(t_compute),
                "device": device,
            }
            save_metric(path, METRIC_NAME, convert_to_json_serializable(results))
            ms = results.get("mean_score")
            wms = results.get("weighted_mean_score")
            t25 = results.get("top25_mean_score")
            if ms:
                extra = f" weighted={wms:.4f}" if wms else ""
                extra += f" top25={t25:.4f}" if t25 else ""
                print(f"    done ({elapsed:.0f}s) mean_ms={ms:.4f}{extra}")
            else:
                print(f"    done ({elapsed:.0f}s)")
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
    parser.add_argument("--embeddings", default=DEFAULT_EMBEDDINGS)
    parser.add_argument("--activations-dir", default=DEFAULT_ACTS_BASE)
    args = parser.parse_args()
    run(args.base_dir, args.device, args.embeddings, args.activations_dir)
