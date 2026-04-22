#!/usr/bin/env python3
"""
Vision/CLIP absorption evaluation.

The LLM absorption metric of Chanin et al. 2024 (arXiv:2409.14507) is defined
on any easily-probable binary concept c:

  (1) fit a linear probe on *model* activations to predict c;
  (2) for each SAE, identify the "main" latents whose activations alone
      reproduce the probe (via top-F1 k-sparse probing);
  (3) an example is "absorbed" when the model probe fires but the main
      latent(s) do not, and instead another latent - whose decoder direction
      is cosine-aligned with the probe - carries the reconstructed signal.

Chanin et al. operationalize c as "token starts with letter X" for LLMs
because first-letter is a cheap, hierarchical, and perfectly-labelled concept.
There is no published *vision* absorption benchmark as of 2026-04. This file
is the analogous construction for CLIP ViT activations with ImageNet val
class labels as the concept set: for each class k, fit a probe on CLIP
CLS-token activations, then run the same absorption check through the SAE.

Inputs
  --acts-path   : .pt with a single tensor [N, D] of CLIP CLS activations,
                  saved by benchmark_training/runners_clip/run_clip_large.py.
                  Default assumes the standard val cache (50k ImageNet val).
  --labels-path : .pt/.npy/.txt with N integer class labels in the SAME order
                  as the activations tensor. ImageNet val activations are
                  saved in sorted filename order (ILSVRC2012_val_00000001.JPEG
                  ... 00050000.JPEG), so labels must be the standard
                  ILSVRC2012_validation_ground_truth.txt file reindexed with
                  the devkit's ILSVRC2012_ID_to_synset mapping.
                  If missing, the script prints instructions and exits.
  --base-dir    : training results root (e.g. .../training_results/clip/linear)
  --n-classes   : how many ImageNet classes to probe (default 100 for speed;
                  1000 for the full run). Classes are sampled uniformly.

Output: per-checkpoint absorption_splitting_vision.json with the same schema
as the GPT-2 runner (absorption_score, mean_split_count, per-class breakdown).
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "SAELens-main"))

from evaluation.metrics.shared import (  # noqa: E402
    convert_to_json_serializable,
    discover_checkpoints,
    free_gpu_memory,
    is_metric_done,
    load_sae_for_eval,
    save_metric,
)

METRIC_NAME = "absorption_splitting_vision"

DEFAULT_ACTS = (
    "/data/gavin/sae_aiu_post/clip_training/activations/layer_23/val/"
    "imagenet_val_activations_clip-vit-large-patch14_23_post_mlp_residual_part1.pt"
)

# Thresholds identical to the LLM metric
TAU_FS = 0.03
TAU_PS = 0.025
TAU_PA = 0.4
K_MAX = 15


def load_acts_and_labels(acts_path: str, labels_path: str):
    if not Path(acts_path).exists():
        raise FileNotFoundError(f"Activations not found: {acts_path}")
    if labels_path is None or not Path(labels_path).exists():
        msg = (
            "\n[ERROR] Labels file missing. ImageNet val labels are not stored "
            "alongside activations.\n"
            "To produce one:\n"
            "  1. Download ILSVRC2012_devkit from image-net.org.\n"
            "  2. Read ILSVRC2012_validation_ground_truth.txt (50k lines, "
            "1-indexed ILSVRC2012 IDs).\n"
            "  3. Map each ID via meta.mat -> synset_id; then to 0..999 via a "
            "fixed synset->class mapping (the one used by torchvision).\n"
            "  4. Save as torch.tensor(labels, dtype=torch.long) to "
            "/data/gavin/sae_aiu_post/clip_training/activations/layer_23/val/"
            "imagenet_val_labels.pt\n"
            "  5. Re-run with --labels-path pointing at that file.\n"
        )
        raise FileNotFoundError(msg)

    acts = torch.load(acts_path, map_location="cpu", weights_only=False)
    if isinstance(acts, dict):
        for k in ("x", "activations", "acts"):
            if k in acts:
                acts = acts[k]
                break

    if labels_path.endswith(".pt"):
        labels = torch.load(labels_path, map_location="cpu", weights_only=False)
        labels = labels.numpy() if torch.is_tensor(labels) else np.asarray(labels)
    elif labels_path.endswith(".npy"):
        labels = np.load(labels_path)
    else:
        labels = np.loadtxt(labels_path, dtype=np.int64)

    labels = labels.astype(np.int64)
    if labels.shape[0] != acts.shape[0]:
        raise ValueError(
            f"labels ({labels.shape[0]}) and acts ({acts.shape[0]}) length mismatch"
        )
    return acts, labels


def train_model_probes(acts_np, labels, class_ids, n_train):
    """Train one binary LR probe per selected ImageNet class."""
    from sklearn.linear_model import LogisticRegression

    X_tr = acts_np[:n_train]
    labels_tr = labels[:n_train]
    probes = {}
    for c in class_ids:
        y = (labels_tr == c).astype(int)
        if y.sum() < 5:
            continue
        clf = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
        clf.fit(X_tr, y)
        probes[int(c)] = {
            "coef": clf.coef_[0].astype(np.float32),
            "intercept": float(clf.intercept_[0]),
        }
    return probes


def k_sparse_probe(z_tr, y_tr, z_te_np, y_te, K=K_MAX, C=100.0):
    from scipy.sparse import issparse
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score

    clf = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=1000)
    clf.fit(z_tr, y_tr)
    weights = np.abs(clf.coef_[0])
    sorted_feats = np.argsort(weights)[::-1]
    coef = clf.coef_[0]
    b = clf.intercept_[0]
    z_te_dense = z_te_np.toarray() if issparse(z_te_np) else z_te_np

    f1_per_k = []
    for k in range(1, K + 1):
        top_k = sorted_feats[:k]
        w_k = np.zeros(coef.shape[0], dtype=np.float32)
        w_k[top_k] = coef[top_k]
        y_pred = ((z_te_dense @ w_k + b) > 0).astype(int)
        f1_per_k.append(float(f1_score(y_te, y_pred, zero_division=0)))
    return f1_per_k, sorted_feats, coef


def count_splits(f1_per_k):
    return sum(
        1 for k in range(1, len(f1_per_k)) if (f1_per_k[k] - f1_per_k[k - 1]) > TAU_FS
    )


def detect_absorption(
    z_te_np, x_hat_te, W_dec_norm, probe_coef, main_latents, probe_correct_mask
):
    w_l = probe_coef / (np.linalg.norm(probe_coef) + 1e-12)
    cosim_all = W_dec_norm @ w_l
    absorbed = 0
    eligible = 0
    for i in range(z_te_np.shape[0]):
        if not probe_correct_mask[i]:
            continue
        if any(z_te_np[i, j] > 0 for j in main_latents):
            continue
        eligible += 1
        active = np.where(z_te_np[i] > 0)[0]
        candidates = [j for j in active if j not in main_latents]
        proj_mag = abs(float(x_hat_te[i] @ w_l))
        if proj_mag < 1e-10:
            continue
        for j in candidates:
            cs = cosim_all[j]
            if cs < TAU_PS:
                continue
            frac = float(z_te_np[i, j]) * cs / proj_mag
            if frac >= TAU_PA:
                absorbed += 1
                break
    return absorbed, eligible


@torch.no_grad()
def eval_absorption_splitting(sae, acts, labels, model_probes, n_train, device):
    from scipy.sparse import csr_matrix

    sae = sae.to(device)
    acts_dev = acts.to(device, dtype=torch.float32)
    z_all = sae.encode(acts_dev)
    x_hat_all = sae.decode(z_all)

    z_np = z_all.cpu().numpy().astype(np.float32)
    x_hat_np = x_hat_all.cpu().numpy().astype(np.float32)
    acts_np = acts.numpy().astype(np.float32)

    W_dec_raw = sae.W_dec.cpu().numpy()
    norms = np.linalg.norm(W_dec_raw, axis=1, keepdims=True) + 1e-12
    W_dec_norm = (W_dec_raw / norms).astype(np.float32)

    z_tr = csr_matrix(z_np[:n_train])
    z_te_np = z_np[n_train:]
    z_te_sp = csr_matrix(z_te_np)
    x_hat_te = x_hat_np[n_train:]

    absorption_per_class = {}
    absorption_scores = []
    splitting_per_class = {}
    split_counts = []

    for class_id, probe in model_probes.items():
        y_all = (labels == class_id).astype(int)
        y_tr, y_te = y_all[:n_train], y_all[n_train:]
        if y_tr.sum() < 3 or y_te.sum() < 3:
            continue

        f1_per_k, sorted_feats, _coef = k_sparse_probe(z_tr, y_tr, z_te_sp, y_te)

        main_latents = {int(sorted_feats[0])}
        for k in range(1, len(f1_per_k)):
            if (f1_per_k[k] - f1_per_k[k - 1]) > TAU_FS:
                main_latents.add(int(sorted_feats[k]))

        sc = count_splits(f1_per_k)
        split_counts.append(sc)
        splitting_per_class[str(class_id)] = {
            "split_count": sc,
            "f1_k1": f1_per_k[0] if f1_per_k else None,
            "f1_k15": f1_per_k[-1] if f1_per_k else None,
        }

        probe_scores = acts_np[n_train:] @ probe["coef"] + probe["intercept"]
        probe_correct = (probe_scores > 0).astype(int) == y_te
        absorbed, eligible = detect_absorption(
            z_te_np, x_hat_te, W_dec_norm, probe["coef"], main_latents, probe_correct
        )
        score = absorbed / eligible if eligible > 0 else 0.0
        absorption_scores.append(score)
        absorption_per_class[str(class_id)] = {
            "absorption_score": score,
            "absorbed": absorbed,
            "eligible": eligible,
            "n_main_latents": len(main_latents),
        }

    return {
        "absorption_score": float(np.mean(absorption_scores))
        if absorption_scores
        else float("nan"),
        "absorption_per_class": absorption_per_class,
        "mean_split_count": float(np.mean(split_counts))
        if split_counts
        else float("nan"),
        "splitting_per_class": splitting_per_class,
        "n_classes": len(absorption_scores),
    }


def run(args):
    print(f"Loading activations: {args.acts_path}")
    acts, labels = load_acts_and_labels(args.acts_path, args.labels_path)
    print(f"  acts={tuple(acts.shape)}  labels={labels.shape}")

    # Pick which classes to probe
    rng = np.random.default_rng(args.seed)
    unique = np.unique(labels)
    if args.n_classes < len(unique):
        class_ids = rng.choice(unique, size=args.n_classes, replace=False)
    else:
        class_ids = unique
    class_ids = sorted(int(c) for c in class_ids)
    print(f"  probing {len(class_ids)} classes")

    n_train = int(acts.shape[0] * 0.8)
    print(f"  train/eval split = {n_train}/{acts.shape[0] - n_train}")

    print("Training model probes (CLIP activations)...")
    t0 = time.time()
    probes = train_model_probes(acts.numpy(), labels, class_ids, n_train)
    print(f"  {len(probes)} probes trained in {time.time() - t0:.1f}s")

    checkpoints = discover_checkpoints(Path(args.base_dir))
    pending = [c for c in checkpoints if not is_metric_done(c["path"], METRIC_NAME)]
    print(f"\n{len(checkpoints)} SAEs, {len(pending)} pending, device={args.device}\n")

    done = failed = 0
    for i, ckpt in enumerate(pending):
        combo_id = ckpt["combo_id"]
        path = ckpt["path"]
        t0 = time.perf_counter()
        print(f"  [{i + 1}/{len(pending)}] {combo_id}")
        try:
            sae, _meta = load_sae_for_eval(path, args.device)
            results = eval_absorption_splitting(
                sae, acts, labels, probes, n_train, args.device
            )
            results["n_samples"] = int(acts.shape[0])
            save_metric(path, METRIC_NAME, convert_to_json_serializable(results))
            print(
                f"    absorption={results['absorption_score']:.4f}  "
                f"splits={results['mean_split_count']:.3f}  "
                f"({time.perf_counter() - t0:.0f}s)"
            )
            done += 1
        except Exception as e:
            print(f"    FAILED: {e}")
            failed += 1
        finally:
            sae = None
            gc.collect()
            free_gpu_memory(args.device)

    print(f"\nDone: {done}, Failed: {failed}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base-dir", required=True)
    p.add_argument("--acts-path", default=DEFAULT_ACTS)
    p.add_argument(
        "--labels-path",
        default="/data/gavin/sae_aiu_post/clip_training/activations/layer_23/"
        "val/imagenet_val_labels.pt",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--n-classes", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    run(args)
