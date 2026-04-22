#!/usr/bin/env python3
"""
Metric 10: Feature Absorption & Splitting for systematic training SAEs.

Combined runner for absorption and splitting scores (from feature_split.md).
Both share the same pipeline: collect GPT-2 activations, build first-letter labels,
run k-sparse probing per letter A-Z through SAE latents.

- Absorption: detects when a non-main latent "absorbs" a feature's contribution
- Splitting: counts how many k values cause F1 jumps > tau_fs (feature fragmentation)

Saves absorption_splitting.json in each checkpoint folder (Option A).

Adapted from feature_analysis_eval_simple/absorption_eval.py and splitting_eval.py.

Usage:
    python run_absorption_splitting.py --base-dir /data/gavin/sae_aiu_post/training_results/gpt2/linear --device cuda:0
    python run_absorption_splitting.py --base-dir /data/gavin/sae_aiu_post/training_results/gpt2/nonlinear --device cuda:0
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

from evaluation.metrics.shared import (
    convert_to_json_serializable,
    discover_checkpoints,
    free_gpu_memory,
    is_metric_done,
    load_sae_for_eval,
    save_metric,
)

METRIC_NAME = "absorption_splitting"

# ── Config ──────────────────────────────────────────────────────────────────
HOOK_NAME = "blocks.6.hook_mlp_out"
DATASET = "apollo-research/Skylion007-openwebtext-tokenizer-gpt2"
N_TOKENS = 5000

# Thresholds from feature_split.md
TAU_FS = 0.03  # F1 jump threshold for feature splitting
TAU_PS = 0.025  # probe-similarity threshold for absorbing latent
TAU_PA = 0.4  # absorption-fraction threshold
K_MAX = 15  # max k for k-sparse probing


# ── Data collection (shared between absorption and splitting) ───────────────
@torch.no_grad()
def collect_acts_and_tokens(model, n_tokens, batch_size, device):
    """Collect model activations and token IDs. Returns (acts, token_ids) on CPU."""
    from datasets import load_dataset

    dataset = load_dataset(DATASET, split="train", streaming=True)
    it = iter(dataset)
    all_acts, all_ids = [], []
    collected = 0

    while collected < n_tokens:
        batch_rows = []
        for _ in range(batch_size):
            try:
                batch_rows.append(next(it))
            except StopIteration:
                break
        if not batch_rows:
            break

        batch_tokens = [
            torch.tensor(r["input_ids"], dtype=torch.long) for r in batch_rows
        ]
        max_len = max(t.shape[0] for t in batch_tokens)
        padded = torch.zeros(len(batch_tokens), max_len, dtype=torch.long)
        for i, t in enumerate(batch_tokens):
            padded[i, : t.shape[0]] = t
        padded = padded.to(device)

        _, cache = model.run_with_cache(
            padded, names_filter=[HOOK_NAME], return_type=None
        )
        acts = cache[HOOK_NAME].reshape(-1, cache[HOOK_NAME].shape[-1])
        ids = padded.reshape(-1)

        need = n_tokens - collected
        all_acts.append(acts[:need].cpu())
        all_ids.append(ids[:need].cpu())
        collected += min(acts.shape[0], need)

    return torch.cat(all_acts, dim=0), torch.cat(all_ids, dim=0)


def build_labels(token_ids, tokenizer):
    """Map each token_id to its first alpha letter (uppercase) or None."""
    label_cache = {}
    for tid in range(tokenizer.vocab_size):
        try:
            s = tokenizer.decode([tid]).lstrip()
            label_cache[tid] = s[0].upper() if s and s[0].isalpha() else None
        except Exception:
            label_cache[tid] = None
    return [label_cache.get(int(tid.item())) for tid in token_ids]


def train_model_probes(acts_np, labels, n_train):
    """Train one binary logistic probe per letter on model activations."""
    from sklearn.linear_model import LogisticRegression

    X_tr = acts_np[:n_train]
    labels_arr = np.array(labels)
    probes = {}
    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        y = (labels_arr == letter).astype(int)
        if y[:n_train].sum() < 5:
            continue
        clf = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
        clf.fit(X_tr, y[:n_train])
        probes[letter] = {
            "coef": clf.coef_[0].astype(np.float32),
            "intercept": float(clf.intercept_[0]),
        }
    return probes


# ── K-sparse probing ───────────────────────────────────────────────────────
def k_sparse_probe(z_tr, y_tr, z_te_np, y_te, K=K_MAX, C=100.0):
    """Train L1 probe, return (f1_per_k, sorted_feature_indices, coef)."""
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
    """Count k values (k=2..K) where F1 jumps > TAU_FS."""
    return sum(
        1 for k in range(1, len(f1_per_k)) if (f1_per_k[k] - f1_per_k[k - 1]) > TAU_FS
    )


# ── Absorption detection ───────────────────────────────────────────────────
def detect_absorption(
    z_te_np, x_hat_te, W_dec_norm, probe_coef, main_latents, probe_correct_mask
):
    """
    Among test tokens where probe is correct but main latents inactive,
    check for absorbing latents. Returns (absorbed_count, eligible_count).
    """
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


# ── Combined per-SAE evaluation ────────────────────────────────────────────
@torch.no_grad()
def eval_absorption_splitting(sae, acts, labels, model_probes, n_train, device):
    """Run both absorption and splitting for one SAE. Returns combined results dict."""
    from scipy.sparse import csr_matrix

    sae = sae.to(device)
    acts_dev = acts.to(device, dtype=torch.float32)

    z_all = sae.encode(acts_dev)
    x_hat_all = sae.decode(z_all)

    z_np = z_all.cpu().numpy().astype(np.float32)
    x_hat_np = x_hat_all.cpu().numpy().astype(np.float32)
    acts_np = acts.numpy().astype(np.float32)

    # Normalized decoder directions for absorption check
    W_dec_raw = sae.W_dec.cpu().numpy()
    norms = np.linalg.norm(W_dec_raw, axis=1, keepdims=True) + 1e-12
    W_dec_norm = (W_dec_raw / norms).astype(np.float32)

    labels_arr = np.array(labels)

    z_tr = csr_matrix(z_np[:n_train])
    z_te_np = z_np[n_train:]
    z_te_sp = csr_matrix(z_te_np)
    x_hat_te = x_hat_np[n_train:]

    absorption_per_letter = {}
    absorption_scores = []
    splitting_per_letter = {}
    split_counts = []

    for letter, probe in model_probes.items():
        y_all = (labels_arr == letter).astype(int)
        y_tr, y_te = y_all[:n_train], y_all[n_train:]

        if y_tr.sum() < 3 or y_te.sum() < 3:
            continue

        f1_per_k, sorted_feats, coef = k_sparse_probe(z_tr, y_tr, z_te_sp, y_te)

        # Main latent(s)
        main_latents = {int(sorted_feats[0])}
        for k in range(1, len(f1_per_k)):
            if (f1_per_k[k] - f1_per_k[k - 1]) > TAU_FS:
                main_latents.add(int(sorted_feats[k]))

        # Splitting score
        sc = count_splits(f1_per_k)
        split_counts.append(sc)
        splitting_per_letter[letter] = {
            "split_count": sc,
            "f1_k1": f1_per_k[0] if f1_per_k else None,
            "f1_k15": f1_per_k[-1] if f1_per_k else None,
        }

        # Absorption score
        probe_scores = acts_np[n_train:] @ probe["coef"] + probe["intercept"]
        probe_correct = (probe_scores > 0).astype(int) == y_te

        absorbed, eligible = detect_absorption(
            z_te_np, x_hat_te, W_dec_norm, probe["coef"], main_latents, probe_correct
        )
        score = absorbed / eligible if eligible > 0 else 0.0
        absorption_scores.append(score)
        absorption_per_letter[letter] = {
            "absorption_score": score,
            "absorbed": absorbed,
            "eligible": eligible,
            "n_main_latents": len(main_latents),
        }

    overall_absorption = (
        float(np.mean(absorption_scores)) if absorption_scores else float("nan")
    )
    overall_splitting = float(np.mean(split_counts)) if split_counts else float("nan")

    return {
        "absorption_score": overall_absorption,
        "absorption_per_letter": absorption_per_letter,
        "mean_split_count": overall_splitting,
        "splitting_per_letter": splitting_per_letter,
        "n_letters": len(absorption_scores),
    }


# ── Main ────────────────────────────────────────────────────────────────────
def run(base_dir: str, device: str, n_tokens: int = N_TOKENS):
    from transformer_lens import HookedTransformer

    checkpoints = discover_checkpoints(Path(base_dir))
    total = len(checkpoints)
    print(f"\nAbsorption + Splitting | {total} SAEs | {base_dir}")
    print(f"Device: {device}, n_tokens: {n_tokens}\n")

    # Check which need processing
    pending = [
        (i, c)
        for i, c in enumerate(checkpoints)
        if not is_metric_done(c["path"], METRIC_NAME)
    ]
    skipped = total - len(pending)
    if not pending:
        print(f"All {total} SAEs already done.")
        return
    print(f"  {skipped} already done, {len(pending)} pending\n")

    # Load model + collect activations once
    print("Loading GPT-2...")
    model = HookedTransformer.from_pretrained(
        "gpt2",
        device=device,
        cache_dir="/data/gavin/.cache/huggingface/transformers",
    )
    model.eval()
    tokenizer = model.tokenizer

    # Check for cached activations
    cache_dir = Path(__file__).parent / "cache"
    cache_dir.mkdir(exist_ok=True)
    cache_acts = cache_dir / f"acts_{n_tokens}.pt"
    cache_ids = cache_dir / f"ids_{n_tokens}.pt"

    if cache_acts.exists() and cache_ids.exists():
        print("Loading cached activations...")
        acts = torch.load(cache_acts)
        token_ids = torch.load(cache_ids)
    else:
        print(f"Collecting {n_tokens} activations...")
        t0 = time.time()
        acts, token_ids = collect_acts_and_tokens(
            model, n_tokens, batch_size=8, device=device
        )
        torch.save(acts, cache_acts)
        torch.save(token_ids, cache_ids)
        print(f"  done ({time.time() - t0:.1f}s) — cached to {cache_dir}")

    labels = build_labels(token_ids, tokenizer)
    n_train = int(len(labels) * 0.8)

    # Train model probes once
    print("Training model probes for 26 letters...")
    t0 = time.time()
    model_probes = train_model_probes(acts.numpy(), labels, n_train)
    print(f"  {len(model_probes)} letter probes trained ({time.time() - t0:.1f}s)")

    # Free model memory — we only need the probes now
    del model
    gc.collect()
    torch.cuda.empty_cache()

    done, failed = 0, 0
    for i, ckpt in pending:
        combo_id = ckpt["combo_id"]
        path = ckpt["path"]
        t0 = time.perf_counter()
        print(f"  [{i + 1}/{total}] {combo_id}")

        try:
            sae, metadata = load_sae_for_eval(path, device)
            results = eval_absorption_splitting(
                sae, acts, labels, model_probes, n_train, device
            )
            results["n_tokens"] = n_tokens
            save_metric(path, METRIC_NAME, convert_to_json_serializable(results))
            elapsed = time.perf_counter() - t0
            print(
                f"    absorption={results['absorption_score']:.4f}  splits={results['mean_split_count']:.3f}  ({elapsed:.0f}s)"
            )
            done += 1
        except Exception as e:
            elapsed = time.perf_counter() - t0
            print(f"    FAILED ({elapsed:.0f}s): {e}")
            failed += 1
        finally:
            if "sae" in dir():
                del sae
            free_gpu_memory(device)

    print(f"\nDone: {done}, Skipped: {skipped}, Failed: {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n-tokens", type=int, default=N_TOKENS)
    args = parser.parse_args()
    run(args.base_dir, args.device, args.n_tokens)
