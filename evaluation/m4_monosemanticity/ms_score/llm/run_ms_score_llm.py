#!/usr/bin/env python3
"""
Metric 4b: Monosemanticity Score (LLM version) for systematic training SAEs.

Mirrors the vision MS score (Eq. 9 from sae-for-vlm paper) adapted for text:
  1. For each feature, collect top-K activating sequences from a text corpus.
  2. Extract text windows around max-activation tokens at multiple window sizes.
  3. Embed windows with SentenceTransformer.
  4. Compute activation-weighted pairwise embedding similarity (= MS score).
  5. Save per-feature scores at each window size + best-window aggregation.

Usage:
    python run_ms_score_llm.py --base-dir /data/gavin/sae_aiu_post/training_results/gpt2/linear --device cuda:0
"""

import argparse
import gc
import heapq
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "SAELens-main"))

from evaluation.metrics.shared import (
    convert_to_json_serializable,
    discover_checkpoints,
    free_gpu_memory,
    is_metric_done,
    load_sae_for_eval,
    save_metric,
    setup_model_and_store,
)

METRIC_NAME = "ms_score_llm"

# ── Config ──────────────────────────────────────────────────────────────────
TOP_K_SEQS = 20
N_COLLECTION_BATCHES = 50
WINDOW_SIZES = [4, 8, 16, 32]
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
BATCH_SIZE = 16
CONTEXT_SIZE = 256
DATASET_PATH = "apollo-research/Skylion007-openwebtext-tokenizer-gpt2"
TOKEN_KEY = "input_ids"


# ── Top activation tracking ────────────────────────────────────────────────
class TopActivationTracker:
    def __init__(self, d_sae: int, top_k: int = TOP_K_SEQS):
        self.d_sae = d_sae
        self.top_k = top_k
        self.heaps: List[list] = [[] for _ in range(d_sae)]
        self.all_tokens: Dict[int, np.ndarray] = {}
        self.global_seq_count = 0

    def process_batch(self, feature_acts: np.ndarray, token_ids: np.ndarray):
        batch_size, seq_len, d_sae = feature_acts.shape
        max_acts = feature_acts.max(axis=1)
        max_positions = feature_acts.argmax(axis=1)
        for seq_i in range(batch_size):
            global_idx = self.global_seq_count + seq_i
            self.all_tokens[global_idx] = token_ids[seq_i]
            for feat_j in range(d_sae):
                act_val = float(max_acts[seq_i, feat_j])
                if act_val <= 0:
                    continue
                token_pos = int(max_positions[seq_i, feat_j])
                entry = (act_val, global_idx, token_pos)
                heap = self.heaps[feat_j]
                if len(heap) < self.top_k:
                    heapq.heappush(heap, entry)
                elif act_val > heap[0][0]:
                    heapq.heapreplace(heap, entry)
        self.global_seq_count += batch_size

    def get_top_sequences(
        self, feature_idx: int
    ) -> List[Tuple[float, np.ndarray, int]]:
        heap = self.heaps[feature_idx]
        results = []
        for act_val, global_idx, token_pos in sorted(heap, reverse=True):
            if global_idx in self.all_tokens:
                results.append((act_val, self.all_tokens[global_idx], token_pos))
        return results

    def prune_unused_tokens(self):
        used_indices = set()
        for heap in self.heaps:
            for _, global_idx, _ in heap:
                used_indices.add(global_idx)
        to_remove = set(self.all_tokens.keys()) - used_indices
        for idx in to_remove:
            del self.all_tokens[idx]


# ── Collection ──────────────────────────────────────────────────────────────
def collect_top_activations(
    model, sae, metadata, device, n_batches=N_COLLECTION_BATCHES
):
    from datasets import load_dataset

    d_sae = sae.cfg.d_sae
    tracker = TopActivationTracker(d_sae=d_sae)
    hook_name = metadata["hook_name"]

    ds = load_dataset(DATASET_PATH, split="train", streaming=True)
    ds_iter = iter(ds)
    token_buffer = []
    seqs_collected = 0

    def refill(min_seqs=40):
        while len(token_buffer) < min_seqs:
            try:
                item = next(ds_iter)
            except StopIteration:
                break
            tokens = item[TOKEN_KEY]
            for start in range(0, len(tokens) - CONTEXT_SIZE + 1, CONTEXT_SIZE):
                token_buffer.append(tokens[start : start + CONTEXT_SIZE])

    for batch_idx in range(n_batches):
        refill(min_seqs=BATCH_SIZE * 2)
        token_batch = []
        for _ in range(BATCH_SIZE):
            if not token_buffer:
                break
            token_batch.append(token_buffer.pop(0))
        if not token_batch:
            break

        token_ids = np.array(token_batch, dtype=np.int64)
        token_tensor = torch.tensor(token_ids, dtype=torch.long, device=device)

        with torch.no_grad():
            _, cache = model.run_with_cache(token_tensor, names_filter=[hook_name])
            hook_acts = cache[hook_name]
            flat_acts = hook_acts.reshape(-1, sae.cfg.d_in)
            feature_acts = sae.encode(flat_acts)
            feature_acts = feature_acts.reshape(len(token_batch), CONTEXT_SIZE, d_sae)

        tracker.process_batch(feature_acts.cpu().numpy(), token_ids)
        seqs_collected += len(token_batch)

        del cache, hook_acts, flat_acts, feature_acts, token_tensor
        if batch_idx % 10 == 0:
            torch.cuda.empty_cache()
            tracker.prune_unused_tokens()

    tracker.prune_unused_tokens()
    print(f"    Collection done: {seqs_collected} sequences")
    return tracker


# ── Text window extraction ──────────────────────────────────────────────────
def extract_window_text(token_ids, max_token_pos, window_size, tokenizer):
    seq_len = len(token_ids)
    half_w = window_size // 2
    start = max(0, max_token_pos - half_w)
    end = min(seq_len, max_token_pos + half_w)
    if end - start < window_size:
        if start == 0:
            end = min(seq_len, start + window_size)
        elif end == seq_len:
            start = max(0, end - window_size)
    return tokenizer.decode(token_ids[start:end].tolist(), skip_special_tokens=True)


# ── Per-feature MS score (Eq. 9 from paper, adapted for text) ──────────────
def compute_ms_for_feature(act_values, embeddings):
    """
    Compute MS score for a single feature given its top-K activation values
    and corresponding text window embeddings.

    Args:
        act_values: (K,) activation values for the top-K sequences
        embeddings: (K, embed_dim) SentenceTransformer embeddings of text windows

    Returns:
        MS score (float) or NaN if not enough data
    """
    K = len(act_values)
    if K < 2:
        return float("nan")

    # Min-max normalize activations to [0, 1]  (Eq. 7)
    a_min = act_values.min()
    a_max = act_values.max()
    if a_max - a_min < 1e-12:
        a_norm = np.ones_like(act_values)
    else:
        a_norm = (act_values - a_min) / (a_max - a_min)

    # Cosine similarity matrix of embeddings  (Eq. 5)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
    normed = embeddings / norms
    sim_matrix = normed @ normed.T  # (K, K)

    # Relevance matrix: r_{nm} = ã_n * ã_m  (Eq. 8)
    relevance = np.outer(a_norm, a_norm)  # (K, K)

    # MS = Σ_{n<m} r_{nm} * s_{nm} / Σ_{n<m} r_{nm}  (Eq. 9)
    triu_idx = np.triu_indices(K, k=1)
    weighted_sim_sum = (relevance[triu_idx] * sim_matrix[triu_idx]).sum()
    weight_sum = relevance[triu_idx].sum()

    if weight_sum < 1e-12:
        return float("nan")
    return float(weighted_sim_sum / weight_sum)


# ── Per-SAE runner ──────────────────────────────────────────────────────────
def compute_ms_score_for_sae(sae, model, tracker, embed_model):
    """
    Batched implementation: for each window size, build ONE big list of all
    valid windows across all features, encode in one call, then compute MS
    per feature using slices of the big embedding tensor. Massively faster
    than per-feature encode loops because SentenceTransformer kernel launch
    overhead is amortized.
    """
    d_sae = sae.cfg.d_sae
    tokenizer = model.tokenizer

    scores = {w: np.full(d_sae, np.nan) for w in WINDOW_SIZES}
    frequency = np.zeros(d_sae, dtype=np.int64)

    # Cache per-feature top sequences once
    feat_data = []  # list of (feat_idx, act_values, [(tok_ids, tok_pos), ...])
    for feat_idx in range(d_sae):
        top_seqs = tracker.get_top_sequences(feat_idx)
        if len(top_seqs) < 2:
            feat_data.append(None)
            continue
        act_values = np.array([act for act, _, _ in top_seqs])
        frequency[feat_idx] = len(top_seqs)
        feat_data.append(
            (act_values, [(tok_ids, tok_pos) for _, tok_ids, tok_pos in top_seqs])
        )

    for w in WINDOW_SIZES:
        # Build a flat list of all valid (feat_idx, local_idx, text) across features
        all_texts = []
        slot_map = []  # parallel: (feat_idx, local_seq_idx)
        for feat_idx, fd in enumerate(feat_data):
            if fd is None:
                continue
            _, seqs = fd
            for li, (tok_ids, tok_pos) in enumerate(seqs):
                text = extract_window_text(tok_ids, tok_pos, w, tokenizer)
                if text.strip():
                    all_texts.append(text)
                    slot_map.append((feat_idx, li))

        if not all_texts:
            continue

        print(f"      [w={w}] embedding {len(all_texts):,} windows...")
        all_embs = embed_model.encode(
            all_texts,
            convert_to_numpy=True,
            batch_size=512,
            show_progress_bar=False,
        )

        # Group embeddings by feature
        from collections import defaultdict

        feat_embs = defaultdict(list)  # feat_idx -> list of (local_seq_idx, emb)
        for (feat_idx, li), emb in zip(slot_map, all_embs):
            feat_embs[feat_idx].append((li, emb))

        for feat_idx, items in feat_embs.items():
            if len(items) < 2:
                continue
            local_idx, embs = zip(*items)
            embs = np.stack(embs, axis=0)
            valid_acts = feat_data[feat_idx][0][list(local_idx)]
            scores[w][feat_idx] = compute_ms_for_feature(valid_acts, embs)

    # Best window per feature (handle all-NaN features safely)
    score_stack = np.stack(
        [scores[w] for w in WINDOW_SIZES], axis=0
    )  # (n_windows, d_sae)
    all_nan_mask = np.isnan(score_stack).all(
        axis=0
    )  # (d_sae,) — features with no valid window
    safe_stack = np.where(np.isnan(score_stack), -np.inf, score_stack)
    best_window_idx = np.argmax(safe_stack, axis=0)  # (d_sae,)
    best_window_scores = score_stack[best_window_idx, np.arange(d_sae)]
    best_window_scores[all_nan_mask] = np.nan
    best_window_size = np.where(
        all_nan_mask, 0, np.array(WINDOW_SIZES)[best_window_idx]
    )

    # Summary stats
    def _summarize(arr, freq):
        valid_mask = ~np.isnan(arr)
        valid = arr[valid_mask]
        if len(valid) == 0:
            return {
                "mean": None,
                "std": None,
                "median": None,
                "weighted_mean": None,
                "top25_mean": None,
                "n_valid": 0,
            }
        # Frequency-weighted mean
        valid_freq = freq[valid_mask].astype(float)
        if valid_freq.sum() > 0:
            weighted_mean = float((valid * valid_freq).sum() / valid_freq.sum())
        else:
            weighted_mean = None
        # Top-25% by frequency
        top25_cutoff = np.quantile(freq.astype(float), 0.75)
        top25_mask = (freq >= top25_cutoff) & valid_mask
        top25_mean = float(arr[top25_mask].mean()) if top25_mask.sum() > 0 else None
        return {
            "mean": float(valid.mean()),
            "std": float(valid.std()),
            "median": float(np.median(valid)),
            "weighted_mean": weighted_mean,
            "top25_mean": top25_mean,
            "n_valid": int(len(valid)),
        }

    summary = {}
    for w in WINDOW_SIZES:
        summary[f"w{w}"] = _summarize(scores[w], frequency)
    summary["best_window"] = _summarize(best_window_scores, frequency)
    summary["n_features"] = int(d_sae)
    summary["n_alive"] = int((frequency > 0).sum())
    summary["n_dead"] = int((frequency == 0).sum())

    result = {
        "hyperparameters": {
            "top_k_seqs": TOP_K_SEQS,
            "n_collection_batches": N_COLLECTION_BATCHES,
            "batch_size": BATCH_SIZE,
            "context_size": CONTEXT_SIZE,
            "n_sequences_total": N_COLLECTION_BATCHES * BATCH_SIZE,
            "n_tokens_total": N_COLLECTION_BATCHES * BATCH_SIZE * CONTEXT_SIZE,
            "window_sizes": WINDOW_SIZES,
            "embed_model": EMBED_MODEL_NAME,
            "embed_batch_size": 512,
            "dataset": DATASET_PATH,
        },
        "per_feature": {
            f"scores_w{w}": [float(x) if not np.isnan(x) else None for x in scores[w]]
            for w in WINDOW_SIZES
        },
        "summary": summary,
    }
    result["per_feature"]["best_window_scores"] = [
        float(x) if not np.isnan(x) else None for x in best_window_scores
    ]
    result["per_feature"]["best_window_size"] = best_window_size.tolist()
    result["per_feature"]["frequency"] = frequency.tolist()

    return convert_to_json_serializable(result)


# ── Main ────────────────────────────────────────────────────────────────────
def run(base_dir: str, device: str):
    from sentence_transformers import SentenceTransformer

    checkpoints = discover_checkpoints(Path(base_dir))
    total = len(checkpoints)
    print(f"\nMS Score (LLM) | {total} SAEs | {base_dir}")
    print(f"Device: {device}\n")

    embed_model = SentenceTransformer(EMBED_MODEL_NAME, device=device)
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

            t_collect_start = time.perf_counter()
            print(f"    Collecting top activations...")
            tracker = collect_top_activations(model, sae, metadata, device)
            t_collect = time.perf_counter() - t_collect_start

            t_compute_start = time.perf_counter()
            print(f"    Computing MS score...")
            results = compute_ms_score_for_sae(sae, model, tracker, embed_model)
            t_compute = time.perf_counter() - t_compute_start

            elapsed = time.perf_counter() - t0
            results["timing"] = {
                "total_seconds": float(elapsed),
                "collect_seconds": float(t_collect),
                "compute_seconds": float(t_compute),
                "device": device,
            }

            ms_bw = results["summary"]["best_window"].get("mean")
            extra = f" best_window_mean={ms_bw:.4f}" if ms_bw else ""
            save_metric(path, METRIC_NAME, results)
            print(
                f"    done ({elapsed:.0f}s) collect={t_collect:.0f}s compute={t_compute:.0f}s{extra}"
            )
            done += 1
        except Exception as e:
            elapsed = time.perf_counter() - t0
            print(f"    FAILED ({elapsed:.0f}s): {e}")
            import traceback

            traceback.print_exc()
            failed += 1
        finally:
            if "sae" in dir():
                del sae
            if "tracker" in dir():
                del tracker
            gc.collect()
            free_gpu_memory(device)

    print(f"\nDone: {done}, Skipped: {skipped}, Failed: {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    run(args.base_dir, args.device)
