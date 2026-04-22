#!/usr/bin/env python3
"""Build the shared on-disk activation cache for GPT-2 core evaluation.

Run ONCE, before any GPT-2 `feature_distribution` / core.json run.

Why this exists: SAELens's `ActivationsStore` does buffer-level shuffling
and `mixing_buffer` without a fixed seed, so two processes streaming the
same HF dataset do NOT land on byte-identical samples. To make the
linear-vs-resnet comparison fair we freeze one activation tensor here and
have every downstream runner `torch.load` it.

Output: /data/gavin/sae_aiu_post/core_eval_cache/gpt2_layer6_mlp_out_50k_v1.pt
  {"x": Tensor (50000, 768) fp32,
   "meta": {hook_name, context_size, n_tokens, dataset_path,
            model_name, seed, created_at, spec_version}}

The runner will read only `x`; `meta` exists so we can audit parity later.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

_THIS = Path(__file__).resolve()
_ROOT = _THIS.parents[2]
for _p in [_ROOT, _ROOT / "SAELens-main"]:
    sp = str(_p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

CACHE_DIR = Path("/data/gavin/sae_aiu_post/core_eval_cache")
CACHE_PATH = CACHE_DIR / "gpt2_layer6_mlp_out_50k_v1.pt"

GPT2_HOOK_NAME = (
    "blocks.6.hook_mlp_out"  # matches trained SAEs (verified from cfg.json)
)
GPT2_DATASET = "apollo-research/Skylion007-openwebtext-tokenizer-gpt2"
GPT2_CONTEXT_SIZE = 512
GPT2_N_TOKENS = 50000
SEED = 0
SPEC_VERSION = 1


def build(device: str, overwrite: bool = False) -> None:
    if CACHE_PATH.exists() and not overwrite:
        print(f"Cache already exists at {CACHE_PATH}; pass --overwrite to rebuild")
        return
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Fix every seed we can touch before constructing the store
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    from transformer_lens import HookedTransformer

    from sae_lens.config import LanguageModelSAERunnerConfig
    from sae_lens.saes.standard_sae import StandardTrainingSAEConfig
    from sae_lens.training.activations_store import ActivationsStore

    dummy_sae_cfg = StandardTrainingSAEConfig(
        d_in=768, d_sae=4096, device=device, dtype="float32"
    )
    cfg = LanguageModelSAERunnerConfig(
        sae=dummy_sae_cfg,
        model_name="gpt2",
        hook_name=GPT2_HOOK_NAME,
        dataset_path=GPT2_DATASET,
        is_dataset_tokenized=True,
        streaming=True,
        context_size=GPT2_CONTEXT_SIZE,
        training_tokens=GPT2_N_TOKENS,
    )
    model = HookedTransformer.from_pretrained("gpt2").to(device)
    store = ActivationsStore.from_config(model, cfg)
    # Re-apply shuffle with an explicit seed so shard selection is deterministic
    try:
        store.shuffle_input_dataset(seed=SEED, buffer_size=1)
    except Exception as e:
        print(
            f"WARN: shuffle_input_dataset failed ({e}); dataset order may still be natural"
        )

    print(f"Collecting {GPT2_N_TOKENS} activations @ {GPT2_HOOK_NAME} ...")
    t0 = time.perf_counter()
    batches = []
    collected = 0
    while collected < GPT2_N_TOKENS:
        b = store.next_batch().to(device)
        batches.append(b.cpu())
        collected += b.shape[0]
    x = torch.cat(batches, dim=0)[:GPT2_N_TOKENS].contiguous().float()
    del model, store, batches
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    meta = {
        "spec_version": SPEC_VERSION,
        "hook_name": GPT2_HOOK_NAME,
        "context_size": GPT2_CONTEXT_SIZE,
        "n_tokens": int(x.shape[0]),
        "d_in": int(x.shape[1]),
        "dataset_path": GPT2_DATASET,
        "model_name": "gpt2",
        "seed": SEED,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "shape": list(x.shape),
        "dtype": str(x.dtype),
    }
    torch.save({"x": x, "meta": meta}, CACHE_PATH)
    elapsed = time.perf_counter() - t0
    size_mb = CACHE_PATH.stat().st_size / 1e6
    print(f"Wrote {CACHE_PATH} ({size_mb:.1f} MB, {elapsed:.1f}s)")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    build(args.device, args.overwrite)
