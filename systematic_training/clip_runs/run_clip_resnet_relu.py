"""
Master runner: CLIP ViT-L/14 ResNet (MLP + skip) SAEs with ReLU encoder
activation only (no LayerNorm) — 2 settings, 30 runs total.

Same architecture grid as run_clip_resnet.py but with encoder_layer_norm=False
and encoder_activation="relu" passed to the ResNet trainer classes. Used to
isolate whether LN is the cause of topk feature collapse seen in resnet_ln_relu.

Settings  : 2layer_4k, 2layer_8k
              Hidden dims scale with d_in (1024): 2-layer [2048]
Archs     : standard, gated, jumprelu, topk, matryoshka_topk  (5 each x 3 sparsity = 15/setting)
Total     : 2 settings x 15 = 30 runs, 110k steps each
WandB     : clip_resnet_relu
Output    : /data/gavin/sae_aiu_post/training_results/clip/resnet_relu/

Uses dictionary_learning framework (not SAELens) — CLIP is a vision model.
Reuses cached CLIP activations from the linear pipeline.

Run:
  cd systematic_training
  nohup python clip_runs/run_clip_resnet_relu.py --device cuda:0 --skip_cache > run_clip_resnet_relu.log 2>&1 &
"""

import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_ST_DIR = _THIS_DIR.parent
_WORKSPACE = _ST_DIR.parent
_VLM_DIR = _WORKSPACE / "sae-for-vlm-main"
_BENCH_DIR = _WORKSPACE / "benchmark_training"

os.environ.setdefault("HF_HOME", "/data/gavin/cache/huggingface")
os.environ.setdefault("TRANSFORMERS_CACHE", "/data/gavin/cache/huggingface")
os.environ.setdefault("HF_DATASETS_CACHE", "/data/gavin/cache/huggingface/datasets")
os.environ.setdefault("WANDB_DIR", str(_ST_DIR / "wandb"))

for _p in [str(_ST_DIR), str(_VLM_DIR), str(_BENCH_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

from datasets.activations import ActivationsDataset
from dictionary_learning.training import trainSAE
from runners_clip.run_clip_large import cache_activations
from shared.progress import (
    is_done,
    load_progress,
    mark_done,
    mark_failed,
    print_progress_summary,
    save_progress,
)

from clip_runs.clip_config import (
    CLIP,
    PATHS,
    TRAINING,
    compute_and_save_final_metrics,
    create_trainer_config,
    get_resnet_trainer_class,
    save_clip_meta,
)

# ── Output / WandB ──────────────────────────────────────────────────────────
RESULTS_ROOT = Path("/data/gavin/sae_aiu_post/training_results")
MODEL = "clip"
TYPE = "resnet_relu"
WANDB_PROJECT = "clip_resnet_relu"

# ── ResNet encoder config ───────────────────────────────────────────────────
# Hidden dims scale with d_in (1024), NOT d_sae — same expansion rates as GPT-2:
#   2-layer: 2x d_in       -> [2048]
#   3-layer: 1.5x, 3x d_in -> [1536, 3072]
ENCODER_DROPOUT = 0.1

# ── Settings (2 configs: 2-layer encoder x 2 widths) ───────────────────────
SETTINGS = [
    {
        "name": "2layer_4k",
        "d_sae": 4096,
        "encoder_num_layers": 2,
        "encoder_layer_dims": [2048],
    },
    {
        "name": "2layer_8k",
        "d_sae": 8192,
        "encoder_num_layers": 2,
        "encoder_layer_dims": [2048],
    },
]

# ── Architectures x sparsity grids ──────────────────────────────────────────
ARCHITECTURES = [
    {
        "name": "top_k",
        "sparsity_param": "k",
        "sparsity_values": [10, 20, 50],
    },
    {
        "name": "standard",
        "sparsity_param": "l1_penalty",
        "sparsity_values": [0.01, 0.05, 0.1],
    },
    {
        "name": "jumprelu",
        "sparsity_param": "sparsity_penalty",
        "sparsity_values": [0.05, 0.1, 0.2],
    },
    {
        "name": "gated",
        "sparsity_param": "l1_penalty",
        "sparsity_values": [0.01, 0.05, 0.1],
    },
    {
        "name": "matryoshka_topk",
        "sparsity_param": "k",
        "sparsity_values": [10, 20, 50],
    },
]


def _fmt(s: float) -> str:
    m, s = divmod(int(s), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m}m {s}s" if h else (f"{m}m {s}s" if m else f"{s}s")


def make_run_id(
    arch_name: str, width_name: str, sparsity_param: str, sparsity_value
) -> str:
    return f"resnet_relu_{arch_name}_L{CLIP['layer']}_{width_name}_{sparsity_param}{sparsity_value}"


def _is_ckpt_complete(out_dir: Path) -> bool:
    return (out_dir / "trainer_0" / "ae.pt").exists()


def run(device: str, skip_cache: bool = False) -> None:
    progress_path = RESULTS_ROOT / MODEL / TYPE / "progress.json"
    progress = load_progress(progress_path)

    total = sum(len(a["sparsity_values"]) for a in ARCHITECTURES) * len(SETTINGS)
    print(f"\n{'=' * 65}")
    print(
        f"CLIP ViT-L/14 ResNet ReLU-only Master Runner  |  {total} runs  |  WandB: {WANDB_PROJECT}"
    )
    print(f"  Settings: {[s['name'] for s in SETTINGS]}")
    print(f"  Output : {RESULTS_ROOT / MODEL / TYPE}")
    print(f"  Device : {device}")
    print(f"{'=' * 65}")
    print_progress_summary(progress)

    # ── Activation caching (reuse linear pipeline) ───────────────────────────
    acts_base = Path(PATHS["acts_base"]) / "activations" / f"layer_{CLIP['layer']}"
    train_acts_dir = acts_base / "train"
    val_acts_dir = acts_base / "val"

    if not skip_cache:
        print("\n-- Caching activations (reusing linear pipeline) --")
        cache_activations(
            PATHS["imagenet_train"], "train", train_acts_dir, device, flat=False
        )
        cache_activations(PATHS["imagenet_val"], "val", val_acts_dir, device, flat=True)
    else:
        print("\n-- Skipping cache (--skip_cache) --")

    # ── Load activations ─────────────────────────────────────────────────────
    print("\n  Loading activation datasets...")
    train_dataset = ActivationsDataset(str(train_acts_dir), device=device)
    val_dataset = ActivationsDataset(str(val_acts_dir), device=device)
    print(f"  Train: {len(train_dataset):,}  |  Val: {len(val_dataset):,}\n")

    # Pre-load val acts tensor for final_metrics computation after each run
    _val_loader_all = DataLoader(
        val_dataset, batch_size=len(val_dataset), shuffle=False
    )
    val_acts_tensor = next(iter(_val_loader_all)).cpu()
    del _val_loader_all
    print(f"  Val acts tensor for final_metrics: {val_acts_tensor.shape}")

    # ── Training loop ────────────────────────────────────────────────────────
    run_num = 0
    for setting in SETTINGS:
        width_name = setting["name"]
        d_sae = setting["d_sae"]

        enc_layers = setting["encoder_num_layers"]
        enc_dims = setting["encoder_layer_dims"]

        print(f"\n{'─' * 65}")
        print(
            f"Setting: {width_name}  (d_sae={d_sae}, {enc_layers}-layer ResNet ReLU-only, hidden={enc_dims})"
        )

        for arch in ARCHITECTURES:
            for sparsity_value in arch["sparsity_values"]:
                run_num += 1
                run_id = make_run_id(
                    arch["name"], width_name, arch["sparsity_param"], sparsity_value
                )
                out_dir = (
                    RESULTS_ROOT / MODEL / TYPE / width_name / "checkpoints" / run_id
                )

                if is_done(progress, run_id):
                    print(f"  [{run_num}/{total}] skip (done): {run_id}")
                    continue
                if _is_ckpt_complete(out_dir):
                    print(f"  [{run_num}/{total}] skip (ckpt exists): {run_id}")
                    mark_done(progress, run_id, width_name)
                    save_progress(progress_path, progress)
                    continue

                t0 = time.perf_counter()
                print(
                    f"\n  [{run_num}/{total}] {run_id}  [{time.strftime('%H:%M:%S')}]"
                )

                combo = {
                    "architecture": arch["name"],
                    "d_sae": d_sae,
                    "sparsity_param": arch["sparsity_param"],
                    "sparsity_value": sparsity_value,
                    "encoder_num_layers": enc_layers,
                    "encoder_dropout": ENCODER_DROPOUT,
                    "encoder_layer_dims": enc_dims,
                }

                try:
                    train_loader = DataLoader(
                        train_dataset,
                        batch_size=TRAINING["batch_size"],
                        shuffle=True,
                    )
                    val_loader = DataLoader(
                        val_dataset,
                        batch_size=TRAINING["batch_size"],
                        shuffle=False,
                    )

                    wb_run_name = f"syst_resnet_relu_{run_id}"
                    trainer_cfg = create_trainer_config(
                        arch=arch["name"],
                        sparsity_param=arch["sparsity_param"],
                        sparsity_value=sparsity_value,
                        d_sae=d_sae,
                        device=device,
                        wandb_name=wb_run_name,
                        num_layers=enc_layers,
                        encoder_dropout=ENCODER_DROPOUT,
                        encoder_layer_dims=enc_dims,
                    )
                    trainer_cfg["trainer"] = get_resnet_trainer_class(arch["name"])
                    # ReLU-only (no LayerNorm): isolates LN as cause of topk collapse
                    trainer_cfg["encoder_layer_norm"] = False
                    trainer_cfg["encoder_activation"] = "relu"

                    out_dir.mkdir(parents=True, exist_ok=True)
                    save_steps = list(
                        range(
                            TRAINING["save_every"],
                            TRAINING["steps"],
                            TRAINING["save_every"],
                        )
                    )

                    trainSAE(
                        data=train_loader,
                        val_data=val_loader,
                        trainer_configs=[trainer_cfg],
                        steps=TRAINING["steps"],
                        use_wandb=True,
                        wandb_entity="",
                        wandb_project=WANDB_PROJECT,
                        save_steps=save_steps,
                        save_dir=str(out_dir),
                        log_steps=TRAINING["log_steps"],
                        normalize_activations=True,
                        device=device,
                    )

                    elapsed = time.perf_counter() - t0
                    print(f"  done: {run_id}  ({_fmt(elapsed)})")
                    mark_done(progress, run_id, width_name, elapsed_seconds=elapsed)
                    save_clip_meta(
                        out_dir, combo, TYPE, width_name, wb_run_name, elapsed
                    )
                    compute_and_save_final_metrics(out_dir, val_acts_tensor, device)

                except KeyboardInterrupt:
                    print("\nInterrupted — saving progress and exiting.")
                    save_progress(progress_path, progress)
                    raise

                except Exception as e:
                    elapsed = time.perf_counter() - t0
                    print(f"  failed: {run_id}  ({_fmt(elapsed)})  error: {e}")
                    import traceback

                    traceback.print_exc()
                    mark_failed(progress, run_id, width_name, str(e))

                finally:
                    save_progress(progress_path, progress)
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    print(f"\n{'=' * 65}")
    print("CLIP resnet_relu training complete.")
    print_progress_summary(progress)
    print(f"{'=' * 65}\n")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    parser = argparse.ArgumentParser(description="CLIP resnet_relu master runner")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--skip_cache", action="store_true")
    args = parser.parse_args()
    run(args.device, args.skip_cache)
