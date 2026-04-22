"""
Master runner: LLaVA (CLIP ViT-L/14-336) ResNet (MLP + skip) SAEs with LayerNorm + ReLU
encoder activation — 2 settings, 30 runs total.

Trains SAEs on CLIP-336 layer 22 activations (same vision tower as llava-1.5-7b-hf).
Activations use random_k=2 tokens per image (paper default).

Settings  : 2layer_4k, 2layer_8k
              Hidden dims scale with d_in (1024): 2-layer [2048]
Archs     : standard, gated, jumprelu, topk, matryoshka_topk  (5 each x 3 sparsity = 15/setting)
Total     : 2 settings x 15 = 30 runs, 110k steps each
WandB     : llava_resnet
Output    : /data/gavin/sae_aiu_post/training_results/llava/resnet/

Uses dictionary_learning framework (not SAELens).
ResNet encoder defaults: encoder_layer_norm=True, encoder_activation="relu".

Run:
  cd systematic_training
  nohup python llava_runs/run_llava_resnet.py --device cuda:0 > run_llava_resnet.log 2>&1 &

  # skip re-caching if activations already on disk:
  nohup python llava_runs/run_llava_resnet.py --device cuda:0 --skip_cache > run_llava_resnet.log 2>&1 &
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
from shared.progress import (
    is_done,
    load_progress,
    mark_done,
    mark_failed,
    print_progress_summary,
    save_progress,
)

from llava_runs.llava_config import (
    LLAVA,
    PATHS,
    TRAINING,
    cache_activations,
    compute_and_save_final_metrics,
    create_trainer_config,
    get_resnet_trainer_class,
    save_llava_meta,
)

# ── Output / WandB ──────────────────────────────────────────────────────────
RESULTS_ROOT = Path("/data/gavin/sae_aiu_post/training_results")
MODEL = "llava"
TYPE = "resnet"
WANDB_PROJECT = "llava_resnet"

# ── ResNet encoder config ───────────────────────────────────────────────────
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
    return f"resnet_{arch_name}_L{LLAVA['layer']}_{width_name}_{sparsity_param}{sparsity_value}"


def _is_ckpt_complete(out_dir: Path) -> bool:
    return (out_dir / "trainer_0" / "ae.pt").exists()


def run(device: str, skip_cache: bool = False) -> None:
    progress_path = RESULTS_ROOT / MODEL / TYPE / "progress.json"
    progress = load_progress(progress_path)

    total = sum(len(a["sparsity_values"]) for a in ARCHITECTURES) * len(SETTINGS)
    print(f"\n{'=' * 65}")
    print(
        f"LLaVA (CLIP-336) ResNet LN+ReLU Master Runner  |  {total} runs  |  WandB: {WANDB_PROJECT}"
    )
    print(f"  Model : {LLAVA['clip_model_name']} layer {LLAVA['layer']}")
    print(f"  Tokens: random_k={LLAVA['random_k']} per image (train), CLS (val)")
    print(f"  Encoder: LN+ReLU (encoder_layer_norm=True, encoder_activation=relu)")
    print(f"  Settings: {[s['name'] for s in SETTINGS]}")
    print(f"  Output: {RESULTS_ROOT / MODEL / TYPE}")
    print(f"  Device: {device}")
    print(f"{'=' * 65}")
    print_progress_summary(progress)

    # ── Activation caching (shared with linear runner) ───────────────────────
    acts_base = Path(PATHS["acts_base"]) / "activations" / f"layer_{LLAVA['layer']}"
    train_acts_dir = acts_base / "train"
    val_acts_dir = acts_base / "val"

    if not skip_cache:
        print("\n-- Caching activations --")
        cache_activations(
            PATHS["imagenet_train"],
            "train",
            train_acts_dir,
            device,
            flat=False,
            random_k=LLAVA["random_k"],
        )
        cache_activations(
            PATHS["imagenet_val"],
            "val",
            val_acts_dir,
            device,
            flat=True,
        )
    else:
        print("\n-- Skipping cache (--skip_cache) --")

    # ── Load activations ─────────────────────────────────────────────────────
    print("\n  Loading activation datasets...")
    train_dataset = ActivationsDataset(str(train_acts_dir), device=device)
    val_dataset = ActivationsDataset(str(val_acts_dir), device=device)
    print(f"  Train: {len(train_dataset):,}  |  Val: {len(val_dataset):,}\n")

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
            f"Setting: {width_name}  (d_sae={d_sae}, {enc_layers}-layer ResNet LN+ReLU, hidden={enc_dims})"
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

                    wb_run_name = f"syst_resnet_{run_id}"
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
                    # LN + ReLU encoder activation (defaults, passed explicitly for clarity)
                    trainer_cfg["encoder_layer_norm"] = True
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
                    save_llava_meta(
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
    print("LLaVA resnet training complete.")
    print_progress_summary(progress)
    print(f"{'=' * 65}\n")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    parser = argparse.ArgumentParser(description="LLaVA resnet master runner")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--skip_cache", action="store_true")
    args = parser.parse_args()
    run(args.device, args.skip_cache)
