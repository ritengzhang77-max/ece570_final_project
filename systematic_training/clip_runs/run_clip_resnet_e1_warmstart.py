"""
E1 — ResNet SAE warmstart from trained linear SAE.

For each (arch, sparsity) pair in {standard, topk, matryoshka_topk} × {3 values}:
  1. Load the matching linear CLIP SAE checkpoint.
  2. Copy encoder.weight.T -> W_skip, encoder.bias -> b_skip,
     decoder.weight -> decoder, b_dec -> b_dec, k/threshold if present.
  3. Zero-init MLP final layer so at step 0, mlp_out = 0 and the ResNet
     is exactly the trained linear SAE.
  4. Re-scale loaded weights by 1/norm_factor (linear ckpts are unnormalized;
     training runs in normalized space).
  5. Train 6000 steps to see if MLP branch can improve vs the frozen linear baseline.

If ResNet can't beat linear with this init, training dynamics are the
problem (MLP competes rather than complements).

Setting   : 2layer_4k only (linear 4k checkpoints match d_sae=4096)
Archs     : standard (l1=0.01/0.05/0.1), top_k (k=10/20/50), matryoshka_topk (k=10/20/50)
Total     : 9 runs, 6000 steps
WandB     : clip_resnet_e1_warmstart
Output    : /data/gavin/sae_aiu_post/training_results/clip/resnet_e1_warmstart/
"""

import argparse
import gc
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
from dictionary_learning.training import get_norm_factor, trainSAE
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

RESULTS_ROOT = Path("/data/gavin/sae_aiu_post/training_results")
LINEAR_ROOT = RESULTS_ROOT / "clip" / "linear"
MODEL = "clip"
TYPE = "resnet_e1_warmstart"
WANDB_PROJECT = "clip_resnet_e1_warmstart"

STEPS_OVERRIDE = 6000
ENCODER_DROPOUT = 0.1

SETTINGS = [
    {
        "name": "2layer_4k",
        "d_sae": 4096,
        "linear_width": "4k",
        "encoder_num_layers": 2,
        "encoder_layer_dims": [2048],
    },
]

ARCHITECTURES = [
    {
        "name": "top_k",
        "sparsity_param": "k",
        "sparsity_values": [10, 20, 50],
        "linear_prefix": "top_k",
    },
    {
        "name": "standard",
        "sparsity_param": "l1_penalty",
        "sparsity_values": [0.01, 0.05, 0.1],
        "linear_prefix": "standard",
    },
    {
        "name": "matryoshka_topk",
        "sparsity_param": "k",
        "sparsity_values": [10, 20, 50],
        "linear_prefix": "matryoshka_topk",
    },
]


def _fmt(s: float) -> str:
    m, s = divmod(int(s), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m}m {s}s" if h else (f"{m}m {s}s" if m else f"{s}s")


def make_run_id(arch_name, width_name, sparsity_param, sparsity_value) -> str:
    return f"e1_ws_{arch_name}_L{CLIP['layer']}_{width_name}_{sparsity_param}{sparsity_value}"


def linear_ckpt_path(
    linear_width: str, linear_prefix: str, sparsity_param: str, sparsity_value
) -> Path:
    run_id = f"{linear_prefix}_L{CLIP['layer']}_{linear_width}_{sparsity_param}{sparsity_value}"
    return LINEAR_ROOT / linear_width / "checkpoints" / run_id / "trainer_0" / "ae.pt"


def _is_ckpt_complete(out_dir: Path) -> bool:
    return (out_dir / "trainer_0" / "ae.pt").exists()


def run(device: str, skip_cache: bool = False) -> None:
    progress_path = RESULTS_ROOT / MODEL / TYPE / "progress.json"
    progress = load_progress(progress_path)

    total = sum(len(a["sparsity_values"]) for a in ARCHITECTURES) * len(SETTINGS)
    print(f"\n{'=' * 65}")
    print(
        f"CLIP E1 warmstart (standard/topk/matryoshka)  |  {total} runs  |  {STEPS_OVERRIDE} steps"
    )
    print(f"  Device : {device}")
    print(f"{'=' * 65}")
    print_progress_summary(progress)

    acts_base = Path(PATHS["acts_base"]) / "activations" / f"layer_{CLIP['layer']}"
    train_acts_dir = acts_base / "train"
    val_acts_dir = acts_base / "val"

    if not skip_cache:
        cache_activations(
            PATHS["imagenet_train"], "train", train_acts_dir, device, flat=False
        )
        cache_activations(PATHS["imagenet_val"], "val", val_acts_dir, device, flat=True)

    print("\n  Loading activations...")
    train_dataset = ActivationsDataset(str(train_acts_dir), device=device)
    val_dataset = ActivationsDataset(str(val_acts_dir), device=device)
    print(f"  Train: {len(train_dataset):,}  |  Val: {len(val_dataset):,}")

    # Pre-compute norm_factor once (trainSAE will recompute but from same data
    # with consistent seed so values should be near-identical; linear ckpts are
    # saved in unnormalized space, so we rescale by 1/norm_factor on warmstart).
    print("\n  Computing norm_factor for warmstart rescale...")
    torch.manual_seed(42)
    nf_loader = DataLoader(
        train_dataset, batch_size=TRAINING["batch_size"], shuffle=True
    )
    norm_factor = get_norm_factor(nf_loader, steps=100)
    print(f"  norm_factor = {norm_factor:.6f}")
    del nf_loader

    _val_loader_all = DataLoader(
        val_dataset, batch_size=len(val_dataset), shuffle=False
    )
    val_acts_tensor = next(iter(_val_loader_all)).cpu()
    del _val_loader_all

    run_num = 0
    for setting in SETTINGS:
        width_name = setting["name"]
        linear_width = setting["linear_width"]
        d_sae = setting["d_sae"]
        enc_layers = setting["encoder_num_layers"]
        enc_dims = setting["encoder_layer_dims"]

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
                    mark_done(progress, run_id, width_name)
                    save_progress(progress_path, progress)
                    continue

                ckpt = linear_ckpt_path(
                    linear_width,
                    arch["linear_prefix"],
                    arch["sparsity_param"],
                    sparsity_value,
                )
                if not ckpt.exists():
                    print(f"  [{run_num}/{total}] SKIP (no linear ckpt): {ckpt}")
                    mark_failed(
                        progress, run_id, width_name, f"missing linear ckpt {ckpt}"
                    )
                    save_progress(progress_path, progress)
                    continue

                t0 = time.perf_counter()
                print(
                    f"\n  [{run_num}/{total}] {run_id}  [{time.strftime('%H:%M:%S')}]"
                )
                print(f"    warmstart from: {ckpt}")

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

                    wb_run_name = f"e1_ws_{run_id}"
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
                    trainer_cfg["steps"] = STEPS_OVERRIDE
                    # rescale schedule params for 6000-step diagnostic
                    if "decay_start" in trainer_cfg:
                        trainer_cfg["decay_start"] = int(0.9 * STEPS_OVERRIDE)
                    if trainer_cfg.get("sparsity_warmup_steps", 0) >= STEPS_OVERRIDE:
                        trainer_cfg["sparsity_warmup_steps"] = int(0.2 * STEPS_OVERRIDE)
                    if trainer_cfg.get("warmup_steps", 0) >= STEPS_OVERRIDE:
                        trainer_cfg["warmup_steps"] = int(0.1 * STEPS_OVERRIDE)
                    trainer_cfg["trainer"] = get_resnet_trainer_class(arch["name"])
                    trainer_cfg["encoder_layer_norm"] = False
                    trainer_cfg["encoder_activation"] = "relu"
                    trainer_cfg["zero_init_mlp_final"] = True
                    trainer_cfg["warmstart_path"] = str(ckpt)
                    trainer_cfg["warmstart_norm_factor"] = float(norm_factor)

                    out_dir.mkdir(parents=True, exist_ok=True)
                    save_steps = []  # 6000 steps, only save at end

                    trainSAE(
                        data=train_loader,
                        val_data=val_loader,
                        trainer_configs=[trainer_cfg],
                        steps=STEPS_OVERRIDE,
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

    print_progress_summary(progress)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--skip_cache", action="store_true")
    args = parser.parse_args()
    run(args.device, args.skip_cache)
