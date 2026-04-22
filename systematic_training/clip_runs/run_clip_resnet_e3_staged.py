"""
E3 — ResNet SAE with staged MLP training.

Phase 1 (steps 0 .. mlp_freeze_steps-1):  pre = skip_out  (MLP gated off by
    non-learnable buffer mlp_gate=0). Skip path trains like a linear SAE.
Phase 2 (steps mlp_freeze_steps .. steps): pre = skip_out + mlp_out. The MLP's
    random small-init weights start contributing; gradients flow through them.

Motivation: E2's learnable alpha stayed at 0 through all 6k steps (a saddle at
zero), so the MLP never turned on. E3 forces the MLP on at a known step instead
of relying on gradient flow to escape the zero saddle.

Setting   : 2layer_4k only
Archs     : standard (l1=0.01/0.05/0.1), top_k (k=10/20/50), matryoshka_topk (k=10/20/50)
Total     : 9 runs, 6000 steps, mlp_freeze_steps=3000
WandB     : clip_resnet_e3_staged
Output    : /data/gavin/sae_aiu_post/training_results/clip/resnet_e3_staged/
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

RESULTS_ROOT = Path("/data/gavin/sae_aiu_post/training_results")
MODEL = "clip"
TYPE = "resnet_e3_staged"
WANDB_PROJECT = "clip_resnet_e3_staged"

STEPS_OVERRIDE = 6000
MLP_FREEZE_STEPS = 3000
ENCODER_DROPOUT = 0.1

SETTINGS = [
    {
        "name": "2layer_4k",
        "d_sae": 4096,
        "encoder_num_layers": 2,
        "encoder_layer_dims": [2048],
    },
]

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
        "name": "matryoshka_topk",
        "sparsity_param": "k",
        "sparsity_values": [10, 20, 50],
    },
]


def _fmt(s: float) -> str:
    m, s = divmod(int(s), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m}m {s}s" if h else (f"{m}m {s}s" if m else f"{s}s")


def make_run_id(arch_name, width_name, sparsity_param, sparsity_value) -> str:
    return f"e3_staged_{arch_name}_L{CLIP['layer']}_{width_name}_{sparsity_param}{sparsity_value}"


def _is_ckpt_complete(out_dir: Path) -> bool:
    return (out_dir / "trainer_0" / "ae.pt").exists()


def run(device: str, skip_cache: bool = False) -> None:
    progress_path = RESULTS_ROOT / MODEL / TYPE / "progress.json"
    progress = load_progress(progress_path)

    total = sum(len(a["sparsity_values"]) for a in ARCHITECTURES) * len(SETTINGS)
    print(f"\n{'=' * 65}")
    print(
        f"CLIP E3 staged-MLP (freeze={MLP_FREEZE_STEPS}/{STEPS_OVERRIDE})  |  {total} runs"
    )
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

    train_dataset = ActivationsDataset(str(train_acts_dir), device=device)
    val_dataset = ActivationsDataset(str(val_acts_dir), device=device)
    print(f"  Train: {len(train_dataset):,}  |  Val: {len(val_dataset):,}")

    _val_loader_all = DataLoader(
        val_dataset, batch_size=len(val_dataset), shuffle=False
    )
    val_acts_tensor = next(iter(_val_loader_all)).cpu()
    del _val_loader_all

    run_num = 0
    for setting in SETTINGS:
        width_name = setting["name"]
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
                    "mlp_freeze_steps": MLP_FREEZE_STEPS,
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

                    wb_run_name = f"e3_staged_{run_id}"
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
                    if "decay_start" in trainer_cfg:
                        trainer_cfg["decay_start"] = int(0.9 * STEPS_OVERRIDE)
                    if trainer_cfg.get("sparsity_warmup_steps", 0) >= STEPS_OVERRIDE:
                        trainer_cfg["sparsity_warmup_steps"] = int(0.2 * STEPS_OVERRIDE)
                    if trainer_cfg.get("warmup_steps", 0) >= STEPS_OVERRIDE:
                        trainer_cfg["warmup_steps"] = int(0.1 * STEPS_OVERRIDE)
                    trainer_cfg["trainer"] = get_resnet_trainer_class(arch["name"])
                    trainer_cfg["encoder_layer_norm"] = False
                    trainer_cfg["encoder_activation"] = "relu"
                    # E3: staged — zero_init=False, no learnable_gate, use mlp_freeze_steps
                    trainer_cfg["zero_init_mlp_final"] = False
                    trainer_cfg["learnable_gate"] = False
                    trainer_cfg["mlp_freeze_steps"] = MLP_FREEZE_STEPS

                    out_dir.mkdir(parents=True, exist_ok=True)
                    save_steps = []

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
