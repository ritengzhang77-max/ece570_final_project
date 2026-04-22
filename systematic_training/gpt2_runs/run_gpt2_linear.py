"""
Master runner: GPT-2 linear SAEs — all 4 width settings, 160 runs total.

Settings  : 4k, 8k, 16k, 32k
Archs     : standard, gated, jumprelu, topk  (4 each × 10 sparsity = 40/setting)
Total     : 4 settings × 40 = 160 runs, 30k steps each
WandB     : gpt2_linear
Output    : /data/gavin/sae_aiu_post/training_results/gpt2/linear/

Run:
  nohup python run_gpt2_linear.py --device cuda:0 > run_gpt2_linear.log 2>&1 &
"""

import argparse
import os
import sys
import time
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_ST_DIR = _THIS_DIR.parent
os.environ.setdefault("WANDB_DIR", str(_ST_DIR / "wandb"))
os.environ.setdefault("WANDB_CACHE_DIR", "/data/gavin/.cache/wandb")
os.environ.setdefault("HF_HOME", "/data/gavin/.cache/huggingface")

if str(_ST_DIR) not in sys.path:
    sys.path.insert(0, str(_ST_DIR))

SAELENS_PATH = _ST_DIR.parent / "SAELens-main"
if str(SAELENS_PATH) not in sys.path:
    sys.path.insert(0, str(SAELENS_PATH))

import random

import numpy as np
import torch

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

from gpt2_runs.gpt2_config import GPT2
from helper_linear.create_config import create_training_config
from sae_lens.llm_sae_training_runner import LanguageModelSAETrainingRunner
from shared.progress import (
    is_done,
    load_progress,
    mark_done,
    mark_failed,
    print_progress_summary,
    save_meta,
    save_progress,
)
from shared.utils import ensure_wandb_finish, free_gpu_memory, save_final_wandb_metrics

# ── Output / WandB ──────────────────────────────────────────────────────────
RESULTS_ROOT = Path("/data/gavin/sae_aiu_post/training_results")
LLM = "gpt2"
TYPE = "linear"
WANDB_PROJECT = "gpt2_linear"

# ── Settings (4 widths) ───────────────────────────────────────────────────────
SETTINGS = [
    {"name": "4k", "d_sae": 4096},
    {"name": "8k", "d_sae": 8192},
    {"name": "16k", "d_sae": 16384},
    {"name": "32k", "d_sae": 32768},
]

# ── Architectures × sparsity grids ───────────────────────────────────────────
ARCHITECTURES = [
    {
        "name": "standard",
        "sparsity_param": "l1_coefficient",
        "sparsity_values": [0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0],
    },
    {
        "name": "gated",
        "sparsity_param": "l1_coefficient",
        "sparsity_values": [0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0],
    },
    {
        "name": "jumprelu",
        "sparsity_param": "l0_coefficient",
        "sparsity_values": [0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0],
    },
    {
        "name": "topk",
        "sparsity_param": "k",
        "sparsity_values": [10, 20, 30, 50, 75, 100, 150, 200, 300, 500],
    },
    {
        "name": "matryoshka_topk",
        "sparsity_param": "k",
        "sparsity_values": [10, 20, 30, 50, 75, 100, 150, 200, 300, 500],
    },
]


def _fmt(s: float) -> str:
    m, s = divmod(int(s), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m}m {s}s" if h else (f"{m}m {s}s" if m else f"{s}s")


def make_run_id(
    arch_name: str, width_name: str, sparsity_param: str, sparsity_value
) -> str:
    return f"{arch_name}_L6_{width_name}_{sparsity_param}{sparsity_value}"


def run(device: str) -> None:
    progress_path = RESULTS_ROOT / LLM / TYPE / "progress.json"
    progress = load_progress(progress_path)

    total = sum(len(a["sparsity_values"]) for a in ARCHITECTURES) * len(SETTINGS)
    print(f"\n{'=' * 65}")
    print(f"GPT-2 Linear Master Runner  |  {total} runs  |  WandB: {WANDB_PROJECT}")
    print(f"Output: {RESULTS_ROOT / LLM / TYPE}")
    print(f"Device: {device}")
    print(f"{'=' * 65}")
    print_progress_summary(progress)

    run_num = 0
    for setting in SETTINGS:
        width_name = setting["name"]
        d_sae = setting["d_sae"]

        print(f"\n{'─' * 65}")
        print(f"Setting: {width_name}  (d_sae={d_sae})")

        for arch in ARCHITECTURES:
            for sparsity_value in arch["sparsity_values"]:
                run_num += 1
                run_id = make_run_id(
                    arch["name"], width_name, arch["sparsity_param"], sparsity_value
                )
                out_dir = (
                    RESULTS_ROOT / LLM / TYPE / width_name / "checkpoints" / run_id
                )
                ckpt = out_dir / "sae_weights.safetensors"

                # Skip if already done
                if is_done(progress, run_id):
                    print(f"  [{run_num}/{total}] skip (done): {run_id}")
                    continue
                if ckpt.exists():
                    print(f"  [{run_num}/{total}] skip (ckpt exists): {run_id}")
                    mark_done(progress, run_id, width_name)
                    save_progress(progress_path, progress)
                    continue

                t0 = time.perf_counter()
                print(
                    f"\n  [{run_num}/{total}] {run_id}  [{time.strftime('%H:%M:%S')}]"
                )

                combo = {
                    "llm": LLM,
                    "architecture": arch["name"],
                    "layer": GPT2["layer"],
                    "width": width_name,
                    "d_sae": d_sae,
                    "sparsity_param": arch["sparsity_param"],
                    "sparsity_value": sparsity_value,
                    "hook_name": GPT2["hook_name"],
                    "d_in": GPT2["d_in"],
                    "model_name": GPT2["model_name"],
                    "model_class_name": GPT2["model_class_name"],
                    "dataset_path": GPT2["dataset_path"],
                    "is_dataset_tokenized": GPT2["is_dataset_tokenized"],
                    "streaming": GPT2["streaming"],
                }

                runner = None
                try:
                    config = create_training_config(
                        combo, device=device, wandb_project_override=WANDB_PROJECT
                    )
                    config.output_path = str(out_dir)
                    wb_run_name = f"syst_linear_{run_id}"
                    config.logger.run_name = wb_run_name

                    runner = LanguageModelSAETrainingRunner(config)
                    free_gpu_memory(device=device)
                    runner.run()

                    if hasattr(runner, "cfg") and runner.cfg.output_path:
                        save_final_wandb_metrics(runner, Path(runner.cfg.output_path))

                    elapsed = time.perf_counter() - t0
                    print(f"  ✓ done: {run_id}  ({_fmt(elapsed)})")
                    mark_done(progress, run_id, width_name, elapsed_seconds=elapsed)
                    save_meta(
                        out_dir,
                        combo,
                        TYPE,
                        width_name,
                        wb_run_name,
                        elapsed_seconds=elapsed,
                    )

                except KeyboardInterrupt:
                    print("\nInterrupted — saving progress and exiting.")
                    save_progress(progress_path, progress)
                    raise

                except Exception as e:
                    elapsed = time.perf_counter() - t0
                    print(f"  ✗ failed: {run_id}  ({_fmt(elapsed)})  error: {e}")
                    mark_failed(progress, run_id, width_name, str(e))
                    if runner is not None:
                        ensure_wandb_finish()
                    runner = None

                finally:
                    save_progress(progress_path, progress)
                    free_gpu_memory(device=device)

    print(f"\n{'=' * 65}")
    print("GPT-2 linear training complete.")
    print_progress_summary(progress)
    print(f"{'=' * 65}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GPT-2 linear master runner")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    run(args.device)
