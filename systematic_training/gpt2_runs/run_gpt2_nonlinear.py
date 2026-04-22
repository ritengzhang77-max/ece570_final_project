"""
Master runner: GPT-2 nonlinear (MLP encoder, no skip) SAEs — 4 settings, 160 runs total.

Settings:
  2layer_4k : MLP 768 -> 1536 -> 4096
  2layer_8k : MLP 768 -> 1536 -> 8192
  3layer_4k : MLP 768 -> 1152 -> 2304 -> 4096
  3layer_8k : MLP 768 -> 1152 -> 2304 -> 8192

Archs     : nonlinear_standard, nonlinear_gated, nonlinear_jumprelu, nonlinear_topk
Total     : 4 settings × 40 = 160 runs, 30k steps each
WandB     : gpt2_nonlinear
Output    : /data/gavin/sae_aiu_post/training_results/gpt2/nonlinear/

Run:
  nohup python run_gpt2_nonlinear.py --device cuda:1 > run_gpt2_nonlinear.log 2>&1 &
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

from sae_lens.llm_sae_training_runner import LanguageModelSAETrainingRunner
from helper_nonlinear.create_config import create_training_config
from shared.utils import free_gpu_memory, ensure_wandb_finish, save_final_wandb_metrics
from shared.progress import (
    load_progress,
    save_progress,
    mark_done,
    mark_failed,
    is_done,
    print_progress_summary,
    save_meta,
)
from gpt2_runs.gpt2_config import GPT2

# ── Output / WandB ──────────────────────────────────────────────────────────
RESULTS_ROOT = Path("/data/gavin/sae_aiu_post/training_results")
LLM = "gpt2"
TYPE = "nonlinear"
WANDB_PROJECT = "gpt2_nonlinear"

# ── Settings: 4 nonlinear encoder configs ────────────────────────────────────
# encoder_layer_dims = hidden dims between d_in and d_sae (O(d_model), not O(d_sae))
SETTINGS = [
    {
        "name": "2layer_4k",
        "d_sae": 4096,
        "encoder_layer_dims": [1536],
        "encoder_num_layers": 2,
    },
    {
        "name": "2layer_8k",
        "d_sae": 8192,
        "encoder_layer_dims": [1536],
        "encoder_num_layers": 2,
    },
    {
        "name": "3layer_4k",
        "d_sae": 4096,
        "encoder_layer_dims": [1152, 2304],
        "encoder_num_layers": 3,
    },
    {
        "name": "3layer_8k",
        "d_sae": 8192,
        "encoder_layer_dims": [1152, 2304],
        "encoder_num_layers": 3,
    },
]

# ── Architectures × sparsity grids ───────────────────────────────────────────
ARCHITECTURES = [
    {
        "name": "nonlinear_standard",
        "sparsity_param": "l1_coefficient",
        "sparsity_values": [0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0],
    },
    {
        "name": "nonlinear_gated",
        "sparsity_param": "l1_coefficient",
        "sparsity_values": [0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0],
    },
    {
        "name": "nonlinear_jumprelu",
        "sparsity_param": "l0_coefficient",
        "sparsity_values": [0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0],
    },
    {
        "name": "nonlinear_topk",
        "sparsity_param": "k",
        "sparsity_values": [10, 20, 30, 50, 75, 100, 150, 200, 300, 500],
    },
    {
        "name": "matryoshka_nonlinear_topk",
        "sparsity_param": "k",
        "sparsity_values": [10, 20, 30, 50, 75, 100, 150, 200, 300, 500],
    },
]


def _fmt(s: float) -> str:
    m, s = divmod(int(s), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m}m {s}s" if h else (f"{m}m {s}s" if m else f"{s}s")


def make_run_id(
    arch_name: str, setting_name: str, sparsity_param: str, sparsity_value
) -> str:
    return f"{arch_name}_L6_{setting_name}_{sparsity_param}{sparsity_value}"


def run(device: str) -> None:
    progress_path = RESULTS_ROOT / LLM / TYPE / "progress.json"
    progress = load_progress(progress_path)

    total = sum(len(a["sparsity_values"]) for a in ARCHITECTURES) * len(SETTINGS)
    print(f"\n{'=' * 65}")
    print(f"GPT-2 Nonlinear Master Runner  |  {total} runs  |  WandB: {WANDB_PROJECT}")
    print(f"Output: {RESULTS_ROOT / LLM / TYPE}")
    print(f"Device: {device}")
    print(f"{'=' * 65}")
    print_progress_summary(progress)

    run_num = 0
    for setting in SETTINGS:
        setting_name = setting["name"]
        d_sae = setting["d_sae"]
        encoder_layer_dims = setting["encoder_layer_dims"]
        encoder_num_layers = setting["encoder_num_layers"]

        print(f"\n{'─' * 65}")
        print(
            f"Setting: {setting_name}  (d_sae={d_sae}, encoder_layer_dims={encoder_layer_dims})"
        )

        for arch in ARCHITECTURES:
            for sparsity_value in arch["sparsity_values"]:
                run_num += 1
                run_id = make_run_id(
                    arch["name"], setting_name, arch["sparsity_param"], sparsity_value
                )
                out_dir = (
                    RESULTS_ROOT / LLM / TYPE / setting_name / "checkpoints" / run_id
                )
                ckpt = out_dir / "sae_weights.safetensors"

                if is_done(progress, run_id):
                    print(f"  [{run_num}/{total}] skip (done): {run_id}")
                    continue
                if ckpt.exists():
                    print(f"  [{run_num}/{total}] skip (ckpt exists): {run_id}")
                    mark_done(progress, run_id, setting_name)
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
                    "width": setting_name,
                    "d_sae": d_sae,
                    "sparsity_param": arch["sparsity_param"],
                    "sparsity_value": sparsity_value,
                    "encoder_layer_dims": encoder_layer_dims,
                    "encoder_num_layers": encoder_num_layers,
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
                    wb_run_name = f"syst_nonlinear_{run_id}"
                    config.logger.run_name = wb_run_name

                    runner = LanguageModelSAETrainingRunner(config)
                    free_gpu_memory(device=device)
                    runner.run()

                    if hasattr(runner, "cfg") and runner.cfg.output_path:
                        save_final_wandb_metrics(runner, Path(runner.cfg.output_path))

                    elapsed = time.perf_counter() - t0
                    print(f"  ✓ done: {run_id}  ({_fmt(elapsed)})")
                    mark_done(progress, run_id, setting_name, elapsed_seconds=elapsed)
                    save_meta(out_dir, combo, TYPE, setting_name, wb_run_name, elapsed_seconds=elapsed)

                except KeyboardInterrupt:
                    print("\nInterrupted — saving progress and exiting.")
                    save_progress(progress_path, progress)
                    raise

                except Exception as e:
                    elapsed = time.perf_counter() - t0
                    print(f"  ✗ failed: {run_id}  ({_fmt(elapsed)})  error: {e}")
                    mark_failed(progress, run_id, setting_name, str(e))
                    if runner is not None:
                        ensure_wandb_finish()
                    runner = None

                finally:
                    save_progress(progress_path, progress)
                    free_gpu_memory(device=device)

    print(f"\n{'=' * 65}")
    print("GPT-2 nonlinear training complete.")
    print_progress_summary(progress)
    print(f"{'=' * 65}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GPT-2 nonlinear master runner")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"{'='*65}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GPT-2 nonlinear master runner")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    run(args.device)
