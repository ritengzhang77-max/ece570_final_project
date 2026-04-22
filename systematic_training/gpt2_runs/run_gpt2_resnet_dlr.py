"""
Master runner: GPT-2 ResNet SAEs with stabilized training (differential LR).

Same architectures/widths/sparsity as gpt2/resnet, but with:
  - Encoder MLP params (W_enc_*, b_enc_*) get lr / ENCODER_LR_DIVISOR
  - Skip + decoder params keep the base lr
  - Gradient clipping already in SAELens at max_norm=1.0

This is a NEW SAE family: "resnet_dlr" (differential learning rate).
Results go to a separate directory — does NOT replace gpt2/resnet.

Settings:
  2layer_4k : MLP 768 -> 1536 -> 4096  + linear skip 768 -> 4096
  2layer_8k : MLP 768 -> 1536 -> 8192  + linear skip 768 -> 8192
  3layer_4k : MLP 768 -> 1152 -> 2304 -> 4096  + linear skip 768 -> 4096
  3layer_8k : MLP 768 -> 1152 -> 2304 -> 8192  + linear skip 768 -> 8192

Archs     : nonlinear_resnet_standard, nonlinear_resnet_gated,
            nonlinear_resnet_jumprelu, nonlinear_resnet_topk
Total     : 4 settings x 40 = 160 runs, 30k steps each
WandB     : gpt2_resnet_dlr
Output    : /data/gavin/sae_aiu_post/training_results/gpt2/resnet_dlr/

Run:
  nohup python run_gpt2_resnet_dlr.py --device cuda:0 > resnet_dlr.log 2>&1 &
"""

import argparse
import os
import re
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
from torch.optim import Adam

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

import logging

from gpt2_runs.gpt2_config import GPT2
from helper_nonlinear_resnet.create_config import create_training_config
from sae_lens.llm_sae_training_runner import (
    LanguageModelSAETrainingRunner,
    LLMSaeEvaluator,
)
from sae_lens.training.optim import get_lr_scheduler
from sae_lens.training.sae_trainer import SAETrainer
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

import wandb

logger = logging.getLogger(__name__)


class StabilizedRunner(LanguageModelSAETrainingRunner):
    """Runner that patches the trainer's optimizer with differential LR
    after the trainer is created but before training starts."""

    def __init__(self, cfg, encoder_lr_divisor: float = 5):
        super().__init__(cfg)
        self.encoder_lr_divisor = encoder_lr_divisor

    def run(self):
        self._set_sae_metadata()
        if self.cfg.logger.log_to_wandb:
            wandb.init(
                project=self.cfg.logger.wandb_project,
                entity=self.cfg.logger.wandb_entity,
                config=self.cfg.to_dict(),
                name=self.cfg.logger.run_name,
                id=self.cfg.logger.wandb_id,
            )

        evaluator = LLMSaeEvaluator(
            model=self.model,
            activations_store=self.activations_store,
            eval_batch_size_prompts=self.cfg.eval_batch_size_prompts,
            n_eval_batches=self.cfg.n_eval_batches,
            model_kwargs=self.cfg.model_kwargs,
        )

        trainer = SAETrainer(
            sae=self.sae,
            data_provider=self.activations_store,
            evaluator=evaluator,
            save_checkpoint_fn=self.save_checkpoint,
            cfg=self.cfg.to_sae_trainer_config(),
        )
        self.trainer = trainer

        # >>> PATCH: replace optimizer with differential LR <<<
        _patch_trainer_optimizer(trainer, self.encoder_lr_divisor)

        if self.cfg.resume_from_checkpoint is not None:
            logger.info(f"Resuming from checkpoint: {self.cfg.resume_from_checkpoint}")
            trainer.load_trainer_state(self.cfg.resume_from_checkpoint)
            self.sae.load_weights_from_checkpoint(self.cfg.resume_from_checkpoint)
            self.activations_store.load_from_checkpoint(self.cfg.resume_from_checkpoint)

        self._compile_if_needed()
        sae = self.run_trainer_with_interruption_handling(trainer)

        if self.cfg.output_path is not None:
            self.save_final_sae(
                sae=sae,
                output_path=self.cfg.output_path,
                log_feature_sparsity=trainer.log_feature_sparsity,
            )

        if self.cfg.logger.log_to_wandb:
            wandb.finish()

        return sae


# ── Output / WandB ──────────────────────────────────────────────────────────
RESULTS_ROOT = Path("/data/gavin/sae_aiu_post/training_results")
LLM = "gpt2"
TYPE = "resnet_dlr"
WANDB_PROJECT = "gpt2_resnet_dlr"

# ── Stabilization config ───────────────────────────────────────────────────
ENCODER_LR_DIVISOR = 5  # encoder_lr = base_lr / 5

# ── Settings: same as gpt2/resnet ───────────────────────────────────────────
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

# ── Architectures x sparsity grids (same as gpt2/resnet) ─────────────────────
ARCHITECTURES = [
    {
        "name": "nonlinear_resnet_standard",
        "sparsity_param": "l1_coefficient",
        "sparsity_values": [0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0],
    },
    {
        "name": "nonlinear_resnet_gated",
        "sparsity_param": "l1_coefficient",
        "sparsity_values": [0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0],
    },
    {
        "name": "nonlinear_resnet_jumprelu",
        "sparsity_param": "l0_coefficient",
        "sparsity_values": [0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0],
    },
    {
        "name": "nonlinear_resnet_topk",
        "sparsity_param": "k",
        "sparsity_values": [10, 20, 30, 50, 75, 100, 150, 200, 300, 500],
    },
]


def _patch_trainer_optimizer(trainer: SAETrainer, encoder_lr_divisor: float):
    """Replace trainer's optimizer with one using differential LR.

    Encoder MLP params (W_enc_*, b_enc_*) get base_lr / encoder_lr_divisor.
    Everything else (W_skip, b_skip, W_dec, b_dec) keeps base_lr.
    """
    sae = trainer.sae
    cfg = trainer.cfg
    base_lr = cfg.lr

    encoder_params = []
    other_params = []
    for name, param in sae.named_parameters():
        if re.match(r"(W_enc_\d+|b_enc_\d+|W_gate_\d+|b_gate_\d+)", name):
            encoder_params.append(param)
        else:
            other_params.append(param)

    n_enc = len(encoder_params)
    n_other = len(other_params)
    enc_lr = base_lr / encoder_lr_divisor
    print(
        f"    Differential LR: {n_enc} encoder params @ {enc_lr:.1e}, "
        f"{n_other} other params @ {base_lr:.1e}"
    )

    trainer.optimizer = Adam(
        [
            {"params": other_params, "lr": base_lr},
            {"params": encoder_params, "lr": enc_lr},
        ],
        betas=(cfg.adam_beta1, cfg.adam_beta2),
    )

    # Rebuild LR scheduler with the new optimizer
    trainer.lr_scheduler = get_lr_scheduler(
        cfg.lr_scheduler_name,
        lr=base_lr,
        optimizer=trainer.optimizer,
        warm_up_steps=cfg.lr_warm_up_steps,
        decay_steps=cfg.lr_decay_steps,
        training_steps=cfg.total_training_steps,
        lr_end=cfg.lr_end,
        num_cycles=cfg.n_restart_cycles,
    )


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
    print(f"GPT-2 ResNet-DLR Master Runner  |  {total} runs  |  WandB: {WANDB_PROJECT}")
    print(f"Output: {RESULTS_ROOT / LLM / TYPE}")
    print(f"Device: {device}")
    print(f"Encoder LR divisor: {ENCODER_LR_DIVISOR}")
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
                    wb_run_name = f"syst_resnet_dlr_{run_id}"
                    config.logger.run_name = wb_run_name

                    runner = StabilizedRunner(
                        config, encoder_lr_divisor=ENCODER_LR_DIVISOR
                    )
                    free_gpu_memory(device=device)
                    runner.run()

                    if hasattr(runner, "cfg") and runner.cfg.output_path:
                        save_final_wandb_metrics(runner, Path(runner.cfg.output_path))

                    elapsed = time.perf_counter() - t0
                    print(f"  ✓ done: {run_id}  ({_fmt(elapsed)})")
                    mark_done(progress, run_id, setting_name, elapsed_seconds=elapsed)
                    save_meta(
                        out_dir,
                        combo,
                        TYPE,
                        setting_name,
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
                    mark_failed(progress, run_id, setting_name, str(e))
                    if runner is not None:
                        ensure_wandb_finish()
                    runner = None

                finally:
                    save_progress(progress_path, progress)
                    free_gpu_memory(device=device)

    print(f"\n{'=' * 65}")
    print("GPT-2 resnet_dlr training complete.")
    print_progress_summary(progress)
    print(f"{'=' * 65}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GPT-2 resnet_dlr master runner")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    run(args.device)
