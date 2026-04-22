"""
Shared training hyperparameters for all SAE benchmark training.

These are model-agnostic and architecture-agnostic defaults.
Model-specific configs live in their respective run directories
(e.g., gpt2_runs/gpt2_config.py, clip_runs/clip_config.py).
"""

# Training hyperparameters (shared across all models and architectures)
TRAINING_CONFIG = {
    "total_training_steps": 30000,
    "train_batch_size_tokens": 4096,
    "lr": 5e-4,
    "lr_warm_up_steps": 0,
    "lr_decay_steps": 6000,  # 20% of 30k
    "lr_scheduler_name": "constant",
    "context_size": 512,
    "n_batches_in_buffer": 32,
    "store_batch_size_prompts": 4,
    "normalize_activations": "expected_average_only_in",
    "apply_b_dec_to_input": True,
    "adam_beta1": 0.9,
    "adam_beta2": 0.999,
    "feature_sampling_window": 1000,
    "dead_feature_window": 1000,
    "dead_feature_threshold": 1e-4,
    "n_eval_batches": 10,
    "eval_batch_size_prompts": 2,
    "n_checkpoints": 0,
    "checkpoint_path": None,
    "save_final_checkpoint": False,
    "dtype": "float32",
    "autocast": True,
    "compile_llm": True,
    "compile_sae": True,
}

# Default WandB settings (project name is always overridden by runners)
DEFAULT_WANDB_CONFIG = {
    "log_to_wandb": True,
    "wandb_project": "sae_benchmark_training",
    "wandb_log_frequency": 50,
    "eval_every_n_wandb_logs": 10,
}
