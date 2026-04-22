"""
CLIP ViT-L/14 model configuration and training helpers for systematic SAE training.

Unlike GPT-2 which uses SAELens (LanguageModelSAETrainingRunner), CLIP uses the
dictionary_learning framework (trainSAE) since it is a vision model.

Model  : openai/clip-vit-large-patch14  (d_model=1024, 24 layers)
Layer  : 23 (second-to-last, post_mlp_residual, CLS token)
Dataset: ImageNet (train for SAE training, val for evaluation)
"""

# ── Model metadata ───────────────────────────────────────────────────────────

CLIP = {
    "model_name": "clip-vit-large-patch14",
    "d_in": 1024,
    "num_layers": 24,
    "layer": 23,
    "attachment_point": "post_mlp_residual",
    "cls_only": True,
}

# ── Training hyperparameters (same as benchmark_training CLIP pipeline) ──────

TRAINING = {
    "steps": 110_000,
    "batch_size": 4096,
    "save_every": 20_000,
    "log_steps": 50,
    "lr": 2e-4,
    # TopK
    "auxk_alpha": 1 / 32,
    "decay_start": 109_999,
    # JumpReLU
    "bandwidth": 0.001,
    # Standard (L1)
    "warmup_steps": 0,
    "resample_steps": None,
}

# ── Paths ────────────────────────────────────────────────────────────────────

PATHS = {
    "acts_base": "/data/gavin/sae_aiu_post/clip_training",
    "imagenet_train": "/data/yipei/ILSVRC2012_train",
    "imagenet_val": "/data/yipei/ILSVRC2012_val",
    "hf_cache": "/data/gavin/cache/huggingface",
}


# ── Config creation helpers ──────────────────────────────────────────────────


def create_trainer_config(
    arch: str,
    sparsity_param: str,
    sparsity_value,
    d_sae: int,
    device: str = "cuda",
    wandb_name: str = "",
    num_layers: int | None = None,
    encoder_dropout: float | None = None,
    encoder_layer_dims: list[int] | None = None,
) -> dict:
    """
    Build a trainer_cfg dict for dictionary_learning.training.trainSAE().

    Args:
        arch: base architecture name (top_k, standard, jumprelu, gated)
        num_layers: if set, adds nonlinear/resnet encoder params
        encoder_dropout: dropout for nonlinear/resnet encoder (default 0.1)
    """
    t = TRAINING

    cfg = {
        "activation_dim": CLIP["d_in"],
        "dict_size": d_sae,
        "lr": t["lr"],
        "device": device,
        "steps": t["steps"],
        "layer": str(CLIP["layer"]),
        "lm_name": CLIP["model_name"],
        "submodule_name": CLIP["attachment_point"],
        "wandb_name": wandb_name,
    }

    # Nonlinear / ResNet encoder params
    if num_layers is not None:
        cfg["num_layers"] = num_layers
        cfg["encoder_dropout"] = encoder_dropout if encoder_dropout is not None else 0.1
    if encoder_layer_dims is not None:
        cfg["encoder_layer_dims"] = encoder_layer_dims

    # Architecture-specific sparsity config
    if arch in ("top_k", "matryoshka_topk"):
        cfg["k"] = sparsity_value
        cfg["auxk_alpha"] = t["auxk_alpha"]
        cfg["decay_start"] = t["decay_start"]
        if arch == "matryoshka_topk":
            cfg["group_fractions"] = [0.25, 0.25, 0.5]
    elif arch == "standard":
        cfg["l1_penalty"] = sparsity_value
        cfg["warmup_steps"] = t["warmup_steps"]
        cfg["resample_steps"] = t["resample_steps"]
    elif arch == "jumprelu":
        cfg["sparsity_penalty"] = sparsity_value
        cfg["bandwidth"] = t["bandwidth"]
    elif arch == "gated":
        cfg["l1_penalty"] = sparsity_value
        cfg["warmup_steps"] = 1000
        cfg["sparsity_warmup_steps"] = 2000

    return cfg


def get_linear_trainer_class(arch_name: str):
    """Return the linear dictionary_learning trainer class."""
    from dictionary_learning.trainers import (
        GatedSAETrainer,
        JumpReluTrainer,
        StandardTrainer,
        TopKTrainer,
    )
    from dictionary_learning.trainers.matroyshka_batch_top_k import (
        MatroyshkaBatchTopKTrainer,
    )

    return {
        "top_k": TopKTrainer,
        "standard": StandardTrainer,
        "jumprelu": JumpReluTrainer,
        "gated": GatedSAETrainer,
        "matryoshka_topk": MatroyshkaBatchTopKTrainer,
    }[arch_name]


def get_nonlinear_trainer_class(arch_name: str):
    """Return the nonlinear dictionary_learning trainer class."""
    from dictionary_learning.trainers import (
        MatryoshkaNonlinearBatchTopKTrainer,
        NonlinearGatedSAETrainer,
        NonlinearJumpReluTrainer,
        NonlinearStandardTrainer,
        NonlinearTopKTrainer,
    )

    return {
        "top_k": NonlinearTopKTrainer,
        "standard": NonlinearStandardTrainer,
        "jumprelu": NonlinearJumpReluTrainer,
        "gated": NonlinearGatedSAETrainer,
        "matryoshka_topk": MatryoshkaNonlinearBatchTopKTrainer,
    }[arch_name]


def get_resnet_trainer_class(arch_name: str):
    """Return the ResNet dictionary_learning trainer class."""
    from dictionary_learning.trainers import (
        MatryoshkaResNetBatchTopKTrainer,
        ResNetGatedSAETrainer,
        ResNetJumpReluTrainer,
        ResNetStandardTrainer,
        ResNetTopKTrainer,
    )

    return {
        "top_k": ResNetTopKTrainer,
        "standard": ResNetStandardTrainer,
        "jumprelu": ResNetJumpReluTrainer,
        "gated": ResNetGatedSAETrainer,
        "matryoshka_topk": MatryoshkaResNetBatchTopKTrainer,
    }[arch_name]


def load_clip_sae(checkpoint_path, device: str = "cuda"):
    """
    Load a CLIP SAE from checkpoint (dictionary_learning format).
    Returns (ae, trainer_cfg).
    """
    import json
    from pathlib import Path

    import torch

    checkpoint_path = Path(checkpoint_path)
    trainer_dir = checkpoint_path / "trainer_0"
    ae_path = trainer_dir / "ae.pt"
    config_path = trainer_dir / "config.json"

    if not ae_path.exists():
        raise FileNotFoundError(f"No ae.pt in {trainer_dir}")

    with open(config_path) as f:
        config = json.load(f)

    trainer_cfg = config.get("trainer", {})
    dict_class = trainer_cfg.get("dict_class", "AutoEncoder")
    activation_dim = trainer_cfg.get("activation_dim", 1024)
    dict_size = trainer_cfg.get("dict_size", 4096)
    k = trainer_cfg.get("k", 10)
    num_layers = trainer_cfg.get("num_layers", 3)
    dropout = trainer_cfg.get("encoder_dropout", 0.1)

    from dictionary_learning import (
        AutoEncoder,
        GatedAutoEncoder,
        JumpReluAutoEncoder,
        ResNetAutoEncoder,
        ResNetAutoEncoderTopK,
        ResNetGatedAutoEncoder,
        ResNetJumpReluAutoEncoder,
    )
    from dictionary_learning.trainers.matroyshka_batch_top_k import (
        MatroyshkaBatchTopKSAE,
    )
    from dictionary_learning.trainers.matroyshka_nonlinear import (
        MatryoshkaResNetBatchTopKSAE,
    )
    from dictionary_learning.trainers.top_k import AutoEncoderTopK

    cls_map = {
        "AutoEncoder": (
            AutoEncoder,
            {"activation_dim": activation_dim, "dict_size": dict_size},
        ),
        "GatedAutoEncoder": (
            GatedAutoEncoder,
            {"activation_dim": activation_dim, "dict_size": dict_size},
        ),
        "AutoEncoderTopK": (
            AutoEncoderTopK,
            {"activation_dim": activation_dim, "dict_size": dict_size, "k": k},
        ),
        "JumpReluAutoEncoder": (
            JumpReluAutoEncoder,
            {"activation_dim": activation_dim, "dict_size": dict_size},
        ),
        "ResNetAutoEncoder": (
            ResNetAutoEncoder,
            {
                "activation_dim": activation_dim,
                "dict_size": dict_size,
                "num_layers": num_layers,
                "dropout": dropout,
            },
        ),
        "ResNetAutoEncoderTopK": (
            ResNetAutoEncoderTopK,
            {
                "activation_dim": activation_dim,
                "dict_size": dict_size,
                "k": k,
                "num_layers": num_layers,
            },
        ),
        "ResNetGatedAutoEncoder": (
            ResNetGatedAutoEncoder,
            {
                "activation_dim": activation_dim,
                "dict_size": dict_size,
                "num_layers": num_layers,
                "dropout": dropout,
            },
        ),
        "ResNetJumpReluAutoEncoder": (
            ResNetJumpReluAutoEncoder,
            {
                "activation_dim": activation_dim,
                "dict_size": dict_size,
                "num_layers": num_layers,
                "dropout": dropout,
            },
        ),
        "MatroyshkaBatchTopKSAE": (
            MatroyshkaBatchTopKSAE,
            {
                "activation_dim": activation_dim,
                "dict_size": dict_size,
                "k": k,
                "group_sizes": trainer_cfg.get("group_sizes", [dict_size]),
            },
        ),
        "MatryoshkaResNetBatchTopKSAE": (
            MatryoshkaResNetBatchTopKSAE,
            {
                "activation_dim": activation_dim,
                "dict_size": dict_size,
                "k": k,
                "group_sizes": trainer_cfg.get("group_sizes", [dict_size]),
                "num_layers": num_layers,
                "dropout": dropout,
            },
        ),
    }

    if dict_class not in cls_map:
        raise ValueError(f"Unknown dict_class: {dict_class}")

    state = torch.load(ae_path, map_location=device)

    # Infer encoder_layer_dims from state dict for ResNet/Nonlinear/Matryoshka classes
    if dict_class.startswith("ResNet") or dict_class.startswith("Matryoshka"):
        layer_prefix = (
            "gate_layers" if "gate_layers.0.weight" in state else "encoder_layers"
        )
        enc_dims = []
        for i in range(10):
            key = f"{layer_prefix}.{i}.weight"
            if key in state:
                enc_dims.append(state[key].shape[0])
            else:
                break
        if enc_dims and enc_dims[-1] == dict_size:
            enc_dims = enc_dims[:-1]
        cls_map[dict_class][1]["encoder_layer_dims"] = enc_dims
        cls_map[dict_class][1]["num_layers"] = len(enc_dims) + 1

    # Auto-detect encoder_layer_norm from state_dict (matches from_pretrained)
    has_ln = any(
        k.startswith("ln_layers.") or k.startswith("gate_ln_layers.") for k in state
    )
    if (
        dict_class.startswith("ResNet")
        or dict_class.startswith("Nonlinear")
        or dict_class.startswith("Matryoshka")
    ):
        cls_map[dict_class][1]["encoder_layer_norm"] = has_ln

    cls, kwargs = cls_map[dict_class]

    # E2 learnable_gate: detect alpha parameter in state_dict and construct accordingly
    if "alpha" in state and dict_class.startswith(("ResNet", "Matryoshka")):
        kwargs["learnable_gate"] = True

    # E3 mlp_freeze_steps: detect mlp_gate buffer; pass any positive value (exact
    # number only matters during training — at load time we just need the buffer
    # to exist so state_dict loads and encode() uses it).
    if "mlp_gate" in state and dict_class.startswith(("ResNet", "Matryoshka")):
        kwargs["mlp_freeze_steps"] = 1

    ae = cls(**kwargs)
    ae.load_state_dict(state)
    ae = ae.to(device)
    ae.eval()
    return ae, trainer_cfg


def compute_and_save_final_metrics(
    out_dir,
    val_acts_tensor,
    device: str,
    n_samples: int = 10000,
) -> dict | None:
    """
    Load the just-saved CLIP SAE from out_dir, compute basic metrics on
    val_acts_tensor, and save final_metrics.json.

    Args:
        out_dir: checkpoint directory containing trainer_0/ae.pt
        val_acts_tensor: validation activations tensor (N, d_in) on CPU
        device: compute device
        n_samples: max samples to use

    Returns:
        metrics dict, or None on failure
    """
    import json
    import traceback
    from pathlib import Path

    import torch

    out_dir = Path(out_dir)
    fm_path = out_dir / "final_metrics.json"

    try:
        ae, _ = load_clip_sae(out_dir, device)
        x = val_acts_tensor[:n_samples].to(device)

        # use_threshold=False for MatryoshkaResNetBatchTopKSAE (scale_biases bug)
        encode_kwargs = {}
        if hasattr(ae, "threshold"):
            encode_kwargs["use_threshold"] = False

        with torch.no_grad():
            z = ae.encode(x, **encode_kwargs)
            x_recon = ae.decode(z)

        mse = ((x - x_recon) ** 2).mean().item()
        x_var = x.var(dim=0).sum().item() / x.shape[1]
        ev = 1.0 - (mse / x_var) if x_var > 0 else 0.0

        active = (z > 0).float()
        l0 = active.sum(dim=1).mean().item()
        ever_active = active.sum(dim=0) > 0
        n_alive = ever_active.sum().item()
        n_dead = z.shape[1] - n_alive

        metrics = {
            "l0": l0,
            "explained_variance": ev,
            "mse_loss": mse,
            "dead_features": int(n_dead),
            "n_alive_features": int(n_alive),
            "dead_feature_fraction": n_dead / z.shape[1],
            "d_sae": int(z.shape[1]),
            "n_samples": int(x.shape[0]),
        }

        with open(fm_path, "w") as f:
            json.dump(metrics, f, indent=2)

        print(f"    final_metrics: L0={l0:.1f} EV={ev:.4f} MSE={mse:.4f} dead={n_dead}")

        del ae, x, z, x_recon, active, ever_active
        torch.cuda.empty_cache()
        return metrics

    except Exception as e:
        print(f"    WARNING: failed to compute final_metrics: {e}")
        traceback.print_exc()
        return None


def save_clip_meta(
    out_dir,
    combo: dict,
    run_type: str,
    setting: str,
    run_name: str,
    elapsed_seconds: float | None = None,
) -> None:
    """Save meta.json for a CLIP training run (CLIP-specific training params)."""
    import json
    from pathlib import Path

    meta = {
        "model": "clip",
        "model_name": CLIP["model_name"],
        "type": run_type,
        "setting": setting,
        "run_name": run_name,
        "architecture": combo["architecture"],
        "sparsity_param": combo["sparsity_param"],
        "sparsity_value": combo["sparsity_value"],
        "layer": CLIP["layer"],
        "d_in": CLIP["d_in"],
        "d_sae": combo["d_sae"],
        "encoder_num_layers": combo.get("encoder_num_layers"),
        "encoder_dropout": combo.get("encoder_dropout"),
        "total_training_steps": TRAINING["steps"],
        "lr": TRAINING["lr"],
        "batch_size": TRAINING["batch_size"],
        "elapsed_seconds": round(elapsed_seconds, 1)
        if elapsed_seconds is not None
        else None,
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
