"""
LLaVA (CLIP ViT-L/14-336) model configuration and training helpers for systematic SAE training.

Mirrors the sae-for-vlm paper's LLaVA pipeline:
- Model: openai/clip-vit-large-patch14-336 (the vision tower inside llava-hf/llava-1.5-7b-hf)
- Layer: 22 (post_mlp_residual)
- Token sampling: random_k=2 tokens per image (not CLS-only)
- d_in: 1024, same as standalone CLIP
- Dataset: ImageNet

LLaVA 1.5 freezes the vision tower, so standalone CLIP-336 activations are identical
to those from the LLaVA vision tower.

Uses dictionary_learning framework (same as CLIP pipeline).
"""

import gc
import json
import os
import sys
from functools import partial
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import tqdm
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder
from transformers import AutoProcessor, CLIPVisionModelWithProjection

# ── Model metadata ───────────────────────────────────────────────────────────

LLAVA = {
    "clip_model_name": "clip-vit-large-patch14-336",
    "llava_model_name": "llava-hf/llava-1.5-7b-hf",
    "d_in": 1024,
    "num_layers": 24,
    "layer": 22,
    "attachment_point": "post_mlp_residual",
    "random_k": 2,  # 2 random tokens per image (paper default)
}

# ── Training hyperparameters (same as CLIP/paper) ────────────────────────────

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
    "acts_base": "/data/gavin/sae_aiu_post/llava_training",
    "imagenet_train": "/data/yipei/ILSVRC2012_train",
    "imagenet_val": "/data/yipei/ILSVRC2012_val",
    "hf_cache": "/data/gavin/cache/huggingface",
}


# ── Activation caching ──────────────────────────────────────────────────────


class FlatImageDataset(Dataset):
    """Loads all JPEG images from a flat directory (no class sub-folders)."""

    def __init__(self, directory: str):
        self.files = sorted(Path(directory).glob("*.JPEG"))
        if not self.files:
            raise FileNotFoundError(f"No .JPEG files found in {directory}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        return Image.open(self.files[idx]).convert("RGB"), 0


class _CollateFn:
    """Picklable collate callable."""

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, batch):
        images = [item[0] for item in batch]
        return self.processor(images=images, return_tensors="pt", padding=True)


class _CLIPLayerHookRandomK(nn.Module):
    """
    Wraps a CLIPEncoderLayer and captures post-MLP-residual hidden states.
    Takes random_k tokens per image (paper default: 2).
    """

    def __init__(self, base_layer, random_k: int = 2):
        super().__init__()
        self.embed_dim = base_layer.embed_dim
        self.self_attn = base_layer.self_attn
        self.layer_norm1 = base_layer.layer_norm1
        self.mlp = base_layer.mlp
        self.layer_norm2 = base_layer.layer_norm2
        self.random_k = random_k
        self.activations: list[torch.Tensor] = []

    def forward(
        self,
        hidden_states,
        attention_mask,
        causal_attention_mask,
        output_attentions=False,
    ):
        residual = hidden_states
        hidden_states = self.layer_norm1(hidden_states)
        hidden_states, attn_weights = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            causal_attention_mask=causal_attention_mask,
            output_attentions=output_attentions,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.layer_norm2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        # Random K tokens per image -> shape (batch * random_k, d_model)
        batch_size, seq_len, d = hidden_states.shape
        indices = torch.randint(
            0, seq_len, (batch_size, self.random_k), device=hidden_states.device
        )
        selected = torch.stack(
            [hidden_states[i, indices[i], :] for i in range(batch_size)]
        )
        selected = selected.reshape(-1, d)
        self.activations.append(selected.detach().cpu())

        return (hidden_states,) + ((attn_weights,) if output_attentions else ())


class _CLIPLayerHookCLS(nn.Module):
    """CLS-only hook for val activations (one vector per image for eval)."""

    def __init__(self, base_layer):
        super().__init__()
        self.embed_dim = base_layer.embed_dim
        self.self_attn = base_layer.self_attn
        self.layer_norm1 = base_layer.layer_norm1
        self.mlp = base_layer.mlp
        self.layer_norm2 = base_layer.layer_norm2
        self.activations: list[torch.Tensor] = []

    def forward(
        self,
        hidden_states,
        attention_mask,
        causal_attention_mask,
        output_attentions=False,
    ):
        residual = hidden_states
        hidden_states = self.layer_norm1(hidden_states)
        hidden_states, attn_weights = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            causal_attention_mask=causal_attention_mask,
            output_attentions=output_attentions,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.layer_norm2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        self.activations.append(hidden_states[:, 0, :].detach().cpu())
        return (hidden_states,) + ((attn_weights,) if output_attentions else ())


def cache_activations(
    image_dir: str,
    split: str,
    out_dir: Path,
    device: str,
    flat: bool = False,
    random_k: int = 2,
) -> None:
    """
    Extract CLIP-336 layer-22 activations and save to out_dir as .pt chunks.
    Train: random_k tokens per image. Val: CLS token only (for eval).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if sorted(out_dir.glob("*_part*.pt")):
        print(f"  [Cache/{split}] Already cached — skipping.")
        return

    print(f"  [Cache/{split}] Extracting -> {out_dir}")

    model_id = f"openai/{LLAVA['clip_model_name']}"
    processor = AutoProcessor.from_pretrained(model_id)
    model = CLIPVisionModelWithProjection.from_pretrained(model_id).to(device)
    model.eval()

    layer = LLAVA["layer"]
    if split == "train":
        hook = _CLIPLayerHookRandomK(
            model.vision_model.encoder.layers[layer], random_k=random_k
        )
    else:
        hook = _CLIPLayerHookCLS(model.vision_model.encoder.layers[layer])
    model.vision_model.encoder.layers[layer] = hook

    ds = FlatImageDataset(image_dir) if flat else ImageFolder(image_dir, transform=None)
    dl = DataLoader(
        ds,
        batch_size=128,
        shuffle=False,
        num_workers=8,
        collate_fn=_CollateFn(processor),
    )

    buffer: list[torch.Tensor] = []
    total = 0
    part = 1
    save_every = 50_000

    def _flush():
        nonlocal buffer, part
        if not buffer:
            return
        tensor = torch.cat(buffer, dim=0)
        fname = f"imagenet_{split}_activations_{LLAVA['clip_model_name']}_{layer}_post_mlp_residual_part{part}.pt"
        torch.save(tensor, out_dir / fname)
        print(f"  [Cache/{split}] part {part}: {tensor.shape[0]} samples -> {fname}")
        buffer = []
        part += 1

    pbar = tqdm.tqdm(dl, desc=f"Caching {split}")
    for batch in pbar:
        with torch.no_grad():
            model(**batch.to(device))
        buffer.extend(hook.activations)
        hook.activations.clear()
        total += batch["pixel_values"].shape[0]
        pbar.set_postfix({"cached": total})
        if total >= save_every * part:
            _flush()

    _flush()

    del model, processor, hook
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    token_desc = f"random_k={random_k}" if split == "train" else "CLS-only"
    print(
        f"  [Cache/{split}] Done — {total} images ({token_desc}), {part - 1} chunk(s).\n"
    )


# ── Config creation helpers (same as clip_config.py) ─────────────────────────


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
    """Build a trainer_cfg dict for trainSAE()."""
    t = TRAINING

    cfg = {
        "activation_dim": LLAVA["d_in"],
        "dict_size": d_sae,
        "lr": t["lr"],
        "device": device,
        "steps": t["steps"],
        "layer": str(LLAVA["layer"]),
        "lm_name": LLAVA["clip_model_name"],
        "submodule_name": LLAVA["attachment_point"],
        "wandb_name": wandb_name,
    }

    if num_layers is not None:
        cfg["num_layers"] = num_layers
        cfg["encoder_dropout"] = encoder_dropout if encoder_dropout is not None else 0.1
    if encoder_layer_dims is not None:
        cfg["encoder_layer_dims"] = encoder_layer_dims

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


def get_resnet_trainer_class(arch_name: str):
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


def compute_and_save_final_metrics(out_dir, val_acts_tensor, device, n_samples=10000):
    """Load the just-saved SAE and compute EV/L0/dead on val data."""
    from systematic_training.clip_runs.clip_config import load_clip_sae

    out_dir = Path(out_dir)
    fm_path = out_dir / "final_metrics.json"

    try:
        ae, _ = load_clip_sae(out_dir, device)
        x = val_acts_tensor[:n_samples].to(device)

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
        import traceback

        traceback.print_exc()
        return None


def save_llava_meta(out_dir, combo, run_type, setting, run_name, elapsed_seconds=None):
    """Save meta.json for a LLaVA training run."""
    meta = {
        "model": "llava",
        "clip_model_name": LLAVA["clip_model_name"],
        "llava_model_name": LLAVA["llava_model_name"],
        "type": run_type,
        "setting": setting,
        "run_name": run_name,
        "architecture": combo["architecture"],
        "sparsity_param": combo["sparsity_param"],
        "sparsity_value": combo["sparsity_value"],
        "layer": LLAVA["layer"],
        "d_in": LLAVA["d_in"],
        "d_sae": combo["d_sae"],
        "encoder_num_layers": combo.get("encoder_num_layers"),
        "encoder_dropout": combo.get("encoder_dropout"),
        "random_k": LLAVA["random_k"],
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
