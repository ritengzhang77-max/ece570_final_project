"""
Shared utilities for systematic training evaluation runners.

Handles:
- Checkpoint discovery across all systematic training groups
- SAE loading (linear, nonlinear, resnet)
- Model + activation store setup
- Skip logic (check if metric already computed)
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

# Path setup
_EVAL_DIR = Path(__file__).resolve().parent.parent
_PROJECT_ROOT = _EVAL_DIR.parent
_SAELENS_PATH = _PROJECT_ROOT / "SAELens-main"

for _p in [str(_PROJECT_ROOT), str(_SAELENS_PATH), str(_EVAL_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("HF_HOME", "/data/gavin/.cache/huggingface")
os.environ.setdefault("HF_DATASETS_CACHE", "/data/gavin/.cache/huggingface/datasets")
os.environ.setdefault(
    "TRANSFORMERS_CACHE", "/data/gavin/.cache/huggingface/transformers"
)

RESULTS_ROOT = Path("/data/gavin/sae_aiu_post/training_results")

# Mapping from run name to (model_name, hook_name, layer, dataset, is_tokenized, streaming)
MODEL_CONFIGS = {
    "gpt2": {
        "model_name": "gpt2",
        "model_class_name": "HookedTransformer",
        "hook_name": "blocks.6.hook_mlp_out",
        "layer": 6,
        "d_in": 768,
        "dataset_path": "apollo-research/Skylion007-openwebtext-tokenizer-gpt2",
        "eval_dataset": "NeelNanda/pile-10k",
        "is_dataset_tokenized": True,
        "streaming": True,
    },
}


def discover_checkpoints(base_dir: Path) -> List[Dict]:
    """
    Auto-discover all checkpoints under a systematic training base dir.

    Expected structure:
        base_dir/<setting>/checkpoints/<combo_id>/sae_weights.safetensors  (SAELens)
        base_dir/<setting>/checkpoints/<combo_id>/trainer_0/ae.pt          (dictionary_learning / CLIP)

    Returns list of dicts with keys: setting, combo_id, path
    """
    base_dir = Path(base_dir)
    checkpoints = []
    for setting_dir in sorted(base_dir.iterdir()):
        if not setting_dir.is_dir():
            continue
        ckpt_root = setting_dir / "checkpoints"
        if not ckpt_root.exists():
            continue
        for combo_dir in sorted(ckpt_root.iterdir()):
            if not combo_dir.is_dir():
                continue
            # Check for SAELens checkpoint
            if (combo_dir / "sae_weights.safetensors").exists():
                checkpoints.append(
                    {
                        "setting": setting_dir.name,
                        "combo_id": combo_dir.name,
                        "path": combo_dir,
                    }
                )
            # Check for dictionary_learning checkpoint
            elif (combo_dir / "trainer_0" / "ae.pt").exists():
                checkpoints.append(
                    {
                        "setting": setting_dir.name,
                        "combo_id": combo_dir.name,
                        "path": combo_dir,
                    }
                )
    return checkpoints


def is_metric_done(checkpoint_path: Path, metric_name: str) -> bool:
    """Check if a metric JSON already exists in the checkpoint folder."""
    return (Path(checkpoint_path) / f"{metric_name}.json").exists()


def save_metric(checkpoint_path: Path, metric_name: str, data: dict) -> None:
    """Save metric results as JSON in the checkpoint folder."""
    out_path = Path(checkpoint_path) / f"{metric_name}.json"
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"    Saved {out_path}")


def load_sae_for_eval(checkpoint_path: Path, device: str):
    """
    Load an SAE from a systematic training checkpoint.
    Handles linear, nonlinear, and resnet architectures.

    Returns (sae, metadata_dict).
    """
    from sae_lens import SAE
    from sae_lens.loading.pretrained_sae_loaders import sae_lens_disk_loader

    checkpoint_path = Path(checkpoint_path)
    cfg_path = checkpoint_path / "cfg.json"
    runner_cfg_path = checkpoint_path / "runner_cfg.json"

    with open(cfg_path) as f:
        cfg_dict = json.load(f)

    architecture = cfg_dict.get("architecture", "standard")
    is_nonlinear = "nonlinear" in architecture

    metadata = {
        "hook_name": cfg_dict.get("metadata", {}).get("hook_name", ""),
        "model_name": cfg_dict.get("metadata", {}).get("model_name", ""),
        "architecture": architecture,
        "d_sae": cfg_dict.get("d_sae"),
        "d_in": cfg_dict.get("d_in"),
    }

    if not is_nonlinear:
        # Standard linear SAE — direct load
        sae = SAE.load_from_disk(str(checkpoint_path), device=device)
        return sae, metadata

    # Nonlinear / resnet — need arch overrides from runner_cfg.json
    arch_overrides = {}
    if runner_cfg_path.exists():
        with open(runner_cfg_path) as f:
            rc = json.load(f)
        sae_cfg = rc.get("sae", {})
        if sae_cfg.get("encoder_num_layers") is not None:
            arch_overrides["encoder_num_layers"] = sae_cfg["encoder_num_layers"]
        if sae_cfg.get("encoder_layer_dims") is not None:
            arch_overrides["encoder_layer_dims"] = sae_cfg["encoder_layer_dims"]

    def _converter(path, dev, cfg_overrides=None):
        merged = {**(cfg_overrides or {}), **arch_overrides}
        cfg_d, state_dict = sae_lens_disk_loader(path, dev, cfg_overrides=merged)
        arch = cfg_d.get("architecture", "")
        # Resnet JumpReLU: log_threshold → threshold
        if "resnet" in arch and "jumprelu" in arch and "log_threshold" in state_dict:
            state_dict["threshold"] = (
                torch.exp(state_dict["log_threshold"]).detach().contiguous()
            )
            del state_dict["log_threshold"]
        # Auto-detect encoder_layer_norm from state dict keys
        has_ln = any(
            k.startswith("ln_enc_") or k.startswith("ln_gate_") for k in state_dict
        )
        cfg_d["encoder_layer_norm"] = has_ln
        # Auto-detect encoder_activation: no reliable way from state dict,
        # but old SAEs used gelu, new ones use relu. Default to gelu if no LN.
        if not has_ln:
            cfg_d["encoder_activation"] = "gelu"
        return cfg_d, state_dict

    sae = SAE.load_from_disk(str(checkpoint_path), device=device, converter=_converter)
    return sae, metadata


def setup_model_and_store(
    sae, metadata: dict, device: str, model_cache: Optional[dict] = None
):
    """
    Load the base model and create an ActivationsStore for evaluation.
    Reuses model from cache if available.

    Returns (model, store, model_cache).
    """
    from transformer_lens import HookedTransformer

    from sae_lens.config import LanguageModelSAERunnerConfig
    from sae_lens.saes.standard_sae import StandardTrainingSAEConfig
    from sae_lens.training.activations_store import ActivationsStore

    model_name = metadata.get("model_name", "gpt2")
    hook_name = metadata.get("hook_name", "blocks.6.hook_mlp_out")

    model_cache = model_cache or {}
    if model_name not in model_cache or model_cache[model_name] is None:
        model = HookedTransformer.from_pretrained(
            model_name,
            device=device,
            cache_dir="/data/gavin/.cache/huggingface/transformers",
        )
        model_cache[model_name] = model
    else:
        model = model_cache[model_name]
        if next(model.parameters()).device.type == "cpu":
            model = model.to(device)
            model_cache[model_name] = model

    dummy_sae_cfg = StandardTrainingSAEConfig(
        d_in=sae.cfg.d_in,
        d_sae=sae.cfg.d_sae,
        device=device,
        dtype="float32",
    )

    # Look up dataset from MODEL_CONFIGS
    mc = MODEL_CONFIGS.get(model_name, MODEL_CONFIGS["gpt2"])

    cfg = LanguageModelSAERunnerConfig(
        sae=dummy_sae_cfg,
        model_name=model_name,
        hook_name=hook_name,
        dataset_path=mc["eval_dataset"],
        is_dataset_tokenized=mc["is_dataset_tokenized"],
        streaming=mc["streaming"],
        train_batch_size_tokens=4096,
        context_size=16,
        n_batches_in_buffer=32,
        training_tokens=4096 * 100,
        store_batch_size_prompts=32,
        device=device,
        seed=42,
        dtype="float32",
    )
    store = ActivationsStore.from_config(model, cfg)
    return model, store, model_cache


def collect_activations_batch(store, sae, device: str, n_batches: int = 15):
    """
    Collect activations from the store and encode through SAE.
    Returns (raw_activations, sae_activations) as numpy arrays.
    """
    all_raw = []
    all_encoded = []
    for _ in range(n_batches):
        batch = store.next_batch()
        if batch is None:
            break
        with torch.no_grad():
            if batch.device != torch.device(device):
                batch = batch.to(device)
            encoded = sae.encode(batch)
            all_raw.append(batch.cpu().numpy())
            all_encoded.append(encoded.cpu().numpy())
    raw = np.concatenate(all_raw, axis=0)
    encoded = np.concatenate(all_encoded, axis=0)
    return raw, encoded


def collect_firing_stats(store, sae, device: str, n_batches: int = 3):
    """
    Collect firing frequency statistics for all features.
    Returns dict with feature_rank_by_firing, feature_firing_counts, total_activations.
    """
    feature_firing_counts = np.zeros(sae.cfg.d_sae, dtype=np.int64)
    total_activations = 0

    for _ in range(n_batches):
        batch = store.next_batch()
        if batch is None:
            break
        batch_size = batch.shape[0]
        total_activations += batch_size
        with torch.no_grad():
            if batch.device != torch.device(device):
                batch = batch.to(device)
            z = sae.encode(batch)
            active = (z > 0).cpu().numpy()
            feature_firing_counts += active.sum(axis=0)

    feature_rank_by_firing = np.argsort(-feature_firing_counts)

    return {
        "feature_rank_by_firing": feature_rank_by_firing,
        "feature_firing_counts": feature_firing_counts.tolist(),
        "total_activations": total_activations,
    }


def get_encoder_decoder_weights(sae) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract encoder and decoder weight matrices from SAE.
    Returns (encoder_weights, decoder_weights) as numpy arrays.
    encoder_weights: (d_in, d_sae) or for nonlinear the first layer
    decoder_weights: (d_sae, d_in)
    """
    # Decoder
    W_dec = sae.W_dec.detach().cpu().numpy()  # (d_sae, d_in)

    # Encoder — handle nonlinear SAEs with multiple layers
    if hasattr(sae, "W_enc") and sae.W_enc is not None:
        W_enc = sae.W_enc.detach().cpu().numpy()  # (d_in, d_sae)
    elif hasattr(sae, "W_enc_1"):
        # Nonlinear first layer
        W_enc = sae.W_enc_1.detach().cpu().numpy()
    else:
        W_enc = None

    return W_enc, W_dec


def free_gpu_memory(device: str = "cuda"):
    """Free GPU memory after evaluation."""
    import gc

    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def convert_to_json_serializable(obj):
    """Recursively convert numpy types to JSON-serializable Python types."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_to_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_json_serializable(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_to_json_serializable(item) for item in obj)
    return obj
