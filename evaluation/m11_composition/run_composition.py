#!/usr/bin/env python3
"""
Metric 11: Feature Composition for systematic training SAEs.

Implements cross-width decoder similarity (feature_split.md §2.3):
  For each matched pair of (small SAE at width_a, large SAE at width_b):
    - Compute cosine similarity between all decoder direction pairs.
    - A latent i in the large SAE is "composed" if cosim > tau_c with >= 2
      latents in the small SAE.
    - Composition rate = fraction of composed latents in the large SAE.

No GPU required — purely decoder weight comparison. CPU only.

Saves composition.json in each LARGE SAE's checkpoint folder (Option A).

Adapted from feature_analysis_eval_simple/composition_eval.py.

Usage:
    python run_composition.py --base-dir /data/gavin/sae_aiu_post/training_results/gpt2/linear
    python run_composition.py --base-dir /data/gavin/sae_aiu_post/training_results/gpt2/nonlinear --small 4k --large 8k
    python run_composition.py --base-dir /data/gavin/sae_aiu_post/training_results/gpt2/resnet --small 2layer_4k --large 2layer_8k
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "SAELens-main"))

from evaluation.metrics.shared import (
    convert_to_json_serializable,
    discover_checkpoints,
    is_metric_done,
    save_metric,
)

METRIC_NAME = "composition"
DEFAULT_TAU_C = 0.2


# ── Decoder loading (CPU only) ─────────────────────────────────────────────
def load_W_dec(checkpoint_path: Path) -> np.ndarray:
    """Load normalized decoder weights (d_sae, d_in) on CPU."""
    checkpoint_path = Path(checkpoint_path)

    # SAELens checkpoint
    if (checkpoint_path / "sae_weights.safetensors").exists():
        import torch
        from sae_lens import SAE
        from sae_lens.loading.pretrained_sae_loaders import sae_lens_disk_loader

        cfg_path = checkpoint_path / "cfg.json"
        with open(cfg_path) as f:
            cfg_dict = json.load(f)

        architecture = cfg_dict.get("architecture", "standard")
        is_nonlinear = "nonlinear" in architecture

        if is_nonlinear:
            runner_cfg_path = checkpoint_path / "runner_cfg.json"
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
                cfg_d, state_dict = sae_lens_disk_loader(
                    path, dev, cfg_overrides=merged
                )
                arch = cfg_d.get("architecture", "")
                if (
                    "resnet" in arch
                    and "jumprelu" in arch
                    and "log_threshold" in state_dict
                ):
                    state_dict["threshold"] = (
                        torch.exp(state_dict["log_threshold"]).detach().contiguous()
                    )
                    del state_dict["log_threshold"]
                return cfg_d, state_dict

            sae = SAE.load_from_disk(
                str(checkpoint_path), device="cpu", converter=_converter
            )
        else:
            sae = SAE.load_from_disk(str(checkpoint_path), device="cpu")

        W = sae.W_dec.detach().numpy().astype(np.float32)
        del sae

    # dictionary_learning checkpoint (CLIP)
    elif (checkpoint_path / "trainer_0" / "ae.pt").exists():
        import torch

        config_path = checkpoint_path / "trainer_0" / "config.json"
        ae_path = checkpoint_path / "trainer_0" / "ae.pt"

        with open(config_path) as f:
            config = json.load(f)

        trainer_cfg = config.get("trainer", {})
        dict_class = trainer_cfg.get("dict_class", "AutoEncoder")
        activation_dim = trainer_cfg.get("activation_dim", 1024)
        dict_size = trainer_cfg.get("dict_size", 4096)

        from dictionary_learning import (
            AutoEncoder,
            AutoEncoderTopK,
            GatedAutoEncoder,
            JumpReluAutoEncoder,
        )

        cls_map = {
            "AutoEncoder": AutoEncoder,
            "GatedAutoEncoder": GatedAutoEncoder,
            "AutoEncoderTopK": AutoEncoderTopK,
            "JumpReluAutoEncoder": JumpReluAutoEncoder,
        }
        try:
            from dictionary_learning import AutoEncoderNonLinear, AutoEncoderResNet

            cls_map["AutoEncoderNonLinear"] = AutoEncoderNonLinear
            cls_map["AutoEncoderResNet"] = AutoEncoderResNet
        except ImportError:
            pass

        ae = cls_map[dict_class](activation_dim, dict_size)
        state = torch.load(ae_path, map_location="cpu")
        ae.load_state_dict(state)

        if hasattr(ae, "decoder"):
            W = ae.decoder.weight.detach().numpy().T.astype(np.float32)
        elif hasattr(ae, "W_dec"):
            W = ae.W_dec.detach().numpy().astype(np.float32)
        else:
            raise ValueError(f"Cannot find decoder weights in {dict_class}")
        del ae
    else:
        raise FileNotFoundError(f"No checkpoint found at {checkpoint_path}")

    # Normalize
    norms = np.linalg.norm(W, axis=1, keepdims=True) + 1e-12
    return W / norms


def _canonical_key(combo_id: str) -> str:
    """Strip the width/setting tag so IDs can be matched across sizes."""
    # Remove patterns like _4k_, _8k_, _16k_, _32k_, _2layer_4k_, _2layer_8k_, etc.
    return re.sub(r"_(?:\d+layer_)?\d+k_", "_", combo_id)


# ── Composition computation ────────────────────────────────────────────────
def compute_composition(W_small, W_large, tau_c=DEFAULT_TAU_C):
    """
    W_small: (m1, d_in), W_large: (m2, d_in) — both normalized.
    Returns composition stats.
    """
    C = W_large @ W_small.T  # (m2, m1)
    above = C > tau_c
    match_counts = above.sum(axis=1)
    composed = match_counts >= 2

    return {
        "composition_rate": float(composed.mean()),
        "n_composed": int(composed.sum()),
        "n_large_latents": int(W_large.shape[0]),
        "n_small_latents": int(W_small.shape[0]),
        "tau_c": tau_c,
        "mean_max_cosim": float(C.max(axis=1).mean()),
    }


# ── Main ────────────────────────────────────────────────────────────────────
def run(base_dir: str, small_setting: str, large_setting: str, tau_c: float):
    base_dir = Path(base_dir)
    checkpoints = discover_checkpoints(base_dir)
    total = len(checkpoints)
    print(f"\nComposition analysis | {total} SAEs | {base_dir}")
    print(f"Small: {small_setting}, Large: {large_setting}, tau_c: {tau_c}\n")

    # Group by setting
    by_setting = {}
    for ckpt in checkpoints:
        s = ckpt["setting"]
        if s not in by_setting:
            by_setting[s] = {}
        by_setting[s][ckpt["combo_id"]] = ckpt

    if small_setting not in by_setting:
        print(
            f"ERROR: setting '{small_setting}' not found. Available: {list(by_setting.keys())}"
        )
        return
    if large_setting not in by_setting:
        print(
            f"ERROR: setting '{large_setting}' not found. Available: {list(by_setting.keys())}"
        )
        return

    small_ckpts = by_setting[small_setting]
    large_ckpts = by_setting[large_setting]

    # Match pairs by canonical key
    pairs = []
    for large_id, large_ckpt in large_ckpts.items():
        large_canon = _canonical_key(large_id)
        for small_id, small_ckpt in small_ckpts.items():
            if _canonical_key(small_id) == large_canon:
                pairs.append((small_ckpt, large_ckpt))
                break

    print(f"  Matched {len(pairs)} pairs ({small_setting} → {large_setting})")

    done, skipped, failed = 0, 0, 0
    for small_ckpt, large_ckpt in pairs:
        large_path = large_ckpt["path"]
        large_id = large_ckpt["combo_id"]
        small_id = small_ckpt["combo_id"]

        if is_metric_done(large_path, METRIC_NAME):
            print(f"  skip: {large_id}")
            skipped += 1
            continue

        t0 = time.perf_counter()
        print(f"  {small_id} vs {large_id}")

        try:
            W_small = load_W_dec(small_ckpt["path"])
            W_large = load_W_dec(large_path)

            results = compute_composition(W_small, W_large, tau_c)
            results["small_setting"] = small_ckpt["setting"]
            results["small_combo_id"] = small_id
            results["large_setting"] = large_ckpt["setting"]
            results["large_combo_id"] = large_id

            save_metric(large_path, METRIC_NAME, convert_to_json_serializable(results))
            elapsed = time.perf_counter() - t0
            print(f"    composition={results['composition_rate']:.4f} ({elapsed:.1f}s)")
            done += 1
        except Exception as e:
            elapsed = time.perf_counter() - t0
            print(f"    FAILED ({elapsed:.1f}s): {e}")
            import traceback

            traceback.print_exc()
            failed += 1

    print(f"\nDone: {done}, Skipped: {skipped}, Failed: {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True)
    parser.add_argument(
        "--small", default="4k", help="Small SAE setting name (default: 4k)"
    )
    parser.add_argument(
        "--large", default="8k", help="Large SAE setting name (default: 8k)"
    )
    parser.add_argument(
        "--tau-c",
        type=float,
        default=DEFAULT_TAU_C,
        help="Cosim threshold (default: 0.2)",
    )
    args = parser.parse_args()
    run(args.base_dir, args.small, args.large, args.tau_c)
