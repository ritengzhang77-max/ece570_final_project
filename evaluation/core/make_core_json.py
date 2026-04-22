#!/usr/bin/env python3
"""Core-eval assembler: emits `core.json` per checkpoint.

Per `docs/core_eval.md` spec v1:
  core.json = reconstruction (from final_metrics.json)
            + firing_distribution (from feature_distribution.json)
            + checkpoint identity (from meta.json)

Satellite metrics (fp_fn, MS, m5, m7-11) are intentionally excluded — they
join at plot time by config_key.

Usage:
    python make_core_json.py --base-dir <training_results/{clip|gpt2}/{family}>
    python make_core_json.py --all    # walks every family under training_results/
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Optional

_THIS = Path(__file__).resolve()
_ROOT = _THIS.parents[2]
for _p in [_ROOT, _ROOT / "SAELens-main"]:
    sp = str(_p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

from evaluation.metrics.shared import discover_checkpoints

SPEC_VERSION = 1
RESULTS_ROOT = Path("/data/gavin/sae_aiu_post/training_results")

DATASET_PATHS = {
    "clip": "/data/gavin/sae_aiu_post/clip_training/activations/layer_23/val",
    "gpt2": "apollo-research/Skylion007-openwebtext-tokenizer-gpt2",
}


def _infer_modality(base_dir: Path) -> str:
    parts = base_dir.resolve().parts
    if "clip" in parts:
        return "clip"
    if "gpt2" in parts:
        return "gpt2"
    raise ValueError(f"cannot infer modality from {base_dir}")


def _dataset_fingerprint(modality: str) -> str:
    """Stable id of the held-out cache. For a real filesystem cache we hash
    path+mtime of the first file; for an HF dataset path we hash the string."""
    if modality == "clip":
        root = Path(DATASET_PATHS["clip"])
        if root.exists():
            files = sorted(str(p) for p in root.glob("*"))
            blob = "\n".join(f"{p}:{Path(p).stat().st_mtime_ns}" for p in files[:32])
        else:
            blob = f"MISSING:{root}"
    else:
        blob = DATASET_PATHS["gpt2"]
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _load_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        return json.load(open(path))
    except Exception as e:
        print(f"    WARN: cannot parse {path}: {e}")
        return None


def _checkpoint_identity(meta: dict) -> dict:
    return {
        "architecture": meta.get("architecture"),
        "width": meta.get("d_sae"),
        "sparsity_param": meta.get("sparsity_param"),
        "sparsity_value": meta.get("sparsity_value"),
        "layer": meta.get("layer"),
        "run_name": meta.get("run_name"),
        "model_family": meta.get("type"),  # linear | resnet | nonlinear
    }


def _identity_from_trainer_config(trainer_cfg: dict, combo_id: str) -> dict:
    """Fallback for SAE-dict library checkpoints (trainer_0/config.json only).

    Shape: {"trainer": {"trainer_class": "TopKTrainer", "dict_size": ..., "k": ...,
                        "layer": "23", ...}}
    """
    t = trainer_cfg.get("trainer", {}) or {}
    cls = t.get("trainer_class", "") or ""
    arch_map = {
        "TopKTrainer": "top_k",
        "StandardTrainer": "standard",
        "GatedTrainer": "gated",
        "JumpReluTrainer": "jumprelu",
        "MatryoshkaTopKTrainer": "matryoshka_topk",
    }
    arch = arch_map.get(cls, cls.replace("Trainer", "").lower())
    sparsity_param, sparsity_value = None, None
    if "topk" in arch.lower() or "TopK" in cls:
        sparsity_param, sparsity_value = "k", t.get("k")
    elif "jumprelu" in arch.lower():
        sparsity_param, sparsity_value = "sparsity_penalty", t.get("sparsity_penalty")
    elif "gated" in arch.lower() or "standard" in arch.lower():
        sparsity_param, sparsity_value = "l1_coefficient", t.get("l1_penalty")
    try:
        layer = int(t.get("layer")) if t.get("layer") is not None else None
    except (TypeError, ValueError):
        layer = None
    return {
        "architecture": arch or None,
        "width": t.get("dict_size"),
        "sparsity_param": sparsity_param,
        "sparsity_value": sparsity_value,
        "layer": layer,
        "run_name": combo_id,
        "model_family": "linear",
    }


def _identity_from_cfg(cfg: dict, combo_id: str) -> dict:
    """Fallback for checkpoints that have cfg.json but no meta.json
    (e.g. matryoshka_topk variants)."""
    arch = cfg.get("architecture", "")
    md = cfg.get("metadata", {}) or {}
    hook = md.get("hook_name") or ""
    layer = None
    if ".hook_" in hook:
        try:
            layer = int(hook.split(".")[1])  # blocks.<N>.hook_...
        except Exception:
            layer = None

    # Sparsity param inference from architecture
    sparsity_param = None
    sparsity_value = None
    if "topk" in arch:
        sparsity_param, sparsity_value = "k", cfg.get("k")
    elif "jumprelu" in arch:
        sparsity_param = "sparsity_penalty"
    elif "gated" in arch or "standard" in arch:
        sparsity_param = "l1_coefficient"

    family = (
        "resnet"
        if "resnet" in arch
        else ("nonlinear" if "nonlinear" in arch else "linear")
    )

    return {
        "architecture": arch or None,
        "width": cfg.get("d_sae"),
        "sparsity_param": sparsity_param,
        "sparsity_value": sparsity_value,
        "layer": layer,
        "run_name": combo_id,
        "model_family": family,
    }


def _reconstruction_block(final_metrics: dict) -> dict:
    return {
        "explained_variance": final_metrics.get("explained_variance"),
        "mse_loss": final_metrics.get("mse_loss"),
        "l0": final_metrics.get("l0"),
        "dead_features": final_metrics.get("dead_features"),
    }


def _firing_block(fd: dict) -> dict:
    return {
        "firing_freq_gini": fd.get("firing_freq_gini"),
        "magnitude_gini": fd.get("magnitude_gini"),
        "firing_freq_entropy": fd.get("firing_freq_entropy"),
        "n_dead": fd.get("n_dead"),
        "n_rare": fd.get("n_rare"),
        "n_hyperactive": fd.get("n_hyperactive"),
        "top_feature_mass_share": fd.get("top_feature_mass_share"),
        "n_examples": fd.get("n_examples"),
        "d_sae": fd.get("d_sae"),
    }


def assemble_one(
    ckpt_path: Path, modality: str, fingerprint: str, combo_id: str
) -> tuple[bool, str]:
    meta = _load_json(ckpt_path / "meta.json")
    fm = _load_json(ckpt_path / "final_metrics.json")
    fd = _load_json(ckpt_path / "feature_distribution.json")
    cfg = _load_json(ckpt_path / "cfg.json") if meta is None else None
    trainer_cfg = (
        _load_json(ckpt_path / "trainer_0" / "config.json")
        if meta is None and cfg is None
        else None
    )

    missing = []
    if meta is None and cfg is None and trainer_cfg is None:
        missing.append("meta/cfg/trainer_config")
    if fm is None:
        missing.append("final_metrics")
    if fd is None:
        missing.append("feature_distribution")
    if missing:
        return False, f"missing: {missing}"

    if meta is not None:
        identity = _checkpoint_identity(meta)
    elif cfg is not None:
        identity = _identity_from_cfg(cfg, combo_id)
    else:
        identity = _identity_from_trainer_config(trainer_cfg, combo_id)
    core = {
        "spec_version": SPEC_VERSION,
        "modality": modality,
        "dataset_fingerprint": fingerprint,
        "checkpoint": identity,
        "reconstruction": _reconstruction_block(fm),
        "firing_distribution": _firing_block(fd),
    }
    out_path = ckpt_path / "core.json"
    with open(out_path, "w") as f:
        json.dump(core, f, indent=2)
    return True, "ok"


def run(base_dir: Path) -> None:
    modality = _infer_modality(base_dir)
    fingerprint = _dataset_fingerprint(modality)
    checkpoints = discover_checkpoints(base_dir)
    print(f"\nCore assembler | {len(checkpoints)} SAEs | {base_dir}")
    print(f"Modality: {modality} | fingerprint: {fingerprint}\n")

    ok, miss = 0, 0
    reasons = {}
    for c in checkpoints:
        path = c["path"]
        wrote, msg = assemble_one(path, modality, fingerprint, c["combo_id"])
        if wrote:
            ok += 1
        else:
            miss += 1
            reasons[msg] = reasons.get(msg, 0) + 1
            print(f"  SKIP {c['combo_id']}: {msg}")
    print(f"\nWrote: {ok}, Skipped: {miss}")
    if reasons:
        print("Skip reasons:")
        for r, n in sorted(reasons.items(), key=lambda kv: -kv[1]):
            print(f"  {n}x {r}")


def run_all() -> None:
    for modality_dir in sorted(RESULTS_ROOT.iterdir()):
        if not modality_dir.is_dir():
            continue
        for family_dir in sorted(modality_dir.iterdir()):
            if not family_dir.is_dir():
                continue
            # Must contain at least one setting with checkpoints
            has_ckpt = any(
                (family_dir / s / "checkpoints").exists()
                for s in family_dir.iterdir()
                if s.is_dir()
            )
            if not has_ckpt:
                continue
            run(family_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=None)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    if args.all:
        run_all()
    else:
        if args.base_dir is None:
            parser.error("either --base-dir or --all required")
        run(args.base_dir)
