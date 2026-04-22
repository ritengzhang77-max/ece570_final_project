"""
Progress tracking and per-run metadata for systematic training runs.

progress.json lives at: training_results/{llm}/{type}/progress.json
Each entry: run_id -> {"status": "done|pending|failed", "setting": str, "error": str (optional)}

meta.json lives inside each checkpoint dir and stores all filterable run attributes.
"""

import json
from pathlib import Path


def load_progress(progress_path: Path) -> dict:
    if progress_path.exists():
        with open(progress_path) as f:
            return json.load(f)
    return {}


def save_progress(progress_path: Path, progress: dict) -> None:
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    with open(progress_path, "w") as f:
        json.dump(progress, f, indent=2)


def mark_done(progress: dict, run_id: str, setting: str, elapsed_seconds: float | None = None) -> None:
    entry = {"status": "done", "setting": setting}
    if elapsed_seconds is not None:
        entry["elapsed_seconds"] = round(elapsed_seconds, 1)
    progress[run_id] = entry


def mark_failed(progress: dict, run_id: str, setting: str, error: str) -> None:
    progress[run_id] = {"status": "failed", "setting": setting, "error": error}


def is_done(progress: dict, run_id: str) -> bool:
    return progress.get(run_id, {}).get("status") == "done"


def save_meta(out_dir: Path, combo: dict, run_type: str, setting: str, run_name: str, elapsed_seconds: float | None = None) -> None:
    """Save meta.json into the checkpoint dir for later filtering."""
    meta = {
        # High-level identifiers
        "llm":           combo["llm"],
        "type":          run_type,           # "linear" / "nonlinear" / "resnet"
        "setting":       setting,            # e.g. "4k", "2layer_4k"
        "run_name":      run_name,           # WandB run name (with syst_ prefix)
        # Architecture
        "architecture":  combo["architecture"],
        "sparsity_param": combo["sparsity_param"],
        "sparsity_value": combo["sparsity_value"],
        # Model / SAE dimensions
        "layer":         combo["layer"],
        "d_in":          combo["d_in"],
        "d_sae":         combo["d_sae"],
        "model_name":    combo["model_name"],
        # Encoder topology (None for linear)
        "encoder_layer_dims":  combo.get("encoder_layer_dims"),
        "encoder_num_layers":  combo.get("encoder_num_layers"),
        # Fixed training config
        "total_training_steps": 30000,
        "lr":            5e-4,
        "train_batch_size_tokens": 4096,
        # Training time
        "elapsed_seconds": round(elapsed_seconds, 1) if elapsed_seconds is not None else None,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)


def print_progress_summary(progress: dict) -> None:
    done = sum(1 for v in progress.values() if v["status"] == "done")
    failed = sum(1 for v in progress.values() if v["status"] == "failed")
    total = len(progress)
    print(f"  Progress: {done} done, {failed} failed, {total - done - failed} pending / {total} total")
