"""
Shared utility functions for SAE benchmark training.
Used by both linear and nonlinear SAE training.
"""

import gc
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import torch

# Add SAELens to path if needed
SAELENS_PATH = Path(__file__).parent.parent.parent / "SAELens-main"
if str(SAELENS_PATH) not in sys.path:
    sys.path.insert(0, str(SAELENS_PATH))

from safetensors.torch import save_file
from transformer_lens import HookedTransformer

from sae_lens import (
    GatedTrainingSAEConfig,
    JumpReLUTrainingSAEConfig,
    LanguageModelSAERunnerConfig,
    LoggingConfig,
    MatryoshkaBatchTopKTrainingSAEConfig,
    MatryoshkaNonlinearTopKTrainingSAEConfig,
    MatryoshkaResNetTopKTrainingSAEConfig,
    NonlinearGatedTrainingSAEConfig,
    NonlinearJumpReLUTrainingSAEConfig,
    NonlinearResNetGatedTrainingSAEConfig,
    NonlinearResNetJumpReLUTrainingSAEConfig,
    NonlinearResNetStandardTrainingSAEConfig,
    NonlinearResNetTopKTrainingSAEConfig,
    NonlinearStandardTrainingSAEConfig,
    NonlinearTopKTrainingSAEConfig,
    StandardTrainingSAEConfig,
    TopKTrainingSAEConfig,
)
from sae_lens.constants import SPARSITY_FILENAME
from sae_lens.load_model import load_model

# Add parent directory to path
PARENT_DIR = Path(__file__).parent.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))


# ============================================================================
# General utilities
# ============================================================================


def ensure_wandb_finish() -> None:
    """
    Ensure the current WandB run is properly finished and synced.
    Call this when a training run exits via exception (e.g. OOM during save)
    so the next combo gets a fresh WandB run and the current run syncs to the server.
    """
    try:
        import wandb

        if wandb.run is not None:
            wandb.finish()
            print(f"  [WandB] Run finished and synced")
    except Exception as e:
        print(f"  [WandB] Warning: Could not finish run: {e}")


def get_output_base_dir():
    """Get default OUTPUT_BASE_DIR. Runners always override config.output_path."""
    return "/data/gavin/sae_aiu_post/training_results"


def get_cached_activations_path(llm_name: str, layer: int) -> Path:
    """Get the path for cached activations for a given LLM and layer."""
    output_base_dir = get_output_base_dir()
    return Path(output_base_dir) / llm_name / "activations" / f"layer_{layer}"


def check_if_cached(llm_name: str, layer: int) -> bool:
    """Check if activations are already cached for a given LLM and layer."""
    cache_path = get_cached_activations_path(llm_name, layer)
    if not cache_path.exists():
        return False
    dataset_files = list(cache_path.glob("*.arrow")) + list(
        cache_path.glob("*.parquet")
    )
    has_info = (cache_path / "dataset_info.json").exists()
    tmp_only = (
        len(list(cache_path.iterdir())) == 1 and (cache_path / ".tmp_shards").exists()
    )
    return (len(dataset_files) > 0 or has_info) and not tmp_only


def load_combinations() -> list[dict[str, Any]]:
    """Load all combinations from JSON file."""
    output_base_dir = get_output_base_dir()
    combinations_path = Path(output_base_dir) / "combinations.json"
    if not combinations_path.exists():
        # Try both linear and nonlinear fallback paths
        linear_path = Path("/data/gavin/sae_aiu_post/linear") / "combinations.json"
        nonlinear_path = (
            Path("/data/gavin/sae_aiu_post/nonlinear_training")
            / "combinations_nonlinear.json"
        )
        if linear_path.exists():
            combinations_path = linear_path
        elif nonlinear_path.exists():
            combinations_path = nonlinear_path
        else:
            combinations_path = (
                Path(output_base_dir) / "combinations.json"
            )  # Keep original for error msg
    if not combinations_path.exists():
        raise FileNotFoundError(
            f"Combinations file not found: {combinations_path}. "
            "Run generate_combinations.py first."
        )

    with open(combinations_path, "r") as f:
        return json.load(f)


def filter_combinations_for_llm(
    combinations: list[dict[str, Any]], llm_name: str
) -> list[dict[str, Any]]:
    """Filter combinations for a specific LLM."""
    return [c for c in combinations if c["llm"] == llm_name]


def save_results(
    llm_name: str, results: dict[str, Any], output_base_dir_override: str | None = None
) -> None:
    """Save results to JSON file."""
    if output_base_dir_override is None:
        output_base_dir = get_output_base_dir()
    else:
        output_base_dir = output_base_dir_override
    results_path = Path(output_base_dir) / llm_name / "results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)

    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Saved results to {results_path}")


def is_combo_complete(
    llm_name: str, combo_id: str, output_base_dir_override: str | None = None
) -> bool:
    """
    Check if a combination has already been completed.

    Args:
        llm_name: Name of the LLM
        combo_id: Combination identifier
        output_base_dir_override: Optional override for output base directory
                                  (useful when nonlinear runner sets a different path)
    """
    if output_base_dir_override is None:
        output_base_dir = get_output_base_dir()
    else:
        output_base_dir = output_base_dir_override
    output_dir = Path(output_base_dir) / llm_name / "checkpoints" / combo_id
    if output_dir.exists():
        weights_file = output_dir / "sae_weights.safetensors"
        cfg_file = output_dir / "cfg.json"
        if weights_file.exists() and cfg_file.exists():
            return True

        final_checkpoints = list(output_dir.glob("final_*"))
        if final_checkpoints:
            return True

    results_path = Path(output_base_dir) / llm_name / "results.json"
    if results_path.exists():
        try:
            with open(results_path, "r") as f:
                results = json.load(f)
                if combo_id in results.get("completed", []):
                    return True
        except (json.JSONDecodeError, IOError):
            pass

    return False


def free_gpu_memory(device: str = None) -> None:
    """
    Free GPU memory by clearing cache and running garbage collection.

    Args:
        device: CUDA device (e.g., 'cuda:0', 'cuda:3'). If None, uses current device.
    """
    # Python garbage collection
    gc.collect()

    # Clear PyTorch CUDA cache
    if torch.cuda.is_available():
        try:
            if device:
                torch.cuda.set_device(device)
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        except Exception:
            # GPU might be unstable - skip CUDA cleanup
            pass


def save_checkpoint_with_memory_cleanup(
    runner,
    combo_id: str,
    device: str = None,
) -> bool:
    """
    Save checkpoint with memory cleanup to avoid OOM errors.

    This function frees GPU memory before attempting to save the checkpoint,
    which helps prevent OOM errors during save_final_sae().

    Args:
        runner: LanguageModelSAETrainingRunner instance (after training completes)
        combo_id: Combination identifier for logging
        device: CUDA device string

    Returns:
        True if checkpoint was saved successfully, False otherwise
    """
    try:
        # Free GPU memory before saving
        print(f"  [Memory] Freeing GPU memory before saving checkpoint...")
        free_gpu_memory(device=device)

        # Move model to CPU temporarily to free more memory
        if hasattr(runner, "model") and runner.model is not None:
            try:
                runner.model = runner.model.cpu()
                print(f"  [Memory] Moved model to CPU")
            except Exception as e:
                print(f"  [Memory] Warning: Could not move model to CPU: {e}")

        # Free memory again after moving model
        free_gpu_memory(device=device)

        # Try to manually save the checkpoint if output_path is set
        if hasattr(runner, "sae") and runner.sae is not None and runner.cfg.output_path:
            try:
                # Move SAE to CPU before saving to free GPU memory
                sae_device = next(runner.sae.parameters()).device
                if sae_device.type == "cuda":
                    print(f"  [Memory] Moving SAE to CPU before saving...")
                    runner.sae = runner.sae.cpu()
                    free_gpu_memory(device=device)

                output_path = Path(runner.cfg.output_path)
                output_path.mkdir(parents=True, exist_ok=True)

                # Save inference model (now on CPU, so no GPU memory needed)
                weights_path, cfg_path = runner.sae.save_inference_model(
                    str(output_path)
                )

                # Save sparsity if trainer was retained (SAELens stores runner.trainer for OOM recovery)
                log_feature_sparsity = None
                if hasattr(runner, "trainer") and runner.trainer is not None:
                    try:
                        log_feature_sparsity = runner.trainer.log_feature_sparsity
                    except Exception:
                        pass
                if log_feature_sparsity is not None:
                    sparsity_path = output_path / SPARSITY_FILENAME
                    save_file(
                        {"sparsity": log_feature_sparsity.cpu()}, str(sparsity_path)
                    )

                # Save runner config
                runner_config = runner.cfg.to_dict()
                with open(output_path / "runner_cfg.json", "w") as f:
                    json.dump(runner_config, f, indent=2)

                # Save final WandB metrics if available
                save_final_wandb_metrics(runner, output_path)

                print(f"  ✓ Checkpoint saved successfully after memory cleanup")
                return True
            except Exception as e:
                print(f"  ✗ Failed to save checkpoint manually: {e}")
                import traceback

                print(f"  Traceback: {traceback.format_exc()}")
                return False

        return False

    except Exception as e:
        print(f"  ✗ Error during memory cleanup and save: {e}")
        return False


KEY_MAP = {
    "metrics/explained_variance": "explained_variance",
    "metrics/explained_variance_legacy": "explained_variance_legacy",
    "metrics/l0": "l0",
    "sparsity/dead_features": "dead_features",
    "losses/l1_loss": "l1_loss",
    "losses/mse_loss": "mse_loss",
    "losses/overall_loss": "overall_loss",
    "details/l1_coefficient": "l1_coefficient",
    "metrics/mean_log10_feature_sparsity": "mean_log10_feature_sparsity",
}


def _get_expected_run_name(runner, output_path: Path) -> str:
    """Get the WandB run name for this combo (used to match the correct run)."""
    if hasattr(runner, "cfg") and hasattr(runner.cfg, "logger") and runner.cfg.logger:
        name = getattr(runner.cfg.logger, "run_name", None)
        if name:
            return name
    return f"gpt2_{output_path.name}"


def _collect_run_dirs(wandb_base: Path) -> list[Path]:
    """Collect run-* dirs from wandb base (checks both wandb/ and wandb/wandb/)."""
    dirs = []
    for candidate in [wandb_base, wandb_base / "wandb"]:
        if candidate.exists():
            for d in candidate.iterdir():
                if d.is_dir() and d.name.startswith("run-"):
                    dirs.append(d)
    return dirs


def save_final_wandb_metrics(runner, output_path: Path) -> None:
    """
    Save final evaluation metrics from WandB to final_metrics.json, and move the
    matched WandB run folder into the SAE checkpoint directory.
    SAELens calls wandb.finish() before returning, so wandb.run is None - we
    read from local WandB run files (wandb-summary.json).
    """
    output_path = Path(output_path)
    final_metrics = {}

    # 1. Try wandb.run.summary (in case called before finish - rare)
    try:
        import wandb

        if wandb.api and hasattr(wandb, "run") and wandb.run is not None:
            summary = wandb.run.summary
            for wb_key, out_key in KEY_MAP.items():
                v = summary.get(wb_key)
                if v is not None:
                    final_metrics[out_key] = v
            if final_metrics:
                metrics_file = output_path / "final_metrics.json"
                with open(metrics_file, "w") as f:
                    json.dump(final_metrics, f, indent=2)
                print(f"  ✓ Final metrics saved to {metrics_file.name}")
                return
    except Exception:
        pass

    # 2. SAELens calls wandb.finish() before return - read from local WandB files
    expected_run_name = _get_expected_run_name(runner, output_path)
    _utils_dir = Path(__file__).resolve().parent
    _benchmark_dir = _utils_dir.parent
    _workspace_root = _benchmark_dir.parent
    wandb_bases = [_benchmark_dir / "wandb", _workspace_root / "wandb"]

    def _load_config(path: Path):
        if not path.exists():
            return None
        try:
            with open(path) as f:
                if path.suffix in (".yaml", ".yml"):
                    import yaml

                    return yaml.safe_load(f)
                return json.load(f)
        except Exception:
            return None

    matched_run_dir = None
    for wb_base in wandb_bases:
        for run_dir in _collect_run_dirs(wb_base):
            files_dir = run_dir / "files"
            summary_file = files_dir / "wandb-summary.json"
            if not summary_file.exists():
                continue
            run_name = None
            for cfg_name in ["config.json", "config.yaml", "config.yml"]:
                cfg = _load_config(files_dir / cfg_name)
                if cfg:
                    logger_cfg = (cfg or {}).get("logger")
                    if isinstance(logger_cfg, dict):
                        run_name = logger_cfg.get("run_name")
                        if run_name is None and "value" in logger_cfg:
                            val = logger_cfg["value"]
                            run_name = (
                                val.get("run_name") if isinstance(val, dict) else None
                            )
                    if run_name:
                        break
            if not run_name:
                try:
                    with open(summary_file) as f:
                        run_name = json.load(f).get("_wandb", {}).get("name")
                except Exception:
                    pass
            if run_name != expected_run_name:
                continue

            try:
                with open(summary_file) as f:
                    summary = json.load(f)
                for wb_key, out_key in KEY_MAP.items():
                    v = summary.get(wb_key)
                    if v is not None:
                        final_metrics[out_key] = v
                matched_run_dir = run_dir
                break
            except Exception:
                continue
        if matched_run_dir is not None:
            break

    if not final_metrics:
        return

    metrics_file = output_path / "final_metrics.json"
    with open(metrics_file, "w") as f:
        json.dump(final_metrics, f, indent=2)
    print(f"  ✓ Final metrics saved to {metrics_file.name}")

    # 3. Move matched WandB run folder into SAE checkpoint dir
    if matched_run_dir is not None:
        try:
            dest = output_path / "wandb_run"
            if dest.exists():
                shutil.rmtree(dest)
            shutil.move(str(matched_run_dir), str(dest))
            print(f"  ✓ WandB run moved to {dest.name}/")
        except Exception as e:
            print(f"  [Metrics] Warning: Could not move WandB run: {e}")


def _save_final_metrics_from_trainer(runner, output_path: Path) -> bool:
    """
    Fallback: extract metrics from trainer state when WandB has nothing.
    Returns True if we saved something.
    """
    try:
        if not hasattr(runner, "trainer") or runner.trainer is None:
            return False
        t = runner.trainer
        metrics = {"n_training_steps": t.n_training_steps}
        # Dead features from sparsity
        if hasattr(t, "log_feature_sparsity") and t.log_feature_sparsity is not None:
            sp = t.log_feature_sparsity
            if hasattr(sp, "cpu"):
                sp = sp.cpu()
            dead = (sp < 1e-6).sum().item() if hasattr(sp, "sum") else None
            if dead is not None:
                metrics["dead_features"] = int(dead)
            if hasattr(sp, "mean") and sp.numel() > 0:
                log10_sp = torch.log10(sp.clamp(min=1e-10))
                metrics["mean_log10_feature_sparsity"] = float(log10_sp.mean().item())
        # L1 coefficient from scheduler
        if (
            hasattr(t, "coefficient_schedulers")
            and "l1_coefficient" in t.coefficient_schedulers
        ):
            metrics["l1_coefficient"] = float(
                t.coefficient_schedulers["l1_coefficient"].value
            )
        # From runner config
        if hasattr(runner, "cfg") and hasattr(runner.cfg, "sae"):
            if hasattr(runner.cfg.sae, "l1_coefficient"):
                metrics.setdefault(
                    "l1_coefficient", float(runner.cfg.sae.l1_coefficient)
                )
        if len(metrics) > 1:
            metrics_file = output_path / "final_metrics.json"
            with open(metrics_file, "w") as f:
                json.dump(metrics, f, indent=2)
            print(
                f"  ✓ Final metrics saved to {metrics_file.name} (from trainer state)"
            )
            return True
        return False
    except Exception:
        return False


def save_final_wandb_metrics_from_local(runner, output_path: Path) -> None:
    """
    Save final metrics by reading from local WandB summary files.
    This is a fallback when WandB API is not available or has no history.
    IMPORTANT: Match by run_name (from logger config) to avoid writing wrong run's
    metrics when multiple runs complete in sequence.
    """
    try:
        from pathlib import Path as PathLib

        # Get expected run_name so we match the correct run
        expected_run_name = None
        if (
            hasattr(runner, "cfg")
            and hasattr(runner.cfg, "logger")
            and runner.cfg.logger
        ):
            expected_run_name = getattr(runner.cfg.logger, "run_name", None)
        if not expected_run_name:
            expected_run_name = f"gpt2_{output_path.name}"

        # Try multiple wandb dirs (benchmark_training/wandb and workspace/wandb)
        _utils_dir = PathLib(__file__).resolve().parent
        _benchmark_dir = _utils_dir.parent
        _workspace_root = _benchmark_dir.parent
        wandb_dirs = [_benchmark_dir / "wandb", _workspace_root / "wandb"]

        def _load_config(path):
            if not path.exists():
                return None
            try:
                with open(path) as f:
                    if path.suffix == ".yaml" or path.suffix == ".yml":
                        import yaml

                        return yaml.safe_load(f)
                    return json.load(f)
            except Exception:
                return None

        for wandb_dir in wandb_dirs:
            if not wandb_dir.exists():
                continue
            run_dirs = [
                d
                for d in wandb_dir.iterdir()
                if d.is_dir() and d.name.startswith("run-")
            ]

            for run_dir in run_dirs:
                files_dir = run_dir / "files"
                summary_file = files_dir / "wandb-summary.json"
                if not summary_file.exists():
                    continue
                # Match by run_name from config.json or config.yaml
                run_name = None
                for cfg_name in ["config.json", "config.yaml", "config.yml"]:
                    config = _load_config(files_dir / cfg_name)
                    if config:
                        logger = (config or {}).get("logger")
                        if isinstance(logger, dict):
                            # WandB wraps values: logger.value.run_name
                            run_name = logger.get("run_name")
                            if run_name is None and "value" in logger:
                                run_name = (
                                    logger["value"].get("run_name")
                                    if isinstance(logger["value"], dict)
                                    else None
                                )
                        if run_name:
                            break
                if not run_name:
                    try:
                        with open(summary_file) as f:
                            run_name = json.load(f).get("_wandb", {}).get("name")
                    except Exception:
                        pass
                if run_name != expected_run_name:
                    continue

                try:
                    with open(summary_file, "r") as f:
                        summary = json.load(f)
                    key_map = {
                        "metrics/explained_variance": "explained_variance",
                        "metrics/explained_variance_legacy": "explained_variance_legacy",
                        "metrics/l0": "l0",
                        "sparsity/dead_features": "dead_features",
                        "losses/l1_loss": "l1_loss",
                        "losses/mse_loss": "mse_loss",
                        "losses/overall_loss": "overall_loss",
                        "details/l1_coefficient": "l1_coefficient",
                        "metrics/mean_log10_feature_sparsity": "mean_log10_feature_sparsity",
                    }
                    final_metrics = {}
                    for wb_key, out_key in key_map.items():
                        v = summary.get(wb_key)
                        if v is not None:
                            final_metrics[out_key] = v

                    if final_metrics:
                        metrics_file = output_path / "final_metrics.json"
                        with open(metrics_file, "w") as f:
                            json.dump(final_metrics, f, indent=2)
                        print(
                            f"  ✓ Final metrics saved to {metrics_file.name} (from local WandB)"
                        )
                        return
                except Exception:
                    continue
        # Last resort: extract from trainer state (OOM often leaves WandB with no history)
        _save_final_metrics_from_trainer(runner, output_path)
    except Exception:
        _save_final_metrics_from_trainer(runner, output_path)


def print_summary(results: dict[str, Any]) -> None:
    """Print summary of results."""
    print(f"\n{'=' * 60}")
    print("Results Summary")
    print(f"{'=' * 60}")
    print(f"Completed: {len(results['completed'])}")
    print(f"Failed: {len(results['failed'])}")
    print(f"Skipped: {len(results['skipped'])}")
    print(f"{'=' * 60}\n")

    if results["failed"]:
        print("Failed combinations:")
        for failure in results["failed"]:
            print(f"  - {failure['combo']}: {failure['error']}")


# ============================================================================
# SAE config creation utilities
# ============================================================================


def _is_nonlinear(arch_name: str) -> bool:
    """Check if architecture is nonlinear (including ResNet and Matryoshka nonlinear variants)."""
    # matryoshka_topk is linear; matryoshka_nonlinear_* and matryoshka_nonlinear_resnet_* are nonlinear
    if arch_name == "matryoshka_topk":
        return False
    return arch_name.startswith("nonlinear_") or arch_name.startswith("matryoshka_")


def _get_linear_config_class(arch_name: str):
    """Get the SAE config class for a given linear architecture."""
    config_classes = {
        "standard": StandardTrainingSAEConfig,
        "gated": GatedTrainingSAEConfig,
        "jumprelu": JumpReLUTrainingSAEConfig,
        "topk": TopKTrainingSAEConfig,
        "matryoshka_topk": MatryoshkaBatchTopKTrainingSAEConfig,
    }
    return config_classes[arch_name]


def _get_nonlinear_config_class(arch_name: str):
    """Get the SAE config class for a given nonlinear architecture."""
    config_classes = {
        "nonlinear_standard": NonlinearStandardTrainingSAEConfig,
        "nonlinear_gated": NonlinearGatedTrainingSAEConfig,
        "nonlinear_jumprelu": NonlinearJumpReLUTrainingSAEConfig,
        "nonlinear_topk": NonlinearTopKTrainingSAEConfig,
        "nonlinear_resnet_standard": NonlinearResNetStandardTrainingSAEConfig,
        "nonlinear_resnet_gated": NonlinearResNetGatedTrainingSAEConfig,
        "nonlinear_resnet_jumprelu": NonlinearResNetJumpReLUTrainingSAEConfig,
        "nonlinear_resnet_topk": NonlinearResNetTopKTrainingSAEConfig,
        "matryoshka_nonlinear_topk": MatryoshkaNonlinearTopKTrainingSAEConfig,
        "matryoshka_nonlinear_resnet_topk": MatryoshkaResNetTopKTrainingSAEConfig,
    }
    return config_classes[arch_name]


def get_sae_config_class(arch_name: str):
    """Get the SAE config class for a given architecture (linear or nonlinear)."""
    if _is_nonlinear(arch_name):
        return _get_nonlinear_config_class(arch_name)
    else:
        return _get_linear_config_class(arch_name)


def create_sae_config(combo: dict, training_config: dict) -> Any:
    """Create an SAE config from a combination dictionary."""
    config_class = get_sae_config_class(combo["architecture"])
    is_nonlinear = _is_nonlinear(combo["architecture"])

    # Base parameters
    config_kwargs = {
        "d_in": combo["d_in"],
        "d_sae": combo["d_sae"],
        "normalize_activations": training_config["normalize_activations"],
        "apply_b_dec_to_input": training_config["apply_b_dec_to_input"],
    }

    # Nonlinear-specific: encoder_hidden_dim, encoder_num_layers, encoder_layer_dims, encoder_dropout
    if is_nonlinear:
        config_kwargs["encoder_hidden_dim"] = combo.get(
            "encoder_hidden_dim", None
        )  # Defaults to 2*d_in if None
        config_kwargs["encoder_num_layers"] = combo.get(
            "encoder_num_layers", 3
        )  # Default 3: d_in -> 0.5*d_sae -> 2/3*d_sae -> d_sae
        if combo.get("encoder_layer_dims") is not None:
            config_kwargs["encoder_layer_dims"] = combo[
                "encoder_layer_dims"
            ]  # Custom: d_in -> h1 -> ... -> d_sae
        config_kwargs["encoder_dropout"] = 0.0  # No dropout
        if combo.get("encoder_layer_norm", False):
            config_kwargs["encoder_layer_norm"] = True
        if combo.get("encoder_activation"):
            config_kwargs["encoder_activation"] = combo["encoder_activation"]

    # Architecture-specific sparsity parameter
    sparsity_param = combo["sparsity_param"]
    config_kwargs[sparsity_param] = combo["sparsity_value"]

    # Special handling for different architectures
    # Normalize: strip "nonlinear_" and "nonlinear_resnet_" prefixes to get the sparsity type
    arch_raw = combo["architecture"]
    if arch_raw.startswith("nonlinear_resnet_"):
        arch_base = arch_raw[
            len("nonlinear_resnet_") :
        ]  # e.g. "standard", "gated", "jumprelu", "topk"
        is_resnet = True
    else:
        arch_base = arch_raw.replace("nonlinear_", "")
        is_resnet = False

    if arch_base == "standard" or arch_base == "gated":
        config_kwargs["l1_warm_up_steps"] = 0

    elif arch_base == "jumprelu":
        config_kwargs["l0_warm_up_steps"] = 0
        config_kwargs["jumprelu_sparsity_loss_mode"] = "tanh"
        config_kwargs["jumprelu_tanh_scale"] = 4.0
        config_kwargs["jumprelu_bandwidth"] = 2.0
        config_kwargs["jumprelu_init_threshold"] = 0.1
        config_kwargs["pre_act_loss_coefficient"] = 3e-6

    elif arch_base == "topk":
        if is_nonlinear:
            config_kwargs["rescale_acts_by_decoder_norm"] = True
            config_kwargs["use_sparse_activations"] = False
            config_kwargs["aux_loss_coefficient"] = 1.0

    # Matryoshka: add nested width levels
    if arch_raw.startswith("matryoshka_"):
        d_sae = combo["d_sae"]
        config_kwargs["matryoshka_widths"] = combo.get(
            "matryoshka_widths", [d_sae // 4, d_sae // 2, d_sae]
        )

    return config_class(**config_kwargs)


def create_training_config(
    combo: dict,
    training_config: dict,
    wandb_config: dict,
    device: str = "cuda",
    wandb_project_prefix: str = "sae_benchmark",
    wandb_project_override: str | None = None,
) -> LanguageModelSAERunnerConfig:
    """Create a complete LanguageModelSAERunnerConfig from a combination."""
    sae_config = create_sae_config(combo, training_config)
    is_nonlinear = _is_nonlinear(combo["architecture"])

    # Create run name for WandB
    run_name = (
        f"{combo['llm']}_{combo['architecture']}_"
        f"L{combo['layer']}_{combo['width']}_"
        f"{combo['sparsity_param']}{combo['sparsity_value']}"
    )

    # Default output path (runners always override config.output_path after creation)
    output_base_dir = get_output_base_dir()
    output_dir = (
        Path(output_base_dir)
        / combo["llm"]
        / "checkpoints"
        / (
            f"{combo['architecture']}_L{combo['layer']}_{combo['width']}_{combo['sparsity_param']}{combo['sparsity_value']}"
        )
    )

    # WandB project name
    if wandb_project_override is not None:
        wandb_project = wandb_project_override
    elif is_nonlinear:
        wandb_project = f"{wandb_project_prefix}_nonlinear_{combo['llm']}"
    else:
        wandb_project = f"{wandb_project_prefix}_{combo['llm']}"

    config = LanguageModelSAERunnerConfig(
        # SAE config
        sae=sae_config,
        # Model config
        model_name=combo["model_name"],
        model_class_name=combo["model_class_name"],
        hook_name=combo["hook_name"],
        # Dataset config
        dataset_path=combo["dataset_path"],
        is_dataset_tokenized=combo["is_dataset_tokenized"],
        streaming=combo["streaming"],
        # Training parameters
        train_batch_size_tokens=training_config["train_batch_size_tokens"],
        lr=training_config["lr"],
        lr_warm_up_steps=training_config["lr_warm_up_steps"],
        lr_decay_steps=training_config["lr_decay_steps"],
        lr_scheduler_name=training_config["lr_scheduler_name"],
        adam_beta1=training_config["adam_beta1"],
        adam_beta2=training_config["adam_beta2"],
        # Activation store parameters
        context_size=training_config["context_size"],
        n_batches_in_buffer=training_config["n_batches_in_buffer"],
        store_batch_size_prompts=training_config["store_batch_size_prompts"],
        training_tokens=training_config["total_training_steps"]
        * training_config["train_batch_size_tokens"],
        use_cached_activations=False,
        cached_activations_path=None,
        # Feature resampling
        feature_sampling_window=training_config["feature_sampling_window"],
        dead_feature_window=training_config["dead_feature_window"],
        dead_feature_threshold=training_config["dead_feature_threshold"],
        # Evaluation
        n_eval_batches=training_config["n_eval_batches"],
        eval_batch_size_prompts=training_config["eval_batch_size_prompts"],
        # Checkpointing
        n_checkpoints=training_config["n_checkpoints"],
        checkpoint_path=str(output_dir) if training_config["checkpoint_path"] else None,
        save_final_checkpoint=training_config["save_final_checkpoint"],
        output_path=str(output_dir),
        # Logging
        logger=LoggingConfig(
            log_to_wandb=wandb_config["log_to_wandb"],
            wandb_project=wandb_project,
            wandb_log_frequency=wandb_config["wandb_log_frequency"],
            eval_every_n_wandb_logs=wandb_config["eval_every_n_wandb_logs"],
            run_name=run_name,
        ),
        # Device and compilation
        device=device,
        dtype=training_config["dtype"],
        autocast=training_config["autocast"],
        compile_llm=training_config["compile_llm"],
        compile_sae=training_config["compile_sae"],
        # Misc
        seed=42,
        prepend_bos=True,
    )

    return config
