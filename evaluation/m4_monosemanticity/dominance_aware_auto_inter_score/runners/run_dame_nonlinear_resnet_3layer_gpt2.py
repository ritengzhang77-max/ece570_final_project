#!/usr/bin/env python3
"""
Run DAME evaluation on nonlinear ResNet GPT-2 3-layer SAE checkpoints.

SAEs from: /data/gavin/sae_aiu_post/training_results/gpt2/resnet/3layer_*/
Output:    /data/gavin/sae_aiu_post/dame/nonlinear_resnet_3layer_gpt2/

80 runs: 3layer_4k (40) + 3layer_8k (40)
  Archs: standard, gated, jumprelu, topk (4 × 10 sparsity = 40/width)
50 features per quantile (200 total per SAE)

Usage:
    python run_dame_nonlinear_resnet_3layer_gpt2.py [--device cuda:2] [--skip-existing]
"""

import argparse
import asyncio
import gc
import json
import logging
import os
import re
import sys
import sys as sys_module
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ["HF_HOME"] = "/data/gavin/.cache/huggingface"
os.environ["HF_DATASETS_CACHE"] = "/data/gavin/.cache/huggingface/datasets"
os.environ["TRANSFORMERS_CACHE"] = "/data/gavin/.cache/huggingface/transformers"
Path("/data/gavin/.cache/huggingface").mkdir(parents=True, exist_ok=True)
Path("/data/gavin/.cache/huggingface/datasets").mkdir(parents=True, exist_ok=True)
Path("/data/gavin/.cache/huggingface/transformers").mkdir(parents=True, exist_ok=True)

project_root = Path(__file__).parent.parent.parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "benchmark_training"))
sys.path.insert(0, str(project_root / "SAELens-main"))
dame_dir = Path(__file__).parent.parent
sys.path.insert(0, str(dame_dir))

from transformer_lens import HookedTransformer
from sae_lens.training.activations_store import ActivationsStore
from sae_lens.config import LanguageModelSAERunnerConfig
from sae_lens.saes.standard_sae import StandardTrainingSAEConfig
from core import (
    ActivationCollector,
    CollectionConfig,
    ExplanationGenerator,
    TokenBasedEvaluator,
    SentenceBasedEvaluator,
)
from core.visualization import create_dame_metric_plots
from tqdm import tqdm

current_dir = Path(__file__).parent.parent
log_dir = current_dir / "log"
log_dir.mkdir(exist_ok=True)

OUTPUT_BASE_DIR = Path("/data/gavin/sae_aiu_post/dame/nonlinear_resnet_3layer_gpt2")
OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)

BENCHMARK_CONFIG = {
    "llm_name": "gpt2",
    "model_name": "gpt2",
    "layer": 6,
    "hook_name": "blocks.6.hook_mlp_out",
    "base_dir": Path("/data/gavin/sae_aiu_post/training_results/gpt2/resnet"),
}

N_FEATURES_PER_QUANTILE = 50
N_BATCHES_FAST_COUNT = 10
N_BATCHES_DISCOVERY = 50

# 3-layer settings: 3layer_4k (40 runs) + 3layer_8k (40 runs) = 80 total
RESNET_3LAYER_SETTINGS = ["3layer_4k", "3layer_8k"]


def _discover_3layer_combo_ids() -> List[str]:
    """Auto-discover all 3-layer combo IDs from checkpoint directories."""
    combo_ids = []
    for setting in RESNET_3LAYER_SETTINGS:
        ckpt_dir = BENCHMARK_CONFIG["base_dir"] / setting / "checkpoints"
        if ckpt_dir.exists():
            for d in sorted(ckpt_dir.iterdir()):
                if d.is_dir() and (d / "sae_weights.safetensors").exists():
                    combo_ids.append((setting, d.name))
    return combo_ids


def _load_resnet_sae(combo_id: str, base_dir: Path, setting: str, device: str):
    """Load ResNet SAE with encoder_num_layers and encoder_layer_dims from runner_cfg."""
    from sae_lens import SAE
    from sae_lens.loading.pretrained_sae_loaders import sae_lens_disk_loader

    sae_path = base_dir / setting / "checkpoints" / combo_id
    arch_overrides = {}
    runner_cfg_path = sae_path / "runner_cfg.json"
    if runner_cfg_path.exists():
        with open(runner_cfg_path) as f:
            rc = json.load(f)
        enc_num = rc.get("sae", {}).get("encoder_num_layers")
        enc_dims = rc.get("sae", {}).get("encoder_layer_dims")
        if enc_num is not None:
            arch_overrides["encoder_num_layers"] = enc_num
        if enc_dims is not None:
            arch_overrides["encoder_layer_dims"] = enc_dims

    def _converter(path, dev, cfg_overrides=None):
        merged = {**(cfg_overrides or {}), **arch_overrides}
        cfg_dict, state_dict = sae_lens_disk_loader(path, dev, cfg_overrides=merged)
        arch = cfg_dict.get("architecture", "")
        if "nonlinear_resnet_jumprelu" in arch and "log_threshold" in state_dict:
            state_dict["threshold"] = (
                torch.exp(state_dict["log_threshold"]).detach().contiguous()
            )
            del state_dict["log_threshold"]
        return cfg_dict, state_dict

    sae = SAE.load_from_disk(str(sae_path), device=device, converter=_converter)
    with open(sae_path / "cfg.json") as f:
        cfg_dict = json.load(f)
    meta = {
        "hook_name": cfg_dict.get("metadata", {}).get(
            "hook_name", "blocks.6.hook_mlp_out"
        ),
        "architecture": cfg_dict.get("architecture", "unknown"),
    }
    return sae, meta


def load_base_model(model_name: str, device: str):
    return HookedTransformer.from_pretrained(
        model_name,
        device=device,
        cache_dir="/data/gavin/.cache/huggingface/transformers",
    )


def setup_activations_store(model, sae, metadata, device: str, dataset_path: str):
    dummy_sae_cfg = StandardTrainingSAEConfig(
        d_in=sae.cfg.d_in,
        d_sae=sae.cfg.d_sae,
        device=device,
        dtype="float32",
    )
    cfg = LanguageModelSAERunnerConfig(
        sae=dummy_sae_cfg,
        model_name=metadata.get("model_name", BENCHMARK_CONFIG["model_name"]),
        hook_name=metadata.get("hook_name", BENCHMARK_CONFIG["hook_name"]),
        dataset_path=dataset_path,
        is_dataset_tokenized=True,
        streaming=True,
        train_batch_size_tokens=4096,
        context_size=16,
        n_batches_in_buffer=32,
        training_tokens=4096 * 100,
        store_batch_size_prompts=32,
        device=device,
        seed=42,
        dtype="float32",
    )
    return ActivationsStore.from_config(model, cfg)


def check_output_exists(combo_id: str, output_base_dir: Path) -> bool:
    model_family = "benchmark_gpt2"
    pattern = re.match(r"^(.+)_L6_(\d+k)_(.+)$", combo_id)
    if not pattern:
        return (output_base_dir / combo_id / "results.json").exists()
    arch, width, sparsity = pattern.group(1), pattern.group(2), pattern.group(3)
    return (
        output_base_dir / model_family / width / arch / sparsity / "results.json"
    ).exists()


def validate_sae_loaded_correctly(sae) -> None:
    has_encoder = (hasattr(sae, "W_enc") and sae.W_enc is not None) or hasattr(
        sae, "W_enc_1"
    )
    if not has_encoder:
        raise ValueError("SAE missing encoder weights")
    if not hasattr(sae, "W_dec") or sae.W_dec is None:
        raise ValueError("SAE missing W_dec")
    if torch.norm(sae.W_dec).item() < 0.1:
        raise ValueError("W_dec norm too small")


def convert_to_json_serializable(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {
            int(k) if isinstance(k, np.integer) else k: convert_to_json_serializable(v)
            for k, v in obj.items()
        }
    elif isinstance(obj, list):
        return [convert_to_json_serializable(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_to_json_serializable(item) for item in obj)
    return obj


def get_combinations() -> List[Dict]:
    return [
        {"combo_id": cid, "setting": setting}
        for setting, cid in _discover_3layer_combo_ids()
    ]


async def run_evaluation_for_sae(
    combo_id: str,
    setting: str,
    device: str,
    output_base_dir: Path,
    model_cache: Optional[Dict[str, Any]] = None,
) -> Dict:
    model_family = "benchmark_gpt2"
    pattern = re.match(r"^(.+)_L6_(\d+k)_(.+)$", combo_id)
    if not pattern:
        output_dir = output_base_dir / combo_id
    else:
        arch, width, sparsity = pattern.group(1), pattern.group(2), pattern.group(3)
        output_dir = output_base_dir / model_family / width / arch / sparsity

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(
        f"\n{'=' * 70}\nProcessing: {combo_id}\nOutput: {output_dir}\n{'=' * 70}"
    )
    sys_module.stdout.flush()
    start_time = datetime.now()

    try:
        logger.info("[1/8] Loading SAE (ResNet 3-layer)...")
        sae, sae_metadata = _load_resnet_sae(
            combo_id=combo_id,
            base_dir=BENCHMARK_CONFIG["base_dir"],
            setting=setting,
            device=device,
        )
        logger.info(f"✓ Loaded SAE: {sae.cfg.d_sae} features")
        validate_sae_loaded_correctly(sae)
        sae_metadata = sae_metadata or {}
        sae_metadata["model_name"] = BENCHMARK_CONFIG["model_name"]
        sae_metadata["hook_name"] = sae_metadata.get(
            "hook_name", BENCHMARK_CONFIG["hook_name"]
        )
        sae_metadata["layer"] = BENCHMARK_CONFIG["layer"]
        sae_metadata["combo_id"] = combo_id

        model_name = BENCHMARK_CONFIG["model_name"]
        model_cache = model_cache or {}
        if model_name not in model_cache or model_cache[model_name] is None:
            logger.info("[2/8] Loading model...")
            model = load_base_model(model_name=model_name, device=device)
            model_cache[model_name] = model
        else:
            model = model_cache[model_name]
            if next(model.parameters()).device.type == "cpu":
                model = model.to(device)
                model_cache[model_name] = model

        logger.info("[3/8] Setting up activation store...")
        store = setup_activations_store(
            model, sae, sae_metadata, device, "NeelNanda/pile-10k"
        )

        sae_architecture = getattr(sae.cfg, "architecture", "standard")
        if callable(sae_architecture):
            sae_architecture = sae_architecture()
        use_absolute_value = "topk" in str(sae_architecture).lower()

        logger.info("\n[4/8] Pass 0: Feature discovery...")
        temp_collector = ActivationCollector(
            model=model, sae=sae, store=store, device=device, config=CollectionConfig()
        )

        def progress_firing(batch_idx, total):
            if batch_idx % 25 == 0:
                logger.info(f"    Firing: {batch_idx}/{total}")

        active_features_firing, sequence_firing_counts, total_sequences_firing, _ = (
            temp_collector.fast_count_features(
                n_batches=N_BATCHES_DISCOVERY,
                use_absolute_value=use_absolute_value,
                min_firing_count=80,
                progress_callback=progress_firing,
            )
        )

        if hasattr(store, "reset_input_dataset"):
            store.reset_input_dataset()
            if hasattr(store, "iterable_sequences") and hasattr(
                store, "_iterate_tokenized_sequences"
            ):
                store.iterable_sequences = store._iterate_tokenized_sequences()

        def progress_dom(batch_idx, total):
            if batch_idx % 5 == 0 or batch_idx == total:
                logger.info(f"    Dominance: {batch_idx}/{total}")

        active_features_dom, _, dominance_scores, total_sequences_dom, _ = (
            temp_collector.fast_count_dominance(
                n_batches=N_BATCHES_FAST_COUNT,
                use_absolute_value=use_absolute_value,
                min_firing_count=0,
                progress_callback=progress_dom,
            )
        )

        active_features = [
            f for f in active_features_firing if sequence_firing_counts[f] >= 80
        ]
        total_sequences = total_sequences_firing

        logger.info("\n[5/8] Quantile sampling by dominance...")
        final_sampled_features, quantile_stats = (
            ActivationCollector.sample_features_by_dominance_quantiles(
                active_features=active_features,
                dominance_scores=dominance_scores,
                sequence_firing_counts=sequence_firing_counts,
                total_sequences=total_sequences,
                n_features_per_quantile=N_FEATURES_PER_QUANTILE,
                min_firing_count=80,
            )
        )

        logger.info("\n[6/8] Combined Pass: Collecting activations...")
        if hasattr(store, "reset_input_dataset"):
            store.reset_input_dataset()
            if hasattr(store, "iterable_sequences") and hasattr(
                store, "_iterate_tokenized_sequences"
            ):
                store.iterable_sequences = store._iterate_tokenized_sequences()

        feature_all_sequences_max = defaultdict(list)
        feature_all_sequences_sum = defaultdict(list)
        batch_tokens_cache = {}
        selected_features_set = set(final_sampled_features)

        for batch_idx in range(N_BATCHES_DISCOVERY):
            batch_tokens = store.get_batch_tokens()
            if batch_tokens is None:
                break
            batch_tokens_cache[batch_idx] = batch_tokens.clone()
            batch_size = batch_tokens.shape[0]
            with torch.no_grad():
                model_acts = store.get_activations(batch_tokens)
                seq_len = batch_tokens.shape[1]
                model_acts_flat = model_acts.reshape(-1, model_acts.shape[-1])
                if model_acts_flat.device != torch.device(device):
                    model_acts_flat = model_acts_flat.to(device)
                sae_acts_flat = sae.encode(model_acts_flat)
                sae_acts = sae_acts_flat.reshape(batch_size, seq_len, sae.cfg.d_sae)
                if use_absolute_value:
                    sae_acts = torch.abs(sae_acts)
                selected_features_list = list(selected_features_set)
                selected_features_tensor = torch.tensor(
                    selected_features_list, device=device, dtype=torch.long
                )
                selected_acts = sae_acts[:, :, selected_features_tensor]
                max_activations = selected_acts.max(dim=1)[0]
                max_token_indices = selected_acts.argmax(dim=1)
                sum_activations = selected_acts.sum(dim=1)
                max_acts_cpu = max_activations.cpu().numpy()
                max_tok_cpu = max_token_indices.cpu().numpy()
                sum_acts_cpu = sum_activations.cpu().numpy()
                for seq_idx in range(batch_size):
                    for feat_list_idx, feat_idx in enumerate(selected_features_list):
                        feature_all_sequences_max[feat_idx].append(
                            (
                                float(max_acts_cpu[seq_idx, feat_list_idx]),
                                float(sum_acts_cpu[seq_idx, feat_list_idx]),
                                batch_idx,
                                seq_idx,
                                int(max_tok_cpu[seq_idx, feat_list_idx]),
                            )
                        )
                        feature_all_sequences_sum[feat_idx].append(
                            (
                                float(sum_acts_cpu[seq_idx, feat_list_idx]),
                                float(max_acts_cpu[seq_idx, feat_list_idx]),
                                batch_idx,
                                seq_idx,
                                int(max_tok_cpu[seq_idx, feat_list_idx]),
                            )
                        )
                del model_acts, model_acts_flat, sae_acts_flat, sae_acts
            if (batch_idx + 1) % 25 == 0:
                logger.info(f"    Batch {batch_idx + 1}/{N_BATCHES_DISCOVERY}")
                gc.collect()
                if torch.cuda.is_available():
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass

        collection_config = CollectionConfig(
            sentence_size=16,
            n_batches=0,
            use_absolute_value=use_absolute_value,
            n_high_for_explanation=20,
            n_high_for_evaluation=40,
            n_low_for_contrast=20,
        )
        collector = ActivationCollector(
            model=model, sae=sae, store=store, device=device, config=collection_config
        )
        sequence_references, collection_stats = collector.bin_and_sample_sequences(
            feature_indices=final_sampled_features,
            all_sequences_max=feature_all_sequences_max,
            all_sequences_sum=feature_all_sequences_sum,
            n_explanation=20,
            n_evaluation=40,
            n_low=20,
            random_seed=42,
        )
        collection_stats_result = collector.collect_optimized(
            feature_indices=final_sampled_features,
            sequence_references=sequence_references,
            batch_tokens_cache=batch_tokens_cache,
            use_absolute_value=use_absolute_value,
        )
        del batch_tokens_cache
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        for feat_idx in collection_stats:
            if feat_idx in collection_stats_result:
                collection_stats[feat_idx].update(collection_stats_result[feat_idx])

        if model is not None:
            try:
                model = model.cpu()
                if model_name in model_cache:
                    model_cache[model_name] = model
            except Exception as e:
                logger.warning(f"Could not move model to CPU: {e}")
        if sae is not None:
            try:
                del sae
                sae = None
            except Exception as e:
                logger.warning(f"Could not delete SAE: {e}")
        if store is not None:
            try:
                del store
                store = None
            except Exception as e:
                logger.warning(f"Could not delete store: {e}")
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

        logger.info("\n[7/8] Explanation generation...")
        explanation_gen = ExplanationGenerator(
            model_name="mistralai/Mistral-7B-Instruct-v0.2",
            n_examples=20,
            include_low_contrast=False,
            provider="offline",
            device=device,
        )
        explanations, _ = await explanation_gen.generate_explanations_batch(
            collector, final_sampled_features
        )
        explanation_gen.cleanup()
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

        logger.info("\n[8/8] Multiple-choice evaluation...")
        token_evaluator = TokenBasedEvaluator(
            model_name="mistralai/Mistral-7B-Instruct-v0.2",
            max_questions=20,
            n_examples=20,
            n_distractors=2,
            provider="offline",
            device=device,
        )
        token_results = {}
        for feat_idx in tqdm(final_sampled_features, desc="Token MC"):
            if feat_idx not in explanations or explanations[feat_idx].get("error"):
                continue
            if not explanations[feat_idx].get("explanation"):
                continue
            exp_seq = explanations[feat_idx].get("explanation_sequence_ids", [])
            exp_set = set(exp_seq) if exp_seq else None
            token_result = await token_evaluator.evaluate_feature(
                feat_idx,
                explanations[feat_idx]["explanation"],
                collector.bin_A_sequences.get(feat_idx, []),
                collector.bin_B_sequences.get(feat_idx, []),
                collector.bin_C_sequences.get(feat_idx, []),
                exp_set,
            )
            token_results[feat_idx] = token_result
        token_evaluator.cleanup()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        sentence_evaluator = SentenceBasedEvaluator(
            model_name="mistralai/Mistral-7B-Instruct-v0.2",
            n_distractors=2,
            max_questions=20,
            n_examples=20,
            provider="offline",
            device=device,
        )
        sentence_results = {}
        for feat_idx in tqdm(final_sampled_features, desc="Sentence MC"):
            if feat_idx not in explanations or explanations[feat_idx].get("error"):
                continue
            if not explanations[feat_idx].get("explanation"):
                continue
            exp_seq = explanations[feat_idx].get("explanation_sequence_ids", [])
            exp_set = set(exp_seq) if exp_seq else None
            sentence_result = await sentence_evaluator.evaluate_feature(
                feat_idx,
                explanations[feat_idx]["explanation"],
                collector.bin_A_sum_sequences.get(feat_idx, []),
                collector.bin_B_sum_sequences.get(feat_idx, []),
                collector.bin_C_sum_sequences.get(feat_idx, []),
                exp_set,
            )
            sentence_results[feat_idx] = sentence_result

        summary_stats = {
            "token": {
                "perfect_ranking": [],
                "correlation": [],
                "pairwise": [],
                "rank_distance": [],
            },
            "sentence": {
                "perfect_ranking": [],
                "correlation": [],
                "pairwise": [],
                "rank_distance": [],
            },
        }
        for r in token_results.values():
            if not r.get("error"):
                for k, v in [
                    ("perfect_ranking", "perfect_ranking_acc"),
                    ("correlation", "mean_rank_correlation"),
                    ("pairwise", "mean_pairwise_acc"),
                    ("rank_distance", "mean_rank_distance"),
                ]:
                    if v in r:
                        summary_stats["token"][k].append(r[v])
        for r in sentence_results.values():
            if not r.get("error"):
                for k, v in [
                    ("perfect_ranking", "perfect_ranking_acc"),
                    ("correlation", "mean_rank_correlation"),
                    ("pairwise", "mean_pairwise_acc"),
                    ("rank_distance", "mean_rank_distance"),
                ]:
                    if v in r:
                        summary_stats["sentence"][k].append(r[v])
        token_means = {
            k: np.mean(v) if v else 0.0 for k, v in summary_stats["token"].items()
        }
        sentence_means = {
            k: np.mean(v) if v else 0.0 for k, v in summary_stats["sentence"].items()
        }

        feature_firing_frequencies = {}
        for feat_idx in final_sampled_features:
            fc = int(sequence_firing_counts[feat_idx])
            feature_firing_frequencies[int(feat_idx)] = {
                "firing_count": fc,
                "firing_percentage": (fc / total_sequences) * 100
                if total_sequences > 0
                else 0.0,
                "total_sequences": total_sequences,
            }

        results = {
            "quantile_stats": convert_to_json_serializable(quantile_stats),
            "explanations": {
                int(k): {"explanation": v.get("explanation"), "error": v.get("error")}
                for k, v in explanations.items()
            },
            "collection_stats": convert_to_json_serializable(collection_stats),
            "token_results": convert_to_json_serializable(token_results),
            "sentence_results": convert_to_json_serializable(sentence_results),
            "feature_firing_frequencies": convert_to_json_serializable(
                feature_firing_frequencies
            ),
            "summary": {
                "n_features_evaluated": len(token_results),
                "token_metrics": token_means,
                "sentence_metrics": sentence_means,
            },
            "metadata": {
                "combo_id": combo_id,
                "llm_name": BENCHMARK_CONFIG["llm_name"],
                "model_name": BENCHMARK_CONFIG["model_name"],
                "layer": BENCHMARK_CONFIG["layer"],
                "hook_name": BENCHMARK_CONFIG["hook_name"],
                "n_features_per_quantile": N_FEATURES_PER_QUANTILE,
                "total_sequences": total_sequences,
            },
        }
        with open(output_dir / "results.json", "w") as f:
            json.dump(results, f, indent=2)
        try:
            create_dame_metric_plots(
                results, final_sampled_features, quantile_stats, output_dir
            )
        except Exception as e:
            logger.warning(f"Failed to create DAME plots: {e}")

        try:
            del collector
        except NameError:
            pass
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

        elapsed = (datetime.now() - start_time).total_seconds()
        logger.info(f"\n✅ Completed in {elapsed / 60:.1f} minutes")
        return {
            "combo_id": combo_id,
            "status": "success",
            "elapsed_seconds": elapsed,
            "n_features_evaluated": len(token_results),
            "token_metrics": token_means,
            "sentence_metrics": sentence_means,
        }

    except Exception as e:
        error_msg = str(e)[:500]
        logger.error(f"❌ Failed: {error_msg}", exc_info=True)
        return {"combo_id": combo_id, "status": "failed", "error": error_msg}


async def run_all(device: str = None, skip_existing: bool = True):
    if device is None:
        device = "cuda:0"
    combinations = get_combinations()
    total = len(combinations)
    completed, skipped, failed = [], [], []
    model_cache = {}

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(
                log_dir
                / f"dame_resnet_3layer_gpt2_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
                mode="w",
            ),
            logging.StreamHandler(sys_module.stdout),
        ],
        force=True,
    )
    global logger
    logger = logging.getLogger(__name__)
    sys_module.stdout.reconfigure(line_buffering=True)

    logger.info(
        f"\n{'=' * 70}\nDAME RESNET 3-LAYER GPT-2 ({total} SAEs)\nDevice: {device}\nOutput: {OUTPUT_BASE_DIR}\n{'=' * 70}\n"
    )
    start_time = datetime.now()

    for i, combo in enumerate(combinations):
        combo_id = combo["combo_id"]
        setting = combo["setting"]
        logger.info(f"\n[{i + 1}/{total}] {combo_id} ({setting})")
        if skip_existing and check_output_exists(combo_id, OUTPUT_BASE_DIR):
            logger.info(f"⏭️  Skipping {combo_id} (output exists)")
            skipped.append({"combo_id": combo_id})
            continue
        result = await run_evaluation_for_sae(
            combo_id, setting, device, OUTPUT_BASE_DIR, model_cache
        )
        if result["status"] == "success":
            completed.append(result)
        else:
            failed.append(result)

    elapsed = (datetime.now() - start_time).total_seconds()
    logger.info(
        f"\n{'=' * 70}\nDONE: {len(completed)} completed, {len(skipped)} skipped, {len(failed)} failed\nTime: {elapsed / 60:.1f} min\n{'=' * 70}"
    )
    summary = {
        "total": total,
        "completed": len(completed),
        "skipped": len(skipped),
        "failed": len(failed),
        "elapsed_seconds": elapsed,
        "completed_details": completed,
        "failed_details": failed,
    }
    with open(OUTPUT_BASE_DIR / "batch_summary_resnet_3layer_gpt2.json", "w") as f:
        json.dump(summary, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument(
        "--no-skip-existing", dest="skip_existing", action="store_false"
    )
        json.dump(summary, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    args = parser.parse_args()
    asyncio.run(run_all(device=args.device, skip_existing=args.skip_existing))


if __name__ == "__main__":
    main()
