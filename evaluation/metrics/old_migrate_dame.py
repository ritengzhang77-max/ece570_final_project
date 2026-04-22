#!/usr/bin/env python3
"""
One-time migration: copy existing DAME results into checkpoint folders (Option A).

Copies results.json from the separate DAME output dirs into each SAE's checkpoint
folder as dame_results.json.

Usage:
    python migrate_dame.py                    # dry-run (show what would be copied)
    python migrate_dame.py --execute          # actually copy
"""

import argparse
import json
import re
import shutil
from pathlib import Path

RESULTS_ROOT = Path("/data/gavin/sae_aiu_post/training_results")

# Mapping: DAME output dir → (model, type) in training_results
DAME_DIRS = {
    "/data/gavin/sae_aiu_post/dame/nonlinear_resnet_2layer_gpt2": ("gpt2", "resnet"),
    "/data/gavin/sae_aiu_post/dame/nonlinear_resnet_3layer_gpt2": ("gpt2", "resnet"),
    "/data/gavin/sae_aiu_post/dame/linear_gpt2": ("gpt2", "linear"),
}


def find_checkpoint_for_combo(combo_id: str, model: str, sae_type: str) -> Path:
    """
    Given a combo_id, find its checkpoint folder in training_results.
    Searches all settings under the type dir.
    """
    type_dir = RESULTS_ROOT / model / sae_type
    if not type_dir.exists():
        return None
    for setting_dir in sorted(type_dir.iterdir()):
        if not setting_dir.is_dir():
            continue
        ckpt = setting_dir / "checkpoints" / combo_id
        if ckpt.exists():
            return ckpt
    return None


def discover_dame_results(dame_dir: Path):
    """
    Discover all results.json files in a DAME output directory.
    Handles both flat structure (combo_id/results.json)
    and nested structure (benchmark_gpt2/width/arch/sparsity/results.json).
    """
    dame_dir = Path(dame_dir)
    results = []

    for results_json in dame_dir.rglob("results.json"):
        # Skip the batch summary
        if "batch_summary" in results_json.name:
            continue

        # Try to extract combo_id from the results.json metadata
        try:
            with open(results_json) as f:
                data = json.load(f)
            combo_id = data.get("metadata", {}).get("combo_id")
            if combo_id:
                results.append((combo_id, results_json))
                continue
        except (json.JSONDecodeError, KeyError):
            pass

        # Fallback: use parent directory name as combo_id
        combo_id = results_json.parent.name
        if combo_id and combo_id != dame_dir.name:
            results.append((combo_id, results_json))

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Migrate DAME results into checkpoint folders"
    )
    parser.add_argument(
        "--execute", action="store_true", help="Actually copy files (default: dry-run)"
    )
    args = parser.parse_args()

    total_found = 0
    total_copied = 0
    total_skipped = 0
    total_missing = 0

    for dame_dir_str, (model, sae_type) in DAME_DIRS.items():
        dame_dir = Path(dame_dir_str)
        if not dame_dir.exists():
            print(f"  DAME dir not found: {dame_dir}")
            continue

        results = discover_dame_results(dame_dir)
        print(f"\n{'=' * 70}")
        print(f"DAME dir: {dame_dir}")
        print(f"Target: {model}/{sae_type}")
        print(f"Found: {len(results)} results.json files")
        print(f"{'=' * 70}")

        for combo_id, results_json in results:
            total_found += 1
            ckpt_dir = find_checkpoint_for_combo(combo_id, model, sae_type)

            if ckpt_dir is None:
                print(f"  MISSING checkpoint: {combo_id}")
                total_missing += 1
                continue

            dest = ckpt_dir / "dame_results.json"
            if dest.exists():
                print(f"  SKIP (exists): {combo_id}")
                total_skipped += 1
                continue

            if args.execute:
                shutil.copy2(results_json, dest)
                print(f"  COPIED: {combo_id}")
                total_copied += 1
            else:
                print(f"  WOULD COPY: {results_json.relative_to(dame_dir)} -> {dest}")
                total_copied += 1

    print(f"\n{'=' * 70}")
    action = "Copied" if args.execute else "Would copy"
    print(
        f"Summary: {total_found} found, {total_copied} {action.lower()}, {total_skipped} skipped, {total_missing} missing checkpoint"
    )
    if not args.execute:
        print("Run with --execute to actually copy files.")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
