#!/usr/bin/env python3
"""Find which configs are missing from the matched pairs."""

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/home/gavin/sae_aiu_post")
sys.path.insert(0, "/home/gavin/sae_aiu_post/SAELens-main")

from evaluation.metrics.shared import discover_checkpoints
from evaluation.vis.comparison.compare_shared import (
    _config_key,
    base_arch,
    parse_combo_id,
)


def scan(base_dir, family):
    ckpts = discover_checkpoints(Path(base_dir))
    rows = []
    for c in ckpts:
        ms_path = c["path"] / "ms_score_llm.json"
        has_file = ms_path.exists()
        ms_val = None
        if has_file:
            with open(ms_path) as f:
                d = json.load(f)
            ms_val = d.get("summary", {}).get("best_window", {}).get("mean")
        p = parse_combo_id(c["combo_id"])
        rows.append(
            {
                "family": family,
                "combo_id": c["combo_id"],
                "config_key": _config_key(c["combo_id"]),
                "arch": base_arch(p["arch"]),
                "has_json": has_file,
                "ms": ms_val,
            }
        )
    return rows


lin = scan("/data/gavin/sae_aiu_post/training_results/gpt2/linear", "linear")
res = scan("/data/gavin/sae_aiu_post/training_results/gpt2/resnet", "resnet")
print(
    f"linear checkpoints: {len(lin)}  (with ms json: {sum(r['has_json'] for r in lin)}, with ms value: {sum(r['ms'] is not None for r in lin)})"
)
print(
    f"resnet checkpoints: {len(res)}  (with ms json: {sum(r['has_json'] for r in res)}, with ms value: {sum(r['ms'] is not None for r in res)})"
)

# which ones are missing the json file?
print("\n--- linear checkpoints missing ms_score_llm.json ---")
for r in lin:
    if not r["has_json"]:
        print(f"  {r['arch']:>20s}  {r['combo_id']}")

print("\n--- resnet checkpoints missing ms_score_llm.json ---")
for r in res:
    if not r["has_json"]:
        print(f"  {r['arch']:>20s}  {r['combo_id']}")

# which ones have json but ms value is None?
print("\n--- linear: has json but ms is None ---")
for r in lin:
    if r["has_json"] and r["ms"] is None:
        print(f"  {r['arch']:>20s}  {r['combo_id']}")
print("\n--- resnet: has json but ms is None ---")
for r in res:
    if r["has_json"] and r["ms"] is None:
        print(f"  {r['arch']:>20s}  {r['combo_id']}")

# now pair matching — find resnet keys with no linear match and vice versa
lin_keys = defaultdict(list)
for r in lin:
    if r["ms"] is not None:
        lin_keys[r["config_key"]].append(r)
res_keys = defaultdict(list)
for r in res:
    if r["ms"] is not None:
        res_keys[r["config_key"]].append(r)

print("\n--- resnet usable but no linear match (config_key mismatch) ---")
for k, rows in res_keys.items():
    if k not in lin_keys:
        for r in rows:
            print(f"  {r['arch']:>20s}  key={k}  combo={r['combo_id']}")

print("\n--- linear usable but no resnet match ---")
unmatched_lin_by_arch = defaultdict(int)
for k, rows in lin_keys.items():
    if k not in res_keys:
        for r in rows:
            unmatched_lin_by_arch[r["arch"]] += 1
            print(f"  {r['arch']:>20s}  key={k}  combo={r['combo_id']}")
print(f"\nunmatched linear summary: {dict(unmatched_lin_by_arch)}")
