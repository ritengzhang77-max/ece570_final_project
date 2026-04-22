"""Recompute E2 final_metrics (after load_clip_sae fix) and build comparison table."""

import json
import sys
from pathlib import Path

_THIS = Path(__file__).resolve()
_ST_DIR = _THIS.parent.parent
_WORKSPACE = _ST_DIR.parent
_VLM_DIR = _WORKSPACE / "sae-for-vlm-main"
for _p in [str(_ST_DIR), str(_VLM_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
from clip_runs.clip_config import CLIP, PATHS, compute_and_save_final_metrics
from datasets.activations import ActivationsDataset

DEVICE = "cuda:0"
VAL_ACTS_DIR = (
    Path(PATHS["acts_base"]) / "activations" / f"layer_{CLIP['layer']}" / "val"
)

E2_ROOT = Path(
    "/data/gavin/sae_aiu_post/training_results/clip/resnet_e2_gate/2layer_4k/checkpoints"
)
E1_ROOT = Path(
    "/data/gavin/sae_aiu_post/training_results/clip/resnet_e1_warmstart/2layer_4k/checkpoints"
)
RESNET_BASE = Path(
    "/data/gavin/sae_aiu_post/training_results/clip/resnet/2layer_4k/checkpoints"
)
LINEAR_BASE = Path(
    "/data/gavin/sae_aiu_post/training_results/clip/linear/4k/checkpoints"
)


def load_metrics(p: Path) -> dict | None:
    fm = p / "final_metrics.json"
    if not fm.exists():
        return None
    return json.loads(fm.read_text())


def main():
    # 1) Recompute E1 + E2 metrics
    print("=== Recomputing E1 + E2 metrics ===")
    val_ds = ActivationsDataset(str(VAL_ACTS_DIR), device="cpu")
    val_acts = torch.stack([val_ds[i] for i in range(len(val_ds))])
    print(f"  val_acts: {val_acts.shape}")

    for run_dir in sorted(list(E1_ROOT.iterdir()) + list(E2_ROOT.iterdir())):
        if not run_dir.is_dir():
            continue
        print(f"  [{run_dir.name}]")
        m = compute_and_save_final_metrics(run_dir, val_acts, DEVICE)
        if m is not None:
            l0 = m.get("l0")
            ev = m.get("frac_variance_explained")
            mse = m.get("mse")
            dd = m.get("dead_features")
            print(
                f"    L0={'NA' if l0 is None else f'{l0:.2f}'} "
                f"EV={'NA' if ev is None else f'{ev:.4f}'} "
                f"MSE={'NA' if mse is None else f'{mse:.4f}'} dead={dd}"
            )

    # 2) Build comparison table
    print("\n=== Comparison: E1/E2 vs resnet baseline vs linear baseline ===")
    keys = [
        # (label, e1_name, e2_name, resnet_base_name, linear_base_name)
        (
            "top_k k=10",
            "e1_ws_top_k_L23_2layer_4k_k10",
            "e2_gate_top_k_L23_2layer_4k_k10",
            "resnet_top_k_L23_2layer_4k_k10",
            "top_k_L23_4k_k10",
        ),
        (
            "top_k k=20",
            "e1_ws_top_k_L23_2layer_4k_k20",
            "e2_gate_top_k_L23_2layer_4k_k20",
            "resnet_top_k_L23_2layer_4k_k20",
            "top_k_L23_4k_k20",
        ),
        (
            "top_k k=50",
            "e1_ws_top_k_L23_2layer_4k_k50",
            "e2_gate_top_k_L23_2layer_4k_k50",
            "resnet_top_k_L23_2layer_4k_k50",
            "top_k_L23_4k_k50",
        ),
        (
            "std l1=0.01",
            "e1_ws_standard_L23_2layer_4k_l1_penalty0.01",
            "e2_gate_standard_L23_2layer_4k_l1_penalty0.01",
            "resnet_standard_L23_2layer_4k_l1_penalty0.01",
            "standard_L23_4k_l1_penalty0.01",
        ),
        (
            "std l1=0.05",
            "e1_ws_standard_L23_2layer_4k_l1_penalty0.05",
            "e2_gate_standard_L23_2layer_4k_l1_penalty0.05",
            "resnet_standard_L23_2layer_4k_l1_penalty0.05",
            "standard_L23_4k_l1_penalty0.05",
        ),
        (
            "std l1=0.1",
            "e1_ws_standard_L23_2layer_4k_l1_penalty0.1",
            "e2_gate_standard_L23_2layer_4k_l1_penalty0.1",
            "resnet_standard_L23_2layer_4k_l1_penalty0.1",
            "standard_L23_4k_l1_penalty0.1",
        ),
        (
            "mat_topk k=10",
            "e1_ws_matryoshka_topk_L23_2layer_4k_k10",
            "e2_gate_matryoshka_topk_L23_2layer_4k_k10",
            "resnet_matryoshka_topk_L23_2layer_4k_k10",
            "matryoshka_topk_L23_4k_k10",
        ),
        (
            "mat_topk k=20",
            "e1_ws_matryoshka_topk_L23_2layer_4k_k20",
            "e2_gate_matryoshka_topk_L23_2layer_4k_k20",
            "resnet_matryoshka_topk_L23_2layer_4k_k20",
            "matryoshka_topk_L23_4k_k20",
        ),
        (
            "mat_topk k=50",
            "e1_ws_matryoshka_topk_L23_2layer_4k_k50",
            "e2_gate_matryoshka_topk_L23_2layer_4k_k50",
            "resnet_matryoshka_topk_L23_2layer_4k_k50",
            "matryoshka_topk_L23_4k_k50",
        ),
    ]

    def fmt(m):
        if m is None:
            return "   --     --     --"
        ev = m.get("explained_variance", m.get("frac_variance_explained"))
        l0 = m.get("l0")
        mse = m.get("mse_loss", m.get("mse"))
        ev_s = "  NA " if ev is None else f"{ev:.3f}"
        l0_s = "  NA  " if l0 is None else f"{l0:6.2f}"
        mse_s = "  NA  " if mse is None else f"{mse:.4f}"
        return f"EV={ev_s} L0={l0_s} MSE={mse_s}"

    hdr = f"{'config':<18} | {'linear':<28} | {'resnet':<28} | {'E1 warmstart':<28} | {'E2 gate':<28}"
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for label, e1n, e2n, rn, ln in keys:
        m_lin = load_metrics(LINEAR_BASE / ln)
        m_res = load_metrics(RESNET_BASE / rn)
        m_e1 = load_metrics(E1_ROOT / e1n)
        m_e2 = load_metrics(E2_ROOT / e2n)
        print(
            f"{label:<18} | {fmt(m_lin):<28} | {fmt(m_res):<28} | {fmt(m_e1):<28} | {fmt(m_e2):<28}"
        )
        rows.append(
            {"config": label, "linear": m_lin, "resnet": m_res, "e1": m_e1, "e2": m_e2}
        )

    out_json = Path(
        "/data/gavin/sae_aiu_post/training_results/clip/e1_e2_comparison.json"
    )
    out_json.write_text(json.dumps(rows, indent=2))
    print(f"\nSaved comparison: {out_json}")


if __name__ == "__main__":
    main()
