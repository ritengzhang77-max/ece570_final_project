"""
Measure local boundary curvature of SAE encoders.

For each SAE, we sample activations x from the cache and compute a directional
second-derivative via symmetric finite differences:

    curvature(x, u) = || z(x + eps*u) + z(x - eps*u) - 2 * z(x) || / eps^2

For a linear encoder (pre-sparsity linear in x), this is exactly 0 in the
interior of the activation region and picks up only small contributions from
the sparsity function's kinks (ReLU/TopK boundary crossings). For a ResNet
encoder with GELU nonlinearities, this quantity is systematically nonzero.

Output (per checkpoint): boundary_curvature.json
    {
      "curvature_mean":  scalar (mean |2nd-diff| over inputs, directions, features),
      "curvature_p50":   median,
      "curvature_p95":   95th percentile,
      "n_inputs":        number of x samples,
      "n_directions":    K,
      "eps":             step size,
    }

Runs on GPT-2 SAEs using the shared activation cache.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

_EVAL_DIR = Path(__file__).resolve().parent.parent
_PROJECT = _EVAL_DIR.parent
for p in (str(_PROJECT), str(_EVAL_DIR), str(_PROJECT / "SAELens-main")):
    if p not in sys.path:
        sys.path.insert(0, p)

from evaluation.metrics.shared import (  # noqa: E402
    discover_checkpoints,
    is_metric_done,
    load_sae_for_eval,
    save_metric,
)

GPT2_CACHE = "/data/gavin/sae_aiu_post/core_eval_cache/gpt2_layer6_mlp_out_50k_v1.pt"


def load_activations(
    cache_path: str, n: int, device: str, seed: int = 0
) -> torch.Tensor:
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    if isinstance(cache, dict):
        for k in ("x", "activations", "acts"):
            if k in cache:
                x = cache[k]
                break
        else:
            raise KeyError(f"no activation tensor in cache keys: {list(cache.keys())}")
    else:
        x = cache
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(x.shape[0], generator=g)[:n]
    return x[idx].to(device=device, dtype=torch.float32)


@torch.no_grad()
def directional_curvature(
    sae, x: torch.Tensor, n_directions: int, eps: float, seed: int
) -> torch.Tensor:
    """Second-directional-derivative proxy per input, averaged over directions.

    Returns a (n_inputs,) tensor of mean |2nd diff| / eps^2.
    """
    g = torch.Generator(device=x.device).manual_seed(seed)
    n, d = x.shape
    z0 = sae.encode(x)  # (n, d_sae)
    vals = torch.zeros(n, device=x.device)
    for _ in range(n_directions):
        u = torch.randn(d, device=x.device, dtype=x.dtype, generator=g)
        u = u / u.norm()
        # Scale eps by per-input norm so perturbations are relative
        scales = x.norm(dim=1, keepdim=True) * eps  # (n, 1)
        dx = scales * u.unsqueeze(0)  # (n, d)
        z_p = sae.encode(x + dx)
        z_m = sae.encode(x - dx)
        # Per-input, per-feature 2nd-order finite difference
        second = (z_p + z_m - 2 * z0) / (scales**2)  # (n, d_sae)
        vals += second.abs().mean(dim=1)
    vals /= n_directions
    return vals.cpu()


def run_one(
    ckpt_dir: Path,
    device: str,
    activations: torch.Tensor,
    n_directions: int,
    eps: float,
    seed: int,
    skip_existing: bool,
) -> bool:
    if skip_existing and is_metric_done(ckpt_dir, "boundary_curvature"):
        return False
    t0 = time.time()
    try:
        sae, meta = load_sae_for_eval(ckpt_dir, device=device)
    except Exception as e:
        print(f"  [skip] load failed: {e}")
        return False
    sae.eval()

    # move x to same device/dtype as sae encoder
    x = activations.to(device=device)
    try:
        curv = directional_curvature(
            sae, x, n_directions=n_directions, eps=eps, seed=seed
        )
    except Exception as e:
        print(f"  [skip] forward failed: {e}")
        return False

    out = {
        "curvature_mean": float(curv.mean().item()),
        "curvature_p50": float(curv.median().item()),
        "curvature_p95": float(curv.quantile(0.95).item()),
        "n_inputs": int(x.shape[0]),
        "n_directions": int(n_directions),
        "eps": float(eps),
        "architecture": meta.get("architecture", ""),
        "elapsed_s": round(time.time() - t0, 2),
    }
    save_metric(ckpt_dir, "boundary_curvature", out)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--base-dir",
        required=True,
        help="e.g. /data/gavin/sae_aiu_post/training_results/gpt2/linear",
    )
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-inputs", type=int, default=256)
    ap.add_argument("--n-directions", type=int, default=16)
    ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default=GPT2_CACHE)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    ckpts = discover_checkpoints(Path(args.base_dir))
    print(f"Discovered {len(ckpts)} checkpoints under {args.base_dir}")

    x = load_activations(
        args.cache, n=args.n_inputs, device=args.device, seed=args.seed
    )
    print(f"Loaded {x.shape[0]} activations (d={x.shape[1]}) on {args.device}")

    done = 0
    for i, c in enumerate(ckpts, 1):
        print(f"[{i}/{len(ckpts)}] {c['combo_id']}")
        if run_one(
            c["path"],
            args.device,
            x,
            n_directions=args.n_directions,
            eps=args.eps,
            seed=args.seed,
            skip_existing=not args.overwrite,
        ):
            done += 1
    print(f"Wrote boundary_curvature.json for {done} checkpoints")


if __name__ == "__main__":
    main()
