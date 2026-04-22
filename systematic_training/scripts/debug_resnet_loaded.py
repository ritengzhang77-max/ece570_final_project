"""Debug: load vanilla resnet + E2 resnet + linear, compare weight magnitudes + encode/decode outputs."""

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
from clip_runs.clip_config import CLIP, PATHS, load_clip_sae
from datasets.activations import ActivationsDataset

DEVICE = "cuda:0"

VAL_ACTS_DIR = (
    Path(PATHS["acts_base"]) / "activations" / f"layer_{CLIP['layer']}" / "val"
)
val_ds = ActivationsDataset(str(VAL_ACTS_DIR), device="cpu")
x = torch.stack([val_ds[i] for i in range(1000)]).to(DEVICE)  # (1000, 1024)
print(f"x shape: {x.shape}, x mean sq norm = {(x**2).sum(-1).mean().item():.4f}")

configs = [
    (
        "linear",
        "/data/gavin/sae_aiu_post/training_results/clip/linear/4k/checkpoints/top_k_L23_4k_k10",
    ),
    (
        "vanilla resnet (110k steps)",
        "/data/gavin/sae_aiu_post/training_results/clip/resnet/2layer_4k/checkpoints/resnet_top_k_L23_2layer_4k_k10",
    ),
    (
        "E2 resnet (6k steps)",
        "/data/gavin/sae_aiu_post/training_results/clip/resnet_e2_gate/2layer_4k/checkpoints/e2_gate_top_k_L23_2layer_4k_k10",
    ),
]

for label, path in configs:
    print(f"\n=== {label} ===")
    ae, _ = load_clip_sae(Path(path), DEVICE)
    with torch.no_grad():
        # Encoder weight stats
        if hasattr(ae, "W_skip"):
            print(
                f"  W_skip shape={ae.W_skip.shape}  |W_skip|_fro={ae.W_skip.norm().item():.3f}  mean_abs={ae.W_skip.abs().mean().item():.5f}"
            )
        if hasattr(ae, "encoder_layers"):
            w0 = ae.encoder_layers[0].weight
            print(f"  enc0 shape={w0.shape}  mean_abs={w0.abs().mean().item():.5f}")
            w_last = ae.encoder_layers[-1].weight
            print(
                f"  enc_last shape={w_last.shape}  mean_abs={w_last.abs().mean().item():.5f}"
            )
        if hasattr(ae, "encoder"):
            print(
                f"  encoder.weight shape={ae.encoder.weight.shape}  mean_abs={ae.encoder.weight.abs().mean().item():.5f}"
            )
        # Decoder
        if hasattr(ae, "decoder"):
            print(
                f"  decoder.weight mean_abs={ae.decoder.weight.abs().mean().item():.5f}"
            )
        if hasattr(ae, "W_dec"):
            print(f"  W_dec mean_abs={ae.W_dec.abs().mean().item():.5f}")
        # b_dec
        if hasattr(ae, "b_dec"):
            print(
                f"  b_dec shape={ae.b_dec.shape}  mean_abs={ae.b_dec.abs().mean().item():.5f}"
            )
        if hasattr(ae, "alpha"):
            print(f"  alpha={ae.alpha.item():.5f}")

        # Encode
        encode_kwargs = {}
        if hasattr(ae, "threshold"):
            encode_kwargs["use_threshold"] = False
        z = ae.encode(x, **encode_kwargs)
        l0 = (z > 0).float().sum(-1).mean().item()
        z_max = z.max().item()
        z_mean_pos = z[z > 0].mean().item() if (z > 0).any() else 0
        print(f"  z: L0={l0:.2f}  max={z_max:.4f}  mean_pos={z_mean_pos:.4f}")
        x_recon = ae.decode(z)
        mse = ((x - x_recon) ** 2).mean().item()
        print(f"  x_recon mean_abs={x_recon.abs().mean().item():.5f}  MSE={mse:.4f}")
        # Bonus: what if we pre-normalize x?
        nf = ((x**2).sum(-1).mean()).sqrt() / (x.shape[-1] ** 0.5)  # unit mean sq norm
        x_norm = x / nf
        z_norm = ae.encode(x_norm, **encode_kwargs)
        x_recon_norm = ae.decode(z_norm) * nf
        mse_renorm = ((x - x_recon_norm) ** 2).mean().item()
        print(f"  If we pre-normalize x by nf={nf.item():.3f}: MSE={mse_renorm:.4f}")
