"""Check: does resnet 110k reconstruct well if we UNDO scale_biases and feed normalized x?"""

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
from dictionary_learning.training import get_norm_factor

DEVICE = "cuda:0"
VAL_ACTS_DIR = (
    Path(PATHS["acts_base"]) / "activations" / f"layer_{CLIP['layer']}" / "val"
)
val_ds = ActivationsDataset(str(VAL_ACTS_DIR), device="cpu")
x = torch.stack([val_ds[i] for i in range(1000)]).to(DEVICE)

# Estimate norm_factor on val (approx same as train)
nf = ((x**2).sum(-1).mean()).sqrt() / (x.shape[-1] ** 0.5)
print(f"nf (estimated): {nf.item():.4f}")

# Use training-time norm factor via the same helper used at training
TRAIN_ACTS_DIR = (
    Path(PATHS["acts_base"]) / "activations" / f"layer_{CLIP['layer']}" / "train"
)
train_ds = ActivationsDataset(str(TRAIN_ACTS_DIR), device=DEVICE)
from torch.utils.data import DataLoader

loader = DataLoader(train_ds, batch_size=1024, shuffle=False)


def _gen(ldr):
    for b in ldr:
        yield b


nf_train = get_norm_factor(_gen(loader), steps=100)
print(f"nf (train): {nf_train:.4f}")

configs = [
    (
        "linear 110k",
        "/data/gavin/sae_aiu_post/training_results/clip/linear/4k/checkpoints/top_k_L23_4k_k10",
    ),
    (
        "vanilla resnet 110k",
        "/data/gavin/sae_aiu_post/training_results/clip/resnet/2layer_4k/checkpoints/resnet_top_k_L23_2layer_4k_k10",
    ),
    (
        "E2 resnet 6k",
        "/data/gavin/sae_aiu_post/training_results/clip/resnet_e2_gate/2layer_4k/checkpoints/e2_gate_top_k_L23_2layer_4k_k10",
    ),
]

for label, path in configs:
    print(f"\n=== {label} ===")
    ae, _ = load_clip_sae(Path(path), DEVICE)
    encode_kwargs = {"use_threshold": False} if hasattr(ae, "threshold") else {}
    with torch.no_grad():
        # (a) Pass raw x as-is (what we've been doing)
        z = ae.encode(x, **encode_kwargs)
        recon = ae.decode(z)
        mse_raw = ((x - recon) ** 2).mean().item()
        print(f"  (a) raw x -> recon: MSE={mse_raw:.4f}")

        # (b) Undo scale_biases (bring model back to normalized-train-space), feed normalized x, then scale recon up
        # For resnet:
        if hasattr(ae, "W_skip"):
            ae.encoder_layers[0].weight.data *= nf_train
            ae.W_skip.data *= nf_train
            ae.decoder.weight.data /= nf_train
            ae.b_dec.data /= nf_train
            x_norm = x / nf_train
            z_n = ae.encode(x_norm, **encode_kwargs)
            recon_n = ae.decode(z_n)
            mse_norm = ((x_norm - recon_n) ** 2).mean().item()
            # Reconstruct raw from normalized
            recon_back_to_raw = recon_n * nf_train
            mse_back = ((x - recon_back_to_raw) ** 2).mean().item()
            print(
                f"  (b) undo scale_biases, normalized space: MSE_norm={mse_norm:.4f}  |  converted back: MSE_raw={mse_back:.4f}"
            )
            print(
                f"      z_n max={z_n.max().item():.3f}  mean_pos={z_n[z_n > 0].mean().item():.4f}"
            )

        # For linear:
        elif hasattr(ae, "encoder"):
            ae.encoder.bias.data /= nf_train
            ae.b_dec.data /= nf_train
            if hasattr(ae, "threshold") and ae.threshold >= 0:
                ae.threshold /= nf_train
            x_norm = x / nf_train
            z_n = ae.encode(x_norm, **encode_kwargs)
            recon_n = ae.decode(z_n)
            mse_norm = ((x_norm - recon_n) ** 2).mean().item()
            recon_back_to_raw = recon_n * nf_train
            mse_back = ((x - recon_back_to_raw) ** 2).mean().item()
            print(
                f"  (b) undo scale_biases, normalized space: MSE_norm={mse_norm:.4f}  |  converted back: MSE_raw={mse_back:.4f}"
            )
            print(
                f"      z_n max={z_n.max().item():.3f}  mean_pos={z_n[z_n > 0].mean().item():.4f}"
            )
