"""Nonlinear encoder SAE with ResNet encoder — Gated variant (L1 sparsity)."""

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn
from typing_extensions import override

from sae_lens.saes.nonlinear_resnet_standard_sae import (
    _compute_resnet_layer_dims,
)
from sae_lens.saes.sae import (
    SAE,
    SAEConfig,
    TrainCoefficientConfig,
    TrainingSAE,
    TrainingSAEConfig,
    TrainStepInput,
)


@dataclass
class NonlinearResNetGatedSAEConfig(SAEConfig):
    """
    Config for NonlinearResNetGatedSAE.
    ResNet encoder drives the gating path; linear encoder drives magnitudes.
    """

    encoder_hidden_dim: int | None = None
    encoder_num_layers: int = 3
    encoder_layer_dims: list[int] | None = None
    encoder_dropout: float = 0.0
    encoder_layer_norm: bool = True
    encoder_activation: str = "relu"

    @override
    @classmethod
    def architecture(cls) -> str:
        return "nonlinear_resnet_gated"


class NonlinearResNetGatedSAE(SAE[NonlinearResNetGatedSAEConfig]):
    """ResNet encoder for gating + linear magnitude encoder (inference)."""

    def __init__(
        self, cfg: NonlinearResNetGatedSAEConfig, use_error_term: bool = False
    ):
        super().__init__(cfg, use_error_term)
        if cfg.encoder_hidden_dim is None:
            cfg.encoder_hidden_dim = 2 * cfg.d_in
        self.b_enc = None
        self.dropout = (
            nn.Dropout(cfg.encoder_dropout)
            if cfg.encoder_dropout > 0
            else nn.Identity()
        )

    @override
    def initialize_weights(self) -> None:
        self.b_dec = nn.Parameter(
            torch.zeros(self.cfg.d_in, dtype=self.dtype, device=self.device)
        )
        w_dec_data = torch.empty(
            self.cfg.d_sae, self.cfg.d_in, dtype=self.dtype, device=self.device
        )
        nn.init.kaiming_uniform_(w_dec_data)
        self.W_dec = nn.Parameter(w_dec_data)
        _init_weights_resnet_gated(self)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        sae_in = self.process_sae_in(x)
        gating_pre = self.hook_sae_acts_pre(_resnet_gate_forward(self, sae_in))
        active_features = (gating_pre > 0).to(self.dtype)
        magnitude_pre = self.hook_sae_acts_pre(
            sae_in @ (self.W_enc * self.r_mag.exp()) + self.b_mag
        )
        feature_magnitudes = self.activation_fn(magnitude_pre)
        return self.hook_sae_acts_post(active_features * feature_magnitudes)

    def decode(self, feature_acts: torch.Tensor) -> torch.Tensor:
        sae_out_pre = feature_acts @ self.W_dec + self.b_dec
        sae_out_pre = self.hook_sae_recons(sae_out_pre)
        sae_out_pre = self.run_time_activation_norm_fn_out(sae_out_pre)
        return self.reshape_fn_out(sae_out_pre, self.d_head)


@dataclass
class NonlinearResNetGatedTrainingSAEConfig(TrainingSAEConfig):
    """Training config for NonlinearResNetGatedTrainingSAE."""

    l1_coefficient: float = 1.0
    l1_warm_up_steps: int = 0
    encoder_hidden_dim: int | None = None
    encoder_num_layers: int = 3
    encoder_layer_dims: list[int] | None = None
    encoder_dropout: float = 0.0
    encoder_layer_norm: bool = True
    encoder_activation: str = "relu"

    @override
    @classmethod
    def architecture(cls) -> str:
        return "nonlinear_resnet_gated"


class NonlinearResNetGatedTrainingSAE(
    TrainingSAE[NonlinearResNetGatedTrainingSAEConfig]
):
    """ResNet gated SAE (training)."""

    def __init__(
        self, cfg: NonlinearResNetGatedTrainingSAEConfig, use_error_term: bool = False
    ):
        if use_error_term:
            raise ValueError("NonlinearResNetGatedSAE does not support use_error_term.")
        super().__init__(cfg, use_error_term)
        if cfg.encoder_hidden_dim is None:
            cfg.encoder_hidden_dim = 2 * cfg.d_in
        self.dropout = (
            nn.Dropout(cfg.encoder_dropout)
            if cfg.encoder_dropout > 0
            else nn.Identity()
        )

    def initialize_weights(self) -> None:
        self.b_dec = nn.Parameter(
            torch.zeros(self.cfg.d_in, dtype=self.dtype, device=self.device)
        )
        w_dec_data = torch.empty(
            self.cfg.d_sae, self.cfg.d_in, dtype=self.dtype, device=self.device
        )
        nn.init.kaiming_uniform_(w_dec_data)
        self.W_dec = nn.Parameter(w_dec_data)
        _init_weights_resnet_gated(self)

    @override
    def get_coefficients(self) -> dict[str, float | TrainCoefficientConfig]:
        return {
            "l1": TrainCoefficientConfig(
                value=self.cfg.l1_coefficient,
                warm_up_steps=self.cfg.l1_warm_up_steps,
            ),
        }

    def encode_with_hidden_pre(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sae_in = self.process_sae_in(x)
        gating_pre = _resnet_gate_forward(self, sae_in)
        active_features = (gating_pre > 0).to(self.dtype)
        magnitude_pre = self.hook_sae_acts_pre(
            sae_in @ (self.W_enc * self.r_mag.exp()) + self.b_mag
        )
        feature_magnitudes = self.activation_fn(magnitude_pre)
        feature_acts = self.hook_sae_acts_post(active_features * feature_magnitudes)
        return feature_acts, magnitude_pre

    def calculate_aux_loss(
        self,
        step_input: TrainStepInput,
        feature_acts: torch.Tensor,
        hidden_pre: torch.Tensor,
        sae_out: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        sae_in_centered = step_input.sae_in - (
            self.b_dec * self.cfg.apply_b_dec_to_input
        )
        pi_gate = _resnet_gate_forward(self, sae_in_centered)
        pi_gate_act = torch.relu(pi_gate)

        l1_loss = (
            step_input.coefficients["l1"]
            * torch.sum(pi_gate_act * self.W_dec.norm(dim=1), dim=-1).mean()
        )
        via_gate_reconstruction = pi_gate_act @ self.W_dec + self.b_dec
        aux_recon_loss = (
            (via_gate_reconstruction - step_input.sae_in).pow(2).sum(dim=-1).mean()
        )
        return {"l1_loss": l1_loss, "auxiliary_reconstruction_loss": aux_recon_loss}

    @override
    def fold_activation_norm_scaling_factor(self, scaling_factor: float):
        getattr(self, "W_gate_1").data *= scaling_factor  # type: ignore
        self.W_gate_skip.data *= scaling_factor  # type: ignore
        self.W_dec.data /= scaling_factor  # type: ignore
        self.b_dec.data /= scaling_factor  # type: ignore
        self.cfg.normalize_activations = "none"

    def log_histograms(self) -> dict[str, NDArray[np.generic]]:
        histograms = {**super().log_histograms()}
        num_layers = self.cfg.encoder_num_layers
        for i in range(1, num_layers + 1):
            b_gate = getattr(self, f"b_gate_{i}")
            histograms[f"weights/b_gate_{i}"] = b_gate.detach().float().cpu().numpy()
        histograms["weights/b_mag"] = self.b_mag.detach().float().cpu().numpy()
        return histograms

    @torch.no_grad()
    def fold_W_dec_norm(self):
        W_dec_norms = self.W_dec.norm(dim=-1).clamp(min=1e-8).unsqueeze(1)
        self.W_dec.data = self.W_dec.data / W_dec_norms
        self.W_enc.data = self.W_enc.data * W_dec_norms.T
        num_layers = self.cfg.encoder_num_layers
        getattr(self, f"W_gate_{num_layers}").data *= W_dec_norms.T
        getattr(self, f"b_gate_{num_layers}").data *= W_dec_norms.squeeze()
        self.W_gate_skip.data *= W_dec_norms.T
        self.b_gate_skip.data *= W_dec_norms.squeeze()
        self.b_mag.data *= W_dec_norms.squeeze()


# ---------------------------------------------------------------------------
# Gated-specific init and forward helpers
# ---------------------------------------------------------------------------


def _init_weights_resnet_gated(sae: "SAE | TrainingSAE") -> None:  # type: ignore[type-arg]
    """Initialize two-path ResNet gating path weights + linear magnitude path.

    Gating path 1 (MLP): d_in → h1 → ... → d_sae  (GELU hidden, linear final)
    Gating path 2 (skip): d_in → d_sae  (W_gate_skip, normal kaiming)
    Gate pre-activation = MLP_output + W_gate_skip @ input + b_gate_skip
    """
    d_in = sae.cfg.d_in
    d_sae = sae.cfg.d_sae
    num_layers = sae.cfg.encoder_num_layers
    encoder_layer_dims = getattr(sae.cfg, "encoder_layer_dims", None)

    layer_dims, eff_layers = _compute_resnet_layer_dims(
        d_in, d_sae, num_layers, encoder_layer_dims
    )
    if sae.cfg.encoder_num_layers != eff_layers:
        sae.cfg.encoder_num_layers = eff_layers

    # Gating MLP layers — scale small so linear skip dominates at init
    for i in range(eff_layers):
        idx = i + 1
        dim_in = layer_dims[i]
        dim_out = layer_dims[i + 1]

        w_gate = torch.empty(dim_in, dim_out, dtype=sae.dtype, device=sae.device)
        nn.init.kaiming_uniform_(w_gate, a=0.0)
        w_gate = w_gate * 0.1
        setattr(sae, f"W_gate_{idx}", nn.Parameter(w_gate))
        b_gate = torch.zeros(dim_out, dtype=sae.dtype, device=sae.device)
        setattr(sae, f"b_gate_{idx}", nn.Parameter(b_gate))

    # Optional LayerNorm after each hidden layer (not the final layer)
    if getattr(sae.cfg, "encoder_layer_norm", False):
        for i in range(eff_layers - 1):
            idx = i + 1
            dim_out = layer_dims[i + 1]
            setattr(
                sae,
                f"ln_gate_{idx}",
                nn.LayerNorm(dim_out, dtype=sae.dtype, device=sae.device),
            )

    # Linear skip for gating path: d_in → d_sae
    w_gate_skip = torch.empty(d_in, d_sae, dtype=sae.dtype, device=sae.device)
    nn.init.kaiming_uniform_(w_gate_skip, a=0.0)
    sae.W_gate_skip = nn.Parameter(w_gate_skip)
    sae.b_gate_skip = nn.Parameter(
        torch.zeros(d_sae, dtype=sae.dtype, device=sae.device)
    )

    # Magnitude path: linear encoder (weight-tied init from W_dec)
    sae.W_enc = nn.Parameter(sae.W_dec.data.T.clone().detach().contiguous())
    sae.r_mag = nn.Parameter(torch.zeros(d_sae, dtype=sae.dtype, device=sae.device))
    sae.b_mag = nn.Parameter(torch.zeros(d_sae, dtype=sae.dtype, device=sae.device))


def _resnet_gate_forward(
    sae: "SAE | TrainingSAE", sae_in: torch.Tensor
) -> torch.Tensor:  # type: ignore[type-arg]
    """Two-path ResNet forward for the gating path. Returns pre-activation (before gate threshold)."""
    num_layers = sae.cfg.encoder_num_layers
    h = sae_in

    # MLP hidden layers with activation (+ optional LayerNorm)
    use_ln = getattr(sae.cfg, "encoder_layer_norm", False)
    act_fn = (
        torch.nn.functional.relu
        if getattr(sae.cfg, "encoder_activation", "gelu") == "relu"
        else torch.nn.functional.gelu
    )
    for i in range(num_layers - 1):
        idx = i + 1
        W = getattr(sae, f"W_gate_{idx}")
        b = getattr(sae, f"b_gate_{idx}")
        h = act_fn(h @ W + b)
        if use_ln:
            h = getattr(sae, f"ln_gate_{idx}")(h)
        if hasattr(sae, "dropout"):
            h = sae.dropout(h)

    # Final MLP layer: linear transform to d_sae
    final_idx = num_layers
    mlp_out = h @ getattr(sae, f"W_gate_{final_idx}") + getattr(
        sae, f"b_gate_{final_idx}"
    )

    # Linear skip: direct input → d_sae
    skip_out = sae_in @ sae.W_gate_skip + sae.b_gate_skip

    return mlp_out + skip_out
