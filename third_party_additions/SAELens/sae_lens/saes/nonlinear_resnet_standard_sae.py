"""Nonlinear encoder SAE with ResNet (skip-connection) encoder and L1 sparsity."""

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn
from typing_extensions import override

from sae_lens.saes.sae import (
    SAE,
    SAEConfig,
    TrainCoefficientConfig,
    TrainingSAE,
    TrainingSAEConfig,
    TrainStepInput,
)


@dataclass
class NonlinearResNetStandardSAEConfig(SAEConfig):
    """
    Config for NonlinearResNetStandardSAE.
    ResNet encoder: skip connections between hidden layers; linear decoder.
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
        return "nonlinear_resnet_standard"


class NonlinearResNetStandardSAE(SAE[NonlinearResNetStandardSAEConfig]):
    """ResNet encoder + ReLU sparsity (inference)."""

    def __init__(
        self, cfg: NonlinearResNetStandardSAEConfig, use_error_term: bool = False
    ):
        super().__init__(cfg, use_error_term)
        if cfg.encoder_hidden_dim is None:
            cfg.encoder_hidden_dim = 2 * cfg.d_in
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
        _init_weights_resnet(self)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        sae_in = self.process_sae_in(x)
        h = _resnet_forward(self, sae_in)
        hidden_pre = self.hook_sae_acts_pre(h)
        return self.hook_sae_acts_post(self.activation_fn(hidden_pre))

    def decode(self, feature_acts: torch.Tensor) -> torch.Tensor:
        sae_out_pre = feature_acts @ self.W_dec + self.b_dec
        sae_out_pre = self.hook_sae_recons(sae_out_pre)
        sae_out_pre = self.run_time_activation_norm_fn_out(sae_out_pre)
        return self.reshape_fn_out(sae_out_pre, self.d_head)


@dataclass
class NonlinearResNetStandardTrainingSAEConfig(TrainingSAEConfig):
    """Training config for NonlinearResNetStandardTrainingSAE."""

    l1_coefficient: float = 1.0
    lp_norm: float = 1.0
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
        return "nonlinear_resnet_standard"


class NonlinearResNetStandardTrainingSAE(
    TrainingSAE[NonlinearResNetStandardTrainingSAEConfig]
):
    """ResNet encoder + L1 sparsity (training)."""

    def __init__(
        self,
        cfg: NonlinearResNetStandardTrainingSAEConfig,
        use_error_term: bool = False,
    ):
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
        _init_weights_resnet(self)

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
        h = _resnet_forward(self, sae_in)
        hidden_pre = self.hook_sae_acts_pre(h)
        feature_acts = self.hook_sae_acts_post(self.activation_fn(hidden_pre))
        return feature_acts, hidden_pre

    def calculate_aux_loss(
        self,
        step_input: TrainStepInput,
        feature_acts: torch.Tensor,
        hidden_pre: torch.Tensor,
        sae_out: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        weighted_feature_acts = feature_acts * self.W_dec.norm(dim=1)
        sparsity = weighted_feature_acts.norm(p=self.cfg.lp_norm, dim=-1)
        l1_loss = (step_input.coefficients["l1"] * sparsity).mean()
        return {"l1_loss": l1_loss}

    @override
    def fold_activation_norm_scaling_factor(self, scaling_factor: float):
        getattr(self, "W_enc_1").data *= scaling_factor  # type: ignore
        self.W_skip.data *= scaling_factor  # type: ignore
        self.W_dec.data /= scaling_factor  # type: ignore
        self.b_dec.data /= scaling_factor  # type: ignore
        self.cfg.normalize_activations = "none"

    def log_histograms(self) -> dict[str, NDArray[np.generic]]:
        histograms = {**super().log_histograms()}
        num_layers = self.cfg.encoder_num_layers
        for i in range(1, num_layers + 1):
            b_enc = getattr(self, f"b_enc_{i}")
            histograms[f"weights/b_enc_{i}"] = b_enc.detach().float().cpu().numpy()
        return histograms


# ---------------------------------------------------------------------------
# Shared ResNet helpers (used by all four ResNet SAE variants)
# ---------------------------------------------------------------------------


def _compute_resnet_layer_dims(
    d_in: int,
    d_sae: int,
    num_layers: int,
    encoder_layer_dims: list[int] | None,
) -> tuple[list[int], int]:
    """Return (layer_dims, effective_num_layers).

    layer_dims[i] -> layer_dims[i+1] is the i-th linear transform.
    """
    if encoder_layer_dims is not None:
        dims = [d_in] + list(encoder_layer_dims) + [d_sae]
        return dims, len(dims) - 1

    # 2-layer: one hidden layer at 2 × d_in, then output
    if num_layers == 2:
        return [d_in, 2 * d_in, d_sae], 2

    # Sentinel 8 → 3 layers with 1.5/2 * d_sae
    if num_layers == 8:
        return [d_in, int(1.5 * d_sae), int(2 * d_sae), d_sae], 3

    if num_layers == 4:
        mults = [0.25, 0.5, 0.75]
        dims = [d_in] + [int(m * d_sae) for m in mults] + [d_sae]
        return dims, 4

    if num_layers == 5:
        mults = [2.5, 5.0, 10.0, 20.0]
        dims = [d_in] + [int(m * d_in) for m in mults] + [d_sae]
        return dims, 5

    if num_layers == 6:
        dims = (
            [d_in]
            + [int((1.0 + 0.5 * i) * d_in) for i in range(num_layers - 1)]
            + [d_sae]
        )
        return dims, 6

    # Default 3-layer schedule
    dims = [d_in, int(0.5 * d_sae), int((2 / 3) * d_sae), d_sae]
    return dims, 3


def _init_weights_resnet(sae: "SAE | TrainingSAE") -> None:  # type: ignore[type-arg]
    """Initialize two-path ResNet encoder weights.

    Path 1 (MLP): d_in → h1 → ... → h_{N-1} → d_sae  (GELU hidden, linear final)
    Path 2 (skip): d_in → d_sae  (W_skip: single linear projection)

    Pre-activation = MLP_output + W_skip @ input + b_skip

    MLP weights are scaled small at init so the linear skip dominates early training,
    ensuring features activate from the start (avoids L0=0 dead encoder).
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

    # MLP layers — scale weights small so linear skip dominates at initialization
    for i in range(eff_layers):
        idx = i + 1
        dim_in = layer_dims[i]
        dim_out = layer_dims[i + 1]

        w_data = torch.empty(dim_in, dim_out, dtype=sae.dtype, device=sae.device)
        nn.init.kaiming_uniform_(w_data, a=0.0)
        w_data = w_data * 0.1
        setattr(sae, f"W_enc_{idx}", nn.Parameter(w_data))

        b_data = torch.zeros(dim_out, dtype=sae.dtype, device=sae.device)
        setattr(sae, f"b_enc_{idx}", nn.Parameter(b_data))

    # Optional LayerNorm after each hidden layer (not the final layer)
    if getattr(sae.cfg, "encoder_layer_norm", False):
        for i in range(eff_layers - 1):
            idx = i + 1
            dim_out = layer_dims[i + 1]
            setattr(
                sae,
                f"ln_enc_{idx}",
                nn.LayerNorm(dim_out, dtype=sae.dtype, device=sae.device),
            )

    # Linear skip: d_in → d_sae (normal kaiming, acts like a standard linear SAE encoder at init)
    w_skip = torch.empty(d_in, d_sae, dtype=sae.dtype, device=sae.device)
    nn.init.kaiming_uniform_(w_skip, a=0.0)
    sae.W_skip = nn.Parameter(w_skip)
    sae.b_skip = nn.Parameter(torch.zeros(d_sae, dtype=sae.dtype, device=sae.device))


def _resnet_forward(sae: "SAE | TrainingSAE", sae_in: torch.Tensor) -> torch.Tensor:  # type: ignore[type-arg]
    """Two-path ResNet forward: MLP path + direct linear skip from input.

    Returns pre-activation (before sparsity function).
    """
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
        W = getattr(sae, f"W_enc_{idx}")
        b = getattr(sae, f"b_enc_{idx}")
        h = act_fn(h @ W + b)
        if use_ln:
            h = getattr(sae, f"ln_enc_{idx}")(h)
        if hasattr(sae, "dropout"):
            h = sae.dropout(h)

    # Final MLP layer: linear transform to d_sae (no activation here)
    final_idx = num_layers
    mlp_out = h @ getattr(sae, f"W_enc_{final_idx}") + getattr(
        sae, f"b_enc_{final_idx}"
    )

    # Linear skip: direct input → d_sae
    skip_out = sae_in @ sae.W_skip + sae.b_skip

    return mlp_out + skip_out
