"""Nonlinear encoder SAE with Gated activation (nonlinear gating, linear magnitude)."""

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn
from typing_extensions import override

from sae_lens.saes.nonlinear_standard_sae import _init_weights_nonlinear
from sae_lens.saes.sae import (
    SAE,
    SAEConfig,
    TrainCoefficientConfig,
    TrainingSAE,
    TrainingSAEConfig,
    TrainStepInput,
)


@dataclass
class NonlinearGatedSAEConfig(SAEConfig):
    """
    Configuration class for a NonlinearGatedSAE.
    Uses a nonlinear (multi-layer MLP) encoder for gating, linear encoder for magnitude.
    """

    encoder_hidden_dim: int | None = None  # If None, defaults to 2 * d_in
    encoder_num_layers: int = 3  # Number of encoder layers (default 3: d_in -> 0.5*d_sae -> 2/3*d_sae -> d_sae)
    encoder_layer_dims: list[int] | None = (
        None  # If set, use [d_in] + encoder_layer_dims + [d_sae]
    )
    encoder_dropout: float = 0.1  # Dropout probability for hidden layers
    encoder_layer_norm: bool = True
    encoder_activation: str = "relu"

    @override
    @classmethod
    def architecture(cls) -> str:
        return "nonlinear_gated"


class NonlinearGatedSAE(SAE[NonlinearGatedSAEConfig]):
    """
    NonlinearGatedSAE uses a nonlinear encoder for gating and linear encoder for magnitude.
    """

    b_gate_1: nn.Parameter  # First layer bias for gating path
    b_gate_2: nn.Parameter  # Second layer bias for gating path
    b_mag: nn.Parameter
    r_mag: nn.Parameter

    def __init__(self, cfg: NonlinearGatedSAEConfig, use_error_term: bool = False):
        super().__init__(cfg, use_error_term)
        if cfg.encoder_hidden_dim is None:
            cfg.encoder_hidden_dim = 2 * cfg.d_in
        self.b_enc = None  # Don't use b_enc for gated architecture
        # Create dropout layer for hidden layers
        self.dropout = (
            nn.Dropout(cfg.encoder_dropout)
            if cfg.encoder_dropout > 0
            else nn.Identity()
        )

    @override
    def initialize_weights(self) -> None:
        # Initialize decoder weights
        self.b_dec = nn.Parameter(
            torch.zeros(self.cfg.d_in, dtype=self.dtype, device=self.device)
        )
        w_dec_data = torch.empty(
            self.cfg.d_sae, self.cfg.d_in, dtype=self.dtype, device=self.device
        )
        nn.init.kaiming_uniform_(w_dec_data)
        self.W_dec = nn.Parameter(w_dec_data)
        _init_weights_nonlinear_gated(self)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        sae_in = self.process_sae_in(x)

        # Nonlinear gating path: multi-layer MLP
        num_layers = self.cfg.encoder_num_layers
        h = sae_in

        # Forward through hidden layers
        use_ln = getattr(self.cfg, "encoder_layer_norm", True)
        act_fn = (
            torch.nn.functional.relu
            if getattr(self.cfg, "encoder_activation", "relu") == "relu"
            else torch.nn.functional.gelu
        )
        for i in range(num_layers - 1):
            h = h @ getattr(self, f"W_gate_{i + 1}") + getattr(self, f"b_gate_{i + 1}")
            h = act_fn(h)
            if use_ln and hasattr(self, f"ln_gate_{i + 1}"):
                h = getattr(self, f"ln_gate_{i + 1}")(h)
            h = self.dropout(h)  # Apply dropout

        # Final layer (no activation, will be ReLU'd)
        gating_pre_activation = self.hook_sae_acts_pre(
            h @ getattr(self, f"W_gate_{num_layers}")
            + getattr(self, f"b_gate_{num_layers}")
        )
        active_features = (gating_pre_activation > 0).to(self.dtype)

        # Linear magnitude path (weight sharing with gating encoder's second layer)
        magnitude_pre_activation = sae_in @ (self.W_enc * self.r_mag.exp()) + self.b_mag
        magnitude_pre_activation = self.hook_sae_acts_pre(magnitude_pre_activation)
        feature_magnitudes = self.activation_fn(magnitude_pre_activation)

        # Combine gating and magnitudes
        return self.hook_sae_acts_post(active_features * feature_magnitudes)

    def decode(self, feature_acts: torch.Tensor) -> torch.Tensor:
        sae_out_pre = feature_acts @ self.W_dec + self.b_dec
        sae_out_pre = self.hook_sae_recons(sae_out_pre)
        sae_out_pre = self.run_time_activation_norm_fn_out(sae_out_pre)
        return self.reshape_fn_out(sae_out_pre, self.d_head)


@dataclass
class NonlinearGatedTrainingSAEConfig(TrainingSAEConfig):
    """
    Configuration class for training a NonlinearGatedTrainingSAE.
    """

    l1_coefficient: float = 1.0
    l1_warm_up_steps: int = 0
    encoder_hidden_dim: int | None = None  # If None, defaults to 2 * d_in
    encoder_num_layers: int = 3  # Number of encoder layers (default 3: d_in -> 0.5*d_sae -> 2/3*d_sae -> d_sae)
    encoder_layer_dims: list[int] | None = (
        None  # If set, use [d_in] + encoder_layer_dims + [d_sae]
    )
    encoder_dropout: float = 0.1  # Dropout probability for hidden layers
    encoder_layer_norm: bool = True
    encoder_activation: str = "relu"

    @override
    @classmethod
    def architecture(cls) -> str:
        return "nonlinear_gated"


class NonlinearGatedTrainingSAE(TrainingSAE[NonlinearGatedTrainingSAEConfig]):
    """
    NonlinearGatedTrainingSAE uses a nonlinear encoder for gating and linear encoder for magnitude.
    """

    b_gate_1: nn.Parameter
    b_gate_2: nn.Parameter
    b_mag: nn.Parameter
    r_mag: nn.Parameter

    def __init__(
        self, cfg: NonlinearGatedTrainingSAEConfig, use_error_term: bool = False
    ):
        if use_error_term:
            raise ValueError(
                "NonlinearGatedSAE does not support `use_error_term`. Please set `use_error_term=False`."
            )
        super().__init__(cfg, use_error_term)
        if cfg.encoder_hidden_dim is None:
            cfg.encoder_hidden_dim = 2 * cfg.d_in
        # Create dropout layer for hidden layers
        self.dropout = (
            nn.Dropout(cfg.encoder_dropout)
            if cfg.encoder_dropout > 0
            else nn.Identity()
        )

    def initialize_weights(self) -> None:
        # Initialize decoder weights
        self.b_dec = nn.Parameter(
            torch.zeros(self.cfg.d_in, dtype=self.dtype, device=self.device)
        )
        w_dec_data = torch.empty(
            self.cfg.d_sae, self.cfg.d_in, dtype=self.dtype, device=self.device
        )
        nn.init.kaiming_uniform_(w_dec_data)
        self.W_dec = nn.Parameter(w_dec_data)
        _init_weights_nonlinear_gated(self)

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

        # Nonlinear gating path: multi-layer MLP
        num_layers = self.cfg.encoder_num_layers
        h = sae_in

        # Forward through hidden layers
        use_ln = getattr(self.cfg, "encoder_layer_norm", True)
        act_fn = (
            torch.nn.functional.relu
            if getattr(self.cfg, "encoder_activation", "relu") == "relu"
            else torch.nn.functional.gelu
        )
        for i in range(num_layers - 1):
            h = h @ getattr(self, f"W_gate_{i + 1}") + getattr(self, f"b_gate_{i + 1}")
            h = act_fn(h)
            if use_ln and hasattr(self, f"ln_gate_{i + 1}"):
                h = getattr(self, f"ln_gate_{i + 1}")(h)
            h = self.dropout(h)  # Apply dropout

        # Final layer (no activation, will be ReLU'd)
        gating_pre_activation = h @ getattr(self, f"W_gate_{num_layers}") + getattr(
            self, f"b_gate_{num_layers}"
        )
        active_features = (gating_pre_activation > 0).to(self.dtype)

        # Linear magnitude path
        magnitude_pre_activation = sae_in @ (self.W_enc * self.r_mag.exp()) + self.b_mag
        magnitude_pre_activation = self.hook_sae_acts_pre(magnitude_pre_activation)
        feature_magnitudes = self.activation_fn(magnitude_pre_activation)

        # Combine gating and magnitudes
        feature_acts = self.hook_sae_acts_post(active_features * feature_magnitudes)
        return feature_acts, magnitude_pre_activation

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

        # Nonlinear gating pre-activation: multi-layer MLP
        num_layers = self.cfg.encoder_num_layers
        h = sae_in_centered

        # Forward through hidden layers
        use_ln = getattr(self.cfg, "encoder_layer_norm", True)
        act_fn = (
            torch.nn.functional.relu
            if getattr(self.cfg, "encoder_activation", "relu") == "relu"
            else torch.nn.functional.gelu
        )
        for i in range(num_layers - 1):
            h = h @ getattr(self, f"W_gate_{i + 1}") + getattr(self, f"b_gate_{i + 1}")
            h = act_fn(h)
            if use_ln and hasattr(self, f"ln_gate_{i + 1}"):
                h = getattr(self, f"ln_gate_{i + 1}")(h)
            h = self.dropout(h)  # Apply dropout

        # Final layer
        pi_gate = h @ getattr(self, f"W_gate_{num_layers}") + getattr(
            self, f"b_gate_{num_layers}"
        )
        pi_gate_act = torch.relu(pi_gate)

        # L1-like penalty scaled by W_dec norms
        l1_loss = (
            step_input.coefficients["l1"]
            * torch.sum(pi_gate_act * self.W_dec.norm(dim=1), dim=-1).mean()
        )

        # Aux reconstruction: reconstruct x purely from gating path
        via_gate_reconstruction = pi_gate_act @ self.W_dec + self.b_dec
        aux_recon_loss = (
            (via_gate_reconstruction - step_input.sae_in).pow(2).sum(dim=-1).mean()
        )

        return {"l1_loss": l1_loss, "auxiliary_reconstruction_loss": aux_recon_loss}

    @override
    def fold_activation_norm_scaling_factor(self, scaling_factor: float):
        """Fold activation normalization scaling factor into encoder weights."""
        # For nonlinear gated encoder, scale the first layer gating weights
        getattr(self, "W_gate_1").data *= scaling_factor  # type: ignore
        self.W_dec.data /= scaling_factor  # type: ignore
        self.b_dec.data /= scaling_factor  # type: ignore
        self.cfg.normalize_activations = "none"

    def log_histograms(self) -> dict[str, NDArray[np.generic]]:
        histograms = {**super().log_histograms()}
        num_layers = self.cfg.encoder_num_layers
        for i in range(1, num_layers + 1):
            b_gate = getattr(self, f"b_gate_{i}")
            histograms[f"weights/b_gate_{i}"] = b_gate.detach().float().cpu().numpy()
        b_mag_dist = self.b_mag.detach().float().cpu().numpy()
        histograms["weights/b_mag"] = b_mag_dist
        return histograms

    @torch.no_grad()
    def fold_W_dec_norm(self):
        W_dec_norms = self.W_dec.norm(dim=-1).clamp(min=1e-8).unsqueeze(1)
        self.W_dec.data = self.W_dec.data / W_dec_norms
        self.W_enc.data = self.W_enc.data * W_dec_norms.T
        # Scale the final gating layer
        num_layers = self.cfg.encoder_num_layers
        getattr(self, f"W_gate_{num_layers}").data = (
            getattr(self, f"W_gate_{num_layers}").data * W_dec_norms.T
        )
        getattr(self, f"b_gate_{num_layers}").data = (
            getattr(self, f"b_gate_{num_layers}").data * W_dec_norms.squeeze()
        )
        self.b_mag.data = self.b_mag.data * W_dec_norms.squeeze()


def _init_weights_nonlinear_gated(
    sae: SAE[NonlinearGatedSAEConfig] | TrainingSAE[NonlinearGatedTrainingSAEConfig],
) -> None:
    """Initialize weights for nonlinear gated encoder (multi-layer MLP for gating)."""
    d_in = sae.cfg.d_in
    d_sae = sae.cfg.d_sae
    num_layers = sae.cfg.encoder_num_layers
    encoder_layer_dims = getattr(sae.cfg, "encoder_layer_dims", None)

    # Layer dimensions: custom, or 3 layers (1.5/2 d_sae, num_layers=8), 4, 5, 6, or default 3
    layer_dims = [d_in]
    if encoder_layer_dims is not None:
        layer_dims = [d_in] + list(encoder_layer_dims) + [d_sae]
        num_layers = len(layer_dims) - 1
    elif num_layers == 8:
        layer_dims = [d_in, int(1.5 * d_sae), int(2 * d_sae), d_sae]
        sae.cfg.encoder_num_layers = 3  # so forward pass uses 3 layers
        num_layers = 3
    elif num_layers == 4:
        mults = [0.25, 0.5, 0.75]
        for i in range(1, num_layers + 1):
            if i < num_layers:
                layer_dims.append(int(mults[i - 1] * d_sae))
            else:
                layer_dims.append(d_sae)
    elif num_layers == 5:
        mults = [2.5, 5.0, 10.0, 20.0]
        for i in range(1, num_layers + 1):
            if i < num_layers:
                layer_dims.append(int(mults[i - 1] * d_in))
            else:
                layer_dims.append(d_sae)
    elif num_layers == 6:
        for i in range(1, num_layers + 1):
            if i < num_layers:
                mult = 1.0 + 0.5 * (i - 1)
                layer_dims.append(int(mult * d_in))
            else:
                layer_dims.append(d_sae)
    else:
        for i in range(1, num_layers + 1):
            if i == 1:
                layer_dims.append(int(0.5 * d_sae))
            elif i == 2:
                layer_dims.append(int((2 / 3) * d_sae))
            elif i == num_layers:
                layer_dims.append(d_sae)
            else:
                prev_dim = layer_dims[-1]
                next_dim = int(prev_dim * 1.5) if i < num_layers else d_sae
                layer_dims.append(next_dim)

    # Initialize gating path: multi-layer MLP
    for i in range(num_layers):
        layer_idx = i + 1
        dim_in = layer_dims[i]
        dim_out = layer_dims[i + 1]

        # Initialize weights
        w_gate_data = torch.empty(dim_in, dim_out, dtype=sae.dtype, device=sae.device)
        if layer_idx == num_layers:
            nn.init.kaiming_uniform_(
                w_gate_data, a=0.0
            )  # a=0.0 for ReLU on final layer
        else:
            nn.init.kaiming_uniform_(w_gate_data)  # Standard init for hidden layers
        setattr(sae, f"W_gate_{layer_idx}", nn.Parameter(w_gate_data))

        # Initialize bias
        b_gate_data = torch.zeros(dim_out, dtype=sae.dtype, device=sae.device)
        setattr(sae, f"b_gate_{layer_idx}", nn.Parameter(b_gate_data))

    # Optional LayerNorm after each hidden layer (not the final layer)
    if getattr(sae.cfg, "encoder_layer_norm", True):
        for i in range(num_layers - 1):
            layer_idx = i + 1
            dim_out = layer_dims[i + 1]
            setattr(
                sae,
                f"ln_gate_{layer_idx}",
                nn.LayerNorm(dim_out, dtype=sae.dtype, device=sae.device),
            )

    # Initialize magnitude path: linear encoder
    w_enc_data = sae.W_dec.data.T.clone().detach().contiguous()
    sae.W_enc = nn.Parameter(w_enc_data)

    sae.r_mag = nn.Parameter(torch.zeros(d_sae, dtype=sae.dtype, device=sae.device))
    sae.b_mag = nn.Parameter(torch.zeros(d_sae, dtype=sae.dtype, device=sae.device))
