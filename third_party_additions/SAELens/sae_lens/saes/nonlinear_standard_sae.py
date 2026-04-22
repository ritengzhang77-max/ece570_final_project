"""Nonlinear encoder SAE with ReLU activation (Standard variant)."""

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
class NonlinearStandardSAEConfig(SAEConfig):
    """
    Configuration class for a NonlinearStandardSAE.
    Uses a multi-layer MLP encoder with ReLU activation.
    """

    encoder_hidden_dim: int | None = None  # If None, defaults to 2 * d_in
    encoder_num_layers: int = 3  # Number of encoder layers (default 3: d_in -> 0.5*d_sae -> 2/3*d_sae -> d_sae)
    encoder_layer_dims: list[int] | None = (
        None  # If set, use [d_in] + encoder_layer_dims + [d_sae]; overrides schedules
    )
    encoder_dropout: float = 0.1  # Dropout probability for hidden layers
    encoder_layer_norm: bool = True
    encoder_activation: str = "relu"

    @override
    @classmethod
    def architecture(cls) -> str:
        return "nonlinear_standard"


class NonlinearStandardSAE(SAE[NonlinearStandardSAEConfig]):
    """
    NonlinearStandardSAE uses a nonlinear (multi-layer MLP) encoder with ReLU activation.
    The decoder remains linear for interpretability.
    """

    def __init__(self, cfg: NonlinearStandardSAEConfig, use_error_term: bool = False):
        super().__init__(cfg, use_error_term)
        # Set hidden dimension if not specified
        if cfg.encoder_hidden_dim is None:
            cfg.encoder_hidden_dim = 2 * cfg.d_in

        # Create dropout layers for hidden layers
        self.dropout = (
            nn.Dropout(cfg.encoder_dropout)
            if cfg.encoder_dropout > 0
            else nn.Identity()
        )

    @override
    def initialize_weights(self) -> None:
        # Initialize decoder weights (from base class)
        self.b_dec = nn.Parameter(
            torch.zeros(self.cfg.d_in, dtype=self.dtype, device=self.device)
        )
        w_dec_data = torch.empty(
            self.cfg.d_sae, self.cfg.d_in, dtype=self.dtype, device=self.device
        )
        nn.init.kaiming_uniform_(w_dec_data)
        self.W_dec = nn.Parameter(w_dec_data)

        # Initialize nonlinear encoder weights
        _init_weights_nonlinear(self)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode the input tensor into the feature space using a nonlinear encoder.
        """
        sae_in = self.process_sae_in(x)

        # Multi-layer encoder with GELU activation for hidden layers, ReLU for dictionary layer
        h = sae_in
        num_layers = self.cfg.encoder_num_layers

        # Forward through hidden layers
        use_ln = getattr(self.cfg, "encoder_layer_norm", True)
        act_fn = (
            torch.nn.functional.relu
            if getattr(self.cfg, "encoder_activation", "relu") == "relu"
            else torch.nn.functional.gelu
        )
        for i in range(num_layers - 1):
            h = h @ getattr(self, f"W_enc_{i + 1}") + getattr(self, f"b_enc_{i + 1}")
            h = act_fn(h)
            if use_ln and hasattr(self, f"ln_enc_{i + 1}"):
                h = getattr(self, f"ln_enc_{i + 1}")(h)
            h = self.dropout(h)

        # Final layer to d_sae
        hidden_pre = self.hook_sae_acts_pre(
            h @ getattr(self, f"W_enc_{num_layers}")
            + getattr(self, f"b_enc_{num_layers}")
        )
        # Apply activation function (ReLU for dictionary layer)
        return self.hook_sae_acts_post(self.activation_fn(hidden_pre))

    def decode(self, feature_acts: torch.Tensor) -> torch.Tensor:
        """
        Decode the feature activations back to the input space.
        """
        sae_out_pre = feature_acts @ self.W_dec + self.b_dec
        sae_out_pre = self.hook_sae_recons(sae_out_pre)
        sae_out_pre = self.run_time_activation_norm_fn_out(sae_out_pre)
        return self.reshape_fn_out(sae_out_pre, self.d_head)


@dataclass
class NonlinearStandardTrainingSAEConfig(TrainingSAEConfig):
    """
    Configuration class for training a NonlinearStandardTrainingSAE.
    """

    l1_coefficient: float = 1.0
    lp_norm: float = 1.0
    l1_warm_up_steps: int = 0
    encoder_hidden_dim: int | None = None  # If None, defaults to 2 * d_in
    encoder_num_layers: int = 3  # Number of encoder layers (default 3: d_in -> 0.5*d_sae -> 2/3*d_sae -> d_sae)
    encoder_layer_dims: list[int] | None = (
        None  # If set, use [d_in] + encoder_layer_dims + [d_sae]; overrides schedules
    )
    encoder_dropout: float = 0.1  # Dropout probability for hidden layers
    encoder_layer_norm: bool = True
    encoder_activation: str = "relu"

    @override
    @classmethod
    def architecture(cls) -> str:
        return "nonlinear_standard"


class NonlinearStandardTrainingSAE(TrainingSAE[NonlinearStandardTrainingSAEConfig]):
    """
    NonlinearStandardTrainingSAE uses a nonlinear encoder with ReLU activation.
    """

    def __init__(
        self, cfg: NonlinearStandardTrainingSAEConfig, use_error_term: bool = False
    ):
        super().__init__(cfg, use_error_term)
        # Set hidden dimension if not specified
        if cfg.encoder_hidden_dim is None:
            cfg.encoder_hidden_dim = 2 * cfg.d_in

        # Create dropout layers for hidden layers
        self.dropout = (
            nn.Dropout(cfg.encoder_dropout)
            if cfg.encoder_dropout > 0
            else nn.Identity()
        )

    def initialize_weights(self) -> None:
        # Initialize decoder weights (from base class)
        self.b_dec = nn.Parameter(
            torch.zeros(self.cfg.d_in, dtype=self.dtype, device=self.device)
        )
        w_dec_data = torch.empty(
            self.cfg.d_sae, self.cfg.d_in, dtype=self.dtype, device=self.device
        )
        nn.init.kaiming_uniform_(w_dec_data)
        self.W_dec = nn.Parameter(w_dec_data)

        # Initialize nonlinear encoder weights
        _init_weights_nonlinear(self)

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

        # Multi-layer encoder with GELU activation for hidden layers, ReLU for dictionary layer
        h = sae_in
        num_layers = self.cfg.encoder_num_layers

        # Forward through hidden layers
        use_ln = getattr(self.cfg, "encoder_layer_norm", True)
        act_fn = (
            torch.nn.functional.relu
            if getattr(self.cfg, "encoder_activation", "relu") == "relu"
            else torch.nn.functional.gelu
        )
        for i in range(num_layers - 1):
            h = h @ getattr(self, f"W_enc_{i + 1}") + getattr(self, f"b_enc_{i + 1}")
            h = act_fn(h)
            if use_ln and hasattr(self, f"ln_enc_{i + 1}"):
                h = getattr(self, f"ln_enc_{i + 1}")(h)
            h = self.dropout(h)

        # Final layer to d_sae
        hidden_pre = self.hook_sae_acts_pre(
            h @ getattr(self, f"W_enc_{num_layers}")
            + getattr(self, f"b_enc_{num_layers}")
        )
        # Apply activation function (ReLU for dictionary layer)
        feature_acts = self.hook_sae_acts_post(self.activation_fn(hidden_pre))
        return feature_acts, hidden_pre

    def calculate_aux_loss(
        self,
        step_input: TrainStepInput,
        feature_acts: torch.Tensor,
        hidden_pre: torch.Tensor,
        sae_out: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # The "standard" auxiliary loss is a sparsity penalty on the feature activations
        weighted_feature_acts = feature_acts * self.W_dec.norm(dim=1)

        # Compute the p-norm (set by cfg.lp_norm) over the feature dimension
        sparsity = weighted_feature_acts.norm(p=self.cfg.lp_norm, dim=-1)
        l1_loss = (step_input.coefficients["l1"] * sparsity).mean()

        return {"l1_loss": l1_loss}

    @override
    def fold_activation_norm_scaling_factor(self, scaling_factor: float):
        """Fold activation normalization scaling factor into encoder weights."""
        # For nonlinear encoder, scale the first layer weights
        getattr(self, "W_enc_1").data *= scaling_factor  # type: ignore
        self.W_dec.data /= scaling_factor  # type: ignore
        self.b_dec.data /= scaling_factor  # type: ignore
        self.cfg.normalize_activations = "none"

    def log_histograms(self) -> dict[str, NDArray[np.generic]]:
        """Log histograms of the weights and biases."""
        histograms = {**super().log_histograms()}
        num_layers = self.cfg.encoder_num_layers
        for i in range(1, num_layers + 1):
            b_enc = getattr(self, f"b_enc_{i}")
            histograms[f"weights/b_enc_{i}"] = b_enc.detach().float().cpu().numpy()
        return histograms


def _init_weights_nonlinear(
    sae: SAE[NonlinearStandardSAEConfig]
    | TrainingSAE[NonlinearStandardTrainingSAEConfig],
) -> None:
    """Initialize weights for nonlinear encoder (multi-layer MLP).

    Architecture (3 layers): d_in -> 0.5*d_sae -> 2/3*d_sae -> d_sae
    Architecture (3 layers, old 1.5/2 d_sae): d_in -> 1.5*d_sae -> 2*d_sae -> d_sae (use num_layers=8 as sentinel)
    Architecture (4 layers, 0.25/0.5/0.75 d_sae): d_in -> 0.25*d_sae -> 0.5*d_sae -> 0.75*d_sae -> d_sae
    Architecture (5 layers, 2.5/5/10/20 schedule): d_in -> 2.5*d_in -> 5*d_in -> 10*d_in -> 20*d_in -> d_sae
    Architecture (6 layers, d_in schedule): d_in -> 1*d_in -> 1.5*d_in -> 2*d_in -> 2.5*d_in -> 3*d_in -> d_sae
    """
    d_in = sae.cfg.d_in
    d_sae = sae.cfg.d_sae
    num_layers = sae.cfg.encoder_num_layers
    encoder_layer_dims = getattr(sae.cfg, "encoder_layer_dims", None)

    layer_dims = [d_in]
    # Custom dimensions: encoder_layer_dims = [h1, h2, ...] -> d_in -> h1 -> h2 -> ... -> d_sae
    if encoder_layer_dims is not None:
        layer_dims = [d_in] + list(encoder_layer_dims) + [d_sae]
        num_layers = len(layer_dims) - 1
    else:
        # 3 layers with 1.5, 2 * d_sae (old Feb 2026 good-run architecture, use num_layers=8 as sentinel)
        if num_layers == 8:
            layer_dims = [d_in, int(1.5 * d_sae), int(2 * d_sae), d_sae]
            sae.cfg.encoder_num_layers = 3  # so forward pass uses 3 layers
            num_layers = 3
        # 4 layers with 0.25, 0.5, 0.75 * d_sae (3 hidden layers)
        elif num_layers == 4:
            mults = [0.25, 0.5, 0.75]
            for i in range(1, num_layers + 1):
                if i < num_layers:
                    layer_dims.append(int(mults[i - 1] * d_sae))
                else:
                    layer_dims.append(d_sae)
        # 5 layers with 2.5, 5, 10, 20 * d_in (4 hidden layers)
        elif num_layers == 5:
            mults = [2.5, 5.0, 10.0, 20.0]
            for i in range(1, num_layers + 1):
                if i < num_layers:
                    layer_dims.append(int(mults[i - 1] * d_in))
                else:
                    layer_dims.append(d_sae)
        # 6 layers with 1, 1.5, 2, 2.5, 3 * d_in
        elif num_layers == 6:
            for i in range(1, num_layers + 1):
                if i < num_layers:
                    mult = 1.0 + 0.5 * (i - 1)
                    layer_dims.append(int(mult * d_in))
                else:
                    layer_dims.append(d_sae)
        else:
            # Default: 3 layers with d_sae-based progression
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

    # Initialize weights and biases for each layer
    for i in range(num_layers):
        layer_idx = i + 1
        dim_in = layer_dims[i]
        dim_out = layer_dims[i + 1]

        # Initialize weights
        w_enc_data = torch.empty(dim_in, dim_out, dtype=sae.dtype, device=sae.device)
        nn.init.kaiming_uniform_(w_enc_data, a=0.0)  # a=0.0 for ReLU activations
        setattr(sae, f"W_enc_{layer_idx}", nn.Parameter(w_enc_data))

        # Initialize bias
        b_enc_data = torch.zeros(dim_out, dtype=sae.dtype, device=sae.device)
        setattr(sae, f"b_enc_{layer_idx}", nn.Parameter(b_enc_data))

    # Optional LayerNorm after each hidden layer (not the final layer)
    if getattr(sae.cfg, "encoder_layer_norm", True):
        for i in range(num_layers - 1):
            layer_idx = i + 1
            dim_out = layer_dims[i + 1]
            setattr(
                sae,
                f"ln_enc_{layer_idx}",
                nn.LayerNorm(dim_out, dtype=sae.dtype, device=sae.device),
            )
