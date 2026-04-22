"""Nonlinear encoder SAE with JumpReLU activation."""

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn
from typing_extensions import override

from sae_lens.saes.jumprelu_sae import JumpReLU, Step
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
class NonlinearJumpReLUSAEConfig(SAEConfig):
    """
    Configuration class for a NonlinearJumpReLUSAE.
    Uses a multi-layer MLP encoder with GELU activation and JumpReLU sparsity.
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
        return "nonlinear_jumprelu"


class NonlinearJumpReLUSAE(SAE[NonlinearJumpReLUSAEConfig]):
    """
    NonlinearJumpReLUSAE uses a nonlinear (2-layer MLP) encoder with JumpReLU activation.
    """

    b_enc_1: nn.Parameter
    b_enc_2: nn.Parameter
    threshold: nn.Parameter

    def __init__(self, cfg: NonlinearJumpReLUSAEConfig, use_error_term: bool = False):
        super().__init__(cfg, use_error_term)
        if cfg.encoder_hidden_dim is None:
            cfg.encoder_hidden_dim = 2 * cfg.d_in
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
        _init_weights_nonlinear(self)
        self.threshold = nn.Parameter(
            torch.zeros(self.cfg.d_sae, dtype=self.dtype, device=self.device)
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        sae_in = self.process_sae_in(x)

        # Nonlinear encoder: multi-layer MLP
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
            h = h @ getattr(self, f"W_enc_{i + 1}") + getattr(self, f"b_enc_{i + 1}")
            h = act_fn(h)
            if use_ln and hasattr(self, f"ln_enc_{i + 1}"):
                h = getattr(self, f"ln_enc_{i + 1}")(h)
            h = self.dropout(h)  # Apply dropout

        # Final layer
        hidden_pre = self.hook_sae_acts_pre(
            h @ getattr(self, f"W_enc_{num_layers}")
            + getattr(self, f"b_enc_{num_layers}")
        )

        base_acts = self.activation_fn(hidden_pre)
        jump_relu_mask = (hidden_pre > self.threshold).to(base_acts.dtype)
        return self.hook_sae_acts_post(base_acts * jump_relu_mask)

    def decode(self, feature_acts: torch.Tensor) -> torch.Tensor:
        sae_out_pre = feature_acts @ self.W_dec + self.b_dec
        sae_out_pre = self.hook_sae_recons(sae_out_pre)
        sae_out_pre = self.run_time_activation_norm_fn_out(sae_out_pre)
        return self.reshape_fn_out(sae_out_pre, self.d_head)


@dataclass
class NonlinearJumpReLUTrainingSAEConfig(TrainingSAEConfig):
    """
    Configuration class for training a NonlinearJumpReLUTrainingSAE.
    """

    jumprelu_init_threshold: float = 0.01
    jumprelu_bandwidth: float = 0.05
    jumprelu_sparsity_loss_mode: Literal["step", "tanh"] = "step"
    l0_coefficient: float = 1.0
    l0_warm_up_steps: int = 0
    pre_act_loss_coefficient: float | None = None
    jumprelu_tanh_scale: float = 4.0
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
        return "nonlinear_jumprelu"


class NonlinearJumpReLUTrainingSAE(TrainingSAE[NonlinearJumpReLUTrainingSAEConfig]):
    """
    NonlinearJumpReLUTrainingSAE uses a nonlinear encoder with JumpReLU activation.
    """

    b_enc_1: nn.Parameter
    b_enc_2: nn.Parameter
    log_threshold: nn.Parameter

    def __init__(
        self, cfg: NonlinearJumpReLUTrainingSAEConfig, use_error_term: bool = False
    ):
        super().__init__(cfg, use_error_term)
        if cfg.encoder_hidden_dim is None:
            cfg.encoder_hidden_dim = 2 * cfg.d_in
        self.bandwidth = cfg.jumprelu_bandwidth
        self.log_threshold = nn.Parameter(
            torch.ones(self.cfg.d_sae, dtype=self.dtype, device=self.device)
            * np.log(cfg.jumprelu_init_threshold)
        )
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
        _init_weights_nonlinear(self)

    @property
    def threshold(self) -> torch.Tensor:
        return torch.exp(self.log_threshold)

    @override
    def get_coefficients(self) -> dict[str, float | TrainCoefficientConfig]:
        return {
            "l0": TrainCoefficientConfig(
                value=self.cfg.l0_coefficient,
                warm_up_steps=self.cfg.l0_warm_up_steps,
            ),
        }

    def encode_with_hidden_pre(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sae_in = self.process_sae_in(x)

        # Nonlinear encoder: multi-layer MLP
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
            h = h @ getattr(self, f"W_enc_{i + 1}") + getattr(self, f"b_enc_{i + 1}")
            h = act_fn(h)
            if use_ln and hasattr(self, f"ln_enc_{i + 1}"):
                h = getattr(self, f"ln_enc_{i + 1}")(h)
            h = self.dropout(h)  # Apply dropout

        # Final layer
        hidden_pre = self.hook_sae_acts_pre(
            h @ getattr(self, f"W_enc_{num_layers}")
            + getattr(self, f"b_enc_{num_layers}")
        )

        feature_acts = JumpReLU.apply(hidden_pre, self.threshold, self.bandwidth)
        return feature_acts, hidden_pre  # type: ignore

    def calculate_aux_loss(
        self,
        step_input: TrainStepInput,
        feature_acts: torch.Tensor,
        hidden_pre: torch.Tensor,
        sae_out: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        threshold = self.threshold
        W_dec_norm = self.W_dec.norm(dim=1)
        if self.cfg.jumprelu_sparsity_loss_mode == "step":
            l0 = torch.sum(
                Step.apply(hidden_pre, threshold, self.bandwidth),  # type: ignore
                dim=-1,
            )
            l0_loss = (step_input.coefficients["l0"] * l0).mean()
        elif self.cfg.jumprelu_sparsity_loss_mode == "tanh":
            per_item_l0_loss = torch.tanh(
                self.cfg.jumprelu_tanh_scale * feature_acts * W_dec_norm
            ).sum(dim=-1)
            l0_loss = (step_input.coefficients["l0"] * per_item_l0_loss).mean()
        else:
            raise ValueError(
                f"Invalid sparsity loss mode: {self.cfg.jumprelu_sparsity_loss_mode}"
            )
        losses = {"l0_loss": l0_loss}

        if self.cfg.pre_act_loss_coefficient is not None:
            pre_act_loss = (
                self.cfg.pre_act_loss_coefficient
                * torch.relu(-hidden_pre).sum(dim=-1).mean()
            )
            losses["pre_act_loss"] = pre_act_loss

        return losses

    @override
    def fold_activation_norm_scaling_factor(self, scaling_factor: float):
        """Fold activation normalization scaling factor into encoder weights."""
        # For nonlinear encoder, scale the first layer weights
        getattr(self, "W_enc_1").data *= scaling_factor  # type: ignore
        self.W_dec.data /= scaling_factor  # type: ignore
        self.b_dec.data /= scaling_factor  # type: ignore
        self.cfg.normalize_activations = "none"

    def log_histograms(self) -> dict[str, NDArray[np.generic]]:
        histograms = {**super().log_histograms()}
        num_layers = self.cfg.encoder_num_layers
        for i in range(1, num_layers + 1):
            b_enc = getattr(self, f"b_enc_{i}")
            histograms[f"weights/b_enc_{i}"] = b_enc.detach().float().cpu().numpy()
        threshold_dist = self.threshold.detach().float().cpu().numpy()
        histograms["weights/threshold"] = threshold_dist
        return histograms

    @torch.no_grad()
    def fold_W_dec_norm(self):
        current_thresh = self.threshold.clone()
        W_dec_norms = self.W_dec.norm(dim=-1).clamp(min=1e-8)
        num_layers = self.cfg.encoder_num_layers
        # Scale the final encoder layer
        getattr(self, f"W_enc_{num_layers}").data = getattr(
            self, f"W_enc_{num_layers}"
        ).data * W_dec_norms.unsqueeze(0)
        getattr(self, f"b_enc_{num_layers}").data = (
            getattr(self, f"b_enc_{num_layers}").data * W_dec_norms
        )
        self.W_dec.data = self.W_dec.data / W_dec_norms.unsqueeze(1)
        self.log_threshold.data = torch.log(current_thresh * W_dec_norms)
