"""Nonlinear encoder SAE with TopK activation."""

from dataclasses import dataclass
from typing import Any, Callable

import torch
from torch import nn
from transformer_lens.hook_points import HookPoint
from typing_extensions import override

from sae_lens.saes.nonlinear_standard_sae import (
    NonlinearStandardSAEConfig,
    _init_weights_nonlinear,
)
from sae_lens.saes.sae import (
    SAE,
    SAEConfig,
    TrainingSAE,
    TrainingSAEConfig,
    TrainStepInput,
    _disable_hooks,
)
from sae_lens.saes.topk_sae import (
    SparseHookPoint,
    TopK,
    _calculate_topk_aux_acts,
    _fold_norm_topk,
    _sparse_matmul_nd,
)


@dataclass
class NonlinearTopKSAEConfig(SAEConfig):
    """
    Configuration class for a NonlinearTopKSAE.
    Uses a multi-layer MLP encoder with GELU activation and TopK sparsity.
    """

    k: int = 100
    encoder_hidden_dim: int | None = None  # If None, defaults to 2 * d_in
    rescale_acts_by_decoder_norm: bool = True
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
        return "nonlinear_topk"


class NonlinearTopKSAE(SAE[NonlinearTopKSAEConfig]):
    """
    NonlinearTopKSAE uses a nonlinear (2-layer MLP) encoder with TopK activation.
    """

    b_enc_1: nn.Parameter
    b_enc_2: nn.Parameter

    def __init__(self, cfg: NonlinearTopKSAEConfig, use_error_term: bool = False):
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

    @override
    def get_activation_fn(self) -> Callable[[torch.Tensor], torch.Tensor]:
        return TopK(self.cfg.k, use_sparse_activations=False)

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

        if self.cfg.rescale_acts_by_decoder_norm:
            hidden_pre = hidden_pre * self.W_dec.norm(dim=-1)

        return self.hook_sae_acts_post(self.activation_fn(hidden_pre))

    def decode(self, feature_acts: torch.Tensor) -> torch.Tensor:
        if self.cfg.rescale_acts_by_decoder_norm:
            feature_acts = feature_acts * (1 / self.W_dec.norm(dim=-1))
        if feature_acts.is_sparse:
            sae_out_pre = _sparse_matmul_nd(feature_acts, self.W_dec) + self.b_dec
        else:
            sae_out_pre = feature_acts @ self.W_dec + self.b_dec
        sae_out_pre = self.hook_sae_recons(sae_out_pre)
        sae_out_pre = self.run_time_activation_norm_fn_out(sae_out_pre)
        return self.reshape_fn_out(sae_out_pre, self.d_head)


@dataclass
class NonlinearTopKTrainingSAEConfig(TrainingSAEConfig):
    """
    Configuration class for training a NonlinearTopKTrainingSAE.
    """

    k: int = 100
    use_sparse_activations: bool = False
    aux_loss_coefficient: float = 1.0
    rescale_acts_by_decoder_norm: bool = True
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
        return "nonlinear_topk"


class NonlinearTopKTrainingSAE(TrainingSAE[NonlinearTopKTrainingSAEConfig]):
    """
    NonlinearTopKTrainingSAE uses a nonlinear encoder with TopK activation.
    """

    b_enc_1: nn.Parameter
    b_enc_2: nn.Parameter

    def __init__(
        self, cfg: NonlinearTopKTrainingSAEConfig, use_error_term: bool = False
    ):
        super().__init__(cfg, use_error_term)
        if cfg.encoder_hidden_dim is None:
            cfg.encoder_hidden_dim = 2 * cfg.d_in
        self.hook_sae_acts_post = SparseHookPoint(self.cfg.d_sae)
        # Create dropout layer for hidden layers
        self.dropout = (
            nn.Dropout(cfg.encoder_dropout)
            if cfg.encoder_dropout > 0
            else nn.Identity()
        )
        self.setup()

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

    @override
    def get_activation_fn(self) -> Callable[[torch.Tensor], torch.Tensor]:
        return TopK(self.cfg.k, use_sparse_activations=self.cfg.use_sparse_activations)

    @override
    def get_coefficients(self) -> dict[str, float]:
        return {}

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

        if self.cfg.rescale_acts_by_decoder_norm:
            hidden_pre = hidden_pre * self.W_dec.norm(dim=-1)

        feature_acts = self.hook_sae_acts_post(self.activation_fn(hidden_pre))
        return feature_acts, hidden_pre

    @override
    def decode(self, feature_acts: torch.Tensor) -> torch.Tensor:
        if self.cfg.rescale_acts_by_decoder_norm:
            feature_acts = feature_acts * (1 / self.W_dec.norm(dim=-1))
        if feature_acts.is_sparse:
            sae_out_pre = _sparse_matmul_nd(feature_acts, self.W_dec) + self.b_dec
        else:
            sae_out_pre = feature_acts @ self.W_dec + self.b_dec
        sae_out_pre = self.hook_sae_recons(sae_out_pre)
        sae_out_pre = self.run_time_activation_norm_fn_out(sae_out_pre)
        return self.reshape_fn_out(sae_out_pre, self.d_head)

    @override
    def calculate_aux_loss(
        self,
        step_input: TrainStepInput,
        feature_acts: torch.Tensor,
        hidden_pre: torch.Tensor,
        sae_out: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        topk_loss = self.calculate_topk_aux_loss(
            sae_in=step_input.sae_in,
            sae_out=sae_out,
            hidden_pre=hidden_pre,
            dead_neuron_mask=step_input.dead_neuron_mask,
        )
        return {"auxiliary_reconstruction_loss": topk_loss}

    def calculate_topk_aux_loss(
        self,
        sae_in: torch.Tensor,
        sae_out: torch.Tensor,
        hidden_pre: torch.Tensor,
        dead_neuron_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if dead_neuron_mask is None or (num_dead := int(dead_neuron_mask.sum())) == 0:
            return sae_out.new_tensor(0.0)
        residual = (sae_in - sae_out).detach()
        k_aux = sae_in.shape[-1] // 2
        scale = min(num_dead / k_aux, 1.0)
        k_aux = min(k_aux, num_dead)
        auxk_acts = _calculate_topk_aux_acts(
            k_aux=k_aux,
            hidden_pre=hidden_pre,
            dead_neuron_mask=dead_neuron_mask,
        )
        recons = self.decode(auxk_acts)
        auxk_loss = (recons - residual).pow(2).sum(dim=-1).mean()
        return self.cfg.aux_loss_coefficient * scale * auxk_loss

    @override
    def fold_activation_norm_scaling_factor(self, scaling_factor: float):
        """Fold activation normalization scaling factor into encoder weights."""
        # For nonlinear encoder, scale the first layer weights
        getattr(self, "W_enc_1").data *= scaling_factor  # type: ignore
        self.W_dec.data /= scaling_factor  # type: ignore
        self.b_dec.data /= scaling_factor  # type: ignore
        self.cfg.normalize_activations = "none"

    @override
    @torch.no_grad()
    def fold_W_dec_norm(self) -> None:
        if not self.cfg.rescale_acts_by_decoder_norm:
            raise NotImplementedError(
                "Folding W_dec_norm is not safe for NonlinearTopKSAEs when rescale_acts_by_decoder_norm is False"
            )
        # For nonlinear encoder, we need to scale the final encoder layer
        W_dec_norms = self.W_dec.norm(dim=-1).clamp(min=1e-8)
        num_layers = self.cfg.encoder_num_layers
        getattr(self, f"W_enc_{num_layers}").data = getattr(
            self, f"W_enc_{num_layers}"
        ).data * W_dec_norms.unsqueeze(0)
        getattr(self, f"b_enc_{num_layers}").data = (
            getattr(self, f"b_enc_{num_layers}").data * W_dec_norms
        )
        self.W_dec.data = self.W_dec.data / W_dec_norms.unsqueeze(1)
