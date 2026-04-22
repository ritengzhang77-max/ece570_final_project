"""Nonlinear encoder SAE with ResNet encoder — TopK variant."""

from dataclasses import dataclass
from typing import Callable

import torch
from torch import nn
from transformer_lens.hook_points import HookPoint
from typing_extensions import override

from sae_lens.saes.nonlinear_resnet_standard_sae import (
    _init_weights_resnet,
    _resnet_forward,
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
    _sparse_matmul_nd,
)


@dataclass
class NonlinearResNetTopKSAEConfig(SAEConfig):
    """Config for NonlinearResNetTopKSAE (inference)."""

    k: int = 100
    encoder_hidden_dim: int | None = None
    rescale_acts_by_decoder_norm: bool = True
    encoder_num_layers: int = 3
    encoder_layer_dims: list[int] | None = None
    encoder_dropout: float = 0.0
    encoder_layer_norm: bool = True
    encoder_activation: str = "relu"

    @override
    @classmethod
    def architecture(cls) -> str:
        return "nonlinear_resnet_topk"


class NonlinearResNetTopKSAE(SAE[NonlinearResNetTopKSAEConfig]):
    """ResNet encoder + TopK sparsity (inference)."""

    def __init__(self, cfg: NonlinearResNetTopKSAEConfig, use_error_term: bool = False):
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

    @override
    def get_activation_fn(self) -> Callable[[torch.Tensor], torch.Tensor]:
        return TopK(self.cfg.k, use_sparse_activations=False)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        sae_in = self.process_sae_in(x)
        hidden_pre = self.hook_sae_acts_pre(_resnet_forward(self, sae_in))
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
class NonlinearResNetTopKTrainingSAEConfig(TrainingSAEConfig):
    """Training config for NonlinearResNetTopKTrainingSAE."""

    k: int = 100
    use_sparse_activations: bool = False
    aux_loss_coefficient: float = 1.0
    rescale_acts_by_decoder_norm: bool = True
    encoder_hidden_dim: int | None = None
    encoder_num_layers: int = 3
    encoder_layer_dims: list[int] | None = None
    encoder_dropout: float = 0.0
    encoder_layer_norm: bool = True
    encoder_activation: str = "relu"

    @override
    @classmethod
    def architecture(cls) -> str:
        return "nonlinear_resnet_topk"


class NonlinearResNetTopKTrainingSAE(TrainingSAE[NonlinearResNetTopKTrainingSAEConfig]):
    """ResNet encoder + TopK sparsity (training)."""

    def __init__(
        self, cfg: NonlinearResNetTopKTrainingSAEConfig, use_error_term: bool = False
    ):
        super().__init__(cfg, use_error_term)
        if cfg.encoder_hidden_dim is None:
            cfg.encoder_hidden_dim = 2 * cfg.d_in
        self.hook_sae_acts_post = SparseHookPoint(self.cfg.d_sae)
        self.dropout = (
            nn.Dropout(cfg.encoder_dropout)
            if cfg.encoder_dropout > 0
            else nn.Identity()
        )
        self.setup()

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
    def get_activation_fn(self) -> Callable[[torch.Tensor], torch.Tensor]:
        return TopK(self.cfg.k, use_sparse_activations=self.cfg.use_sparse_activations)

    @override
    def get_coefficients(self) -> dict[str, float]:
        return {}

    def encode_with_hidden_pre(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sae_in = self.process_sae_in(x)
        hidden_pre = self.hook_sae_acts_pre(_resnet_forward(self, sae_in))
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
        if (
            step_input.dead_neuron_mask is None
            or int(step_input.dead_neuron_mask.sum()) == 0
        ):
            return {"auxiliary_reconstruction_loss": sae_out.new_tensor(0.0)}
        num_dead = int(step_input.dead_neuron_mask.sum())
        residual = (step_input.sae_in - sae_out).detach()
        k_aux = step_input.sae_in.shape[-1] // 2
        scale = min(num_dead / k_aux, 1.0)
        k_aux = min(k_aux, num_dead)
        auxk_acts = _calculate_topk_aux_acts(
            k_aux=k_aux,
            hidden_pre=hidden_pre,
            dead_neuron_mask=step_input.dead_neuron_mask,
        )
        recons = self.decode(auxk_acts)
        auxk_loss = (recons - residual).pow(2).sum(dim=-1).mean()
        return {
            "auxiliary_reconstruction_loss": self.cfg.aux_loss_coefficient
            * scale
            * auxk_loss
        }

    @override
    def fold_activation_norm_scaling_factor(self, scaling_factor: float):
        getattr(self, "W_enc_1").data *= scaling_factor  # type: ignore
        self.W_skip.data *= scaling_factor  # type: ignore
        self.W_dec.data /= scaling_factor  # type: ignore
        self.b_dec.data /= scaling_factor  # type: ignore
        self.cfg.normalize_activations = "none"

    @override
    @torch.no_grad()
    def fold_W_dec_norm(self) -> None:
        if not self.cfg.rescale_acts_by_decoder_norm:
            raise NotImplementedError(
                "fold_W_dec_norm is not safe for NonlinearResNetTopKSAE when rescale_acts_by_decoder_norm is False"
            )
        W_dec_norms = self.W_dec.norm(dim=-1).clamp(min=1e-8)
        num_layers = self.cfg.encoder_num_layers
        getattr(self, f"W_enc_{num_layers}").data *= W_dec_norms.unsqueeze(0)
        getattr(self, f"b_enc_{num_layers}").data *= W_dec_norms
        self.W_skip.data *= W_dec_norms.unsqueeze(0)
        self.b_skip.data *= W_dec_norms
        self.W_dec.data = self.W_dec.data / W_dec_norms.unsqueeze(1)
