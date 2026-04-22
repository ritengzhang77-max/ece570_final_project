"""
Matryoshka nonlinear and ResNet SAE autoencoders + trainers.

Combines multi-width reconstruction loss (from MatroyshkaBatchTopKSAE/Trainer)
with nonlinear MLP / ResNet encoders (from nonlinear.py).

Classes:
  - MatryoshkaNonlinearBatchTopKSAE   (MLP encoder + group-based batch TopK)
  - MatryoshkaResNetBatchTopKSAE      (ResNet encoder + group-based batch TopK)
  - MatryoshkaNonlinearBatchTopKTrainer
  - MatryoshkaResNetBatchTopKTrainer
"""

from functools import partial
from typing import Optional

import torch as t
import torch.nn as nn
import torch.nn.functional as F

from ..dictionary import Dictionary
from ..nonlinear import (
    _apply_resnet_extras,
    _build_encoder_layer_dims,
    _build_mlp_layers,
    _build_resnet_mlp_layers,
    _mlp_encode_hidden,
    _resnet_encode_pre,
)
from .matroyshka_batch_top_k import MatroyshkaBatchTopKTrainer
from .trainer import set_decoder_norm_to_unit_norm

# ═══════════════════════════════════════════════════════════════════════════════
# SAE classes
# ═══════════════════════════════════════════════════════════════════════════════


class MatryoshkaNonlinearBatchTopKSAE(Dictionary, nn.Module):
    """
    Matryoshka SAE with nonlinear MLP encoder.

    Combines:
      - Multi-layer MLP encoder (GELU hidden + ReLU final) from NonlinearAutoEncoderTopK
      - Group-based batch TopK sparsity + W_dec as nn.Parameter from MatroyshkaBatchTopKSAE
    """

    def __init__(
        self,
        activation_dim: int,
        dict_size: int,
        k: int,
        group_sizes: list[int],
        num_layers: int = 3,
        dropout: float = 0.1,
        encoder_layer_dims: list[int] | None = None,
    ):
        super().__init__()
        self.activation_dim = activation_dim
        self.dict_size = dict_size
        self.num_layers = num_layers
        self.dropout = dropout

        # ── Group setup (from MatroyshkaBatchTopKSAE) ──
        assert sum(group_sizes) == dict_size, "group sizes must sum to dict_size"
        assert all(s > 0 for s in group_sizes), "all group sizes must be positive"
        assert isinstance(k, int) and k > 0, f"k={k} must be a positive integer"

        self.register_buffer("k", t.tensor(k, dtype=t.int))
        self.register_buffer("threshold", t.tensor(-1.0, dtype=t.float32))

        self.active_groups = len(group_sizes)
        self.group_indices = [0] + list(t.cumsum(t.tensor(group_sizes), dim=0))
        self.register_buffer("group_sizes", t.tensor(group_sizes))

        # ── Nonlinear MLP encoder ──
        self.encoder_layer_dims = _build_encoder_layer_dims(
            activation_dim,
            dict_size,
            num_layers,
            encoder_layer_dims=encoder_layer_dims,
        )
        self.encoder_layers = _build_mlp_layers(self.encoder_layer_dims)

        # ── Decoder as nn.Parameter (for group slicing in trainer loss) ──
        self.W_dec = nn.Parameter(
            nn.init.kaiming_uniform_(t.empty(dict_size, activation_dim))
        )
        self.b_dec = nn.Parameter(t.zeros(activation_dim))
        self.W_dec.data = set_decoder_norm_to_unit_norm(
            self.W_dec.data.T, activation_dim, dict_size
        ).T

    def encode(
        self, x: t.Tensor, return_active: bool = False, use_threshold: bool = True
    ):
        h = _mlp_encode_hidden(
            x - self.b_dec, self.encoder_layers, self.dropout, self.training
        )
        post_relu = F.relu(self.encoder_layers[-1](h))

        if use_threshold:
            encoded = post_relu * (post_relu > self.threshold)
        else:
            flattened = post_relu.flatten()
            topk = flattened.topk(self.k * x.size(0), sorted=False, dim=-1)
            encoded = (
                t.zeros_like(flattened)
                .scatter_(-1, topk.indices, topk.values)
                .reshape(post_relu.shape)
            )

        max_act_index = self.group_indices[self.active_groups]
        encoded[:, max_act_index:] = 0

        if return_active:
            return encoded, encoded.sum(0) > 0, post_relu
        return encoded

    def decode(self, x: t.Tensor) -> t.Tensor:
        return x @ self.W_dec + self.b_dec

    def forward(self, x: t.Tensor, output_features: bool = False):
        f = self.encode(x)
        x_hat = self.decode(f)
        if output_features:
            return x_hat, f
        return x_hat

    def scale_biases(self, scale: float):
        self.encoder_layers[0].weight.data /= scale
        self.b_dec.data *= scale
        if self.threshold >= 0:
            self.threshold *= scale

    @classmethod
    def from_pretrained(cls, path, k=None, device=None, **kwargs):
        state_dict = t.load(path, map_location="cpu", weights_only=False)
        activation_dim = state_dict["b_dec"].shape[0]
        dict_size = state_dict["W_dec"].shape[0]
        if k is None:
            k = state_dict["k"].item()
        group_sizes = state_dict["group_sizes"].tolist()
        num_layers = sum(
            1
            for key in state_dict
            if key.startswith("encoder_layers.") and key.endswith(".weight")
        )
        ae = cls(activation_dim, dict_size, k, group_sizes, num_layers=num_layers)
        ae.load_state_dict(state_dict)
        if device is not None:
            ae.to(device)
        return ae


class MatryoshkaResNetBatchTopKSAE(Dictionary, nn.Module):
    """
    Matryoshka SAE with ResNet (MLP + linear skip) encoder.

    Combines:
      - ResNet encoder (MLP small-init + skip projection) from ResNetAutoEncoderTopK
      - Group-based batch TopK sparsity + W_dec as nn.Parameter from MatroyshkaBatchTopKSAE
    """

    def __init__(
        self,
        activation_dim: int,
        dict_size: int,
        k: int,
        group_sizes: list[int],
        num_layers: int = 3,
        dropout: float = 0.1,
        encoder_layer_dims: list[int] | None = None,
        encoder_layer_norm: bool = True,
        encoder_activation: str = "relu",
        zero_init_mlp_final: bool = False,
        learnable_gate: bool = False,
        mlp_freeze_steps: int = 0,
    ):
        super().__init__()
        self.activation_dim = activation_dim
        self.dict_size = dict_size
        self.num_layers = num_layers
        self.dropout = dropout

        # ── Group setup ──
        assert sum(group_sizes) == dict_size, "group sizes must sum to dict_size"
        assert all(s > 0 for s in group_sizes), "all group sizes must be positive"
        assert isinstance(k, int) and k > 0, f"k={k} must be a positive integer"

        self.register_buffer("k", t.tensor(k, dtype=t.int))
        self.register_buffer("threshold", t.tensor(-1.0, dtype=t.float32))

        self.active_groups = len(group_sizes)
        self.group_indices = [0] + list(t.cumsum(t.tensor(group_sizes), dim=0))
        self.register_buffer("group_sizes", t.tensor(group_sizes))

        # ── Encoder activation + LayerNorm ──
        self.act_fn = F.relu if encoder_activation == "relu" else F.gelu

        # ── ResNet encoder: MLP path (small init) + skip path ──
        self.encoder_layer_dims = _build_encoder_layer_dims(
            activation_dim,
            dict_size,
            num_layers,
            encoder_layer_dims=encoder_layer_dims,
        )
        self.encoder_layers = _build_resnet_mlp_layers(self.encoder_layer_dims)
        _apply_resnet_extras(
            self,
            self.encoder_layers,
            zero_init_mlp_final,
            learnable_gate,
            mlp_freeze_steps=mlp_freeze_steps,
        )

        # Optional LayerNorm after each hidden layer
        if encoder_layer_norm and len(self.encoder_layer_dims) > 2:
            self.ln_layers = nn.ModuleList(
                [nn.LayerNorm(dim) for dim in self.encoder_layer_dims[1:-1]]
            )
        else:
            self.ln_layers = None

        self.W_skip = nn.Parameter(t.empty(activation_dim, dict_size))
        nn.init.kaiming_uniform_(self.W_skip, a=0.0)
        self.b_skip = nn.Parameter(t.zeros(dict_size))

        # ── Decoder as nn.Parameter ──
        self.W_dec = nn.Parameter(
            nn.init.kaiming_uniform_(t.empty(dict_size, activation_dim))
        )
        self.b_dec = nn.Parameter(t.zeros(activation_dim))
        self.W_dec.data = set_decoder_norm_to_unit_norm(
            self.W_dec.data.T, activation_dim, dict_size
        ).T

    def _mlp_alpha(self):
        if self.mlp_freeze_steps > 0:
            return self.mlp_gate
        if self.learnable_gate:
            return self.alpha
        return None

    def encode(
        self, x: t.Tensor, return_active: bool = False, use_threshold: bool = True
    ):
        pre_act = _resnet_encode_pre(
            x - self.b_dec,
            self.encoder_layers,
            self.W_skip,
            self.b_skip,
            self.dropout,
            self.training,
            act_fn=self.act_fn,
            ln_layers=self.ln_layers,
            alpha=self._mlp_alpha(),
        )
        post_relu = F.relu(pre_act)

        if use_threshold:
            encoded = post_relu * (post_relu > self.threshold)
        else:
            flattened = post_relu.flatten()
            topk = flattened.topk(self.k * x.size(0), sorted=False, dim=-1)
            encoded = (
                t.zeros_like(flattened)
                .scatter_(-1, topk.indices, topk.values)
                .reshape(post_relu.shape)
            )

        max_act_index = self.group_indices[self.active_groups]
        encoded[:, max_act_index:] = 0

        if return_active:
            return encoded, encoded.sum(0) > 0, post_relu
        return encoded

    def decode(self, x: t.Tensor) -> t.Tensor:
        return x @ self.W_dec + self.b_dec

    def forward(self, x: t.Tensor, output_features: bool = False):
        f = self.encode(x)
        x_hat = self.decode(f)
        if output_features:
            return x_hat, f
        return x_hat

    def scale_biases(self, scale: float):
        self.encoder_layers[0].weight.data /= scale
        self.W_skip.data /= scale
        self.W_dec.data *= scale
        self.b_dec.data *= scale
        # NOTE: threshold is NOT scaled — encoder produces same z as training

    @classmethod
    def from_pretrained(cls, path, k=None, device=None, **kwargs):
        state_dict = t.load(path, map_location="cpu", weights_only=False)
        activation_dim = state_dict["b_dec"].shape[0]
        dict_size = state_dict["W_dec"].shape[0]
        if k is None:
            k = state_dict["k"].item()
        group_sizes = state_dict["group_sizes"].tolist()
        num_layers = sum(
            1
            for key in state_dict
            if key.startswith("encoder_layers.") and key.endswith(".weight")
        )
        has_ln = any(k_.startswith("ln_layers.") for k_ in state_dict)
        ae = cls(
            activation_dim,
            dict_size,
            k,
            group_sizes,
            num_layers=num_layers,
            encoder_layer_norm=has_ln,
        )
        ae.load_state_dict(state_dict)
        if device is not None:
            ae.to(device)
        return ae


# ═══════════════════════════════════════════════════════════════════════════════
# Trainer classes — extend MatroyshkaBatchTopKTrainer with nonlinear/resnet SAEs
# ═══════════════════════════════════════════════════════════════════════════════


class MatryoshkaNonlinearBatchTopKTrainer(MatroyshkaBatchTopKTrainer):
    """Matryoshka BatchTopK trainer with nonlinear MLP encoder."""

    def __init__(
        self,
        *args,
        num_layers: int = 3,
        encoder_dropout: float = 0.1,
        encoder_layer_dims: list[int] | None = None,
        **kwargs,
    ):
        kwargs["dict_class"] = partial(
            MatryoshkaNonlinearBatchTopKSAE,
            num_layers=num_layers,
            dropout=encoder_dropout,
            encoder_layer_dims=encoder_layer_dims,
        )
        kwargs.setdefault("wandb_name", "MatryoshkaNonlinearBatchTopKTrainer")
        super().__init__(*args, **kwargs)

    @property
    def config(self):
        cfg = super().config
        cfg["trainer_class"] = "MatryoshkaNonlinearBatchTopKTrainer"
        cfg["dict_class"] = "MatryoshkaNonlinearBatchTopKSAE"
        cfg["num_layers"] = self.ae.num_layers
        cfg["encoder_dropout"] = self.ae.dropout
        return cfg


class MatryoshkaResNetBatchTopKTrainer(MatroyshkaBatchTopKTrainer):
    """Matryoshka BatchTopK trainer with ResNet (MLP + skip) encoder."""

    def __init__(
        self,
        *args,
        num_layers: int = 3,
        encoder_dropout: float = 0.1,
        encoder_layer_dims: list[int] | None = None,
        **kwargs,
    ):
        warmstart_path = kwargs.pop("warmstart_path", None)
        warmstart_norm_factor = kwargs.pop("warmstart_norm_factor", None)
        mlp_freeze_steps = int(kwargs.pop("mlp_freeze_steps", 0))
        kwargs["dict_class"] = partial(
            MatryoshkaResNetBatchTopKSAE,
            num_layers=num_layers,
            dropout=encoder_dropout,
            encoder_layer_dims=encoder_layer_dims,
            encoder_layer_norm=kwargs.pop("encoder_layer_norm", True),
            encoder_activation=kwargs.pop("encoder_activation", "relu"),
            zero_init_mlp_final=kwargs.pop("zero_init_mlp_final", False),
            learnable_gate=kwargs.pop("learnable_gate", False),
            mlp_freeze_steps=mlp_freeze_steps,
        )
        kwargs.setdefault("wandb_name", "MatryoshkaResNetBatchTopKTrainer")
        super().__init__(*args, **kwargs)
        self.mlp_freeze_steps = mlp_freeze_steps
        if warmstart_path is not None:
            from ..warmstart import warmstart_resnet_from_linear

            warmstart_resnet_from_linear(
                self.ae,
                warmstart_path,
                "MatryoshkaResNetBatchTopKSAE",
                warmstart_norm_factor,
            )

    def update(self, step, x):
        if self.mlp_freeze_steps > 0:
            self.ae.mlp_gate.fill_(1.0 if step >= self.mlp_freeze_steps else 0.0)
        return super().update(step, x)

    @property
    def config(self):
        cfg = super().config
        cfg["trainer_class"] = "MatryoshkaResNetBatchTopKTrainer"
        cfg["dict_class"] = "MatryoshkaResNetBatchTopKSAE"
        cfg["num_layers"] = self.ae.num_layers
        cfg["encoder_dropout"] = self.ae.dropout
        cfg["mlp_freeze_steps"] = self.mlp_freeze_steps
        return cfg
