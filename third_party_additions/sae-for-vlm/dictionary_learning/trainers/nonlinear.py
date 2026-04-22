"""
Nonlinear SAE trainer wrappers.

Thin subclasses of the linear trainers that inject nonlinear SAE dict_class
via functools.partial. All loss/update logic is inherited unchanged, except
for JumpReLU which must override loss() because the parent directly accesses
self.ae.W_enc / self.ae.b_enc (which don't exist in the MLP encoder).
"""

from collections import namedtuple
from functools import partial
from typing import Optional

import torch
from torch import nn

from ..nonlinear import (
    NonlinearAutoEncoder,
    NonlinearAutoEncoderTopK,
    NonlinearGatedAutoEncoder,
    NonlinearJumpReluAutoEncoder,
    ResNetAutoEncoder,
    ResNetAutoEncoderTopK,
    ResNetGatedAutoEncoder,
    ResNetJumpReluAutoEncoder,
)
from .gdm import GatedSAETrainer
from .jumprelu import JumpReLUFunction, JumpReluTrainer, StepFunction
from .standard import StandardTrainer
from .top_k import TopKTrainer
from .trainer import (
    SAETrainer,
    get_lr_schedule,
    get_sparsity_warmup_fn,
    remove_gradient_parallel_to_decoder_directions,
    set_decoder_norm_to_unit_norm,
)

# ── NonlinearStandardTrainer ────────────────────────────────────────────────


class NonlinearStandardTrainer(StandardTrainer):
    """Standard trainer with nonlinear MLP encoder."""

    def __init__(
        self,
        *args,
        num_layers: int = 3,
        encoder_dropout: float = 0.1,
        **kwargs,
    ):
        kwargs["dict_class"] = partial(
            NonlinearAutoEncoder,
            num_layers=num_layers,
            dropout=encoder_dropout,
            encoder_layer_dims=kwargs.pop("encoder_layer_dims", None),
        )
        kwargs.setdefault("wandb_name", "NonlinearStandardTrainer")
        super().__init__(*args, **kwargs)

    @property
    def config(self):
        cfg = super().config
        cfg["dict_class"] = "NonlinearAutoEncoder"
        cfg["trainer_class"] = "NonlinearStandardTrainer"
        cfg["num_layers"] = self.ae.num_layers
        cfg["encoder_dropout"] = self.ae.dropout
        return cfg


# ── NonlinearTopKTrainer ────────────────────────────────────────────────────


class NonlinearTopKTrainer(TopKTrainer):
    """TopK trainer with nonlinear MLP encoder."""

    def __init__(
        self,
        *args,
        num_layers: int = 3,
        encoder_dropout: float = 0.1,
        **kwargs,
    ):
        kwargs["dict_class"] = partial(
            NonlinearAutoEncoderTopK,
            num_layers=num_layers,
            dropout=encoder_dropout,
            encoder_layer_dims=kwargs.pop("encoder_layer_dims", None),
        )
        kwargs.setdefault("wandb_name", "NonlinearTopKTrainer")
        super().__init__(*args, **kwargs)

    @property
    def config(self):
        cfg = super().config
        cfg["dict_class"] = "NonlinearAutoEncoderTopK"
        cfg["trainer_class"] = "NonlinearTopKTrainer"
        cfg["num_layers"] = self.ae.num_layers
        cfg["encoder_dropout"] = self.ae.dropout
        return cfg


# ── NonlinearGatedSAETrainer ────────────────────────────────────────────────


class NonlinearGatedSAETrainer(GatedSAETrainer):
    """Gated SAE trainer with nonlinear MLP gating path."""

    def __init__(
        self,
        *args,
        num_layers: int = 3,
        encoder_dropout: float = 0.1,
        **kwargs,
    ):
        kwargs["dict_class"] = partial(
            NonlinearGatedAutoEncoder,
            num_layers=num_layers,
            dropout=encoder_dropout,
            encoder_layer_dims=kwargs.pop("encoder_layer_dims", None),
        )
        kwargs.setdefault("wandb_name", "NonlinearGatedSAETrainer")
        super().__init__(*args, **kwargs)

    @property
    def config(self):
        cfg = super().config
        cfg["dict_class"] = "NonlinearGatedAutoEncoder"
        cfg["trainer_class"] = "NonlinearGatedSAETrainer"
        cfg["num_layers"] = self.ae.num_layers
        cfg["encoder_dropout"] = self.ae.dropout
        return cfg


# ── NonlinearJumpReluTrainer ────────────────────────────────────────────────


class NonlinearJumpReluTrainer(nn.Module, SAETrainer):
    """
    JumpReLU trainer with nonlinear MLP encoder.

    Must override loss() because the parent JumpReluTrainer directly accesses
    self.ae.W_enc / self.ae.b_enc for the pre_jump computation, which don't
    exist in the nonlinear MLP encoder. Instead, we call
    self.ae.encode(x, output_pre_jump=True) to get pre_jump activations.
    """

    def __init__(
        self,
        steps: int,
        activation_dim: int,
        dict_size: int,
        layer: int,
        lm_name: str,
        num_layers: int = 3,
        encoder_dropout: float = 0.1,
        encoder_layer_dims: list[int] | None = None,
        seed: Optional[int] = None,
        lr: float = 7e-5,
        bandwidth: float = 0.001,
        sparsity_penalty: float = 1.0,
        warmup_steps: int = 1000,
        sparsity_warmup_steps: Optional[int] = 2000,
        decay_start: Optional[int] = None,
        target_l0: float = 20.0,
        device: str = "cpu",
        wandb_name: str = "NonlinearJumpReluTrainer",
        submodule_name: Optional[str] = None,
    ):
        super().__init__()

        assert layer is not None and lm_name is not None
        self.lm_name = lm_name
        self.layer = layer
        self.submodule_name = submodule_name
        self.device = device
        self.steps = steps
        self.lr = lr
        self.seed = seed

        self.bandwidth = bandwidth
        self.sparsity_coefficient = sparsity_penalty
        self.warmup_steps = warmup_steps
        self.sparsity_warmup_steps = sparsity_warmup_steps
        self.decay_start = decay_start
        self.target_l0 = target_l0
        self.wandb_name = wandb_name

        if seed is not None:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        self.ae = NonlinearJumpReluAutoEncoder(
            activation_dim=activation_dim,
            dict_size=dict_size,
            num_layers=num_layers,
            dropout=encoder_dropout,
            device=device,
            encoder_layer_dims=encoder_layer_dims,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            self.ae.parameters(), lr=lr, betas=(0.0, 0.999), eps=1e-8
        )

        lr_fn = get_lr_schedule(
            steps,
            warmup_steps,
            decay_start,
            resample_steps=None,
            sparsity_warmup_steps=sparsity_warmup_steps,
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lr_lambda=lr_fn
        )
        self.sparsity_warmup_fn = get_sparsity_warmup_fn(steps, sparsity_warmup_steps)

        self.dead_feature_threshold = 10_000_000
        self.num_tokens_since_fired = torch.zeros(
            dict_size, dtype=torch.long, device=device
        )
        self.dead_features = -1
        self.logging_parameters = ["dead_features"]

    def loss(self, x: torch.Tensor, step: int, logging=False, **_):
        sparsity_scale = self.sparsity_warmup_fn(step)

        # Use encode() with output_pre_jump instead of manual W_enc @ x + b_enc
        f, pre_jump = self.ae.encode(x, output_pre_jump=True)

        active_indices = f.sum(0) > 0
        did_fire = torch.zeros_like(self.num_tokens_since_fired, dtype=torch.bool)
        did_fire[active_indices] = True
        self.num_tokens_since_fired += x.size(0)
        self.num_tokens_since_fired[active_indices] = 0
        self.dead_features = (
            (self.num_tokens_since_fired > self.dead_feature_threshold).sum().item()
        )

        recon = self.ae.decode(f)
        recon_loss = (x - recon).pow(2).sum(dim=-1).mean()
        l0 = StepFunction.apply(f, self.ae.threshold, self.bandwidth).sum(dim=-1).mean()

        sparsity_loss = (
            self.sparsity_coefficient
            * ((l0 / self.target_l0) - 1).pow(2)
            * sparsity_scale
        )
        loss = recon_loss + sparsity_loss

        if not logging:
            return loss
        else:
            return namedtuple("LossLog", ["x", "recon", "f", "losses"])(
                x,
                recon,
                f,
                {"l2_loss": recon_loss.item(), "loss": loss.item()},
            )

    def update(self, step, x):
        x = x.to(self.device)
        loss = self.loss(x, step=step)
        loss.backward()

        # Constrain decoder norm (W_dec is nn.Parameter, not nn.Linear)
        self.ae.W_dec.grad = remove_gradient_parallel_to_decoder_directions(
            self.ae.W_dec.T,
            self.ae.W_dec.grad.T,
            self.ae.activation_dim,
            self.ae.dict_size,
        ).T
        torch.nn.utils.clip_grad_norm_(self.ae.parameters(), 1.0)

        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad()

        self.ae.W_dec.data = set_decoder_norm_to_unit_norm(
            self.ae.W_dec.T, self.ae.activation_dim, self.ae.dict_size
        ).T

        return loss.item()

    @property
    def config(self):
        return {
            "trainer_class": "NonlinearJumpReluTrainer",
            "dict_class": "NonlinearJumpReluAutoEncoder",
            "lr": self.lr,
            "steps": self.steps,
            "seed": self.seed,
            "activation_dim": self.ae.activation_dim,
            "dict_size": self.ae.dict_size,
            "device": self.device,
            "layer": self.layer,
            "lm_name": self.lm_name,
            "wandb_name": self.wandb_name,
            "submodule_name": self.submodule_name,
            "bandwidth": self.bandwidth,
            "sparsity_penalty": self.sparsity_coefficient,
            "sparsity_warmup_steps": self.sparsity_warmup_steps,
            "target_l0": self.target_l0,
            "num_layers": self.ae.num_layers,
            "encoder_dropout": self.ae.dropout,
        }


# ══════════════════════════════════════════════════════════════════════════════
# ResNet trainer wrappers — same pattern as nonlinear but with ResNet SAE classes
# ══════════════════════════════════════════════════════════════════════════════

# ── ResNetStandardTrainer ────────────────────────────────────────────────


class ResNetStandardTrainer(StandardTrainer):
    """Standard trainer with ResNet (MLP + skip) encoder."""

    def __init__(
        self,
        *args,
        num_layers: int = 3,
        encoder_dropout: float = 0.1,
        **kwargs,
    ):
        warmstart_path = kwargs.pop("warmstart_path", None)
        warmstart_norm_factor = kwargs.pop("warmstart_norm_factor", None)
        mlp_freeze_steps = int(kwargs.pop("mlp_freeze_steps", 0))
        kwargs["dict_class"] = partial(
            ResNetAutoEncoder,
            num_layers=num_layers,
            dropout=encoder_dropout,
            encoder_layer_dims=kwargs.pop("encoder_layer_dims", None),
            encoder_layer_norm=kwargs.pop("encoder_layer_norm", True),
            encoder_activation=kwargs.pop("encoder_activation", "relu"),
            zero_init_mlp_final=kwargs.pop("zero_init_mlp_final", False),
            learnable_gate=kwargs.pop("learnable_gate", False),
            mlp_freeze_steps=mlp_freeze_steps,
        )
        kwargs.setdefault("wandb_name", "ResNetStandardTrainer")
        super().__init__(*args, **kwargs)
        self.mlp_freeze_steps = mlp_freeze_steps
        if warmstart_path is not None:
            from ..warmstart import warmstart_resnet_from_linear

            warmstart_resnet_from_linear(
                self.ae, warmstart_path, "ResNetAutoEncoder", warmstart_norm_factor
            )

    def update(self, step, activations):
        if self.mlp_freeze_steps > 0:
            self.ae.mlp_gate.fill_(1.0 if step >= self.mlp_freeze_steps else 0.0)
        return super().update(step, activations)

    @property
    def config(self):
        cfg = super().config
        cfg["dict_class"] = "ResNetAutoEncoder"
        cfg["trainer_class"] = "ResNetStandardTrainer"
        cfg["num_layers"] = self.ae.num_layers
        cfg["encoder_dropout"] = self.ae.dropout
        cfg["mlp_freeze_steps"] = self.mlp_freeze_steps
        return cfg


# ── ResNetTopKTrainer ────────────────────────────────────────────────────


class ResNetTopKTrainer(TopKTrainer):
    """TopK trainer with ResNet (MLP + skip) encoder."""

    def __init__(
        self,
        *args,
        num_layers: int = 3,
        encoder_dropout: float = 0.1,
        **kwargs,
    ):
        warmstart_path = kwargs.pop("warmstart_path", None)
        warmstart_norm_factor = kwargs.pop("warmstart_norm_factor", None)
        mlp_freeze_steps = int(kwargs.pop("mlp_freeze_steps", 0))
        kwargs["dict_class"] = partial(
            ResNetAutoEncoderTopK,
            num_layers=num_layers,
            dropout=encoder_dropout,
            encoder_layer_dims=kwargs.pop("encoder_layer_dims", None),
            encoder_layer_norm=kwargs.pop("encoder_layer_norm", True),
            encoder_activation=kwargs.pop("encoder_activation", "relu"),
            zero_init_mlp_final=kwargs.pop("zero_init_mlp_final", False),
            learnable_gate=kwargs.pop("learnable_gate", False),
            mlp_freeze_steps=mlp_freeze_steps,
        )
        kwargs.setdefault("wandb_name", "ResNetTopKTrainer")
        super().__init__(*args, **kwargs)
        self.mlp_freeze_steps = mlp_freeze_steps
        if warmstart_path is not None:
            from ..warmstart import warmstart_resnet_from_linear

            warmstart_resnet_from_linear(
                self.ae, warmstart_path, "ResNetAutoEncoderTopK", warmstart_norm_factor
            )

    def update(self, step, x):
        if self.mlp_freeze_steps > 0:
            self.ae.mlp_gate.fill_(1.0 if step >= self.mlp_freeze_steps else 0.0)
        return super().update(step, x)

    @property
    def config(self):
        cfg = super().config
        cfg["dict_class"] = "ResNetAutoEncoderTopK"
        cfg["trainer_class"] = "ResNetTopKTrainer"
        cfg["num_layers"] = self.ae.num_layers
        cfg["encoder_dropout"] = self.ae.dropout
        cfg["mlp_freeze_steps"] = self.mlp_freeze_steps
        return cfg


# ── ResNetGatedSAETrainer ────────────────────────────────────────────────


class ResNetGatedSAETrainer(GatedSAETrainer):
    """Gated SAE trainer with ResNet gating path."""

    def __init__(
        self,
        *args,
        num_layers: int = 3,
        encoder_dropout: float = 0.1,
        **kwargs,
    ):
        kwargs["dict_class"] = partial(
            ResNetGatedAutoEncoder,
            num_layers=num_layers,
            dropout=encoder_dropout,
            encoder_layer_dims=kwargs.pop("encoder_layer_dims", None),
            encoder_layer_norm=kwargs.pop("encoder_layer_norm", True),
            encoder_activation=kwargs.pop("encoder_activation", "relu"),
        )
        kwargs.setdefault("wandb_name", "ResNetGatedSAETrainer")
        super().__init__(*args, **kwargs)

    @property
    def config(self):
        cfg = super().config
        cfg["dict_class"] = "ResNetGatedAutoEncoder"
        cfg["trainer_class"] = "ResNetGatedSAETrainer"
        cfg["num_layers"] = self.ae.num_layers
        cfg["encoder_dropout"] = self.ae.dropout
        return cfg


# ── ResNetJumpReluTrainer ────────────────────────────────────────────────


class ResNetJumpReluTrainer(nn.Module, SAETrainer):
    """
    JumpReLU trainer with ResNet (MLP + skip) encoder.

    Standalone implementation (same reason as NonlinearJumpReluTrainer):
    parent JumpReluTrainer directly accesses self.ae.W_enc / self.ae.b_enc
    which don't exist in the ResNet encoder.
    """

    def __init__(
        self,
        steps: int,
        activation_dim: int,
        dict_size: int,
        layer: int,
        lm_name: str,
        num_layers: int = 3,
        encoder_dropout: float = 0.1,
        encoder_layer_dims: list[int] | None = None,
        encoder_layer_norm: bool = True,
        encoder_activation: str = "relu",
        seed: Optional[int] = None,
        lr: float = 7e-5,
        bandwidth: float = 0.001,
        sparsity_penalty: float = 1.0,
        warmup_steps: int = 1000,
        sparsity_warmup_steps: Optional[int] = 2000,
        decay_start: Optional[int] = None,
        target_l0: float = 20.0,
        device: str = "cpu",
        wandb_name: str = "ResNetJumpReluTrainer",
        submodule_name: Optional[str] = None,
    ):
        super().__init__()

        assert layer is not None and lm_name is not None
        self.lm_name = lm_name
        self.layer = layer
        self.submodule_name = submodule_name
        self.device = device
        self.steps = steps
        self.lr = lr
        self.seed = seed

        self.bandwidth = bandwidth
        self.sparsity_coefficient = sparsity_penalty
        self.warmup_steps = warmup_steps
        self.sparsity_warmup_steps = sparsity_warmup_steps
        self.decay_start = decay_start
        self.target_l0 = target_l0
        self.wandb_name = wandb_name
        self.encoder_layer_norm = encoder_layer_norm
        self.encoder_activation = encoder_activation

        if seed is not None:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        self.ae = ResNetJumpReluAutoEncoder(
            activation_dim=activation_dim,
            dict_size=dict_size,
            num_layers=num_layers,
            dropout=encoder_dropout,
            device=device,
            encoder_layer_dims=encoder_layer_dims,
            encoder_layer_norm=encoder_layer_norm,
            encoder_activation=encoder_activation,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            self.ae.parameters(), lr=lr, betas=(0.0, 0.999), eps=1e-8
        )

        lr_fn = get_lr_schedule(
            steps,
            warmup_steps,
            decay_start,
            resample_steps=None,
            sparsity_warmup_steps=sparsity_warmup_steps,
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lr_lambda=lr_fn
        )
        self.sparsity_warmup_fn = get_sparsity_warmup_fn(steps, sparsity_warmup_steps)

        self.dead_feature_threshold = 10_000_000
        self.num_tokens_since_fired = torch.zeros(
            dict_size, dtype=torch.long, device=device
        )
        self.dead_features = -1
        self.logging_parameters = ["dead_features"]

    def loss(self, x: torch.Tensor, step: int, logging=False, **_):
        sparsity_scale = self.sparsity_warmup_fn(step)

        f, pre_jump = self.ae.encode(x, output_pre_jump=True)

        active_indices = f.sum(0) > 0
        did_fire = torch.zeros_like(self.num_tokens_since_fired, dtype=torch.bool)
        did_fire[active_indices] = True
        self.num_tokens_since_fired += x.size(0)
        self.num_tokens_since_fired[active_indices] = 0
        self.dead_features = (
            (self.num_tokens_since_fired > self.dead_feature_threshold).sum().item()
        )

        recon = self.ae.decode(f)
        recon_loss = (x - recon).pow(2).sum(dim=-1).mean()
        l0 = StepFunction.apply(f, self.ae.threshold, self.bandwidth).sum(dim=-1).mean()

        sparsity_loss = (
            self.sparsity_coefficient
            * ((l0 / self.target_l0) - 1).pow(2)
            * sparsity_scale
        )
        loss = recon_loss + sparsity_loss

        if not logging:
            return loss
        else:
            return namedtuple("LossLog", ["x", "recon", "f", "losses"])(
                x,
                recon,
                f,
                {"l2_loss": recon_loss.item(), "loss": loss.item()},
            )

    def update(self, step, x):
        x = x.to(self.device)
        loss = self.loss(x, step=step)
        loss.backward()

        self.ae.W_dec.grad = remove_gradient_parallel_to_decoder_directions(
            self.ae.W_dec.T,
            self.ae.W_dec.grad.T,
            self.ae.activation_dim,
            self.ae.dict_size,
        ).T
        torch.nn.utils.clip_grad_norm_(self.ae.parameters(), 1.0)

        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad()

        self.ae.W_dec.data = set_decoder_norm_to_unit_norm(
            self.ae.W_dec.T, self.ae.activation_dim, self.ae.dict_size
        ).T

        return loss.item()

    @property
    def config(self):
        return {
            "trainer_class": "ResNetJumpReluTrainer",
            "dict_class": "ResNetJumpReluAutoEncoder",
            "lr": self.lr,
            "steps": self.steps,
            "seed": self.seed,
            "activation_dim": self.ae.activation_dim,
            "dict_size": self.ae.dict_size,
            "device": self.device,
            "layer": self.layer,
            "lm_name": self.lm_name,
            "wandb_name": self.wandb_name,
            "submodule_name": self.submodule_name,
            "bandwidth": self.bandwidth,
            "sparsity_penalty": self.sparsity_coefficient,
            "sparsity_warmup_steps": self.sparsity_warmup_steps,
            "target_l0": self.target_l0,
            "num_layers": self.ae.num_layers,
            "encoder_dropout": self.ae.dropout,
        }
