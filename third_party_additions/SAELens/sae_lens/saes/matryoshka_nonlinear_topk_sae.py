"""
Matryoshka variants of nonlinear and ResNet TopK SAEs.

Adds nested multi-width reconstruction losses during training to encourage
feature hierarchy, following the Matryoshka SAE approach (arXiv:2503.17547).

After training, saved as their base architecture (NonlinearTopK / ResNetTopK).
"""

import warnings
from dataclasses import dataclass, field

import torch
from typing_extensions import override

from sae_lens.saes.nonlinear_topk_sae import (
    NonlinearTopKTrainingSAE,
    NonlinearTopKTrainingSAEConfig,
)
from sae_lens.saes.nonlinear_resnet_topk_sae import (
    NonlinearResNetTopKTrainingSAE,
    NonlinearResNetTopKTrainingSAEConfig,
)
from sae_lens.saes.sae import TrainStepInput, TrainStepOutput
from sae_lens.saes.topk_sae import _sparse_matmul_nd


# ═══════════════════════════════════════════════════════════════════════════════
# Shared validation
# ═══════════════════════════════════════════════════════════════════════════════


def _validate_matryoshka_widths(matryoshka_widths: list[int], d_sae: int) -> None:
    if matryoshka_widths[-1] != d_sae:
        warnings.warn(
            "WARNING: The final matryoshka level width is not set to cfg.d_sae. "
            "A final matryoshka level of width=cfg.d_sae will be added."
        )
        matryoshka_widths.append(d_sae)

    for prev, curr in zip(matryoshka_widths[:-1], matryoshka_widths[1:]):
        if prev >= curr:
            raise ValueError("cfg.matryoshka_widths must be strictly increasing.")

    if len(matryoshka_widths) == 1:
        warnings.warn(
            "WARNING: You have only set one matryoshka level. "
            "This is equivalent to a standard SAE and is likely not what you want."
        )


def _decode_matryoshka_level(
    sae,
    feature_acts: torch.Tensor,
    width: int,
    inv_W_dec_norm: torch.Tensor,
) -> torch.Tensor:
    """Decode feature activations at a matryoshka level (first `width` features)."""
    inner_feature_acts = feature_acts[:, :width]
    if sae.cfg.rescale_acts_by_decoder_norm:
        inner_feature_acts = inner_feature_acts * inv_W_dec_norm[:width]
    if inner_feature_acts.is_sparse:
        sae_out_pre = _sparse_matmul_nd(inner_feature_acts, sae.W_dec[:width]) + sae.b_dec
    else:
        sae_out_pre = inner_feature_acts @ sae.W_dec[:width] + sae.b_dec
    sae_out_pre = sae.run_time_activation_norm_fn_out(sae_out_pre)
    return sae.reshape_fn_out(sae_out_pre, sae.d_head)


# ═══════════════════════════════════════════════════════════════════════════════
# Matryoshka Nonlinear TopK
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class MatryoshkaNonlinearTopKTrainingSAEConfig(NonlinearTopKTrainingSAEConfig):
    """
    Training config for Matryoshka + Nonlinear TopK SAE.

    Adds nested reconstruction losses at intermediate widths during training.
    """

    matryoshka_widths: list[int] = field(default_factory=list)

    @override
    @classmethod
    def architecture(cls) -> str:
        return "matryoshka_nonlinear_topk"


class MatryoshkaNonlinearTopKTrainingSAE(NonlinearTopKTrainingSAE):
    """Nonlinear TopK SAE trained with Matryoshka multi-width reconstruction losses."""

    cfg: MatryoshkaNonlinearTopKTrainingSAEConfig  # type: ignore[assignment]

    def __init__(
        self, cfg: MatryoshkaNonlinearTopKTrainingSAEConfig, use_error_term: bool = False
    ):
        super().__init__(cfg, use_error_term)
        _validate_matryoshka_widths(cfg.matryoshka_widths, cfg.d_sae)

    @override
    def training_forward_pass(self, step_input: TrainStepInput) -> TrainStepOutput:
        base_output = super().training_forward_pass(step_input)
        inv_W_dec_norm = 1 / self.W_dec.norm(dim=-1)
        for width in self.cfg.matryoshka_widths[:-1]:
            inner_reconstruction = _decode_matryoshka_level(
                self, base_output.feature_acts, width, inv_W_dec_norm
            )
            inner_mse_loss = (
                self.mse_loss_fn(inner_reconstruction, step_input.sae_in)
                .sum(dim=-1)
                .mean()
            )
            base_output.losses[f"inner_mse_loss_{width}"] = inner_mse_loss
            base_output.loss = base_output.loss + inner_mse_loss
        return base_output


# ═══════════════════════════════════════════════════════════════════════════════
# Matryoshka ResNet TopK
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class MatryoshkaResNetTopKTrainingSAEConfig(NonlinearResNetTopKTrainingSAEConfig):
    """
    Training config for Matryoshka + ResNet TopK SAE.

    Adds nested reconstruction losses at intermediate widths during training.
    """

    matryoshka_widths: list[int] = field(default_factory=list)

    @override
    @classmethod
    def architecture(cls) -> str:
        return "matryoshka_nonlinear_resnet_topk"


class MatryoshkaResNetTopKTrainingSAE(NonlinearResNetTopKTrainingSAE):
    """ResNet TopK SAE trained with Matryoshka multi-width reconstruction losses."""

    cfg: MatryoshkaResNetTopKTrainingSAEConfig  # type: ignore[assignment]

    def __init__(
        self, cfg: MatryoshkaResNetTopKTrainingSAEConfig, use_error_term: bool = False
    ):
        super().__init__(cfg, use_error_term)
        _validate_matryoshka_widths(cfg.matryoshka_widths, cfg.d_sae)

    @override
    def training_forward_pass(self, step_input: TrainStepInput) -> TrainStepOutput:
        base_output = super().training_forward_pass(step_input)
        inv_W_dec_norm = 1 / self.W_dec.norm(dim=-1)
        for width in self.cfg.matryoshka_widths[:-1]:
            inner_reconstruction = _decode_matryoshka_level(
                self, base_output.feature_acts, width, inv_W_dec_norm
            )
            inner_mse_loss = (
                self.mse_loss_fn(inner_reconstruction, step_input.sae_in)
                .sum(dim=-1)
                .mean()
            )
            base_output.losses[f"inner_mse_loss_{width}"] = inner_mse_loss
            base_output.loss = base_output.loss + inner_mse_loss
        return base_output
