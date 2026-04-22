# ruff: noqa: E402
__version__ = "6.27.0"

import logging

logger = logging.getLogger(__name__)

from sae_lens.saes import (
    SAE,
    BatchTopKTrainingSAE,
    BatchTopKTrainingSAEConfig,
    GatedSAE,
    GatedSAEConfig,
    GatedTrainingSAE,
    GatedTrainingSAEConfig,
    JumpReLUSAE,
    JumpReLUSAEConfig,
    JumpReLUSkipTranscoder,
    JumpReLUSkipTranscoderConfig,
    JumpReLUTrainingSAE,
    JumpReLUTrainingSAEConfig,
    JumpReLUTranscoder,
    JumpReLUTranscoderConfig,
    MatchingPursuitSAE,
    MatchingPursuitSAEConfig,
    MatchingPursuitTrainingSAE,
    MatchingPursuitTrainingSAEConfig,
    MatryoshkaBatchTopKTrainingSAE,
    MatryoshkaBatchTopKTrainingSAEConfig,
    MatryoshkaNonlinearTopKTrainingSAE,
    MatryoshkaNonlinearTopKTrainingSAEConfig,
    MatryoshkaResNetTopKTrainingSAE,
    MatryoshkaResNetTopKTrainingSAEConfig,
    NonlinearGatedSAE,
    NonlinearGatedSAEConfig,
    NonlinearGatedTrainingSAE,
    NonlinearGatedTrainingSAEConfig,
    NonlinearJumpReLUSAE,
    NonlinearJumpReLUSAEConfig,
    NonlinearJumpReLUTrainingSAE,
    NonlinearJumpReLUTrainingSAEConfig,
    NonlinearResNetGatedSAE,
    NonlinearResNetGatedSAEConfig,
    NonlinearResNetGatedTrainingSAE,
    NonlinearResNetGatedTrainingSAEConfig,
    NonlinearResNetJumpReLUSAE,
    NonlinearResNetJumpReLUSAEConfig,
    NonlinearResNetJumpReLUTrainingSAE,
    NonlinearResNetJumpReLUTrainingSAEConfig,
    NonlinearResNetStandardSAE,
    NonlinearResNetStandardSAEConfig,
    NonlinearResNetStandardTrainingSAE,
    NonlinearResNetStandardTrainingSAEConfig,
    NonlinearResNetTopKSAE,
    NonlinearResNetTopKSAEConfig,
    NonlinearResNetTopKTrainingSAE,
    NonlinearResNetTopKTrainingSAEConfig,
    NonlinearStandardSAE,
    NonlinearStandardSAEConfig,
    NonlinearStandardTrainingSAE,
    NonlinearStandardTrainingSAEConfig,
    NonlinearTopKSAE,
    NonlinearTopKSAEConfig,
    NonlinearTopKTrainingSAE,
    NonlinearTopKTrainingSAEConfig,
    SAEConfig,
    SkipTranscoder,
    SkipTranscoderConfig,
    StandardSAE,
    StandardSAEConfig,
    StandardTrainingSAE,
    StandardTrainingSAEConfig,
    TemporalSAE,
    TemporalSAEConfig,
    TopKSAE,
    TopKSAEConfig,
    TopKTrainingSAE,
    TopKTrainingSAEConfig,
    TrainingSAE,
    TrainingSAEConfig,
    Transcoder,
    TranscoderConfig,
)

from .analysis.hooked_sae_transformer import HookedSAETransformer
from .cache_activations_runner import CacheActivationsRunner
from .config import (
    CacheActivationsRunnerConfig,
    LanguageModelSAERunnerConfig,
    LoggingConfig,
    PretokenizeRunnerConfig,
)
from .evals import run_evals
from .llm_sae_training_runner import LanguageModelSAETrainingRunner, SAETrainingRunner
from .loading.pretrained_sae_loaders import (
    PretrainedSaeDiskLoader,
    PretrainedSaeHuggingfaceLoader,
)
from .pretokenize_runner import PretokenizeRunner, pretokenize_runner
from .registry import register_sae_class, register_sae_training_class
from .training.activations_store import ActivationsStore
from .training.upload_saes_to_huggingface import upload_saes_to_huggingface

__all__ = [
    "SAE",
    "SAEConfig",
    "TrainingSAE",
    "TrainingSAEConfig",
    "HookedSAETransformer",
    "ActivationsStore",
    "LanguageModelSAERunnerConfig",
    "LanguageModelSAETrainingRunner",
    "CacheActivationsRunnerConfig",
    "CacheActivationsRunner",
    "PretokenizeRunnerConfig",
    "PretokenizeRunner",
    "pretokenize_runner",
    "run_evals",
    "upload_saes_to_huggingface",
    "PretrainedSaeHuggingfaceLoader",
    "PretrainedSaeDiskLoader",
    "register_sae_class",
    "register_sae_training_class",
    "StandardSAE",
    "StandardSAEConfig",
    "StandardTrainingSAE",
    "StandardTrainingSAEConfig",
    "GatedSAE",
    "GatedSAEConfig",
    "GatedTrainingSAE",
    "GatedTrainingSAEConfig",
    "TopKSAE",
    "TopKSAEConfig",
    "TopKTrainingSAE",
    "TopKTrainingSAEConfig",
    "JumpReLUSAE",
    "JumpReLUSAEConfig",
    "JumpReLUTrainingSAE",
    "JumpReLUTrainingSAEConfig",
    "SAETrainingRunner",
    "LoggingConfig",
    "BatchTopKTrainingSAE",
    "BatchTopKTrainingSAEConfig",
    "Transcoder",
    "TranscoderConfig",
    "SkipTranscoder",
    "SkipTranscoderConfig",
    "JumpReLUTranscoder",
    "JumpReLUTranscoderConfig",
    "JumpReLUSkipTranscoder",
    "JumpReLUSkipTranscoderConfig",
    "MatryoshkaBatchTopKTrainingSAE",
    "MatryoshkaBatchTopKTrainingSAEConfig",
    "TemporalSAE",
    "TemporalSAEConfig",
    "MatchingPursuitSAE",
    "MatchingPursuitTrainingSAE",
    "MatchingPursuitSAEConfig",
    "MatchingPursuitTrainingSAEConfig",
    "NonlinearStandardSAE",
    "NonlinearStandardSAEConfig",
    "NonlinearStandardTrainingSAE",
    "NonlinearStandardTrainingSAEConfig",
    "NonlinearTopKSAE",
    "NonlinearTopKSAEConfig",
    "NonlinearTopKTrainingSAE",
    "NonlinearTopKTrainingSAEConfig",
    "NonlinearJumpReLUSAE",
    "NonlinearJumpReLUSAEConfig",
    "NonlinearJumpReLUTrainingSAE",
    "NonlinearJumpReLUTrainingSAEConfig",
    "NonlinearGatedSAE",
    "NonlinearGatedSAEConfig",
    "NonlinearGatedTrainingSAE",
    "NonlinearGatedTrainingSAEConfig",
    "NonlinearResNetStandardSAE",
    "NonlinearResNetStandardSAEConfig",
    "NonlinearResNetStandardTrainingSAE",
    "NonlinearResNetStandardTrainingSAEConfig",
    "NonlinearResNetGatedSAE",
    "NonlinearResNetGatedSAEConfig",
    "NonlinearResNetGatedTrainingSAE",
    "NonlinearResNetGatedTrainingSAEConfig",
    "NonlinearResNetJumpReLUSAE",
    "NonlinearResNetJumpReLUSAEConfig",
    "NonlinearResNetJumpReLUTrainingSAE",
    "NonlinearResNetJumpReLUTrainingSAEConfig",
    "NonlinearResNetTopKSAE",
    "NonlinearResNetTopKSAEConfig",
    "NonlinearResNetTopKTrainingSAE",
    "NonlinearResNetTopKTrainingSAEConfig",
]


register_sae_class("standard", StandardSAE, StandardSAEConfig)
register_sae_training_class("standard", StandardTrainingSAE, StandardTrainingSAEConfig)
register_sae_class("gated", GatedSAE, GatedSAEConfig)
register_sae_training_class("gated", GatedTrainingSAE, GatedTrainingSAEConfig)
register_sae_class("topk", TopKSAE, TopKSAEConfig)
register_sae_training_class("topk", TopKTrainingSAE, TopKTrainingSAEConfig)
register_sae_class("jumprelu", JumpReLUSAE, JumpReLUSAEConfig)
register_sae_training_class("jumprelu", JumpReLUTrainingSAE, JumpReLUTrainingSAEConfig)
register_sae_training_class(
    "batchtopk", BatchTopKTrainingSAE, BatchTopKTrainingSAEConfig
)
register_sae_training_class(
    "matryoshka_batchtopk",
    MatryoshkaBatchTopKTrainingSAE,
    MatryoshkaBatchTopKTrainingSAEConfig,
)
register_sae_class("transcoder", Transcoder, TranscoderConfig)
register_sae_class("skip_transcoder", SkipTranscoder, SkipTranscoderConfig)
register_sae_class("jumprelu_transcoder", JumpReLUTranscoder, JumpReLUTranscoderConfig)
register_sae_class(
    "jumprelu_skip_transcoder", JumpReLUSkipTranscoder, JumpReLUSkipTranscoderConfig
)
register_sae_class("temporal", TemporalSAE, TemporalSAEConfig)
register_sae_class("matching_pursuit", MatchingPursuitSAE, MatchingPursuitSAEConfig)
register_sae_training_class(
    "matching_pursuit", MatchingPursuitTrainingSAE, MatchingPursuitTrainingSAEConfig
)
# Register nonlinear SAE classes
register_sae_class(
    "nonlinear_standard", NonlinearStandardSAE, NonlinearStandardSAEConfig
)
register_sae_training_class(
    "nonlinear_standard",
    NonlinearStandardTrainingSAE,
    NonlinearStandardTrainingSAEConfig,
)
register_sae_class("nonlinear_topk", NonlinearTopKSAE, NonlinearTopKSAEConfig)
register_sae_training_class(
    "nonlinear_topk", NonlinearTopKTrainingSAE, NonlinearTopKTrainingSAEConfig
)
register_sae_class(
    "nonlinear_jumprelu", NonlinearJumpReLUSAE, NonlinearJumpReLUSAEConfig
)
register_sae_training_class(
    "nonlinear_jumprelu",
    NonlinearJumpReLUTrainingSAE,
    NonlinearJumpReLUTrainingSAEConfig,
)
register_sae_class("nonlinear_gated", NonlinearGatedSAE, NonlinearGatedSAEConfig)
register_sae_training_class(
    "nonlinear_gated", NonlinearGatedTrainingSAE, NonlinearGatedTrainingSAEConfig
)
# Register ResNet SAE classes
register_sae_class(
    "nonlinear_resnet_standard",
    NonlinearResNetStandardSAE,
    NonlinearResNetStandardSAEConfig,
)
register_sae_training_class(
    "nonlinear_resnet_standard",
    NonlinearResNetStandardTrainingSAE,
    NonlinearResNetStandardTrainingSAEConfig,
)
register_sae_class(
    "nonlinear_resnet_gated", NonlinearResNetGatedSAE, NonlinearResNetGatedSAEConfig
)
register_sae_training_class(
    "nonlinear_resnet_gated",
    NonlinearResNetGatedTrainingSAE,
    NonlinearResNetGatedTrainingSAEConfig,
)
register_sae_class(
    "nonlinear_resnet_jumprelu",
    NonlinearResNetJumpReLUSAE,
    NonlinearResNetJumpReLUSAEConfig,
)
register_sae_training_class(
    "nonlinear_resnet_jumprelu",
    NonlinearResNetJumpReLUTrainingSAE,
    NonlinearResNetJumpReLUTrainingSAEConfig,
)
register_sae_class(
    "nonlinear_resnet_topk", NonlinearResNetTopKSAE, NonlinearResNetTopKSAEConfig
)
register_sae_training_class(
    "nonlinear_resnet_topk",
    NonlinearResNetTopKTrainingSAE,
    NonlinearResNetTopKTrainingSAEConfig,
)
# Register Matryoshka nonlinear/resnet SAE classes
# Inference: matryoshka variants use the same inference SAE as their parent (matryoshka is training-only)
register_sae_class(
    "matryoshka_nonlinear_topk", NonlinearTopKSAE, NonlinearTopKSAEConfig
)
register_sae_training_class(
    "matryoshka_nonlinear_topk",
    MatryoshkaNonlinearTopKTrainingSAE,
    MatryoshkaNonlinearTopKTrainingSAEConfig,
)
register_sae_class(
    "matryoshka_nonlinear_resnet_topk",
    NonlinearResNetTopKSAE,
    NonlinearResNetTopKSAEConfig,
)
register_sae_training_class(
    "matryoshka_nonlinear_resnet_topk",
    MatryoshkaResNetTopKTrainingSAE,
    MatryoshkaResNetTopKTrainingSAEConfig,
)
