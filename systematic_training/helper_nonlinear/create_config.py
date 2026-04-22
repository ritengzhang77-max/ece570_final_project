"""
Helper utilities for nonlinear SAE training.
Wraps shared utilities with nonlinear-specific configs.
"""

import sys
from pathlib import Path
PARENT_DIR = Path(__file__).parent.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

from shared.training_config import TRAINING_CONFIG, DEFAULT_WANDB_CONFIG
from shared.utils import create_training_config as _create_training_config


def create_training_config(
    combo: dict, device: str = "cuda", wandb_project_override: str | None = None
):
    """Create a complete LanguageModelSAERunnerConfig from a combination (nonlinear)."""
    return _create_training_config(
        combo=combo,
        training_config=TRAINING_CONFIG,
        wandb_config=DEFAULT_WANDB_CONFIG,
        device=device,
        wandb_project_override=wandb_project_override,
    )
