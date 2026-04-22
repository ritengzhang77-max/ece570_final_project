"""
Analysis 5: Mean Direction Divergence Analysis

This analysis measures how encoder/decoder weights diverge from the original activation mean direction.
"""

from .mean_direction_analysis import (
    compute_angular_divergences,
    compute_mean_direction_from_activations,
    create_divergence_plots,
)

__all__ = [
    "compute_mean_direction_from_activations",
    "compute_angular_divergences",
    "create_divergence_plots",
]
