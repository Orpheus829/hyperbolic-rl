"""
Hyperbolic head: maps Euclidean features → Poincaré ball → back to Euclidean.
Returns both x_h (for δ analysis) and log-mapped features (for policy/value heads).
"""

import torch
import torch.nn as nn
from models.hyperbolic_ops import EuclideanToHyperbolic, log_map_zero
from typing import Tuple


class HyperbolicHead(nn.Module):
    """
    Euclidean → Poincaré ball → Euclidean projection.

    Forward returns:
        x_h   : hyperbolic representation (for δ-hyperbolicity analysis)
        x_back: log_map(x_h) — Euclidean features for downstream policy/value heads
    """

    def __init__(self, input_dim: int, curvature: float = 1.0):
        super().__init__()
        self.c = curvature
        self.to_hyp = EuclideanToHyperbolic(c=curvature)

    def forward(self, x_e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x_e: Euclidean features (..., input_dim)
        Returns:
            x_h    : hyperbolic points in Poincaré ball (..., input_dim)
            x_back : log_map_zero(x_h)  — Euclidean, same dim (..., input_dim)
        """
        x_h = self.to_hyp(x_e)
        x_back = log_map_zero(x_h, self.c)
        return x_h, x_back
