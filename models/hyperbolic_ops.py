"""
Hyperbolic geometry operations in the Poincaré Ball model.

All operations use curvature c (default c=1.0).
Points x must satisfy c * ||x||^2 < 1 (inside the ball).

References:
    Ganea et al. (2018) - Hyperbolic Neural Networks, NeurIPS
    Cetin et al. (2023) - Hyperbolic Deep Reinforcement Learning, ICLR
"""

import numpy as np
import torch
import torch.nn as nn

EPS = 1e-8
MAX_NORM = 1 - 1e-5  # Keep points strictly inside ball


def project_to_ball(x: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    """Clip points to remain inside the Poincaré ball."""
    max_norm = MAX_NORM / (c ** 0.5)
    norm = x.norm(dim=-1, keepdim=True).clamp(min=EPS)
    return torch.where(norm > max_norm, x / norm * max_norm, x)


def mobius_add(x: torch.Tensor, y: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    """
    Möbius addition in the Poincaré ball:
        x ⊕ y = [(1 + 2c<x,y> + c||y||²)x + (1 - c||x||²)y]
                / [1 + 2c<x,y> + c²||x||²||y||²]
    """
    x2 = (x * x).sum(dim=-1, keepdim=True)
    y2 = (y * y).sum(dim=-1, keepdim=True)
    xy = (x * y).sum(dim=-1, keepdim=True)

    num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
    denom = 1 + 2 * c * xy + c ** 2 * x2 * y2
    return project_to_ball(num / denom.clamp(min=EPS), c)


def exp_map_zero(v: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    """
    Exponential map at the origin (Euclidean → Poincaré ball):
        exp_0(v) = tanh(sqrt(c) * ||v||) * v / (sqrt(c) * ||v||)
    """
    sqrt_c = c ** 0.5
    norm = v.norm(dim=-1, keepdim=True).clamp(min=EPS)
    return project_to_ball(torch.tanh(sqrt_c * norm) * v / (sqrt_c * norm), c)


def log_map_zero(x: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    """
    Logarithmic map at the origin (Poincaré ball → Euclidean):
        log_0(x) = atanh(sqrt(c) * ||x||) * x / (sqrt(c) * ||x||)
    """
    sqrt_c = c ** 0.5
    norm = x.norm(dim=-1, keepdim=True).clamp(min=EPS)
    norm_clamped = (sqrt_c * norm).clamp(max=1 - EPS)
    return torch.atanh(norm_clamped) * x / (sqrt_c * norm)


def hyperbolic_distance(x: torch.Tensor, y: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    """
    Geodesic distance in the Poincaré ball:
        d(x, y) = (2/sqrt(c)) * atanh(sqrt(c) * ||-x ⊕ y||)
    """
    sqrt_c = c ** 0.5
    diff = mobius_add(-x, y, c)
    norm = diff.norm(dim=-1).clamp(min=EPS)
    arg = (sqrt_c * norm).clamp(max=1 - EPS)
    return (2.0 / sqrt_c) * torch.atanh(arg)


class HyperbolicLinear(nn.Module):
    """
    Hyperbolic linear layer — gyroplane classifier (Ganea et al., 2018, Eq. 9).

    For each output neuron k, computes the signed geodesic distance from x
    to the hyperbolic hyperplane H_{p_k, w_k}:

        f_k(x) = sign(<(-p_k) ⊕ x, w_k>) *
                 (2/sqrt(c)) * atanh(sqrt(c) * ||proj_{w_k}((-p_k) ⊕ x)||)

    where:
        p_k ∈ B^n  — hyperplane bias point (learned, kept in ball)
        w_k ∈ R^n  — normal direction (learned, unconstrained Euclidean)
    """

    def __init__(self, in_features: int, out_features: int, c: float = 1.0):
        super().__init__()
        self.c = c
        self.in_features = in_features
        self.out_features = out_features

        # Normal vectors w_k — initialized small for S-RYM stability
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        # Hyperplane bias points p_k — initialized near origin (already in ball)
        self.bias_p = nn.Parameter(torch.zeros(out_features, in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (..., in_features) — points in the Poincaré ball
        Returns:
            logits: (..., out_features) — signed geodesic distances to hyperplanes
        """
        # Ensure bias points remain inside the ball
        p = project_to_ball(self.bias_p, self.c)   # (out_features, in_features)
        w = self.weight                              # (out_features, in_features)

        batch_shape = x.shape[:-1]                  # e.g. (batch,) or (batch, seq)
        n_out = self.out_features

        # Expand x and p to (batch, out_features, in_features)
        x_exp = x.unsqueeze(-2).expand(*batch_shape, n_out, self.in_features)
        p_exp = p.unsqueeze(0).expand(*batch_shape, n_out, self.in_features)

        # Flatten batch dims for Möbius add, then restore
        flat_x = x_exp.reshape(-1, self.in_features)
        flat_p = p_exp.reshape(-1, self.in_features)
        diff = mobius_add(-flat_p, flat_x, self.c)                    # (-p) ⊕ x
        diff = diff.reshape(*batch_shape, n_out, self.in_features)    # (..., out, in)

        # Unit normal direction
        w_norm = w.norm(dim=-1, keepdim=True).clamp(min=EPS)          # (out, 1)
        w_hat = w / w_norm                                             # (out, in)

        # Signed inner product <diff, w_hat> — determines sign of output
        inner = (diff * w_hat).sum(dim=-1)                             # (..., out)
        sign = torch.sign(inner)

        # Geodesic distance to hyperplane = atanh of component along w
        proj_len = inner.abs().clamp(min=EPS)
        sqrt_c = self.c ** 0.5
        arg = (sqrt_c * proj_len).clamp(max=1 - EPS)
        dist = (2.0 / sqrt_c) * torch.atanh(arg)                      # (..., out)

        return sign * dist


class EuclideanToHyperbolic(nn.Module):
    """Maps Euclidean features to the Poincaré ball via exponential map at origin."""

    def __init__(self, c: float = 1.0):
        super().__init__()
        self.c = c

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return exp_map_zero(x, self.c)
