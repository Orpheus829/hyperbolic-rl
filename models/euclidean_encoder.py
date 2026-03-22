"""
Euclidean encoder with Spectrally-Regularized hYperbolic Mappings (S-RYM).
Applies spectral normalization to stabilize hyperbolic training.
"""

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


class EuclideanEncoder(nn.Module):
    """
    MLP encoder with spectral normalization (S-RYM).

    Maps raw state observations to a Euclidean latent space,
    which is then projected to the Poincaré ball by the hyperbolic head.

    Spectral normalization constrains the Lipschitz constant of each
    layer, preventing gradient explosion when mapped to hyperbolic space.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list,
        output_dim: int,
        use_spectral_norm: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.use_spectral_norm = use_spectral_norm

        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            linear = nn.Linear(in_dim, h_dim)
            if use_spectral_norm:
                linear = spectral_norm(linear)
            layers.extend([linear, nn.LayerNorm(h_dim), nn.ReLU()])
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = h_dim

        # Final projection — also spectrally normalized
        final = nn.Linear(in_dim, output_dim)
        if use_spectral_norm:
            final = spectral_norm(final)
        layers.append(final)

        self.network = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        """Standard init — spectral norm handles the rest."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class EuclideanPolicyHead(nn.Module):
    """Standard Euclidean policy + value heads (for baseline agent)."""

    def __init__(self, input_dim: int, action_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.policy = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.value = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor):
        return self.policy(x), self.value(x).squeeze(-1)
