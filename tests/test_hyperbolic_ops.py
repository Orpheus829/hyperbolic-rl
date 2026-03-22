"""
Tests for hyperbolic geometry operations.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import pytest
from models.hyperbolic_ops import (
    exp_map_zero,
    log_map_zero,
    mobius_add,
    hyperbolic_distance,
    project_to_ball,
    HyperbolicLinear,
    EuclideanToHyperbolic,
)


class TestProjectToBall:
    def test_points_inside_ball(self):
        x = torch.randn(10, 4) * 0.3
        projected = project_to_ball(x, c=1.0)
        norms = projected.norm(dim=-1)
        assert (norms < 1.0).all()

    def test_large_points_clipped(self):
        x = torch.ones(5, 3) * 10.0
        projected = project_to_ball(x, c=1.0)
        assert (projected.norm(dim=-1) < 1.0).all()

    def test_origin_unchanged(self):
        x = torch.zeros(5, 3)
        assert torch.allclose(project_to_ball(x), x)


class TestExpLogMaps:
    def test_exp_stays_in_ball(self):
        v = torch.randn(20, 8)
        x_h = exp_map_zero(v, c=1.0)
        assert (x_h.norm(dim=-1) < 1.0).all()

    def test_log_exp_inverse(self):
        v = torch.randn(10, 4) * 0.1
        assert torch.allclose(log_map_zero(exp_map_zero(v)), v, atol=1e-5)

    def test_exp_at_origin(self):
        v = torch.zeros(5, 4)
        assert torch.allclose(exp_map_zero(v), torch.zeros_like(v), atol=1e-6)

    def test_different_curvatures(self):
        v = torch.randn(10, 4) * 0.5
        for c in [0.1, 0.5, 1.0, 2.0]:
            x_h = exp_map_zero(v, c=c)
            max_norm = (1 - 1e-5) / (c ** 0.5)
            assert (x_h.norm(dim=-1) <= max_norm + 1e-4).all()


class TestMobiusAdd:
    def test_right_identity(self):
        x = torch.randn(5, 4) * 0.3
        zero = torch.zeros_like(x)
        assert torch.allclose(mobius_add(x, zero), x, atol=1e-5)

    def test_result_in_ball(self):
        x = torch.randn(10, 4) * 0.3
        y = torch.randn(10, 4) * 0.3
        assert (mobius_add(x, y).norm(dim=-1) < 1.0).all()

    def test_self_inverse(self):
        x = torch.randn(5, 4) * 0.3
        assert torch.allclose(mobius_add(x, -x), torch.zeros_like(x), atol=1e-4)


class TestHyperbolicDistance:
    def test_self_distance_zero(self):
        x = torch.randn(5, 4) * 0.3
        assert torch.allclose(hyperbolic_distance(x, x), torch.zeros(5), atol=1e-5)

    def test_symmetry(self):
        x = torch.randn(5, 4) * 0.3
        y = torch.randn(5, 4) * 0.3
        assert torch.allclose(hyperbolic_distance(x, y), hyperbolic_distance(y, x), atol=1e-5)

    def test_non_negative(self):
        x = torch.randn(10, 4) * 0.3
        y = torch.randn(10, 4) * 0.3
        assert (hyperbolic_distance(x, y) >= 0).all()

    def test_triangle_inequality(self):
        x = torch.randn(10, 4) * 0.3
        y = torch.randn(10, 4) * 0.3
        z = torch.randn(10, 4) * 0.3
        assert (hyperbolic_distance(x, z) <= hyperbolic_distance(x, y) + hyperbolic_distance(y, z) + 1e-4).all()


class TestHyperbolicLinear:
    def test_output_shape(self):
        layer = HyperbolicLinear(in_features=16, out_features=8, c=1.0)
        x_h = exp_map_zero(torch.randn(5, 16) * 0.3)
        out = layer(x_h)
        assert out.shape == (5, 8)

    def test_has_bias_p_parameter(self):
        """Gyroplane requires bias_p (hyperplane point p), not just weight."""
        layer = HyperbolicLinear(16, 8)
        assert hasattr(layer, "bias_p"), "bias_p parameter missing from HyperbolicLinear"
        assert layer.bias_p.shape == (8, 16)

    def test_has_weight_parameter(self):
        layer = HyperbolicLinear(16, 8)
        assert hasattr(layer, "weight")
        assert layer.weight.shape == (8, 16)

    def test_no_plain_bias_scalar(self):
        """Must not have a plain scalar bias — that's the Euclidean linear interface."""
        layer = HyperbolicLinear(16, 8)
        assert not hasattr(layer, "bias") or layer.bias is None or \
               (hasattr(layer, "bias") and layer.bias.shape == (8, 16)), \
               "HyperbolicLinear should not have a scalar bias like nn.Linear"

    def test_forward_no_nan(self):
        layer = HyperbolicLinear(32, 16)
        x_h = exp_map_zero(torch.randn(10, 32) * 0.2)
        out = layer(x_h)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_gradient_flows(self):
        layer = HyperbolicLinear(8, 4)
        x = torch.randn(5, 8, requires_grad=True) * 0.2
        x_h = exp_map_zero(x)
        out = layer(x_h).sum()
        out.backward()
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()

    def test_output_not_equivalent_to_euclidean_linear(self):
        """
        HyperbolicLinear output must NOT equal log_map + F.linear.
        If they were equal, the layer would not be genuinely hyperbolic.
        """
        torch.manual_seed(0)
        layer = HyperbolicLinear(8, 4, c=1.0)
        x_e = torch.randn(5, 8) * 0.3
        x_h = exp_map_zero(x_e)

        hyp_out = layer(x_h)

        # What the broken version would produce
        import torch.nn.functional as F
        from models.hyperbolic_ops import log_map_zero
        euc_out = F.linear(log_map_zero(x_h), layer.weight)

        # They should differ because the gyroplane formula is not log_map + linear
        assert not torch.allclose(hyp_out, euc_out, atol=1e-4), \
            "HyperbolicLinear output equals log_map+linear — gyroplane not implemented"

    @pytest.mark.parametrize("c", [0.5, 1.0, 2.0])
    def test_curvature_variants(self, c):
        layer = HyperbolicLinear(8, 4, c=c)
        x_h = exp_map_zero(torch.randn(5, 8) * 0.2, c=c)
        out = layer(x_h)
        assert not torch.isnan(out).any()


class TestEuclideanToHyperbolic:
    def test_output_in_ball(self):
        module = EuclideanToHyperbolic(c=1.0)
        x = torch.randn(20, 16)
        assert (module(x).norm(dim=-1) < 1.0).all()

    def test_deterministic(self):
        module = EuclideanToHyperbolic(c=1.0)
        x = torch.randn(32, 8)
        assert torch.allclose(module(x), module(x))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
