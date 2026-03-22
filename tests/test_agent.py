"""
Tests for EuclideanPPO and HyperbolicPPO agents.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import pytest
from models.agent import EuclideanPPO, HyperbolicPPO, PPOConfig, RolloutBuffer
from environment.market_simulator import MarketConfig
from environment.gym_environment import TradingEnv


OBS_DIM = 5
ACTION_DIM = 11


def get_euc_cfg(**kwargs):
    return PPOConfig(hidden_dims=[32, 32], embedding_dim=16, use_spectral_norm=False, **kwargs)


def get_hyp_cfg(**kwargs):
    return PPOConfig(hidden_dims=[32, 32], embedding_dim=16, curvature=1.0,
                     use_spectral_norm=True, **kwargs)


class TestRolloutBuffer:
    def test_add_and_len(self):
        buf = RolloutBuffer()
        buf.add(np.zeros(5), 0, 0.0, 1.0, 0.5, False)
        assert len(buf) == 1

    def test_clear(self):
        buf = RolloutBuffer()
        for _ in range(10):
            buf.add(np.zeros(5), 0, 0.0, 1.0, 0.5, False)
        buf.clear()
        assert len(buf) == 0


class TestEuclideanPPO:
    def setup_method(self):
        self.cfg = get_euc_cfg()
        self.agent = EuclideanPPO(OBS_DIM, ACTION_DIM, self.cfg)

    def test_select_action_returns_valid(self):
        state = np.random.rand(OBS_DIM).astype(np.float32)
        action, log_prob, value = self.agent.select_action(state)
        assert 0 <= action < ACTION_DIM
        assert isinstance(log_prob, float)
        assert isinstance(value, float)

    def test_forward_shapes(self):
        x = torch.randn(8, OBS_DIM)
        logits, value = self.agent(x)
        assert logits.shape == (8, ACTION_DIM)
        assert value.shape == (8,)

    def test_store_accepts_hyp_rep_kwarg(self):
        """EuclideanPPO.store must accept hyp_rep=None without crashing."""
        state = np.zeros(OBS_DIM, dtype=np.float32)
        # This was the crash bug — 7th positional arg (hyp_rep=None) must be accepted
        self.agent.store(state, 0, 0.0, 0.0, 0.0, False, None)
        assert len(self.agent.buffer) == 1

    def test_update_runs(self):
        env = TradingEnv(MarketConfig(seed=0))
        state = env.reset()
        for _ in range(30):
            action, log_prob, value = self.agent.select_action(state)
            next_state, reward, done, _ = env.step(action)
            self.agent.store(state, action, log_prob, reward, value, done)
            state = next_state if not done else env.reset()
        loss = self.agent.update()
        assert "policy_loss" in loss
        assert not np.isnan(loss["policy_loss"])

    def test_no_nan_in_output(self):
        state = np.random.rand(OBS_DIM).astype(np.float32)
        for _ in range(20):
            action, log_prob, value = self.agent.select_action(state)
            assert not np.isnan(log_prob)
            assert not np.isnan(value)

    def test_gradient_flows(self):
        x = torch.randn(4, OBS_DIM)
        logits, value = self.agent(x)
        loss = logits.sum() + value.sum()
        loss.backward()
        for name, param in self.agent.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No grad for {name}"


class TestHyperbolicPPO:
    def setup_method(self):
        self.cfg = get_hyp_cfg()
        self.agent = HyperbolicPPO(OBS_DIM, ACTION_DIM, self.cfg)

    def test_select_action_returns_valid(self):
        state = np.random.rand(OBS_DIM).astype(np.float32)
        action, log_prob, value, hyp_rep = self.agent.select_action(state)
        assert 0 <= action < ACTION_DIM
        assert isinstance(log_prob, float)
        assert hyp_rep.shape == (self.cfg.embedding_dim,)

    def test_hyperbolic_rep_in_ball(self):
        """Hyperbolic representations must lie inside Poincaré ball."""
        state = np.random.rand(OBS_DIM).astype(np.float32)
        _, _, _, hyp_rep = self.agent.select_action(state)
        norm = hyp_rep.norm().item()
        assert norm < 1.0, f"Hyperbolic rep outside ball: norm={norm:.4f}"

    def test_forward_shapes(self):
        x = torch.randn(8, OBS_DIM)
        logits, value, x_h = self.agent(x)
        assert logits.shape == (8, ACTION_DIM)
        assert value.shape == (8,)
        assert x_h.shape == (8, self.cfg.embedding_dim)

    def test_no_nan_outputs(self):
        for _ in range(20):
            state = np.random.rand(OBS_DIM).astype(np.float32)
            action, log_prob, value, hyp_rep = self.agent.select_action(state)
            assert not np.isnan(log_prob), "NaN in log_prob"
            assert not np.isnan(value), "NaN in value"
            assert not torch.isnan(hyp_rep).any(), "NaN in hyp_rep"

    def test_update_runs(self):
        env = TradingEnv(MarketConfig(seed=1))
        state = env.reset()
        for _ in range(30):
            action, log_prob, value, hyp_rep = self.agent.select_action(state)
            next_state, reward, done, _ = env.step(action)
            self.agent.store(state, action, log_prob, reward, value, done, hyp_rep)
            state = next_state if not done else env.reset()
        loss = self.agent.update()
        assert "policy_loss" in loss
        assert not np.isnan(loss["policy_loss"])

    def test_gradient_flows(self):
        x = torch.randn(4, OBS_DIM)
        logits, value, x_h = self.agent(x)
        loss = logits.sum() + value.sum()
        loss.backward()
        for name, param in self.agent.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No grad for {name}"
                assert not torch.isnan(param.grad).any(), f"NaN grad in {name}"

    def test_srym_spectral_norm_applied_when_enabled(self):
        """When use_spectral_norm=True, encoder layers must have weight_orig attribute."""
        cfg = get_hyp_cfg(use_spectral_norm=True)
        agent = HyperbolicPPO(OBS_DIM, ACTION_DIM, cfg)
        sn_found = any(
            hasattr(m, "weight_orig")
            for m in agent.encoder.modules()
        )
        assert sn_found, "Spectral norm not found in encoder despite use_spectral_norm=True"

    def test_srym_spectral_norm_absent_when_disabled(self):
        """When use_spectral_norm=False, no weight_orig should exist."""
        cfg = get_hyp_cfg(use_spectral_norm=False)
        agent = HyperbolicPPO(OBS_DIM, ACTION_DIM, cfg)
        sn_found = any(
            hasattr(m, "weight_orig")
            for m in agent.encoder.modules()
        )
        assert not sn_found, "Spectral norm found despite use_spectral_norm=False"

    def test_no_stored_reps_field(self):
        """_stored_reps was dead code; confirm it no longer exists."""
        assert not hasattr(self.agent, "_stored_reps"), \
            "_stored_reps dead field still present"


class TestPPOCurvatureVariants:
    @pytest.mark.parametrize("c", [0.1, 0.5, 1.0, 2.0])
    def test_curvature(self, c):
        cfg = get_hyp_cfg(curvature=c)
        agent = HyperbolicPPO(OBS_DIM, ACTION_DIM, cfg)
        state = np.random.rand(OBS_DIM).astype(np.float32)
        action, log_prob, value, hyp_rep = agent.select_action(state)
        assert 0 <= action < ACTION_DIM
        max_norm = (1 - 1e-4) / (c ** 0.5)
        assert hyp_rep.norm().item() < max_norm + 1e-3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestRepresentationBuffer:
    """Gap A: delta must be measured over the rolling buffer, not a single episode."""

    def test_buffer_accumulates_across_episodes(self):
        from metrics.delta_hyperbolicity import RepresentationBuffer
        buf = RepresentationBuffer(maxlen=200)
        import torch
        for _ in range(5):
            ep_reps = torch.randn(10, 8) * 0.3
            buf.add_episode(ep_reps)
        assert len(buf) == 50, f"Expected 50 reps, got {len(buf)}"

    def test_buffer_respects_maxlen(self):
        from metrics.delta_hyperbolicity import RepresentationBuffer
        import torch
        buf = RepresentationBuffer(maxlen=30)
        for _ in range(10):
            buf.add_episode(torch.randn(10, 8) * 0.3)
        assert len(buf) == 30, "Buffer should be capped at maxlen"

    def test_buffer_get_tensor(self):
        from metrics.delta_hyperbolicity import RepresentationBuffer
        import torch
        buf = RepresentationBuffer(maxlen=100)
        buf.add_episode(torch.randn(20, 16) * 0.3)
        t = buf.get_tensor()
        assert t is not None
        assert t.shape == (20, 16)

    def test_buffer_returns_none_when_empty(self):
        from metrics.delta_hyperbolicity import RepresentationBuffer
        buf = RepresentationBuffer()
        assert buf.get_tensor() is None


class TestACBlind:
    """Gap E: ACBlindStrategy must be a valid callable with reset()."""

    def test_ac_blind_callable(self):
        from baselines.strategies import ACBlindStrategy
        from environment.market_simulator import AlmgrenChrissSimulator, MarketConfig
        strat = ACBlindStrategy(risk_aversion=0.1)
        sim = AlmgrenChrissSimulator(MarketConfig(seed=0))
        sim.reset()
        frac = strat(sim, 0)
        assert 0.0 <= frac <= 1.0

    def test_ac_blind_has_reset(self):
        from baselines.strategies import ACBlindStrategy
        strat = ACBlindStrategy()
        assert hasattr(strat, "reset")
        strat.reset()
        assert strat._price_log == []

    def test_ac_blind_exported(self):
        from baselines import AC_Blind, ACBlindStrategy
        assert AC_Blind is ACBlindStrategy

    def test_run_episode_resets_ac_blind(self):
        """run_episode must call reset() on stateful strategies between episodes."""
        from baselines.strategies import run_episode, ACBlindStrategy
        from environment.market_simulator import MarketConfig
        strat = ACBlindStrategy()
        cfg = MarketConfig(seed=0)
        # Run two episodes — history must not bleed across
        run_episode(strat, cfg, seed=0)
        len_after_first = len(strat._price_log)
        assert len_after_first == 0, \
            f"Price log not reset after episode: {len_after_first} entries remain"


class TestWelchTTest:
    """Gap C: significance testing."""

    def test_welch_ttest_identical_samples(self):
        from experiments.evaluate import welch_ttest
        a = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = welch_ttest(a, a)
        assert result["t_stat"] == 0.0
        assert result["p_value"] > 0.05
        assert not result["significant_p05"]

    def test_welch_ttest_clearly_different(self):
        from experiments.evaluate import welch_ttest
        a = [1.0] * 20
        b = [100.0] * 20
        result = welch_ttest(a, b)
        assert result["significant_p05"]
        assert result["t_stat"] < 0  # a < b → negative t

    def test_significance_table_keys(self):
        from experiments.evaluate import significance_table
        multi = {
            "Hyperbolic PPO": {"mean_shortfall": [10.0, 12.0, 11.0]},
            "Euclidean PPO":  {"mean_shortfall": [20.0, 22.0, 21.0]},
            "TWAP":           {"mean_shortfall": [30.0, 32.0, 31.0]},
        }
        table = significance_table(multi, "mean_shortfall")
        assert "HypPPO_vs_Euclidean PPO" in table
        assert "HypPPO_vs_TWAP" in table
        assert "p_value" in table["HypPPO_vs_TWAP"]
