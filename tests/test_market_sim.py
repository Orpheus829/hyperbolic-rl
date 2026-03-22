"""
Tests for the Almgren-Chriss market simulator.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
from environment.market_simulator import AlmgrenChrissSimulator, MarketConfig
from environment.gym_environment import TradingEnv


class TestMarketConfig:
    def test_default_config(self):
        cfg = MarketConfig()
        assert cfg.initial_shares == 10000
        assert cfg.horizon == 50
        assert cfg.volatility == 0.05
        # risk_aversion must be non-trivial (not 1e-6) so AC != TWAP
        assert cfg.risk_aversion >= 0.01, "risk_aversion too small; AC will collapse to TWAP"

    def test_custom_config(self):
        cfg = MarketConfig(initial_shares=5000, horizon=20, volatility=0.1)
        assert cfg.initial_shares == 5000
        assert cfg.horizon == 20


class TestAlmgrenChrissSimulator:
    def setup_method(self):
        self.cfg = MarketConfig(seed=42)
        self.sim = AlmgrenChrissSimulator(self.cfg)

    def test_reset(self):
        state = self.sim.reset()
        assert state.shape == (5,)
        assert self.sim.inventory == self.cfg.initial_shares
        assert self.sim.time_step == 0

    def test_state_dim_5(self):
        """State must be 5-dimensional with all dynamic features."""
        state = self.sim.reset()
        assert len(state) == 5

    def test_state_inventory_ratio_at_start(self):
        state = self.sim.reset()
        assert abs(state[0] - 1.0) < 1e-6, "inventory ratio should be 1.0 at start"

    def test_state_time_to_go_at_start(self):
        state = self.sim.reset()
        assert abs(state[1] - 1.0) < 1e-6, "time-to-go should be 1.0 at start"

    def test_state_price_momentum_zero_at_start(self):
        """price_momentum = (price - prev_price) / initial_price = 0 at reset."""
        state = self.sim.reset()
        assert abs(state[3]) < 1e-6, "momentum should be 0 at start (price == prev_price)"

    def test_state_elapsed_ratio_zero_at_start(self):
        state = self.sim.reset()
        assert abs(state[4]) < 1e-6, "elapsed_ratio should be 0 at start"

    def test_state_features_change_after_step(self):
        """After a step, momentum and elapsed_ratio must be non-trivial."""
        self.sim.reset()
        self.sim.step(100)
        state = self.sim._get_state()
        # elapsed ratio should now be 1/horizon
        assert abs(state[4] - 1.0 / self.cfg.horizon) < 1e-6
        # momentum may be non-zero due to price noise and impact
        # (we just check it's finite)
        assert np.isfinite(state[3])

    def test_step_reduces_inventory(self):
        self.sim.reset()
        _, _, _, info = self.sim.step(500)
        assert self.sim.inventory == self.cfg.initial_shares - 500

    def test_step_clamps_to_inventory(self):
        self.sim.reset()
        self.sim.step(99999)
        assert self.sim.inventory == 0

    def test_episode_completes(self):
        self.sim.reset()
        done = False
        steps = 0
        while not done:
            _, _, done, _ = self.sim.step(1000)
            steps += 1
            assert steps <= self.cfg.horizon + 5, "Episode did not terminate"
        assert done

    def test_final_step_liquidates_all(self):
        """At step T-1 the simulator must force-sell all remaining inventory."""
        self.sim.reset()
        for _ in range(self.cfg.horizon - 1):
            self.sim.step(0)
        assert self.sim.time_step == self.cfg.horizon - 1
        _, _, done, _ = self.sim.step(0)
        assert self.sim.inventory == 0
        assert done

    def test_reproducibility(self):
        cfg1 = MarketConfig(seed=123)
        cfg2 = MarketConfig(seed=123)
        sim1 = AlmgrenChrissSimulator(cfg1)
        sim2 = AlmgrenChrissSimulator(cfg2)
        s1 = sim1.reset()
        s2 = sim2.reset()
        assert np.allclose(s1, s2)
        for _ in range(10):
            st1, _, _, _ = sim1.step(100)
            st2, _, _, _ = sim2.step(100)
            assert np.allclose(st1, st2)

    def test_episode_stats(self):
        self.sim.reset()
        done = False
        while not done:
            _, _, done, _ = self.sim.step(200)
        stats = self.sim.get_episode_stats()
        assert "total_shortfall" in stats
        assert "mean_shortfall_per_share" in stats
        assert len(stats["inventory_history"]) == self.cfg.horizon + 1

    def test_action_to_shares_boundaries(self):
        self.sim.reset()
        assert self.sim.action_to_shares(0) == 0
        assert self.sim.action_to_shares(10) == self.cfg.initial_shares
        half = self.sim.action_to_shares(5)
        assert abs(half - self.cfg.initial_shares // 2) <= 1

    def test_positive_shortfall_on_large_trade(self):
        self.sim.reset()
        _, _, _, info = self.sim.step(self.cfg.initial_shares)
        assert info["shortfall"] > 0

    def test_prev_price_tracked(self):
        """prev_price must exist and update after each step."""
        self.sim.reset()
        assert hasattr(self.sim, "prev_price")
        price_before = self.sim.price
        self.sim.step(100)
        assert self.sim.prev_price == price_before


class TestTradingEnv:
    def setup_method(self):
        self.env = TradingEnv(MarketConfig(seed=0))

    def test_reset_state_shape(self):
        state = self.env.reset()
        assert state.shape == (self.env.observation_dim,)

    def test_step_returns_correct_types(self):
        self.env.reset()
        state, reward, done, info = self.env.step(5)
        assert isinstance(state, np.ndarray)
        assert isinstance(reward, float)
        assert isinstance(done, bool)
        assert isinstance(info, dict)

    def test_ac_optimal_action_valid(self):
        self.env.reset()
        action = self.env.almgren_chriss_optimal_action()
        assert 0 <= action < self.env.action_dim

    def test_full_episode_zero_inventory(self):
        self.env.reset()
        done = False
        while not done:
            _, _, done, _ = self.env.step(self.env.action_dim - 1)
        assert self.env.sim.inventory == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
