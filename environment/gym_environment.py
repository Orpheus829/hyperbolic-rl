"""
Gym-compatible wrappers for both synthetic and tick-data environments.
Action space: continuous [0, 1] — fraction of remaining inventory to sell.
"""

import numpy as np
from typing import Optional
from environment.market_simulator import AlmgrenChrissSimulator, TickDataEnv, MarketConfig


class TradingEnv:
    """
    Gym-style wrapper for synthetic Almgren-Chriss environment.
    Action: float in [0, 1] (fraction of remaining inventory to sell).
    """

    def __init__(self, config: MarketConfig = None):
        self.config = config or MarketConfig()
        self.sim = AlmgrenChrissSimulator(self.config)
        self.observation_dim = self.sim.observation_dim

    def reset(self) -> np.ndarray:
        return self.sim.reset()

    def step(self, action: float):
        return self.sim.step(action)

    def get_episode_stats(self) -> dict:
        return self.sim.get_episode_stats()

    def almgren_chriss_optimal_action(self) -> float:
        """
        Closed-form AC optimal fraction to sell at current step.
        n_j = n_0 * sinh(κ(T-t)) / sinh(κT)  →  fraction = 1 - n_{t+1}/n_t
        """
        cfg = self.config
        t = self.sim.time_step
        T = cfg.horizon
        n0 = cfg.initial_shares
        kappa = np.sqrt(cfg.risk_aversion * cfg.volatility ** 2 / (cfg.temporary_impact + 1e-10))
        inv = self.sim.inventory

        if inv == 0:
            return 0.0
        if kappa < 1e-10:
            steps_left = max(T - t, 1)
            return min(1.0, 1.0 / steps_left)

        sinh_kT = np.sinh(kappa * T) + 1e-10
        n_next = n0 * np.sinh(kappa * max(T - t - 1, 0)) / sinh_kT
        n_next = float(np.clip(n_next, 0, inv))
        shares_sell = inv - n_next
        return float(np.clip(shares_sell / inv, 0.0, 1.0))


class TickTradingEnv:
    """
    Gym-style wrapper for the tick-data replay environment.
    Gracefully falls back to synthetic if CSV not provided or invalid.
    """

    def __init__(self, config: MarketConfig = None, csv_path: Optional[str] = None):
        self.config = config or MarketConfig()
        self.env = TickDataEnv(self.config, csv_path=csv_path)
        self.observation_dim = self.env.observation_dim
        self.using_real_data = self.env.price_series is not None

    def reset(self) -> np.ndarray:
        return self.env.reset()

    def step(self, action: float):
        return self.env.step(action)

    def get_episode_stats(self) -> dict:
        return self.env.get_episode_stats()
