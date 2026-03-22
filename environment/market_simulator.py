"""
Almgren-Chriss Market Simulator for Optimal Trade Execution.
Supports both synthetic mode and tick-data replay mode.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Tuple, Optional, List
from pathlib import Path

EPS = 1e-8


@dataclass
class MarketConfig:
    initial_price: float = 100.0
    initial_shares: int = 10000
    horizon: int = 50
    volatility: float = 0.05
    permanent_impact: float = 0.01
    temporary_impact: float = 0.1
    spread_cost: float = 0.005
    risk_aversion: float = 0.1      # κ≈0.05 with default sigma/eta
    tau: float = 1.0
    seed: Optional[int] = None


class AlmgrenChrissSimulator:
    """
    Synthetic Almgren-Chriss market simulator.

    Price dynamics:
        S_{t+1} = S_t + sigma*sqrt(tau)*eps_t - gamma*v_t

    Execution price:
        S_exec = S_t - epsilon*sign(v_t) - eta*v_t

    Action: continuous fraction in [0, 1] of remaining inventory to sell.
    """

    def __init__(self, config: MarketConfig):
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self._reset_state()

    def _reset_state(self):
        self.price = self.config.initial_price
        self.prev_price = self.config.initial_price
        self.inventory = self.config.initial_shares
        self.time_step = 0
        self.total_cost = 0.0
        self.cost_history = []
        self.price_history = [self.price]
        self.inventory_history = [self.inventory]
        self.arrival_price = self.config.initial_price

    def reset(self) -> np.ndarray:
        self._reset_state()
        return self._get_state()

    def _get_state(self) -> np.ndarray:
        cfg = self.config
        price_momentum = (self.price - self.prev_price) / (cfg.initial_price + EPS)
        elapsed_ratio = self.time_step / cfg.horizon
        return np.array([
            self.inventory / cfg.initial_shares,
            (cfg.horizon - self.time_step) / cfg.horizon,
            self.price / cfg.initial_price,
            price_momentum,
            elapsed_ratio,
        ], dtype=np.float32)

    def step(self, fraction: float) -> Tuple[np.ndarray, float, bool, dict]:
        """
        fraction: float in [0, 1] — proportion of current inventory to sell.
        Clamped to [0, 1]; at final step forces full liquidation.
        """
        cfg = self.config
        fraction = float(np.clip(fraction, 0.0, 1.0))

        if self.time_step == cfg.horizon - 1:
            fraction = 1.0

        shares_to_sell = int(round(fraction * self.inventory))
        shares_to_sell = min(shares_to_sell, self.inventory)

        temp_impact = (
            cfg.spread_cost * np.sign(shares_to_sell)
            + cfg.temporary_impact * shares_to_sell
        ) if shares_to_sell > 0 else 0.0

        execution_price = self.price - temp_impact
        benchmark_revenue = self.arrival_price * shares_to_sell
        shortfall = benchmark_revenue - execution_price * shares_to_sell

        self.inventory -= shares_to_sell
        self.prev_price = self.price
        self.price -= cfg.permanent_impact * shares_to_sell
        self.price += cfg.volatility * np.sqrt(cfg.tau) * self.rng.standard_normal()

        self.time_step += 1
        self.total_cost += shortfall
        self.cost_history.append(shortfall)
        self.price_history.append(self.price)
        self.inventory_history.append(self.inventory)

        done = (self.inventory == 0) or (self.time_step >= cfg.horizon)
        reward = -shortfall / (cfg.initial_price * cfg.initial_shares + EPS)

        return self._get_state(), reward, done, {
            "shares_sold": shares_to_sell,
            "fraction": fraction,
            "execution_price": execution_price,
            "shortfall": shortfall,
            "total_cost": self.total_cost,
            "inventory": self.inventory,
            "time_step": self.time_step,
        }

    def get_episode_stats(self) -> dict:
        return {
            "total_shortfall": self.total_cost,
            "mean_shortfall_per_share": self.total_cost / self.config.initial_shares,
            "shortfall_std": np.std(self.cost_history) if self.cost_history else 0.0,
            "price_history": np.array(self.price_history),
            "inventory_history": np.array(self.inventory_history),
            "cost_history": np.array(self.cost_history),
        }

    @property
    def observation_dim(self) -> int:
        return 5


class TickDataEnv:
    """
    Tick-data replay environment.

    Loads a CSV with columns [timestamp, price] (or just [price]).
    Segments it into episodes of length `horizon`, replaying real price
    paths while still applying Almgren-Chriss impact model.

    Falls back to synthetic mode if the CSV is not found or malformed.
    Action: continuous fraction in [0, 1] of remaining inventory to sell.
    """

    def __init__(self, config: MarketConfig, csv_path: Optional[str] = None):
        self.config = config
        self.csv_path = csv_path
        self.price_series: Optional[np.ndarray] = None
        self._episode_start = 0
        self.rng = np.random.default_rng(config.seed)

        if csv_path and Path(csv_path).exists():
            self._load_csv(csv_path)

        # internal state
        self._reset_state()

    def _load_csv(self, path: str):
        try:
            import csv
            prices = []
            with open(path, newline="") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                # Detect price column: prefer "price", "close", "mid" else last column
                if header:
                    lower = [h.lower().strip() for h in header]
                    for candidate in ("price", "close", "mid", "last"):
                        if candidate in lower:
                            col = lower.index(candidate)
                            break
                    else:
                        col = len(header) - 1
                else:
                    col = 0
                for row in reader:
                    try:
                        prices.append(float(row[col]))
                    except (ValueError, IndexError):
                        continue
            if len(prices) >= self.config.horizon + 1:
                self.price_series = np.array(prices, dtype=np.float64)
                print(f"TickDataEnv: loaded {len(prices):,} price ticks from {path}")
            else:
                print(f"TickDataEnv: CSV too short ({len(prices)} rows), falling back to synthetic")
        except Exception as e:
            print(f"TickDataEnv: failed to load CSV ({e}), falling back to synthetic")

    def _reset_state(self):
        cfg = self.config
        if self.price_series is not None:
            # Sample a random starting window from the price series
            max_start = len(self.price_series) - cfg.horizon - 1
            self._episode_start = self.rng.integers(0, max(1, max_start))
            self.price = float(self.price_series[self._episode_start])
        else:
            self.price = cfg.initial_price

        self.prev_price = self.price
        self.arrival_price = self.price
        self.inventory = cfg.initial_shares
        self.time_step = 0
        self.total_cost = 0.0
        self.cost_history: List[float] = []
        self.price_history = [self.price]
        self.inventory_history = [self.inventory]

    def reset(self) -> np.ndarray:
        self._reset_state()
        return self._get_state()

    def _get_state(self) -> np.ndarray:
        cfg = self.config
        price_momentum = (self.price - self.prev_price) / (self.arrival_price + EPS)
        elapsed_ratio = self.time_step / cfg.horizon
        return np.array([
            self.inventory / cfg.initial_shares,
            (cfg.horizon - self.time_step) / cfg.horizon,
            self.price / self.arrival_price,
            price_momentum,
            elapsed_ratio,
        ], dtype=np.float32)

    def _next_price(self) -> float:
        """Return next price: from tick series if loaded, else synthetic."""
        cfg = self.config
        if self.price_series is not None:
            idx = self._episode_start + self.time_step + 1
            if idx < len(self.price_series):
                return float(self.price_series[idx])
        # Synthetic fallback
        return self.price + cfg.volatility * np.sqrt(cfg.tau) * self.rng.standard_normal()

    def step(self, fraction: float) -> Tuple[np.ndarray, float, bool, dict]:
        cfg = self.config
        fraction = float(np.clip(fraction, 0.0, 1.0))
        if self.time_step == cfg.horizon - 1:
            fraction = 1.0

        shares_to_sell = int(round(fraction * self.inventory))
        shares_to_sell = min(shares_to_sell, self.inventory)

        temp_impact = (
            cfg.spread_cost * np.sign(shares_to_sell)
            + cfg.temporary_impact * shares_to_sell
        ) if shares_to_sell > 0 else 0.0

        execution_price = self.price - temp_impact
        shortfall = self.arrival_price * shares_to_sell - execution_price * shares_to_sell

        self.inventory -= shares_to_sell
        self.prev_price = self.price
        # Permanent impact shifts the mid-price
        self.price -= cfg.permanent_impact * shares_to_sell
        # Next tick price (real or synthetic)
        self.price = self._next_price()

        self.time_step += 1
        self.total_cost += shortfall
        self.cost_history.append(shortfall)
        self.price_history.append(self.price)
        self.inventory_history.append(self.inventory)

        done = (self.inventory == 0) or (self.time_step >= cfg.horizon)
        reward = -shortfall / (self.arrival_price * cfg.initial_shares + EPS)

        return self._get_state(), reward, done, {
            "shares_sold": shares_to_sell,
            "fraction": fraction,
            "execution_price": execution_price,
            "shortfall": shortfall,
            "total_cost": self.total_cost,
            "inventory": self.inventory,
            "time_step": self.time_step,
            "using_real_data": self.price_series is not None,
        }

    def get_episode_stats(self) -> dict:
        return {
            "total_shortfall": self.total_cost,
            "mean_shortfall_per_share": self.total_cost / self.config.initial_shares,
            "shortfall_std": np.std(self.cost_history) if self.cost_history else 0.0,
            "price_history": np.array(self.price_history),
            "inventory_history": np.array(self.inventory_history),
            "cost_history": np.array(self.cost_history),
            "using_real_data": self.price_series is not None,
        }

    @property
    def observation_dim(self) -> int:
        return 5
