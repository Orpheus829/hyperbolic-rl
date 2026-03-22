"""
Performance metrics for evaluating execution strategies.
"""

import numpy as np
import torch
from typing import List, Dict, Optional
from models.hyperbolic_ops import hyperbolic_distance


def compute_implementation_shortfall(
    execution_prices: np.ndarray,
    arrival_price: float,
    shares_sold: np.ndarray,
) -> float:
    """
    Implementation Shortfall = sum((arrival_price - exec_price) * shares)
    Positive value = cost (paid more than ideal).
    """
    return float(np.sum((arrival_price - execution_prices) * shares_sold))


def compute_sharpe_ratio(
    shortfalls: np.ndarray,
    benchmark_shortfalls: Optional[np.ndarray] = None,
) -> float:
    """
    Sharpe ratio of outperformance vs a benchmark.
    If no benchmark, use shortfall directly (lower = better).
    """
    if benchmark_shortfalls is not None:
        outperformance = benchmark_shortfalls - shortfalls
        return float(np.mean(outperformance) / (np.std(outperformance) + 1e-10))
    return float(-np.mean(shortfalls) / (np.std(shortfalls) + 1e-10))


def compute_episode_metrics(episode_stats: dict) -> dict:
    """Extract key metrics from a single episode's stats."""
    return {
        "total_shortfall": episode_stats["total_shortfall"],
        "shortfall_per_share": episode_stats["mean_shortfall_per_share"],
        "shortfall_std": episode_stats["shortfall_std"],
    }


def aggregate_metrics(episodes: List[dict]) -> dict:
    """Aggregate metrics across multiple episodes."""
    shortfalls = np.array([ep["total_shortfall"] for ep in episodes])
    per_share = np.array([ep["shortfall_per_share"] for ep in episodes])

    return {
        "mean_shortfall": float(np.mean(shortfalls)),
        "std_shortfall": float(np.std(shortfalls)),
        "mean_shortfall_per_share": float(np.mean(per_share)),
        "std_shortfall_per_share": float(np.std(per_share)),
        "sharpe": compute_sharpe_ratio(shortfalls),        "n_episodes": len(episodes),
    }


def compute_generalization_gap(
    train_metrics: dict,
    test_metrics: dict,
    metric_key: str = "mean_shortfall",
) -> float:
    """
    Generalization gap = |test_metric - train_metric| / |train_metric|.
    Lower is better (more robust to regime changes).
    """
    train_val = train_metrics[metric_key]
    test_val = test_metrics[metric_key]
    return float(abs(test_val - train_val) / (abs(train_val) + 1e-10))


class MetricsTracker:
    """Tracks training metrics across episodes."""

    def __init__(self):
        self.episode_rewards: List[float] = []
        self.episode_shortfalls: List[float] = []
        self.policy_losses: List[float] = []
        self.value_losses: List[float] = []
        self.entropies: List[float] = []
        self.delta_hyperbolicities: List[float] = []

    def log_episode(self, total_reward: float, total_shortfall: float):
        self.episode_rewards.append(total_reward)
        self.episode_shortfalls.append(total_shortfall)

    def log_update(self, loss_dict: dict):
        self.policy_losses.append(loss_dict.get("policy_loss", 0))
        self.value_losses.append(loss_dict.get("value_loss", 0))
        self.entropies.append(loss_dict.get("entropy", 0))

    def log_delta(self, delta: float):
        self.delta_hyperbolicities.append(delta)

    def summary(self, window: int = 50) -> dict:
        """Rolling summary over last `window` episodes."""
        def _mean(lst):
            return float(np.mean(lst[-window:])) if lst else 0.0

        return {
            "mean_reward": _mean(self.episode_rewards),
            "mean_shortfall": _mean(self.episode_shortfalls),
            "policy_loss": _mean(self.policy_losses),
            "value_loss": _mean(self.value_losses),
            "entropy": _mean(self.entropies),
            "delta_rel": _mean(self.delta_hyperbolicities),
        }
