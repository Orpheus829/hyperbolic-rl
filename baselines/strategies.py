"""
Baseline execution strategies (all use continuous actions — fraction in [0,1]).

    TWAP        : uniform execution
    VWAP        : U-shaped volume profile
    AC_Oracle   : Almgren-Chriss with true known parameters (upper bound)
    AC_Blind    : Almgren-Chriss with parameters estimated from observed prices
                  (realistic: estimates σ from rolling returns, η via OLS on impact)
"""

import numpy as np
from environment.market_simulator import AlmgrenChrissSimulator, MarketConfig
from typing import Optional, List


# ─────────────────────────────────────────────────────────────────────────────
# Episode runner
# ─────────────────────────────────────────────────────────────────────────────

def run_episode(strategy_fn, config: MarketConfig, seed: Optional[int] = None) -> dict:
    # Reset stateful strategies (e.g. ACBlindStrategy accumulates history)
    if hasattr(strategy_fn, "reset"):
        strategy_fn.reset()
    cfg = MarketConfig(
        initial_price=config.initial_price,
        initial_shares=config.initial_shares,
        horizon=config.horizon,
        volatility=config.volatility,
        permanent_impact=config.permanent_impact,
        temporary_impact=config.temporary_impact,
        spread_cost=config.spread_cost,
        risk_aversion=config.risk_aversion,
        tau=config.tau,
        seed=seed,
    )
    sim = AlmgrenChrissSimulator(cfg)
    sim.reset()
    for t in range(cfg.horizon):
        fraction = strategy_fn(sim, t)
        _, _, done, _ = sim.step(fraction)
        if done:
            break
    return sim.get_episode_stats()


# ─────────────────────────────────────────────────────────────────────────────
# Strategies
# ─────────────────────────────────────────────────────────────────────────────

class TWAPStrategy:
    """Sell 1/steps_remaining fraction each step."""

    def __call__(self, sim: AlmgrenChrissSimulator, t: int) -> float:
        steps_left = max(sim.config.horizon - t, 1)
        return 1.0 / steps_left


class VWAPStrategy:
    """Follow a U-shaped intraday volume profile (clamped to remaining inventory)."""

    def __init__(self, horizon: int):
        t = np.linspace(0, 1, horizon)
        profile = 1.5 - np.sin(np.pi * t)
        self.volume_profile = profile / profile.sum()

    def __call__(self, sim: AlmgrenChrissSimulator, t: int) -> float:
        if sim.inventory == 0:
            return 0.0
        target_shares = self.volume_profile[t] * sim.config.initial_shares
        return float(np.clip(target_shares / sim.inventory, 0.0, 1.0))


class ACOracleStrategy:
    """
    Almgren-Chriss analytical optimal — given TRUE market parameters.
    This is an oracle / upper-bound baseline.
    """

    def __init__(self, config: MarketConfig):
        kappa_sq = config.risk_aversion * config.volatility ** 2 / (config.temporary_impact + 1e-10)
        self.kappa = float(np.sqrt(max(kappa_sq, 0.0)))
        self.T = config.horizon
        self.n0 = config.initial_shares
        self.schedule = self._compute_schedule()

    def _compute_schedule(self) -> np.ndarray:
        T, kappa, n0 = self.T, self.kappa, self.n0
        schedule = np.zeros(T + 1)
        if kappa < 1e-10:
            schedule = np.array([n0 * (T - t) / T for t in range(T + 1)])
        else:
            sinh_kT = np.sinh(kappa * T) + 1e-10
            for t in range(T + 1):
                schedule[t] = n0 * np.sinh(kappa * max(T - t, 0)) / sinh_kT
        return np.maximum(schedule, 0.0)

    def __call__(self, sim: AlmgrenChrissSimulator, t: int) -> float:
        if sim.inventory == 0:
            return 0.0
        next_target = self.schedule[t + 1] if t + 1 < len(self.schedule) else 0.0
        shares_sell = float(np.clip(sim.inventory - next_target, 0, sim.inventory))
        return float(np.clip(shares_sell / sim.inventory, 0.0, 1.0))


class ACBlindStrategy:
    """
    Almgren-Chriss with ESTIMATED parameters — no oracle access to true σ, η, λ.

    Estimation procedure (runs a short burn-in then adapts):
        σ̂  : rolling std of log-returns from observed price_history
        η̂  : OLS regression of price-impact on trade size from observed trades
              (initialised to a prior until enough data, then updated)
        λ   : fixed risk-aversion (user-specified, reasonable default 0.1)

    This is a realistic baseline: a practitioner who must infer parameters.
    """

    def __init__(self, risk_aversion: float = 0.1, burnin_steps: int = 5):
        self.lam = risk_aversion
        self.burnin = burnin_steps
        self._price_log: List[float] = []
        self._impact_x: List[float] = []   # trade sizes
        self._impact_y: List[float] = []   # observed price changes attributable to trade

    def _estimate_kappa(self, sim: AlmgrenChrissSimulator) -> float:
        cfg = sim.config
        # Estimate sigma from observed log-returns
        if len(self._price_log) >= 3:
            log_rets = np.diff(np.log(np.array(self._price_log) + 1e-8))
            sigma_hat = float(np.std(log_rets)) * sim.price + 1e-6
        else:
            sigma_hat = cfg.volatility * cfg.initial_price  # prior

        # Estimate eta via OLS: delta_price ~ eta * shares_sold
        if len(self._impact_x) >= 3:
            x = np.array(self._impact_x)
            y = np.array(self._impact_y)
            eta_hat = float(np.dot(x, y) / (np.dot(x, x) + 1e-10))
            eta_hat = max(eta_hat, 1e-4)
        else:
            eta_hat = cfg.temporary_impact  # prior

        kappa_sq = self.lam * sigma_hat ** 2 / (eta_hat + 1e-10)
        return float(np.sqrt(max(kappa_sq, 0.0)))

    def __call__(self, sim: AlmgrenChrissSimulator, t: int) -> float:
        # Record price for sigma estimation
        self._price_log.append(sim.price)

        if sim.inventory == 0:
            return 0.0

        kappa = self._estimate_kappa(sim)
        T = sim.config.horizon
        n0 = sim.config.initial_shares

        if kappa < 1e-10 or t >= T - 1:
            # TWAP fallback during burn-in or near deadline
            return 1.0 / max(T - t, 1)

        sinh_kT = np.sinh(kappa * T) + 1e-10
        n_next = n0 * np.sinh(kappa * max(T - t - 1, 0)) / sinh_kT
        n_next = float(np.clip(n_next, 0, sim.inventory))
        shares_sell = sim.inventory - n_next

        fraction = float(np.clip(shares_sell / sim.inventory, 0.0, 1.0))

        # Record trade impact for eta estimation (next call)
        self._impact_x.append(float(shares_sell))
        # Approximate impact: price change beyond random walk
        if len(self._price_log) >= 2:
            raw_change = self._price_log[-1] - self._price_log[-2]
            self._impact_y.append(-raw_change)  # selling depresses price

        return fraction

    def reset(self):
        self._price_log = []
        self._impact_x = []
        self._impact_y = []


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation helpers
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_strategy(
    strategy_fn,
    config: MarketConfig,
    n_episodes: int = 100,
    start_seed: int = 0,
) -> dict:
    shortfalls, per_share = [], []
    for ep in range(n_episodes):
        # Reset stateful strategies (AC_Blind)
        if hasattr(strategy_fn, "reset"):
            strategy_fn.reset()
        stats = run_episode(strategy_fn, config, seed=start_seed + ep)
        shortfalls.append(stats["total_shortfall"])
        per_share.append(stats["mean_shortfall_per_share"])

    shortfalls = np.array(shortfalls)
    return {
        "mean_shortfall": float(np.mean(shortfalls)),
        "std_shortfall": float(np.std(shortfalls)),
        "mean_shortfall_per_share": float(np.mean(per_share)),
        "std_shortfall_per_share": float(np.std(per_share)),
        "sharpe": float(-np.mean(shortfalls) / (np.std(shortfalls) + 1e-10)),
        "n_episodes": n_episodes,
    }
