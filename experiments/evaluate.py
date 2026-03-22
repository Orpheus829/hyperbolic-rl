"""
Evaluation script: compare all strategies across market regimes.

Fixes applied:
  Gap B: multi-seed evaluation (n_seeds independent runs per regime)
  Gap C: Welch t-test for Hyperbolic PPO vs Euclidean PPO significance
  Gap E: AC_Blind (parameter-estimating) added alongside oracle AC

All strategies share the same episode seeds for fair path comparison.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import torch
import json
from pathlib import Path
from typing import Dict, Optional, List

from environment.market_simulator import MarketConfig
from environment.gym_environment import TradingEnv
from models.agent import EuclideanPPO, HyperbolicPPO, PPOConfig
from experiments.train import train_agent
from baselines.strategies import (
    TWAPStrategy, VWAPStrategy, AlmgrenChrissStrategy, AC_Blind,
    run_episode,
)
from metrics.performance import aggregate_metrics, compute_generalization_gap
from metrics.visualization import plot_execution_comparison

REGIMES = {
    "low_vol":       {"volatility": 0.01, "horizon": 50},
    "med_vol":       {"volatility": 0.05, "horizon": 50},
    "high_vol":      {"volatility": 0.10, "horizon": 50},
    "short_horizon": {"volatility": 0.05, "horizon": 10},
    "long_horizon":  {"volatility": 0.05, "horizon": 100},
}

EVAL_SEED = 10000   # separate seed block from training seeds


def make_cfg(base: MarketConfig, overrides: dict) -> MarketConfig:
    return MarketConfig(
        initial_price=base.initial_price,
        initial_shares=base.initial_shares,
        volatility=overrides.get("volatility", base.volatility),
        horizon=overrides.get("horizon", base.horizon),
        permanent_impact=base.permanent_impact,
        temporary_impact=base.temporary_impact,
        spread_cost=base.spread_cost,
        risk_aversion=base.risk_aversion,
        tau=base.tau,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Per-strategy evaluators (all use identical seeds)
# ─────────────────────────────────────────────────────────────────────────────

def eval_baseline(name: str, cfg: MarketConfig, n_episodes: int,
                  start_seed: int) -> dict:
    strats = {
        "TWAP":     lambda c: TWAPStrategy(),
        "VWAP":     lambda c: VWAPStrategy(c.horizon),
        "AC":       lambda c: AlmgrenChrissStrategy(c),
        "AC_Blind": lambda c: AC_Blind(risk_aversion=c.risk_aversion),
    }
    strategy = strats[name](cfg)
    all_stats = []
    for ep in range(n_episodes):
        ep_cfg = MarketConfig(
            initial_price=cfg.initial_price,
            initial_shares=cfg.initial_shares,
            volatility=cfg.volatility,
            horizon=cfg.horizon,
            permanent_impact=cfg.permanent_impact,
            temporary_impact=cfg.temporary_impact,
            spread_cost=cfg.spread_cost,
            risk_aversion=cfg.risk_aversion,
            tau=cfg.tau,
            seed=start_seed + ep,
        )
        all_stats.append(run_episode(strategy, ep_cfg, seed=start_seed + ep))
    return aggregate_metrics(all_stats)


def eval_rl(agent, cfg: MarketConfig, n_episodes: int,
            start_seed: int, is_hyperbolic: bool) -> dict:
    agent.eval()
    all_stats = []
    with torch.no_grad():
        for ep in range(n_episodes):
            ep_cfg = MarketConfig(
                initial_price=cfg.initial_price,
                initial_shares=cfg.initial_shares,
                volatility=cfg.volatility,
                horizon=cfg.horizon,
                permanent_impact=cfg.permanent_impact,
                temporary_impact=cfg.temporary_impact,
                spread_cost=cfg.spread_cost,
                risk_aversion=cfg.risk_aversion,
                tau=cfg.tau,
                seed=start_seed + ep,
            )
            env = TradingEnv(ep_cfg)
            state = env.reset()
            done = False
            while not done:
                if is_hyperbolic:
                    action, _, _, _ = agent.select_action(state)
                else:
                    action, _, _ = agent.select_action(state)
                state, _, done, _ = env.step(action)
            all_stats.append(env.get_episode_stats())
    return aggregate_metrics(all_stats)


# ─────────────────────────────────────────────────────────────────────────────
# Multi-seed runner (Gap B fix)
# ─────────────────────────────────────────────────────────────────────────────

def multiseed_eval(
    base_config: MarketConfig,
    ppo_cfg: PPOConfig,
    n_train_episodes: int,
    n_eval_episodes: int,
    n_seeds: int,
    regime_overrides: dict,
    output_dir: str = "outputs",
) -> Dict[str, Dict[str, list]]:
    """
    Train and evaluate both agents from scratch for n_seeds independent seeds.
    Returns {strategy: {metric: [value_per_seed]}}.
    Used to compute mean ± std and significance tests.
    """
    cfg = make_cfg(base_config, regime_overrides)
    results: Dict[str, Dict[str, list]] = {}

    for seed_idx in range(n_seeds):
        seed = 100 * seed_idx  # well-separated seeds
        torch.manual_seed(seed)
        np.random.seed(seed)

        train_cfg = MarketConfig(
            initial_price=cfg.initial_price,
            initial_shares=cfg.initial_shares,
            volatility=cfg.volatility,
            horizon=cfg.horizon,
            permanent_impact=cfg.permanent_impact,
            temporary_impact=cfg.temporary_impact,
            spread_cost=cfg.spread_cost,
            risk_aversion=cfg.risk_aversion,
            tau=cfg.tau,
            seed=seed,
        )
        env = TradingEnv(train_cfg)

        # Train both agents
        euc = EuclideanPPO(env.observation_dim, env.action_dim, ppo_cfg)
        hyp = HyperbolicPPO(env.observation_dim, env.action_dim, ppo_cfg)
        train_agent(euc, env, ppo_cfg, n_train_episodes, is_hyperbolic=False, verbose=False)
        train_agent(hyp, env, ppo_cfg, n_train_episodes, is_hyperbolic=True,  verbose=False)

        eval_seed = EVAL_SEED + seed
        strategies = {
            "TWAP":          lambda: eval_baseline("TWAP",     cfg, n_eval_episodes, eval_seed),
            "VWAP":          lambda: eval_baseline("VWAP",     cfg, n_eval_episodes, eval_seed),
            "AC":            lambda: eval_baseline("AC",       cfg, n_eval_episodes, eval_seed),
            "AC_Blind":      lambda: eval_baseline("AC_Blind", cfg, n_eval_episodes, eval_seed),
            "Euclidean PPO": lambda: eval_rl(euc, cfg, n_eval_episodes, eval_seed, False),
            "Hyperbolic PPO":lambda: eval_rl(hyp, cfg, n_eval_episodes, eval_seed, True),
        }

        for name, fn in strategies.items():
            m = fn()
            if name not in results:
                results[name] = {k: [] for k in m if isinstance(m[k], (int, float))}
            for k in results[name]:
                results[name][k].append(float(m[k]))

        print(f"  seed {seed_idx+1}/{n_seeds} done")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Statistical significance (Gap C fix) — Welch t-test
# ─────────────────────────────────────────────────────────────────────────────

def welch_ttest(a: list, b: list) -> dict:
    """
    Welch's t-test (unequal variance) comparing two samples.
    Returns t-statistic, p-value, and significance flag (p < 0.05).
    Falls back gracefully if scipy unavailable.
    """
    a, b = np.array(a), np.array(b)
    try:
        from scipy import stats
        t, p = stats.ttest_ind(a, b, equal_var=False)
    except ImportError:
        # Manual Welch t-test
        na, nb = len(a), len(b)
        va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
        se = np.sqrt(va / na + vb / nb)
        t = float((np.mean(a) - np.mean(b)) / (se + 1e-12))
        # df via Welch-Satterthwaite
        df = (va/na + vb/nb)**2 / ((va/na)**2/(na-1) + (vb/nb)**2/(nb-1))
        # Approximate p-value: use normal distribution for large df
        from math import erfc, sqrt
        p = float(erfc(abs(t) / sqrt(2)))
    return {
        "t_stat": float(t),
        "p_value": float(p),
        "significant_p05": bool(float(p) < 0.05),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "std_a":  float(np.std(a)),
        "std_b":  float(np.std(b)),
    }


def significance_table(multi_results: Dict[str, Dict[str, list]],
                        metric: str = "mean_shortfall") -> dict:
    """
    Run Welch t-test: Hyperbolic PPO vs every other strategy on `metric`.
    Lower shortfall is better, so negative t means Hyp wins.
    """
    hyp = multi_results.get("Hyperbolic PPO", {}).get(metric, [])
    table = {}
    for name, data in multi_results.items():
        if name == "Hyperbolic PPO":
            continue
        other = data.get(metric, [])
        if len(hyp) >= 2 and len(other) >= 2:
            table[f"HypPPO_vs_{name}"] = welch_ttest(hyp, other)
    return table


# ─────────────────────────────────────────────────────────────────────────────
# Full evaluation pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_evaluation(
    euc_agent=None,
    hyp_agent=None,
    ppo_cfg: PPOConfig = None,
    n_episodes: int = 100,
    output_dir: str = "outputs",
    base_config: MarketConfig = None,
    n_seeds: int = 1,
    n_train_episodes: int = 1000,
) -> dict:
    """
    Cross-regime evaluation. If n_seeds > 1, runs multi-seed training and
    reports mean ± std with Welch t-test significance.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(exist_ok=True)
    base_config = base_config or MarketConfig()
    ppo_cfg = ppo_cfg or PPOConfig()

    all_results = {}

    for regime_name, regime_params in REGIMES.items():
        print(f"\n{'─'*50}")
        print(f"Regime: {regime_name}")
        cfg = make_cfg(base_config, regime_params)

        if n_seeds > 1:
            # Multi-seed path
            print(f"  Running {n_seeds} seeds × {n_train_episodes} train eps...")
            multi = multiseed_eval(
                base_config, ppo_cfg,
                n_train_episodes=n_train_episodes,
                n_eval_episodes=n_episodes,
                n_seeds=n_seeds,
                regime_overrides=regime_params,
                output_dir=output_dir,
            )
            # Summarise: mean ± std per strategy
            summary = {}
            for strat, metrics in multi.items():
                summary[strat] = {
                    k: float(np.mean(v)) for k, v in metrics.items()
                }
                summary[strat]["std_shortfall"] = float(
                    np.std(multi[strat].get("mean_shortfall", [0]))
                )
            regime_results = summary

            # Significance tests (Gap C)
            sig = significance_table(multi, "mean_shortfall")
            regime_results["_significance"] = sig
            print("\n  Welch t-tests (HypPPO vs others, metric=mean_shortfall):")
            for k, v in sig.items():
                star = "***" if v["p_value"] < 0.001 else ("**" if v["p_value"] < 0.01
                       else ("*" if v["p_value"] < 0.05 else "ns"))
                print(f"    {k:35s}: t={v['t_stat']:+.3f}  p={v['p_value']:.4f}  {star}")

        else:
            # Single-seed path (pre-trained agents)
            regime_results = {}
            for bname in ["TWAP", "VWAP", "AC", "AC_Blind"]:
                m = eval_baseline(bname, cfg, n_episodes, EVAL_SEED)
                regime_results[bname] = m
                print(f"  {bname:10s}: shortfall={m['mean_shortfall']:>10,.1f}"
                      f" ± {m['std_shortfall']:>7,.1f}  Sharpe={m['sharpe']:+.3f}")

            if euc_agent is not None:
                m = eval_rl(euc_agent, cfg, n_episodes, EVAL_SEED, False)
                regime_results["Euclidean PPO"] = m
                print(f"  {'EucPPO':10s}: shortfall={m['mean_shortfall']:>10,.1f}"
                      f" ± {m['std_shortfall']:>7,.1f}  Sharpe={m['sharpe']:+.3f}")

            if hyp_agent is not None:
                m = eval_rl(hyp_agent, cfg, n_episodes, EVAL_SEED, True)
                regime_results["Hyperbolic PPO"] = m
                print(f"  {'HypPPO':10s}: shortfall={m['mean_shortfall']:>10,.1f}"
                      f" ± {m['std_shortfall']:>7,.1f}  Sharpe={m['sharpe']:+.3f}")

        all_results[regime_name] = regime_results

        # Chart (skip _significance key)
        plot_data = {k: v for k, v in regime_results.items()
                     if not k.startswith("_") and "mean_shortfall" in v}
        if plot_data:
            plot_execution_comparison(
                plot_data,
                save_path=str(out_dir / f"comparison_{regime_name}.png"),
            )

    # Generalisation gap
    if euc_agent is not None and hyp_agent is not None and n_seeds == 1:
        train_r = "med_vol"
        print(f"\n{'─'*50}")
        print("Generalisation Gaps (vs med_vol)")
        for test_r in REGIMES:
            if test_r == train_r:
                continue
            euc_g = compute_generalization_gap(
                all_results[train_r].get("Euclidean PPO", {}),
                all_results[test_r].get("Euclidean PPO", {}),
            )
            hyp_g = compute_generalization_gap(
                all_results[train_r].get("Hyperbolic PPO", {}),
                all_results[test_r].get("Hyperbolic PPO", {}),
            )
            print(f"  {test_r:18s}: EucPPO={euc_g:.3f}  HypPPO={hyp_g:.3f}")

    # Serialise
    def _serialise(obj):
        if isinstance(obj, dict):
            return {k: _serialise(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_serialise(x) for x in obj]
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        return obj

    with open(str(out_dir / "evaluation_results.json"), "w") as f:
        json.dump(_serialise(all_results), f, indent=2)

    print(f"\nResults saved to {out_dir}/")
    return all_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_dir", type=str, default="outputs")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--n_seeds", type=int, default=1,
                        help="Number of independent seeds for significance testing")
    parser.add_argument("--n_train_episodes", type=int, default=1000,
                        help="Training episodes per seed (used when n_seeds > 1)")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output_dir", type=str, default="outputs")
    args = parser.parse_args()

    base_config = MarketConfig()
    env = TradingEnv(base_config)
    ppo_cfg = PPOConfig(device=args.device)

    euc_agent, hyp_agent = None, None

    if args.n_seeds == 1:
        euc_path = Path(args.checkpoint_dir) / "euclidean_agent.pt"
        if euc_path.exists():
            euc_agent = EuclideanPPO(env.observation_dim, env.action_dim, ppo_cfg)
            euc_agent.load_state_dict(torch.load(str(euc_path), map_location=args.device))

        hyp_path = Path(args.checkpoint_dir) / "hyperbolic_agent.pt"
        if hyp_path.exists():
            hyp_agent = HyperbolicPPO(env.observation_dim, env.action_dim, ppo_cfg)
            hyp_agent.load_state_dict(torch.load(str(hyp_path), map_location=args.device))

    run_evaluation(
        euc_agent=euc_agent,
        hyp_agent=hyp_agent,
        ppo_cfg=ppo_cfg,
        n_episodes=args.episodes,
        n_seeds=args.n_seeds,
        n_train_episodes=args.n_train_episodes,
        output_dir=args.output_dir,
        base_config=base_config,
    )


if __name__ == "__main__":
    main()
