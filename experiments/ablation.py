"""
Ablation studies: sweep curvature, embedding dim, volatility regimes, horizons.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import json
from pathlib import Path
from itertools import product

from environment.market_simulator import MarketConfig
from environment.gym_environment import TradingEnv
from models.agent import HyperbolicPPO, EuclideanPPO, PPOConfig
from experiments.train import train_agent
from metrics.delta_hyperbolicity import delta_hyperbolicity_from_buffer

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def run_single(
    obs_dim: int,
    action_dim: int,
    market_cfg: MarketConfig,
    ppo_cfg: PPOConfig,
    n_episodes: int = 1000,
    is_hyperbolic: bool = True,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = TradingEnv(market_cfg)

    if is_hyperbolic:
        agent = HyperbolicPPO(obs_dim, action_dim, ppo_cfg)
    else:
        agent = EuclideanPPO(obs_dim, action_dim, ppo_cfg)

    tracker = train_agent(
        agent, env, ppo_cfg,
        n_episodes=n_episodes,
        is_hyperbolic=is_hyperbolic,
        verbose=False,
    )
    summary = tracker.summary(window=200)
    summary["delta_rel"] = (
        tracker.delta_hyperbolicities[-1]
        if tracker.delta_hyperbolicities else float("nan")
    )
    return summary


def ablation_curvature(
    output_dir: str = "outputs",
    curvatures: list = None,
    n_episodes: int = 1000,
):
    """Sweep curvature c ∈ {0.1, 0.5, 1.0, 2.0}."""
    curvatures = curvatures or [0.1, 0.5, 1.0, 2.0]
    out_dir = Path(output_dir)
    out_dir.mkdir(exist_ok=True)

    market_cfg = MarketConfig(horizon=50, volatility=0.05)
    env = TradingEnv(market_cfg)
    results = {}

    print("\n=== Ablation: Curvature ===")
    for c in curvatures:
        ppo_cfg = PPOConfig(curvature=c, embedding_dim=64)
        res = run_single(
            env.observation_dim, env.action_dim,
            market_cfg, ppo_cfg, n_episodes, is_hyperbolic=True,
        )
        results[f"c={c}"] = res
        print(f"  c={c:.1f}: shortfall={res['mean_shortfall']:,.1f}, δ_rel={res['delta_rel']:.3f}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    labels = list(results.keys())
    shortfalls = [results[k]["mean_shortfall"] for k in labels]
    deltas = [results[k]["delta_rel"] for k in labels]

    axes[0].bar(labels, shortfalls, color="#4C72B0")
    axes[0].set_title("Mean Shortfall vs Curvature")
    axes[0].set_ylabel("Shortfall ($)")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(labels, deltas, color="#55A868")
    axes[1].axhline(0.3, color="red", linestyle="--", label="Target δ=0.3")
    axes[1].set_title("δ-Hyperbolicity vs Curvature")
    axes[1].set_ylabel("δ_rel")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(out_dir / "ablation_curvature.png"), dpi=150, bbox_inches="tight")
    plt.close()

    with open(str(out_dir / "ablation_curvature.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def ablation_embedding_dim(
    output_dir: str = "outputs",
    dims: list = None,
    n_episodes: int = 1000,
):
    """Sweep embedding dimension d ∈ {16, 32, 64, 128}."""
    dims = dims or [16, 32, 64, 128]
    out_dir = Path(output_dir)
    out_dir.mkdir(exist_ok=True)

    market_cfg = MarketConfig(horizon=50, volatility=0.05)
    env = TradingEnv(market_cfg)
    results = {}

    print("\n=== Ablation: Embedding Dimension ===")
    for d in dims:
        ppo_cfg = PPOConfig(curvature=1.0, embedding_dim=d)
        res = run_single(
            env.observation_dim, env.action_dim,
            market_cfg, ppo_cfg, n_episodes, is_hyperbolic=True,
        )
        results[f"d={d}"] = res
        print(f"  d={d:3d}: shortfall={res['mean_shortfall']:,.1f}, δ_rel={res['delta_rel']:.3f}")

    fig, ax = plt.subplots(figsize=(6, 4))
    labels = list(results.keys())
    shortfalls = [results[k]["mean_shortfall"] for k in labels]
    ax.bar(labels, shortfalls, color="#DD8452")
    ax.set_title("Mean Shortfall vs Embedding Dimension")
    ax.set_ylabel("Shortfall ($)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(out_dir / "ablation_embedding_dim.png"), dpi=150, bbox_inches="tight")
    plt.close()

    with open(str(out_dir / "ablation_embedding_dim.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def ablation_volatility_regime(
    output_dir: str = "outputs",
    volatilities: list = None,
    n_episodes: int = 1000,
):
    """Compare Euclidean vs Hyperbolic across volatility regimes."""
    volatilities = volatilities or [0.01, 0.05, 0.10]
    out_dir = Path(output_dir)
    out_dir.mkdir(exist_ok=True)
    results = {"euclidean": {}, "hyperbolic": {}}

    print("\n=== Ablation: Volatility Regime ===")
    for sigma in volatilities:
        market_cfg = MarketConfig(horizon=50, volatility=sigma)
        env = TradingEnv(market_cfg)
        ppo_cfg = PPOConfig(curvature=1.0, embedding_dim=64)

        for mode, is_hyp in [("euclidean", False), ("hyperbolic", True)]:
            res = run_single(
                env.observation_dim, env.action_dim,
                market_cfg, ppo_cfg, n_episodes, is_hyperbolic=is_hyp,
            )
            results[mode][f"σ={sigma}"] = res
            print(f"  {mode:10s} σ={sigma}: shortfall={res['mean_shortfall']:,.1f}")

    # Plot
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(volatilities))
    width = 0.35
    euc_vals = [results["euclidean"][f"σ={s}"]["mean_shortfall"] for s in volatilities]
    hyp_vals = [results["hyperbolic"][f"σ={s}"]["mean_shortfall"] for s in volatilities]

    ax.bar(x - width / 2, euc_vals, width, label="Euclidean PPO", color="#4C72B0")
    ax.bar(x + width / 2, hyp_vals, width, label="Hyperbolic PPO", color="#55A868")
    ax.set_xticks(x)
    ax.set_xticklabels([f"σ={s}" for s in volatilities])
    ax.set_title("Euclidean vs Hyperbolic: Volatility Regimes")
    ax.set_ylabel("Mean Shortfall ($)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(out_dir / "ablation_volatility.png"), dpi=150, bbox_inches="tight")
    plt.close()

    with open(str(out_dir / "ablation_volatility.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def ablation_horizon(
    output_dir: str = "outputs",
    horizons: list = None,
    n_episodes: int = 1000,
):
    """Compare Euclidean vs Hyperbolic across time horizons."""
    horizons = horizons or [10, 50, 100]
    out_dir = Path(output_dir)
    out_dir.mkdir(exist_ok=True)
    results = {"euclidean": {}, "hyperbolic": {}}

    print("\n=== Ablation: Time Horizon ===")
    for T in horizons:
        market_cfg = MarketConfig(horizon=T, volatility=0.05)
        env = TradingEnv(market_cfg)
        ppo_cfg = PPOConfig(curvature=1.0, embedding_dim=64)

        for mode, is_hyp in [("euclidean", False), ("hyperbolic", True)]:
            res = run_single(
                env.observation_dim, env.action_dim,
                market_cfg, ppo_cfg, n_episodes, is_hyperbolic=is_hyp,
            )
            results[mode][f"T={T}"] = res
            print(f"  {mode:10s} T={T}: shortfall={res['mean_shortfall']:,.1f}")

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(horizons))
    width = 0.35
    euc_vals = [results["euclidean"][f"T={T}"]["mean_shortfall"] for T in horizons]
    hyp_vals = [results["hyperbolic"][f"T={T}"]["mean_shortfall"] for T in horizons]

    ax.bar(x - width / 2, euc_vals, width, label="Euclidean PPO", color="#4C72B0")
    ax.bar(x + width / 2, hyp_vals, width, label="Hyperbolic PPO", color="#55A868")
    ax.set_xticks(x)
    ax.set_xticklabels([f"T={T}" for T in horizons])
    ax.set_title("Euclidean vs Hyperbolic: Time Horizons")
    ax.set_ylabel("Mean Shortfall ($)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(out_dir / "ablation_horizon.png"), dpi=150, bbox_inches="tight")
    plt.close()

    with open(str(out_dir / "ablation_horizon.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def run_all_ablations(output_dir: str = "outputs", n_episodes: int = 500):
    """Run all ablation studies."""
    print("Running all ablation studies...")
    results = {}
    results["curvature"] = ablation_curvature(output_dir, n_episodes=n_episodes)
    results["embedding_dim"] = ablation_embedding_dim(output_dir, n_episodes=n_episodes)
    results["volatility"] = ablation_volatility_regime(output_dir, n_episodes=n_episodes)
    results["horizon"] = ablation_horizon(output_dir, n_episodes=n_episodes)
    print(f"\nAll ablation results saved to {output_dir}/")
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", choices=["all", "curvature", "dim", "vol", "horizon"], default="all")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--output_dir", type=str, default="outputs")
    args = parser.parse_args()

    if args.study == "all":
        run_all_ablations(args.output_dir, args.episodes)
    elif args.study == "curvature":
        ablation_curvature(args.output_dir, n_episodes=args.episodes)
    elif args.study == "dim":
        ablation_embedding_dim(args.output_dir, n_episodes=args.episodes)
    elif args.study == "vol":
        ablation_volatility_regime(args.output_dir, n_episodes=args.episodes)
    elif args.study == "horizon":
        ablation_horizon(args.output_dir, n_episodes=args.episodes)
