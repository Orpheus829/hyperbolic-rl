"""
Main entry point for the Hyperbolic Trade Execution project.

Runs the full pipeline:
    1. Train Euclidean and Hyperbolic PPO agents
    2. Evaluate all strategies across market regimes
    3. Run ablation studies
    4. Generate comparison plots

Usage:
    python main.py                          # Full pipeline (default settings)
    python main.py --episodes 3000          # More training
    python main.py --skip_ablations         # Skip ablation sweeps
    python main.py --mode hyperbolic_only   # Train only hyperbolic agent
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import json
import time
import numpy as np
import torch
from pathlib import Path

from environment.market_simulator import MarketConfig
from environment.gym_environment import TradingEnv
from models.agent import EuclideanPPO, HyperbolicPPO, PPOConfig
from baselines.strategies import (
    TWAPStrategy, VWAPStrategy, AlmgrenChrissStrategy,
    ACBlindStrategy, evaluate_strategy,
)
AC_Blind = ACBlindStrategy
from experiments.train import train_agent
from experiments.evaluate import run_evaluation
from experiments.ablation import run_all_ablations
from metrics.visualization import (
    plot_execution_comparison,
    plot_training_curves,
    plot_inventory_trajectories,
)


def print_banner():
    print("\n" + "=" * 70)
    print("  Hyperbolic State Representations for Optimal Trade Execution")
    print("  PyTorch Implementation — Cetin et al. (2023) + Almgren-Chriss")
    print("=" * 70 + "\n")


def print_section(title: str):
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")


def main():
    parser = argparse.ArgumentParser(
        description="Hyperbolic RL for Optimal Trade Execution"
    )
    parser.add_argument("--episodes", type=int, default=2000,
                        help="Training episodes per agent")
    parser.add_argument("--eval_episodes", type=int, default=100,
                        help="Evaluation episodes per regime")
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument("--volatility", type=float, default=0.05)
    parser.add_argument("--curvature", type=float, default=1.0)
    parser.add_argument("--embedding_dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--skip_ablations", action="store_true",
                        help="Skip ablation studies (faster)")
    parser.add_argument("--n_seeds", type=int, default=1,
                        help="Seeds for multi-seed significance testing (1=single, 5=recommended)")
    parser.add_argument("--mode", choices=["both", "euclidean_only", "hyperbolic_only"],
                        default="both")
    args = parser.parse_args()

    print_banner()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(exist_ok=True)
    start_time = time.time()

    # ─────────────────────────────────────────────
    # 1. Setup
    # ─────────────────────────────────────────────
    print_section("1. Environment Setup")
    market_cfg = MarketConfig(
        horizon=args.horizon,
        volatility=args.volatility,
        seed=args.seed,
    )
    env = TradingEnv(market_cfg)
    ppo_cfg = PPOConfig(
        lr=args.lr,
        curvature=args.curvature,
        embedding_dim=args.embedding_dim,
        device=args.device,
    )
    print(f"  Market: {market_cfg.initial_shares:,} shares | T={market_cfg.horizon} | σ={market_cfg.volatility}")
    print(f"  Action space: {env.action_dim} discrete actions (0–100% of inventory)")
    print(f"  Observation dim: {env.observation_dim}")
    print(f"  Device: {args.device}")

    # ─────────────────────────────────────────────
    # 2. Baseline Strategies
    # ─────────────────────────────────────────────
    print_section("2. Baseline Strategy Evaluation")
    baseline_results = {}

    twap = TWAPStrategy()
    vwap = VWAPStrategy(market_cfg.horizon)
    ac = AlmgrenChrissStrategy(market_cfg)

    for name, strat in [("TWAP", twap), ("VWAP", vwap), ("AC (Optimal)", ac)]:
        res = evaluate_strategy(strat, market_cfg, n_episodes=args.eval_episodes)
        baseline_results[name] = res
        print(f"  {name:15s}: shortfall={res['mean_shortfall']:>10,.1f} ± {res['std_shortfall']:>8,.1f}")

    # ─────────────────────────────────────────────
    # 3. Train RL Agents
    # ─────────────────────────────────────────────
    euc_agent, hyp_agent = None, None
    euc_tracker, hyp_tracker = None, None

    if args.mode in ("both", "euclidean_only"):
        print_section("3a. Training Euclidean PPO")
        euc_agent = EuclideanPPO(env.observation_dim, env.action_dim, ppo_cfg)
        euc_tracker = train_agent(
            euc_agent, env, ppo_cfg,
            n_episodes=args.episodes,
            is_hyperbolic=False,
            verbose=True,
        )
        torch.save(euc_agent.state_dict(), str(out_dir / "euclidean_agent.pt"))
        plot_training_curves(euc_tracker, save_path=str(out_dir / "euclidean_training.png"))
        print(f"  Saved → {out_dir}/euclidean_agent.pt")

    if args.mode in ("both", "hyperbolic_only"):
        print_section("3b. Training Hyperbolic PPO (S-RYM)")
        hyp_agent = HyperbolicPPO(env.observation_dim, env.action_dim, ppo_cfg)
        hyp_tracker = train_agent(
            hyp_agent, env, ppo_cfg,
            n_episodes=args.episodes,
            is_hyperbolic=True,
            verbose=True,
        )
        torch.save(hyp_agent.state_dict(), str(out_dir / "hyperbolic_agent.pt"))
        plot_training_curves(hyp_tracker, save_path=str(out_dir / "hyperbolic_training.png"))
        print(f"  Saved → {out_dir}/hyperbolic_agent.pt")
        if hyp_tracker.delta_hyperbolicities:
            final_delta = hyp_tracker.delta_hyperbolicities[-1]
            print(f"  Final δ_rel = {final_delta:.4f}  (target < 0.3)")

    # ─────────────────────────────────────────────
    # 4. Cross-Regime Evaluation
    # ─────────────────────────────────────────────
    print_section("4. Cross-Regime Evaluation")
    eval_results = run_evaluation(
        euc_agent=euc_agent,
        hyp_agent=hyp_agent,
        ppo_cfg=ppo_cfg,
        n_episodes=args.eval_episodes,
        output_dir=str(out_dir),
        base_config=market_cfg,
        n_seeds=args.n_seeds,
        n_train_episodes=args.episodes,
    )

    # ─────────────────────────────────────────────
    # 5. Final Comparison (Training Regime)
    # ─────────────────────────────────────────────
    print_section("5. Final Performance Summary")
    summary_results = dict(baseline_results)

    if euc_agent is not None:
        from experiments.evaluate import evaluate_rl_agent
        metrics = evaluate_rl_agent(euc_agent, env, args.eval_episodes, is_hyperbolic=False)
        summary_results["Euclidean PPO"] = metrics

    if hyp_agent is not None:
        from experiments.evaluate import evaluate_rl_agent
        metrics = evaluate_rl_agent(hyp_agent, env, args.eval_episodes, is_hyperbolic=True)
        summary_results["Hyperbolic PPO"] = metrics

    print(f"\n  {'Strategy':<18} {'Mean Shortfall':>15} {'Std':>10} {'Sharpe':>8}")
    print(f"  {'─'*18} {'─'*15} {'─'*10} {'─'*8}")
    for name, res in summary_results.items():
        print(
            f"  {name:<18} {res['mean_shortfall']:>15,.1f} "
            f"{res.get('std_shortfall', 0):>10,.1f} "
            f"{res.get('sharpe', 0):>8.3f}"
        )

    plot_execution_comparison(
        summary_results,
        save_path=str(out_dir / "final_comparison.png"),
    )

    # ─────────────────────────────────────────────
    # 6. Ablation Studies (Optional)
    # ─────────────────────────────────────────────
    if not args.skip_ablations:
        print_section("6. Ablation Studies")
        ablation_episodes = min(args.episodes // 4, 500)
        print(f"  Running ablations with {ablation_episodes} episodes each...")
        run_all_ablations(str(out_dir), n_episodes=ablation_episodes)

    # ─────────────────────────────────────────────
    # 7. Save Final Summary
    # ─────────────────────────────────────────────
    elapsed = time.time() - start_time
    final_summary = {
        "config": {
            "episodes": args.episodes,
            "horizon": args.horizon,
            "volatility": args.volatility,
            "curvature": args.curvature,
            "embedding_dim": args.embedding_dim,
        },
        "baseline_results": {k: {kk: float(vv) for kk, vv in v.items() if isinstance(vv, (int, float))}
                             for k, v in baseline_results.items()},
        "final_comparison": {k: {kk: float(vv) for kk, vv in v.items() if isinstance(vv, (int, float))}
                             for k, v in summary_results.items()},
        "elapsed_seconds": elapsed,
    }

    if hyp_tracker and hyp_tracker.delta_hyperbolicities:
        final_summary["final_delta_rel"] = float(hyp_tracker.delta_hyperbolicities[-1])

    with open(str(out_dir / "final_summary.json"), "w") as f:
        json.dump(final_summary, f, indent=2)

    print(f"\n{'=' * 70}")
    print(f"  Pipeline complete in {elapsed:.1f}s")
    print(f"  All outputs saved to: {out_dir.resolve()}/")
    print(f"{'=' * 70}\n")

    return final_summary


if __name__ == "__main__":
    main()
