"""
Training script for Euclidean and Hyperbolic PPO agents on trade execution.

Usage:
    python experiments/train.py --mode euclidean --episodes 2000
    python experiments/train.py --mode hyperbolic --episodes 2000
    python experiments/train.py --mode both --episodes 2000
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import torch
import json
from pathlib import Path

from environment.market_simulator import MarketConfig
from environment.gym_environment import TradingEnv
from models.agent import EuclideanPPO, HyperbolicPPO, PPOConfig
from metrics.performance import MetricsTracker
from metrics.delta_hyperbolicity import (
    RepresentationBuffer, delta_from_buffer,
)
from metrics.visualization import plot_training_curves, plot_poincare_disk


def train_agent(
    agent,
    env: TradingEnv,
    config: PPOConfig,
    n_episodes: int,
    update_every: int = 20,
    delta_every: int = 100,
    verbose: bool = True,
    is_hyperbolic: bool = False,
) -> MetricsTracker:
    """
    Main training loop for PPO agent.

    Key fix (Gap A): δ-hyperbolicity is now computed from a rolling
    RepresentationBuffer that accumulates representations across ALL episodes,
    not just the current episode. This gives a meaningful estimate of the
    full representation distribution's tree-like structure.

    Args:
        agent:        EuclideanPPO or HyperbolicPPO
        env:          TradingEnv instance
        config:       PPOConfig
        n_episodes:   total training episodes
        update_every: episodes between PPO updates
        delta_every:  episodes between δ-hyperbolicity computations
        verbose:      print progress
        is_hyperbolic: whether agent is HyperbolicPPO
    """
    tracker = MetricsTracker()

    # Rolling buffer accumulates reps across episodes (Gap A fix)
    rep_buffer = RepresentationBuffer(maxlen=2000) if is_hyperbolic else None

    for episode in range(1, n_episodes + 1):
        state = env.reset()
        done = False
        total_reward = 0.0
        episode_reps = []          # collect this episode's reps for the buffer

        while not done:
            if is_hyperbolic:
                action, log_prob, value, hyp_rep = agent.select_action(state)
                episode_reps.append(hyp_rep)
            else:
                action, log_prob, value = agent.select_action(state)
                hyp_rep = None

            next_state, reward, done, info = env.step(action)
            agent.store(state, action, log_prob, reward, value, done, hyp_rep)
            state = next_state
            total_reward += reward

        stats = env.get_episode_stats()
        tracker.log_episode(total_reward, stats["total_shortfall"])

        # Add this episode's reps to the rolling buffer
        if is_hyperbolic and episode_reps:
            rep_buffer.add_episode(torch.stack(episode_reps))

        # PPO update
        if episode % update_every == 0 and len(agent.buffer) > 0:
            loss_dict = agent.update()
            tracker.log_update(loss_dict)

        # δ-hyperbolicity: compute over the FULL rolling buffer, not one episode
        if is_hyperbolic and episode % delta_every == 0 and len(rep_buffer) >= 50:
            delta = delta_from_buffer(rep_buffer, c=config.curvature)
            if not np.isnan(delta):
                tracker.log_delta(delta)
                if verbose:
                    print(f"  δ-rel (n={len(rep_buffer):,}): {delta:.4f}")

        # Logging
        if verbose and episode % 100 == 0:
            summary = tracker.summary(window=100)
            print(
                f"Episode {episode:4d}/{n_episodes} | "
                f"Reward: {summary['mean_reward']:+.4f} | "
                f"Shortfall: {summary['mean_shortfall']:,.1f} | "
                f"PLoss: {summary['policy_loss']:.4f} | "
                f"VLoss: {summary['value_loss']:.4f}"
            )

    return tracker


def main():
    parser = argparse.ArgumentParser(description="Train PPO agents for trade execution")
    parser.add_argument("--mode", choices=["euclidean", "hyperbolic", "both"], default="both")
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument("--volatility", type=float, default=0.05)
    parser.add_argument("--curvature", type=float, default=1.0)
    parser.add_argument("--embedding_dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="outputs")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(exist_ok=True)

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

    results = {}

    if args.mode in ("euclidean", "both"):
        print("\n" + "=" * 60)
        print("Training Euclidean PPO")
        print("=" * 60)
        euc_agent = EuclideanPPO(env.observation_dim, env.action_dim, ppo_cfg)
        euc_tracker = train_agent(
            euc_agent, env, ppo_cfg,
            n_episodes=args.episodes,
            is_hyperbolic=False,
        )
        results["euclidean"] = euc_tracker.summary(window=200)
        plot_training_curves(euc_tracker, save_path=str(out_dir / "euclidean_training.png"))
        torch.save(euc_agent.state_dict(), str(out_dir / "euclidean_agent.pt"))
        print(f"\nEuclidean PPO: {results['euclidean']}")

    if args.mode in ("hyperbolic", "both"):
        print("\n" + "=" * 60)
        print("Training Hyperbolic PPO (S-RYM)")
        print("=" * 60)
        hyp_agent = HyperbolicPPO(env.observation_dim, env.action_dim, ppo_cfg)
        hyp_tracker = train_agent(
            hyp_agent, env, ppo_cfg,
            n_episodes=args.episodes,
            is_hyperbolic=True,
        )
        results["hyperbolic"] = hyp_tracker.summary(window=200)
        plot_training_curves(hyp_tracker, save_path=str(out_dir / "hyperbolic_training.png"))
        torch.save(hyp_agent.state_dict(), str(out_dir / "hyperbolic_agent.pt"))
        if hyp_tracker.delta_hyperbolicities:
            print(f"\nFinal δ-rel: {hyp_tracker.delta_hyperbolicities[-1]:.4f}  (target < 0.3)")
        print(f"\nHyperbolic PPO: {results['hyperbolic']}")

    with open(str(out_dir / "training_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {out_dir}/")
    return results


if __name__ == "__main__":
    main()
