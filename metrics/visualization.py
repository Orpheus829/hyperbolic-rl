"""
Visualization utilities for hyperbolic representations and training analysis.
"""

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Optional, List, Dict
from models.hyperbolic_ops import log_map_zero


def plot_poincare_disk(
    points: torch.Tensor,
    labels: Optional[np.ndarray] = None,
    title: str = "Poincaré Disk Embeddings",
    label_names: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    figsize=(7, 7),
):
    """
    Visualize 2D points in the Poincaré disk.
    If points are higher-dimensional, project to 2D via log-map + PCA.
    """
    pts = points.detach().cpu().numpy()

    if pts.shape[-1] > 2:
        # Project to 2D using PCA on log-mapped points
        from sklearn.decomposition import PCA
        pts_e = log_map_zero(points).detach().cpu().numpy()
        pca = PCA(n_components=2)
        pts = pca.fit_transform(pts_e)
        # Normalize to fit in disk
        max_norm = np.max(np.linalg.norm(pts, axis=-1)) + 1e-8
        pts = pts / max_norm * 0.9

    fig, ax = plt.subplots(figsize=figsize)
    circle = plt.Circle((0, 0), 1, fill=False, color="black", linewidth=2)
    ax.add_patch(circle)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")

    if labels is not None:
        unique_labels = np.unique(labels)
        cmap = plt.cm.get_cmap("tab10", len(unique_labels))
        for i, lbl in enumerate(unique_labels):
            mask = labels == lbl
            name = label_names[i] if label_names else str(lbl)
            ax.scatter(pts[mask, 0], pts[mask, 1], c=[cmap(i)], label=name, s=30, alpha=0.7)
        ax.legend(loc="upper right", fontsize=9)
    else:
        sc = ax.scatter(pts[:, 0], pts[:, 1], c=np.arange(len(pts)), cmap="viridis", s=30, alpha=0.7)
        plt.colorbar(sc, ax=ax, label="Time step")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    return fig


def plot_training_curves(
    metrics_tracker,
    save_path: Optional[str] = None,
    figsize=(14, 10),
):
    """Plot training curves: reward, shortfall, losses, delta-hyperbolicity."""
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    fig.suptitle("Training Curves", fontsize=16)

    def smooth(data, k=20):
        if len(data) < k:
            return data
        return np.convolve(data, np.ones(k) / k, mode="valid")

    plots = [
        (axes[0, 0], metrics_tracker.episode_rewards, "Episode Reward", "blue"),
        (axes[0, 1], metrics_tracker.episode_shortfalls, "Episode Shortfall", "red"),
        (axes[0, 2], metrics_tracker.delta_hyperbolicities, "δ-Hyperbolicity (rel)", "green"),
        (axes[1, 0], metrics_tracker.policy_losses, "Policy Loss", "purple"),
        (axes[1, 1], metrics_tracker.value_losses, "Value Loss", "orange"),
        (axes[1, 2], metrics_tracker.entropies, "Entropy", "brown"),
    ]

    for ax, data, title, color in plots:
        if data:
            ax.plot(data, alpha=0.3, color=color)
            smoothed = smooth(data)
            if len(smoothed):
                ax.plot(
                    range(len(data) - len(smoothed), len(data)),
                    smoothed,
                    color=color,
                    linewidth=2,
                )
        ax.set_title(title)
        ax.set_xlabel("Episode / Update")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    return fig


def plot_execution_comparison(
    results: Dict[str, dict],
    save_path: Optional[str] = None,
    figsize=(12, 5),
):
    """Bar chart comparing mean shortfall across strategies."""
    strategies = list(results.keys())
    mean_shortfalls = [results[s]["mean_shortfall"] for s in strategies]
    std_shortfalls = [results[s].get("std_shortfall", 0) for s in strategies]

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"][:len(strategies)]
    axes[0].bar(strategies, mean_shortfalls, yerr=std_shortfalls, color=colors, capsize=5)
    axes[0].set_title("Mean Implementation Shortfall")
    axes[0].set_ylabel("Shortfall ($)")
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].grid(axis="y", alpha=0.3)

    sharpes = [results[s].get("sharpe", 0) for s in strategies]
    axes[1].bar(strategies, sharpes, color=colors)
    axes[1].set_title("Sharpe Ratio (higher = better)")
    axes[1].set_ylabel("Sharpe")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].axhline(y=1.0, color="black", linestyle="--", alpha=0.5, label="Target = 1.0")
    axes[1].legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    return fig


def plot_inventory_trajectories(
    trajectories: Dict[str, List[np.ndarray]],
    save_path: Optional[str] = None,
    figsize=(10, 5),
):
    """Plot average inventory depletion trajectories for each strategy."""
    fig, ax = plt.subplots(figsize=figsize)
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]
    for i, (name, trajs) in enumerate(trajectories.items()):
        mean_traj = np.mean(trajs, axis=0)
        std_traj = np.std(trajs, axis=0)
        t = np.arange(len(mean_traj))
        ax.plot(t, mean_traj, label=name, color=colors[i % len(colors)], linewidth=2)
        ax.fill_between(
            t,
            mean_traj - std_traj,
            mean_traj + std_traj,
            alpha=0.15,
            color=colors[i % len(colors)],
        )

    ax.set_xlabel("Time Step")
    ax.set_ylabel("Inventory (shares)")
    ax.set_title("Inventory Depletion Trajectories")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    return fig
