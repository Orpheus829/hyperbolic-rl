"""
PPO agents with continuous Gaussian policy and value normalisation.

Both EuclideanPPO and HyperbolicPPO use:
  - Gaussian policy over continuous action in [0, 1]
  - RunningMeanStd for return normalisation (value learning stability)
  - GAE with done-masking
  - Clipped surrogate loss + entropy bonus + MSE value loss
  - Gradient clipping

Action = fraction of remaining inventory to sell (squashed to [0,1] via sigmoid).
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass, field

from models.euclidean_encoder import EuclideanEncoder, EuclideanPolicyHead
from models.hyperbolic_head import HyperbolicHead


# ─────────────────────────────────────────────────────────────────────────────
# Running statistics for value normalisation (Welford online algorithm)
# ─────────────────────────────────────────────────────────────────────────────

class RunningMeanStd:
    """
    Online mean and variance tracking for return normalisation.
    Implements Welford's algorithm; thread-unsafe but sufficient for single-process RL.
    """

    def __init__(self, epsilon: float = 1e-4):
        self.mean = 0.0
        self.var = 1.0
        self.count = epsilon

    def update(self, x: np.ndarray):
        batch_mean = float(np.mean(x))
        batch_var = float(np.var(x))
        batch_count = len(x)
        total = self.count + batch_count
        delta = batch_mean - self.mean
        self.mean += delta * batch_count / total
        self.var = (
            (self.var * self.count + batch_var * batch_count + delta ** 2 * self.count * batch_count / total)
            / total
        )
        self.count = total

    def normalise(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        normed = (x - self.mean) / (np.sqrt(self.var) + 1e-8)
        return np.clip(normed, -clip, clip)


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    minibatch_size: int = 64
    hidden_dims: List[int] = field(default_factory=lambda: [128, 128])
    embedding_dim: int = 64
    curvature: float = 1.0
    use_spectral_norm: bool = True
    normalise_returns: bool = True   # enable RunningMeanStd
    log_std_init: float = -0.5       # initial log std for Gaussian policy
    device: str = "cpu"


# ─────────────────────────────────────────────────────────────────────────────
# Rollout buffer
# ─────────────────────────────────────────────────────────────────────────────

class RolloutBuffer:
    """Stores transitions from multiple episodes before a PPO update."""

    def __init__(self):
        self.states: List[np.ndarray] = []
        self.actions: List[float] = []
        self.log_probs: List[float] = []
        self.rewards: List[float] = []
        self.values: List[float] = []
        self.dones: List[float] = []
        self.hyperbolic_reps: List[torch.Tensor] = []

    def add(self, state, action, log_prob, reward, value, done, hyp_rep=None):
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(float(done))
        if hyp_rep is not None:
            self.hyperbolic_reps.append(hyp_rep)

    def clear(self):
        self.__init__()

    def __len__(self):
        return len(self.states)

    def get_all_hyperbolic_reps(self) -> Optional[torch.Tensor]:
        if self.hyperbolic_reps:
            return torch.stack(self.hyperbolic_reps)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Continuous Gaussian policy head (shared by both agents)
# ─────────────────────────────────────────────────────────────────────────────

class GaussianPolicyHead(nn.Module):
    """
    Continuous policy: outputs mean ∈ (0,1) via sigmoid and learned log_std.
    Action is squashed to (0,1) representing fraction of inventory to sell.
    """

    def __init__(self, input_dim: int, log_std_init: float = -0.5):
        super().__init__()
        self.mean_head = nn.Linear(input_dim, 1)
        # log_std is a global learnable scalar (not state-dependent)
        self.log_std = nn.Parameter(torch.tensor(log_std_init))

        nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
        nn.init.zeros_(self.mean_head.bias)

    def forward(self, x: torch.Tensor):
        mean = torch.sigmoid(self.mean_head(x)).squeeze(-1)   # (batch,) in (0,1)
        std = torch.exp(self.log_std).clamp(min=1e-4, max=2.0)
        return torch.distributions.Normal(mean, std.expand_as(mean))

    def log_prob(self, dist, action: torch.Tensor) -> torch.Tensor:
        # action ∈ [0,1]; compute log_prob under the Normal
        return dist.log_prob(action)

    def entropy(self, dist) -> torch.Tensor:
        return dist.entropy()


# ─────────────────────────────────────────────────────────────────────────────
# Euclidean PPO
# ─────────────────────────────────────────────────────────────────────────────

class EuclideanPPO(nn.Module):
    """PPO with Euclidean MLP encoder and continuous Gaussian policy."""

    def __init__(self, obs_dim: int, config: PPOConfig):
        super().__init__()
        self.config = config
        self.device = torch.device(config.device)

        self.encoder = EuclideanEncoder(
            input_dim=obs_dim,
            hidden_dims=config.hidden_dims,
            output_dim=config.embedding_dim,
            use_spectral_norm=False,
        )
        self.policy_head = GaussianPolicyHead(config.embedding_dim, config.log_std_init)
        self.value_head = nn.Sequential(
            nn.Linear(config.embedding_dim, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )
        nn.init.orthogonal_(self.value_head[0].weight, gain=1.0)
        nn.init.orthogonal_(self.value_head[2].weight, gain=1.0)

        self.optimizer = optim.Adam(self.parameters(), lr=config.lr)
        self.buffer = RolloutBuffer()
        self.return_rms = RunningMeanStd()
        self.to(self.device)

    def forward(self, state: torch.Tensor):
        feat = self.encoder(state)
        dist = self.policy_head(feat)
        value = self.value_head(feat).squeeze(-1)
        return dist, value

    def select_action(self, state: np.ndarray) -> Tuple[float, float, float]:
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            dist, value = self(state_t)
        action = dist.sample().clamp(0.0, 1.0)
        log_prob = self.policy_head.log_prob(dist, action)
        return float(action.item()), float(log_prob.item()), float(value.item())

    def store(self, state, action, log_prob, reward, value, done, hyp_rep=None):
        self.buffer.add(state, action, log_prob, reward, value, done)

    def update(self) -> dict:
        return _ppo_update(self, self.buffer, self.config, hyperbolic=False)


# ─────────────────────────────────────────────────────────────────────────────
# Hyperbolic PPO
# ─────────────────────────────────────────────────────────────────────────────

class HyperbolicPPO(nn.Module):
    """PPO with S-RYM hyperbolic encoder and continuous Gaussian policy."""

    def __init__(self, obs_dim: int, config: PPOConfig):
        super().__init__()
        self.config = config
        self.device = torch.device(config.device)

        self.encoder = EuclideanEncoder(
            input_dim=obs_dim,
            hidden_dims=config.hidden_dims,
            output_dim=config.embedding_dim,
            use_spectral_norm=config.use_spectral_norm,
        )
        # HyperbolicHead maps features → Poincaré ball and returns x_h
        self.hyp_head = HyperbolicHead(
            input_dim=config.embedding_dim,
            curvature=config.curvature,
        )
        self.policy_head = GaussianPolicyHead(config.embedding_dim, config.log_std_init)
        self.value_head = nn.Sequential(
            nn.Linear(config.embedding_dim, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )
        nn.init.orthogonal_(self.value_head[0].weight, gain=1.0)
        nn.init.orthogonal_(self.value_head[2].weight, gain=1.0)

        self.optimizer = optim.Adam(self.parameters(), lr=config.lr)
        self.buffer = RolloutBuffer()
        self.return_rms = RunningMeanStd()
        self.to(self.device)

    def forward(self, state: torch.Tensor):
        feat = self.encoder(state)
        x_h, feat_back = self.hyp_head(feat)     # feat_back = log_map(x_h)
        dist = self.policy_head(feat_back)
        value = self.value_head(feat_back).squeeze(-1)
        return dist, value, x_h

    def select_action(self, state: np.ndarray) -> Tuple[float, float, float, torch.Tensor]:
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            dist, value, x_h = self(state_t)
        action = dist.sample().clamp(0.0, 1.0)
        log_prob = self.policy_head.log_prob(dist, action)
        return float(action.item()), float(log_prob.item()), float(value.item()), x_h.squeeze(0).cpu()

    def store(self, state, action, log_prob, reward, value, done, hyp_rep=None):
        self.buffer.add(state, action, log_prob, reward, value, done, hyp_rep)

    def update(self) -> dict:
        return _ppo_update(self, self.buffer, self.config, hyperbolic=True)

    def get_hyperbolic_reps(self) -> Optional[torch.Tensor]:
        return self.buffer.get_all_hyperbolic_reps()


# ─────────────────────────────────────────────────────────────────────────────
# Shared PPO update
# ─────────────────────────────────────────────────────────────────────────────

def _compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    lam: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    n = len(rewards)
    advantages = torch.zeros(n)
    gae = 0.0
    for t in reversed(range(n)):
        next_val = float(values[t + 1]) if t < n - 1 else 0.0
        delta = rewards[t] + gamma * next_val * (1 - dones[t]) - values[t]
        gae = float(delta) + gamma * lam * (1 - float(dones[t])) * gae
        advantages[t] = gae
    returns = advantages + values
    return advantages, returns


def _ppo_update(agent, buffer: RolloutBuffer, config: PPOConfig, hyperbolic: bool) -> dict:
    device = agent.device

    states = torch.FloatTensor(np.array(buffer.states)).to(device)
    actions = torch.FloatTensor(buffer.actions).to(device)
    old_log_probs = torch.FloatTensor(buffer.log_probs).to(device)
    rewards = torch.FloatTensor(buffer.rewards)
    values = torch.FloatTensor(buffer.values)
    dones = torch.FloatTensor(buffer.dones)

    advantages, returns = _compute_gae(rewards, values, dones, config.gamma, config.gae_lambda)

    # ── Return normalisation (RunningMeanStd) ────────────────────────────────
    if config.normalise_returns:
        ret_np = returns.numpy()
        agent.return_rms.update(ret_np)
        returns_norm = torch.FloatTensor(agent.return_rms.normalise(ret_np))
    else:
        returns_norm = returns

    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    advantages = advantages.to(device)
    returns_norm = returns_norm.to(device)

    policy_losses, value_losses, entropy_losses = [], [], []

    n = len(buffer)
    for _ in range(config.update_epochs):
        perm = torch.randperm(n)
        for start in range(0, n, config.minibatch_size):
            idx = perm[start: start + config.minibatch_size]
            mb_s = states[idx]
            mb_a = actions[idx]
            mb_old_lp = old_log_probs[idx]
            mb_adv = advantages[idx]
            mb_ret = returns_norm[idx]

            if hyperbolic:
                dist, new_vals, _ = agent(mb_s)
            else:
                dist, new_vals = agent(mb_s)

            new_lp = agent.policy_head.log_prob(dist, mb_a)
            entropy = agent.policy_head.entropy(dist).mean()

            ratio = torch.exp(new_lp - mb_old_lp)
            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1 - config.clip_epsilon, 1 + config.clip_epsilon) * mb_adv
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = nn.functional.mse_loss(new_vals, mb_ret)
            loss = policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy

            agent.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), config.max_grad_norm)
            agent.optimizer.step()

            policy_losses.append(policy_loss.item())
            value_losses.append(value_loss.item())
            entropy_losses.append(entropy.item())

    buffer.clear()
    return {
        "policy_loss": float(np.mean(policy_losses)),
        "value_loss": float(np.mean(value_losses)),
        "entropy": float(np.mean(entropy_losses)),
    }
