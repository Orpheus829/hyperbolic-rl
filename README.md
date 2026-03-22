# Hyperbolic State Representations for Optimal Trade Execution

[![CI](https://github.com/YOUR_USERNAME/hyperbolic-execution/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/hyperbolic-execution/actions)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A PyTorch implementation exploring whether **hyperbolic geometry** improves
reinforcement learning agents for optimal trade execution.

The core hypothesis: execution state spaces have a natural tree-like hierarchical
structure (many trajectories early → few near deadline), and hyperbolic
representations exploit this structure better than Euclidean ones.

---

## Method

The agent encodes market state into the **Poincaré ball** via:

1. **S-RYM encoder** — MLP with spectral normalisation (Cetin et al., 2023)
2. **Exponential map** — projects Euclidean features into the Poincaré ball
3. **Hyperbolic Linear layer** — true gyroplane classifier (Ganea et al., 2018 Eq. 9)
4. **Gaussian policy head** — continuous sell-fraction action ∈ [0, 1]

Both `EuclideanPPO` and `HyperbolicPPO` use identical PPO training
(GAE, clipped surrogate, entropy bonus, `RunningMeanStd` return normalisation).
The only difference is whether state representations pass through the Poincaré
ball or stay Euclidean throughout.

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/hyperbolic-execution.git
cd hyperbolic-execution
pip install -r requirements.txt
```

**Requirements:** Python 3.10+, PyTorch 2.0+, NumPy, Matplotlib, SciPy, scikit-learn

---

## Quick Start

```bash
# Train both agents and evaluate (single seed, fast)
python main.py --episodes 2000 --skip_ablations

# Full pipeline with statistical significance testing (5 seeds, ~30 min on CPU)
python main.py --episodes 2000 --n_seeds 5 --skip_ablations

# Train only
python experiments/train.py --mode both --episodes 2000

# Evaluate trained checkpoints across 5 market regimes
python experiments/evaluate.py --checkpoint_dir outputs/ --episodes 100

# Run all tests
pytest tests/ -v

# With real tick data (CSV — see data/README.md for format)
python main.py --csv_path data/SPY_1min.csv --episodes 2000
```

---

## Project Structure

```
hyperbolic_execution/
├── environment/
│   ├── market_simulator.py     # Almgren-Chriss dynamics + tick-data replay
│   └── gym_environment.py      # Gym-style wrapper (synthetic & CSV modes)
├── models/
│   ├── hyperbolic_ops.py       # Poincaré ball: exp/log maps, Möbius add,
│   │                           #   geodesic distance, HyperbolicLinear (Eq.9)
│   ├── euclidean_encoder.py    # MLP encoder with spectral norm (S-RYM)
│   ├── hyperbolic_head.py      # Euclidean → Poincaré → Euclidean projection
│   └── agent.py                # EuclideanPPO + HyperbolicPPO
│                               #   Gaussian policy · GAE · RunningMeanStd
├── baselines/
│   └── strategies.py           # TWAP · VWAP · AC Oracle · AC Blind
├── metrics/
│   ├── performance.py          # Shortfall, Sharpe, MetricsTracker
│   ├── delta_hyperbolicity.py  # RepresentationBuffer + Gromov δ
│   └── visualization.py        # Training curves, Poincaré disk, comparisons
├── experiments/
│   ├── train.py                # PPO training loop
│   ├── evaluate.py             # Cross-regime eval + Welch t-test significance
│   └── ablation.py             # Curvature / dim / volatility / horizon sweeps
├── tests/                      # 50+ unit tests
├── data/                       # Place tick-data CSV files here (gitignored)
├── .github/workflows/ci.yml    # GitHub Actions — tests on Python 3.10 & 3.11
└── main.py                     # Full pipeline entry point
```

---

## Key Arguments (`main.py`)

| Argument | Default | Description |
|---|---|---|
| `--episodes` | 2000 | Training episodes per agent |
| `--eval_episodes` | 100 | Evaluation episodes per regime |
| `--n_seeds` | 1 | Independent seeds for Welch t-test (≥3 recommended) |
| `--curvature` | 1.0 | Poincaré ball curvature c |
| `--embedding_dim` | 64 | Latent space dimension |
| `--skip_ablations` | False | Skip hyperparameter sweeps |
| `--mode` | both | `both` / `euclidean_only` / `hyperbolic_only` |
| `--csv_path` | None | Path to tick-data CSV for real-data mode |

---

## Baselines

| Strategy | Parameters | Description |
|---|---|---|
| TWAP | — | Uniform sell fraction each step |
| VWAP | — | U-shaped intraday volume profile |
| AC Oracle | True σ, η, λ | Almgren-Chriss analytical optimal (upper bound) |
| AC Blind | Estimated σ̂, η̂ | Estimates params from rolling returns + OLS |

**AC Oracle** is an oracle: it knows the true market parameters. It represents the
analytical best achievable under the model. **AC Blind** is the realistic baseline:
it infers parameters from observed price history, as a practitioner would.

---

## Evaluation

Five market regimes tested:

| Regime | σ | T |
|---|---|---|
| Low volatility | 0.01 | 50 |
| Medium volatility | 0.05 | 50 |
| High volatility | 0.10 | 50 |
| Short horizon | 0.05 | 10 |
| Long horizon | 0.05 | 100 |

All strategies are evaluated on **identical market paths** (shared seeds).
With `--n_seeds N`, the pipeline trains both agents from scratch per seed,
then reports mean ± std and Welch t-test p-values.

---

## Known Limitations

- **Synthetic environment only** — the Almgren-Chriss model assumes linear
  price impact and Gaussian price noise. Real markets have nonlinear impact,
  fat-tailed returns, and intraday seasonality. Results on this simulator
  are proof-of-concept; real-data validation requires tick data and the
  `--csv_path` mode.

- **Confounded comparison** — `HyperbolicPPO` uses spectral normalisation
  (S-RYM); `EuclideanPPO` does not. Performance differences may partially
  reflect S-RYM's stabilisation rather than the geometry. A fully controlled
  experiment would add a third agent: `EuclideanPPO + SpectralNorm`.

- **Redundant state feature** — `elapsed_ratio` (t/T) is the linear complement
  of `time_to_go` ((T-t)/T). One of them could be replaced with a more
  informative feature (e.g. bid-ask spread, realised volatility).

- **No multi-asset support** — single-asset liquidation only. Portfolio
  execution with correlated assets is not implemented.

---

## References

1. Cetin et al. (2023) — *Hyperbolic Deep Reinforcement Learning*, ICLR
   [[paper]](https://openreview.net/forum?id=GN4E3skkFO)
2. Almgren & Chriss (2000) — *Optimal Execution of Portfolio Transactions*, Risk
3. Ganea et al. (2018) — *Hyperbolic Neural Networks*, NeurIPS
   [[paper]](https://arxiv.org/abs/1805.09112)
4. Ning et al. (2020) — *Double Deep Q-Learning for Optimal Execution*, arXiv
   [[paper]](https://arxiv.org/abs/2005.02051)
