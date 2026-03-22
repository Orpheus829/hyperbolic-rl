"""
δ-hyperbolicity computation.

Key fix from review: δ must be measured over the FULL representation
distribution, not a single episode (~50 points). We maintain a rolling
RepresentationBuffer that accumulates x_h tensors across episodes and
computes δ periodically over a large random sample.

δ_relative = 2δ / diam(X) ∈ [0, 1]
    δ_rel ≈ 0 → perfect tree structure
    δ_rel ≈ 1 → Euclidean flat
Target: < 0.3
"""

import torch
import numpy as np
from collections import deque
from typing import Optional
from models.hyperbolic_ops import hyperbolic_distance


# ─────────────────────────────────────────────────────────────────────────────
# Rolling representation buffer
# ─────────────────────────────────────────────────────────────────────────────

class RepresentationBuffer:
    """
    Accumulates hyperbolic representations across episodes.
    Maintains a fixed-size FIFO so old representations are dropped.
    """

    def __init__(self, maxlen: int = 2000):
        self._buf: deque = deque(maxlen=maxlen)

    def add_episode(self, reps: torch.Tensor):
        """Add all representations from one episode."""
        for r in reps:
            self._buf.append(r.detach().cpu())

    def get_tensor(self) -> Optional[torch.Tensor]:
        if len(self._buf) < 4:
            return None
        return torch.stack(list(self._buf))

    def __len__(self):
        return len(self._buf)


# ─────────────────────────────────────────────────────────────────────────────
# Gromov δ via 4-point condition
# ─────────────────────────────────────────────────────────────────────────────

def gromov_delta(
    points: torch.Tensor,
    c: float = 1.0,
    n_samples: int = 1000,
    seed: int = 42,
) -> float:
    """
    Estimate Gromov δ via random 4-tuple sampling.

    For each sampled 4-tuple (a, b, c, d):
        S1 = d(a,c) + d(b,d)
        S2 = d(a,b) + d(c,d)
        S3 = d(a,d) + d(b,c)
        contribution = S1 - max(S2, S3)

    δ = max over all samples.
    δ_relative = 2δ / diam(X).
    """
    torch.manual_seed(seed)
    n = len(points)
    if n < 4:
        return float("nan")

    # Sub-sample for tractability
    sample_n = min(n, 500)
    idx = torch.randperm(n)[:sample_n]
    pts = points[idx]

    deltas = []
    for _ in range(n_samples):
        i4 = torch.randperm(sample_n)[:4]
        a, b, cc, d = pts[i4[0]], pts[i4[1]], pts[i4[2]], pts[i4[3]]

        def dist(p, q):
            return hyperbolic_distance(p.unsqueeze(0), q.unsqueeze(0), c).item()

        dac = dist(a, cc); dbd = dist(b, d)
        dab = dist(a, b);  dcd = dist(cc, d)
        dad = dist(a, d);  dbc = dist(b, cc)

        s1, s2, s3 = dac + dbd, dab + dcd, dad + dbc
        deltas.append(s1 - max(s2, s3))

    delta = max(deltas)

    # Diameter: sample 200 pairs
    diam_pts = pts[torch.randperm(sample_n)[:min(sample_n, 200)]]
    max_d = 0.0
    for i in range(len(diam_pts)):
        for j in range(i + 1, len(diam_pts)):
            max_d = max(max_d, hyperbolic_distance(
                diam_pts[i].unsqueeze(0), diam_pts[j].unsqueeze(0), c).item())

    diam = max_d if max_d > 0 else 1.0
    return float(np.clip(2 * delta / diam, 0.0, 1.0))


def delta_from_buffer(rep_buffer: RepresentationBuffer, c: float = 1.0) -> float:
    """
    Compute δ from the full rolling representation buffer.
    Returns nan if not enough points yet.
    """
    pts = rep_buffer.get_tensor()
    if pts is None:
        return float("nan")
    return gromov_delta(pts, c=c)
