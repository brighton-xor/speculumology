"""
experiments/xor_regime_a.py
Regime A experiment: XOR classification with a quadratic feature map.

This reproduces the Regime A result from Wallace (2026) v54, Section 9.1.
The quadratic feature map makes the task linearly separable, satisfying
Assumption E(ε₀) exactly.  All five Speculumology bounds should hold with
equality or near-equality.

Usage:
    python experiments/xor_regime_a.py

Expected output (5 seeds, ~2000 epochs each):
    - Z → 0  (mismatch minimisation, Theorem 4.2)
    - L_est stabilises near a finite value  (geometric control, Theorem 6.1)
    - ε₀ → 0  (Regime A: no negative curvature at convergence)
    - W_obs → 0  (self-alignment, Theorem 7.5)
    - stability_ratio < 1  (below edge of stability throughout)
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn

from speculumology.metrics import (
    compute_speculum_metrics,
    record_wnet_baseline,
    add_sharpness_metrics,
)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def make_xor_dataset(n: int = 400, seed: int = 42):
    """XOR dataset with quadratic feature map (Regime A).

    Feature map φ(x) = [x₁, x₂, x₁x₂, x₁², x₂²] makes XOR linearly
    separable.  Labels: y = 1 iff x₁x₂ > 0.
    """
    rng = np.random.default_rng(seed)
    X   = rng.uniform(-1, 1, (n, 2)).astype(np.float32)
    y   = (X[:, 0] * X[:, 1] > 0).astype(np.float32)
    phi = np.column_stack([
        X[:, 0],
        X[:, 1],
        X[:, 0] * X[:, 1],
        X[:, 0] ** 2,
        X[:, 1] ** 2,
    ])
    return (
        torch.tensor(phi),
        torch.tensor(y).unsqueeze(1),
    )


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class LinearModel(nn.Module):
    """Single linear layer: the minimal Regime A frame."""
    def __init__(self, d_in: int = 5):
        super().__init__()
        self.fc = nn.Linear(d_in, 1)

    def forward(self, x):
        return torch.sigmoid(self.fc(x))


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    seed: int = 0,
    n_epochs: int = 2000,
    lr: float = 0.5,
    l2: float = 1e-3,
    noise_D: float = lr / 2,
    log_every: int = 200,
) -> list[dict]:
    """Run Regime A training and return per-epoch metrics."""
    torch.manual_seed(seed)
    X, y    = make_xor_dataset(seed=42)
    model   = LinearModel()
    opt     = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=l2)
    baseline = record_wnet_baseline(model)
    history  = []

    for epoch in range(1, n_epochs + 1):
        opt.zero_grad()
        pred = model(X)
        loss = nn.functional.binary_cross_entropy(pred, y)
        loss.backward()
        opt.step()

        if epoch % log_every == 0 or epoch == 1:
            m = compute_speculum_metrics(
                model, X, loss,
                noise_D=noise_D,
                wnet_baseline=baseline,
            )
            m = add_sharpness_metrics(m, model, X, learning_rate=lr, noise_D=noise_D)
            m["epoch"] = epoch
            history.append(m)
            print(
                f"  epoch {epoch:5d} | "
                f"Z={m['z']:.4f}  "
                f"L_est={m['L_est']:.3f if m['L_est'] else 'N/A'}  "
                f"ε₀={m.get('eps0', 0):.4f}  "
                f"W_obs={m['w_obs']:.4f if m['w_obs'] is not None else 'N/A'}  "
                f"r_t={m.get('stability_ratio', 0):.3f}"
            )

    return history


if __name__ == "__main__":
    print("Speculumology — Regime A (XOR, quadratic features)")
    print("=" * 60)
    all_histories = []
    for seed in range(5):
        print(f"\nSeed {seed}:")
        h = train(seed=seed)
        all_histories.append(h)

    # Summary across seeds
    final_z    = [h[-1]["z"]    for h in all_histories]
    final_eps0 = [h[-1].get("eps0", 0) for h in all_histories]
    final_wobs = [h[-1]["w_obs"] or 0 for h in all_histories]

    print("\n" + "=" * 60)
    print("Final values (mean ± std across 5 seeds):")
    for name, vals in [("Z", final_z), ("ε₀", final_eps0), ("W_obs", final_wobs)]:
        arr = np.array(vals)
        print(f"  {name:6s}: {arr.mean():.5f} ± {arr.std():.5f}")
    print("\nExpected: Z ≈ 0, ε₀ ≈ 0, W_obs ≈ 0  (Theorems 4.2, 7.5)")
