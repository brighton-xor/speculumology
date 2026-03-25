"""
experiments/eos_diagnostic.py
Earlier-than-EoS learning rate warning via barrier_safe.

Standard edge-of-stability detection fires when η·λ_max > 2 (delta_overshoot > 0).
This experiment demonstrates that barrier_safe gives an even earlier warning:
it fires when delta_overshoot > ε₀ — before the nominal EoS threshold, because
ε₀ sets the thermodynamic tolerance the attractor can absorb.

In plain terms: your learning rate can cause the optimizer to escape the current
attractor even when delta_overshoot is still small, if ε₀ is also small.
barrier_safe = False is the condition to act on.

Usage:
    python experiments/eos_diagnostic.py

What to look for:
    Regime A (logistic regression): barrier_safe stays True across all learning
    rates up to the point where training diverges outright.

    Regime B (MLP, epoch-by-epoch): barrier_safe flips to False before loss
    spikes. Each False reading means reduce your learning rate.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from speculumology.metrics import (
    compute_speculum_metrics,
    record_wnet_baseline,
    add_sharpness_metrics,
)


# ---------------------------------------------------------------------------
# Dataset: XOR with quadratic features (Regime A, ε₀ = 0)
# ---------------------------------------------------------------------------

def make_xor(n: int = 400, seed: int = 42):
    rng = np.random.default_rng(seed)
    X   = rng.uniform(-1, 1, (n, 2)).astype(np.float32)
    y   = (X[:, 0] * X[:, 1] > 0).astype(np.float32)
    phi = np.column_stack([
        X[:, 0], X[:, 1],
        X[:, 0] * X[:, 1],
        X[:, 0] ** 2, X[:, 1] ** 2,
    ])
    return torch.tensor(phi), torch.tensor(y).unsqueeze(1)


# ---------------------------------------------------------------------------
# Regime A: scan learning rates, report barrier_safe
# ---------------------------------------------------------------------------

def regime_a_lr_scan(lrs=(0.1, 0.5, 1.0, 2.0, 5.0), epochs=500, seed=0):
    """For each learning rate, train and record the terminal barrier state."""
    X, y = make_xor()
    print("\nRegime A — EoS barrier scan (logistic regression)")
    print(f"{'lr':>6} | {'final δ':>9} | {'final ε₀':>9} | "
          f"{'barrier_safe':>12} | {'loss':>8}")
    print("-" * 55)

    for lr in lrs:
        torch.manual_seed(seed)
        model    = nn.Sequential(nn.Linear(5, 1))
        opt      = torch.optim.SGD(model.parameters(), lr=lr)
        baseline = record_wnet_baseline(model)
        D        = lr / 2.0

        for _ in range(epochs):
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(X).squeeze(), y.squeeze())
            loss.backward()
            opt.step()

        # Final metrics
        m = compute_speculum_metrics(model, X, loss, noise_D=D, wnet_baseline=baseline)
        m = add_sharpness_metrics(m, model, X, learning_rate=lr, noise_D=D)

        print(f"{lr:>6.1f} | {m['delta_overshoot']:>9.4f} | {m['eps0']:>9.4f} | "
              f"{str(m['barrier_safe']):>12} | {loss.item():>8.4f}")


# ---------------------------------------------------------------------------
# Regime B: track barrier_safe across training epochs
# ---------------------------------------------------------------------------

def regime_b_trajectory(lr=0.05, epochs=800, seed=0):
    """Track δ, ε₀, and barrier_safe epoch-by-epoch in Regime B (MLP on XOR)."""
    X_raw, y = make_xor()
    X = X_raw[:, :2]  # raw 2-D features only (non-linear, ε₀ > 0)

    torch.manual_seed(seed)
    model    = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
    opt      = torch.optim.SGD(model.parameters(), lr=lr)
    baseline = record_wnet_baseline(model)
    D        = lr / 2.0

    history = []
    print(f"\nRegime B trajectory (MLP, lr={lr})")
    print(f"{'epoch':>6} | {'loss':>8} | {'δ':>8} | {'ε₀':>8} | {'safe':>6}")
    print("-" * 45)

    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(X).squeeze(), y.squeeze())
        loss.backward()
        opt.step()

        if epoch % 100 == 0 or epoch == 1:
            m = compute_speculum_metrics(model, X, loss, noise_D=D, wnet_baseline=baseline)
            m = add_sharpness_metrics(m, model, X, learning_rate=lr, noise_D=D)
            history.append({
                "epoch":        epoch,
                "loss":         loss.item(),
                "delta":        m["delta_overshoot"],
                "eps0":         m["eps0"],
                "barrier_safe": m["barrier_safe"],
            })
            safe_str = "✓" if m["barrier_safe"] else "✗ WARN"
            print(f"{epoch:>6} | {loss.item():>8.4f} | {m['delta_overshoot']:>8.4f} | "
                  f"{m['eps0']:>8.4f} | {safe_str:>6}")

    unsafe = sum(1 for h in history if not h["barrier_safe"])
    print(f"\n{unsafe}/{len(history)} checkpoints had barrier_safe = False")
    print("A False reading means δ > ε₀: the quasi-potential barrier has been")
    print("eroded and the attractor is at risk even below the nominal EoS threshold.")
    return history


if __name__ == "__main__":
    print("Speculumology — Edge-of-Stability Diagnostic (Lemma 11.1)")
    print("=" * 60)
    regime_a_lr_scan()
    regime_b_trajectory()
