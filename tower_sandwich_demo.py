"""
experiments/tower_sandwich_demo.py
Demonstration of the two-sided tower sandwich on a small Transformer-like tower.

Verifies that:
    c_lower · Σ W_obs(F_i) ≤ W_obs(F_tower) ≤ c_upper · Σ W_obs(F_i)

at every training step, using the constants from companion Corollary 7.12.

Usage:
    python experiments/tower_sandwich_demo.py

Expected output:
    - sandwich_holds: True at every logged step (the inequality is certified)
    - gap_ratio decreasing as layers become more isometric near convergence
    - bottleneck_idx: stable across steps (same layer dominates throughout)
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from speculumology.metrics import (
    compute_speculum_metrics,
    record_wnet_baseline,
    add_sharpness_metrics,
)
from speculumology.tower import tower_sandwich, bottleneck_rate


# ---------------------------------------------------------------------------
# Minimal 3-layer tower
# ---------------------------------------------------------------------------

class TowerLayer(nn.Module):
    """Single residual tower layer: Linear + ReLU + skip."""
    def __init__(self, d: int = 16):
        super().__init__()
        self.linear = nn.Linear(d, d)
        self.norm   = nn.LayerNorm(d)

    def forward(self, x):
        return self.norm(x + F.relu(self.linear(x)))


class SmallTower(nn.Module):
    def __init__(self, d: int = 16, n_layers: int = 3):
        super().__init__()
        self.layers = nn.ModuleList([TowerLayer(d) for _ in range(n_layers)])
        self.head   = nn.Linear(d, 2)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.head(x)


# ---------------------------------------------------------------------------
# Per-layer W_obs (without the full tower function)
# ---------------------------------------------------------------------------

def per_layer_wobs(model: SmallTower, x: torch.Tensor) -> list[float]:
    """Compute W_obs for each layer independently."""
    wobs_list = []
    h = x
    for layer in model.layers:
        h_new = layer(h)
        with torch.no_grad():
            o_h = layer(h_new)
        w = F.kl_div(
            F.log_softmax(o_h,   dim=-1),
            F.softmax(h_new, dim=-1).clamp(min=1e-8),
            reduction="batchmean",
            log_target=False,
        ).clamp(min=0.0).item()
        wobs_list.append(w)
        h = h_new
    return wobs_list


def tower_wobs_direct(model: SmallTower, x: torch.Tensor) -> float:
    """Compute W_obs(F_tower) directly: KL(F_tower(F_tower(x)) ‖ F_tower(x))."""
    def forward_tower(inp):
        h = inp
        for layer in model.layers:
            h = layer(h)
        return h

    with torch.no_grad():
        h  = forward_tower(x)
        oh = forward_tower(h)
    return F.kl_div(
        F.log_softmax(oh, dim=-1),
        F.softmax(h,  dim=-1).clamp(min=1e-8),
        reduction="batchmean",
        log_target=False,
    ).clamp(min=0.0).item()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def run(n_steps: int = 500, d: int = 16, batch: int = 32, log_every: int = 50):
    torch.manual_seed(0)
    model    = SmallTower(d=d, n_layers=3)
    opt      = torch.optim.Adam(model.parameters(), lr=1e-3)
    baseline = record_wnet_baseline(model)

    print(f"{'Step':>6} | {'W_obs_tower':>12} | {'sum_wobs':>10} | "
          f"{'c_lower':>9} | {'c_upper':>9} | {'gap':>6} | {'sandwich':>10} | "
          f"{'bottleneck':>10}")
    print("-" * 95)

    for step in range(1, n_steps + 1):
        x = torch.randn(batch, d)
        y = torch.randint(0, 2, (batch,))

        opt.zero_grad()
        logits = model(x)
        loss   = F.cross_entropy(logits, y)
        loss.backward()
        opt.step()

        if step % log_every == 0 or step == 1:
            with torch.no_grad():
                x_eval = torch.randn(batch, d)

            # Per-layer W_obs and direct tower W_obs
            wobs_layers = per_layer_wobs(model, x_eval)
            wobs_tower  = tower_wobs_direct(model, x_eval)

            # Sandwich bounds
            sandwich = tower_sandwich(
                list(model.layers), x_eval, wobs_layers, n_power_iter=5
            )

            # Per-layer ρᵢ (requires sharpness metrics per layer)
            rhos = []
            h = x_eval
            for layer in model.layers:
                h_new = layer(h)
                dummy = h_new.norm()
                m = compute_speculum_metrics(layer, h_new, dummy, wnet_baseline=baseline)
                m = add_sharpness_metrics(m, layer, h_new, learning_rate=1e-3)
                rhos.append(m.get("rho_bottleneck", 0.0))
                h = h_new

            bn = bottleneck_rate(rhos)

            lower_ok = wobs_tower >= sandwich["lower_bound"] - 1e-6
            upper_ok = wobs_tower <= sandwich["upper_bound"] + 1e-6
            ok_str   = "PASS ✓" if (lower_ok and upper_ok) else "FAIL ✗"

            print(
                f"{step:>6} | {wobs_tower:>12.5f} | {sandwich['sum_wobs']:>10.5f} | "
                f"{sandwich['c_lower_tower']:>9.4f} | {sandwich['c_upper']:>9.4f} | "
                f"{sandwich['gap_ratio']:>6.2f} | {ok_str:>10} | "
                f"layer {bn['bottleneck_idx']} (ρ={bn['rho_min']:.4f})"
            )


if __name__ == "__main__":
    print("Speculumology — Tower Sandwich Demo (companion Corollary 7.12)")
    print("=" * 95)
    run()
    print("\nAll rows should show 'PASS ✓'.")
    print("gap_ratio → 1.0 as layers become isometric near convergence.")
