"""
speculumology
=============
PyTorch implementation of the Speculumology framework proxy hooks.

Reference: Wallace, B. A. (2026). An Exploratory Axiomatic Framework for
Representation Mismatch and Bounded Non-Equilibrium Stability in
Representation Systems (v54).

Quick start
-----------
    from speculumology import compute_speculum_metrics, record_wnet_baseline

    baseline = record_wnet_baseline(model)        # once at initialisation

    for inputs, targets in dataloader:
        loss = criterion(model(inputs), targets)
        loss.backward()
        m = compute_speculum_metrics(model, inputs, loss, wnet_baseline=baseline)
        optimizer.step()
        # m["w_obs"]     : W_obs(F) — observer mismatch
        # m["lambda_min"]: work-floor proxy λ_min
        # m["L_est"]     : geometric-control ratio L = Z / ΔW_net
        # m["eps0"]      : ε₀ (after add_sharpness_metrics)
"""

from .metrics import (
    record_wnet_baseline,
    compute_speculum_metrics,
    power_iter_hmax,
    add_sharpness_metrics,
    estimate_jacobian_norm,
    estimate_sigma_min,
    recursive_ntk,
)
from .tower import (
    transformer_tower_metrics,
    tower_sandwich,
    bottleneck_rate,
)

__all__ = [
    # Core metrics
    "record_wnet_baseline",
    "compute_speculum_metrics",
    "power_iter_hmax",
    "add_sharpness_metrics",
    "estimate_jacobian_norm",
    "estimate_sigma_min",
    "recursive_ntk",
    # Tower
    "transformer_tower_metrics",
    "tower_sandwich",
    "bottleneck_rate",
]

__version__ = "0.54.0"
__author__  = "Brighton A. Wallace"
