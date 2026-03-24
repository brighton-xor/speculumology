"""
speculumology
=============
PyTorch implementation of the Speculumology framework proxy hooks.

Reference: Wallace, B. A. (2026). An Exploratory Axiomatic Framework for
Representation Mismatch and Bounded Non-Equilibrium Stability in
Representation Systems (v56).

Quick start
-----------
    from speculumology import compute_speculum_metrics, record_wnet_baseline

    baseline = record_wnet_baseline(model)        # once at initialisation

    for inputs, targets in dataloader:
        loss = criterion(model(inputs), targets)
        loss.backward()
        m = compute_speculum_metrics(model, inputs, loss, wnet_baseline=baseline)
        m = add_sharpness_metrics(m, model, inputs, learning_rate=lr)
        optimizer.step()

        # Core fields:
        # m["w_obs"]              – observer mismatch W_obs(F)
        # m["lambda_min"]         – work-floor proxy λ_min
        # m["L_est"]              – geometric-control ratio L = Z / ΔW_net
        # m["eps0"]               – curvature ratio ε₀  (after add_sharpness_metrics)
        # m["barrier_safe"]       – δ ≤ ε₀?  (Lemma 11.1 — True = attractor intact)
        # m["pac_bayes_complexity"] – KL(Q‖P) = ΔW_net/D  (Theorem 14.1)

New in v56
----------
    barrier_safe         Lemma 11.1 (companion §11): δ ≲ ε₀ diagnostic
    pac_bayes_complexity Theorem 14.1 (companion §14): KL(Q‖P) = ΔW_net/D
    pac_bayes_bound()    Dynamical PAC-Bayes bound (Theorem 14.1)
    compute_alpha_0()    Explicit α₀ threshold for ε₀-Adam (Theorem 12.3)
    check_exponential_family()  Cramér-Rao at equality check (Theorem 14.2)
"""

from .metrics import (
    record_wnet_baseline,
    compute_speculum_metrics,
    power_iter_hmax,
    add_sharpness_metrics,
    pac_bayes_bound,
    compute_alpha_0,
    check_exponential_family,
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
    # v56 new
    "pac_bayes_bound",
    "compute_alpha_0",
    "check_exponential_family",
    # Jacobian hooks
    "estimate_jacobian_norm",
    "estimate_sigma_min",
    "recursive_ntk",
    # Tower
    "transformer_tower_metrics",
    "tower_sandwich",
    "bottleneck_rate",
]

__version__ = "0.56.0"
__author__  = "Brighton A. Wallace"
