"""
speculumology/tower.py
Tower and hierarchical-system metrics for the Speculumology framework.

Reference: Wallace, B. A. (2026). Speculumology v54, Part 2 §7.3 and
companion proof document §7 (Theorems 7.9, 7.11, 7.18–7.20).

These functions implement the computable side of the tower subadditivity
sandwich:

    (σ_min^tower)² Σ W_obs(F_i) − O(ε₀)
        ≤  W_obs(F_tower)
        ≤  (∏ ‖J_{F_i*}‖) · Σ W_obs(F_i)

and the explicit convergence rate:

    E[W_obs(F_tower(t))]  ≤  n · L₀ⁿ⁻¹ · max_i Cᵢ · exp(−ρ_min · t)

with ρ_min = min_i (λ₊^(i) ε₀^(i) / 2)  (bottleneck layer rate).
"""
from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn.functional as func

from .metrics import (
    compute_speculum_metrics,
    estimate_jacobian_norm,
    estimate_sigma_min,
)


def transformer_tower_metrics(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    num_layers: Optional[int] = None,
    wnet_baseline: Optional[float] = None,
) -> dict:
    """Compute layer-wise and aggregate tower metrics for a Transformer.

    Implements the tower W_obs bound from Part 2, Corollary 7.17 and
    Theorem 7.18.  Call after ``loss.backward()``.

    Args:
        model:          A Transformer module with a ``.layers`` attribute
                        (or ``.encoder.layers``).
        inputs:         Input batch (token IDs or embeddings).
        num_layers:     Number of layers to traverse (defaults to all).
        wnet_baseline:  W_net at initialisation for L_est computation.

    Returns:
        dict with keys:
            tower_wobs          – Σ_i W_obs(F_i)  (subadditivity sum proxy)
            per_layer_wobs      – list of per-layer W_obs values
            L_tot               – Σ_i L^(i) (cumulative control ratio)
            delta_wnet_tower    – Σ_i ΔW_net^(i) (total coordination work)
            lambda_min          – λ_min of the last layer (proxy for tower)
            predicted_upper_bound – 2 · L_tot · √(λ_min · ΔW_net^tower)
                                    (tight bound from Corollary 7.7 applied
                                    tower-wide; exp factor defaults to 1.0)
    """
    layers = (
        model.encoder.layers
        if hasattr(model, "encoder")
        else model.layers
    )
    if num_layers is None:
        num_layers = len(layers)

    h = model.embeddings(inputs) if hasattr(model, "embeddings") else inputs

    tower_wobs       = 0.0
    layer_l_est      = []
    layer_delta_wnet = []
    per_layer_wobs   = []
    lm               = {}

    for i in range(num_layers):
        layer = layers[i]
        h_new = layer(h)

        # Self-composition: O(ℓ_i)(h) = ℓ_i(ℓ_i(h))
        with torch.no_grad():
            o_h = layer(h_new)

        # Per-layer W_obs = KL( ℓ_i(ℓ_i(h)) ‖ ℓ_i(h) )
        w_obs_i = func.kl_div(
            func.log_softmax(o_h,   dim=-1),
            func.softmax(h_new, dim=-1).clamp(min=1e-8),
            reduction="batchmean",
            log_target=False,
        ).clamp(min=0.0).item()

        per_layer_wobs.append(w_obs_i)
        tower_wobs += w_obs_i

        # Per-layer speculum metrics
        dummy_loss = h_new.norm()
        lm = compute_speculum_metrics(
            layer,
            inputs=h_new,
            loss=dummy_loss,
            wnet_baseline=wnet_baseline,
        )
        if lm["L_est"] is not None:
            layer_l_est.append(lm["L_est"])
            layer_delta_wnet.append(
                lm["wnet"] - (wnet_baseline or lm["wnet"])
            )

        h = h_new

    L_tot       = sum(layer_l_est) if layer_l_est else 0.0
    delta_tower = max(sum(layer_delta_wnet), 1e-12) if layer_delta_wnet else 1e-12
    lam_min     = lm.get("lambda_min", 0.0) or 0.0

    # Tight bound (Corollary 7.7 at tower level).
    # exp_factor = exp(-λ₊ ε₀ / 2); defaults to 1.0 (conservative) until
    # Hessian eigenvalues are estimated via add_sharpness_metrics().
    exp_factor  = 1.0
    tight_bound = 2.0 * L_tot * math.sqrt(lam_min * delta_tower) * exp_factor

    return {
        "tower_wobs":            tower_wobs,
        "per_layer_wobs":        per_layer_wobs,
        "L_tot":                 L_tot,
        "delta_wnet_tower":      delta_tower,
        "lambda_min":            lam_min,
        "predicted_upper_bound": tight_bound,
    }


def tower_sandwich(
    layers: List[torch.nn.Module],
    inputs: torch.Tensor,
    per_layer_wobs: List[float],
    n_power_iter: int = 5,
) -> dict:
    """Compute the full two-sided sandwich on W_obs(F_tower).

    Implements the sandwich from companion Corollary 7.12 (sandwich):

        c_lower · Σ W_obs(F_i) − O(ε₀)
            ≤  W_obs(F_tower)
            ≤  c_upper · Σ W_obs(F_i)

    with:
        c_upper = ∏_i ‖J_{F_i*}‖          (from estimate_jacobian_norm)
        c_lower = (σ_min^tower)²           (from σ_min of composed JVP)

    The tighter c_lower uses the full tower Jacobian product σ_min^tower
    (companion Thm 7.11(iii)), which is always ≥ ∏_i σ_min^(i).

    Args:
        layers:          List of per-layer modules (in forward order).
        inputs:          Input batch for Jacobian estimation.
        per_layer_wobs:  List of per-layer W_obs values (from tower_metrics).
        n_power_iter:    Power-iteration steps for σ estimates.

    Returns:
        dict with keys:
            sum_wobs       – Σ_i W_obs(F_i)
            c_upper        – ∏_i ‖J_{F_i*}‖
            c_lower_prod   – (∏_i σ_min^(i))²  (sub-multiplicativity bound)
            c_lower_tower  – (σ_min^tower)²     (tighter direct bound)
            upper_bound    – c_upper · Σ W_obs(F_i)
            lower_bound    – c_lower_tower · Σ W_obs(F_i)
            gap_ratio      – c_upper / c_lower_tower  (1.0 = isometric layers)
    """
    sum_wobs = sum(per_layer_wobs)

    # c_upper: product of per-layer Jacobian norms
    j_norms = [estimate_jacobian_norm(layer, inputs, n_power_iter) for layer in layers]
    c_upper = 1.0
    for jn in j_norms:
        c_upper *= jn

    # c_lower via sub-multiplicativity: (∏ σ_min^(i))²
    sigma_mins = [estimate_sigma_min(layer, inputs, n_power_iter) for layer in layers]
    c_lower_prod = 1.0
    for sm in sigma_mins:
        c_lower_prod *= sm
    c_lower_prod = c_lower_prod ** 2

    # c_lower via full tower Jacobian: (σ_min^tower)²
    # Compose the layers into a single function and estimate σ_min directly
    def composed_model(x):
        for layer in layers:
            x = layer(x)
        return x

    sigma_tower  = estimate_sigma_min(composed_model, inputs, n_power_iter)
    c_lower_tower = sigma_tower ** 2

    return {
        "sum_wobs":       sum_wobs,
        "c_upper":        c_upper,
        "c_lower_prod":   c_lower_prod,
        "c_lower_tower":  c_lower_tower,
        "upper_bound":    c_upper * sum_wobs,
        "lower_bound":    c_lower_tower * sum_wobs,
        "gap_ratio":      c_upper / (c_lower_tower + 1e-12),
        "per_layer_j_norms":  j_norms,
        "per_layer_sigma_mins": sigma_mins,
        "sigma_min_tower":    sigma_tower,
    }


def bottleneck_rate(
    per_layer_rho: List[float],
) -> dict:
    """Identify the bottleneck layer and return the two-sided convergence rate.

    Implements Theorems 7.18 and thm:tower_rate_lower (companion §7):

        (σ_min^tower)² · C'_k · exp(−ρ_min · t)
            ≤  E[W_obs(F_tower(t))]
            ≤  n · L₀ⁿ⁻¹ · max_i Cᵢ · exp(−ρ_min · t)

    This function computes ρ_min and identifies the bottleneck layer k.
    The full upper and lower bounds require the prefactor constants Cᵢ
    and σ_min^tower from ``tower_sandwich``.

    Args:
        per_layer_rho: List of per-layer rates ρᵢ = λ₊^(i) · ε₀^(i) / 2.
                       Obtain from add_sharpness_metrics()["rho_bottleneck"]
                       applied layer-by-layer.

    Returns:
        dict with keys:
            rho_min        – min_i ρᵢ  (bottleneck rate)
            bottleneck_idx – index k of the bottleneck layer
            rho_all        – the full list (for diagnostics)
            is_uniform     – True if all ρᵢ are within 5% of rho_min
    """
    if not per_layer_rho:
        return {"rho_min": 0.0, "bottleneck_idx": 0, "rho_all": [], "is_uniform": True}

    rho_min = min(per_layer_rho)
    k       = per_layer_rho.index(rho_min)
    rho_max = max(per_layer_rho)
    uniform = (rho_max - rho_min) / (rho_min + 1e-12) < 0.05

    return {
        "rho_min":        rho_min,
        "bottleneck_idx": k,
        "rho_all":        per_layer_rho,
        "is_uniform":     uniform,
    }
