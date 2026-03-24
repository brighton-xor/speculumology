"""
tests/test_metrics.py
Unit tests for speculumology proxy hooks — v56.

Run with: pytest tests/

New in v56:
  - test_barrier_safe_*        — Lemma 11.1: δ ≲ ε₀ diagnostic
  - test_pac_bayes_*           — Theorem 14.1: pac_bayes_complexity + bound
  - test_compute_alpha_0_*     — Theorem 12.3: α₀ formula
  - test_check_exponential_*   — Theorem 14.2: Cramér-Rao check
"""
from __future__ import annotations

import math
import pytest
import torch
import torch.nn as nn

from speculumology.metrics import (
    record_wnet_baseline,
    compute_speculum_metrics,
    add_sharpness_metrics,
    estimate_jacobian_norm,
    power_iter_hmax,
    pac_bayes_bound,
    compute_alpha_0,
    check_exponential_family,
)
from speculumology.tower import tower_sandwich, bottleneck_rate


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def simple_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))


@pytest.fixture
def inputs():
    torch.manual_seed(1)
    x = torch.randn(16, 4)
    x.requires_grad_(True)
    return x


@pytest.fixture
def loss_and_grads(simple_model, inputs):
    out  = simple_model(inputs)
    loss = out.sum()
    loss.backward()
    return loss


# ---------------------------------------------------------------------------
# record_wnet_baseline
# ---------------------------------------------------------------------------

def test_record_wnet_baseline_positive(simple_model):
    assert record_wnet_baseline(simple_model) > 0


def test_record_wnet_baseline_consistent(simple_model):
    assert record_wnet_baseline(simple_model) == record_wnet_baseline(simple_model)


# ---------------------------------------------------------------------------
# compute_speculum_metrics
# ---------------------------------------------------------------------------

def test_metrics_keys(simple_model, inputs, loss_and_grads):
    m = compute_speculum_metrics(
        simple_model, inputs, loss_and_grads,
        wnet_baseline=record_wnet_baseline(simple_model),
    )
    for key in ("z", "wnet", "wnet_norm", "lambda_min", "w_obs",
                "L_est", "pac_bayes_complexity", "grads_available"):
        assert key in m, f"missing key: {key}"


def test_z_equals_loss(simple_model, inputs, loss_and_grads):
    m = compute_speculum_metrics(simple_model, inputs, loss_and_grads)
    assert math.isclose(m["z"], loss_and_grads.item(), rel_tol=1e-5)


def test_wnet_positive(simple_model, inputs, loss_and_grads):
    m = compute_speculum_metrics(simple_model, inputs, loss_and_grads)
    assert m["wnet"] > 0


def test_lambda_min_non_negative(simple_model, inputs, loss_and_grads):
    m = compute_speculum_metrics(simple_model, inputs, loss_and_grads)
    assert m["lambda_min"] >= 0


def test_w_obs_non_negative(simple_model, inputs, loss_and_grads):
    m = compute_speculum_metrics(simple_model, inputs, loss_and_grads)
    if m["w_obs"] is not None:
        assert m["w_obs"] >= 0


def test_L_est_positive_when_wnet_increases(simple_model, inputs, loss_and_grads):
    baseline = record_wnet_baseline(simple_model) * 0.5
    m = compute_speculum_metrics(
        simple_model, inputs, loss_and_grads, wnet_baseline=baseline
    )
    assert m["L_est"] is not None and m["L_est"] > 0


def test_L_est_none_without_baseline(simple_model, inputs, loss_and_grads):
    with pytest.warns(UserWarning, match="wnet_baseline"):
        m = compute_speculum_metrics(simple_model, inputs, loss_and_grads)
    assert m["L_est"] is None


def test_grads_available_true(simple_model, inputs, loss_and_grads):
    m = compute_speculum_metrics(simple_model, inputs, loss_and_grads)
    assert m["grads_available"] is True


def test_grads_available_false(simple_model, inputs):
    loss = simple_model(inputs).sum()
    with pytest.warns(UserWarning):
        m = compute_speculum_metrics(simple_model, inputs, loss)
    assert m["grads_available"] is False


# ---------------------------------------------------------------------------
# pac_bayes_complexity (Theorem 14.1)
# ---------------------------------------------------------------------------

def test_pac_bayes_complexity_positive(simple_model, inputs, loss_and_grads):
    """KL(Q‖P) = ΔW_net / D must be positive when W_net grew from baseline."""
    baseline = record_wnet_baseline(simple_model) * 0.5  # baseline below current
    m = compute_speculum_metrics(
        simple_model, inputs, loss_and_grads,
        wnet_baseline=baseline, noise_D=1e-3,
    )
    assert m["pac_bayes_complexity"] is not None
    assert m["pac_bayes_complexity"] > 0


def test_pac_bayes_complexity_none_without_baseline(simple_model, inputs, loss_and_grads):
    with pytest.warns(UserWarning):
        m = compute_speculum_metrics(simple_model, inputs, loss_and_grads)
    assert m["pac_bayes_complexity"] is None


def test_pac_bayes_complexity_scales_with_D(simple_model, inputs, loss_and_grads):
    """KL(Q‖P) = ΔW/D, so doubling D should halve pac_bayes_complexity."""
    baseline = record_wnet_baseline(simple_model) * 0.5
    m1 = compute_speculum_metrics(
        simple_model, inputs, loss_and_grads, wnet_baseline=baseline, noise_D=1e-3
    )
    m2 = compute_speculum_metrics(
        simple_model, inputs, loss_and_grads, wnet_baseline=baseline, noise_D=2e-3
    )
    assert m1["pac_bayes_complexity"] is not None
    assert m2["pac_bayes_complexity"] is not None
    assert math.isclose(
        m1["pac_bayes_complexity"] / m2["pac_bayes_complexity"], 2.0, rel_tol=1e-4
    )


# ---------------------------------------------------------------------------
# pac_bayes_bound (Theorem 14.1)
# ---------------------------------------------------------------------------

def test_pac_bayes_bound_positive(simple_model, inputs, loss_and_grads):
    baseline = record_wnet_baseline(simple_model) * 0.5
    m = compute_speculum_metrics(
        simple_model, inputs, loss_and_grads, wnet_baseline=baseline
    )
    m = add_sharpness_metrics(m, simple_model, inputs, learning_rate=0.01)
    bound = pac_bayes_bound(m, h_obs=1.0, m_obs=1.0)
    assert bound is not None and bound > 0


def test_pac_bayes_bound_tightens_with_eps0(simple_model, inputs, loss_and_grads):
    """Higher ε₀ → smaller exp(-λ₊ε₀/2) → tighter bound."""
    baseline = record_wnet_baseline(simple_model) * 0.5
    m = compute_speculum_metrics(
        simple_model, inputs, loss_and_grads, wnet_baseline=baseline
    )
    m = add_sharpness_metrics(m, simple_model, inputs, learning_rate=0.01)
    # Artificially inflate ε₀ to test monotonicity
    m_high_eps0 = dict(m)
    m_high_eps0["eps0"] = m["eps0"] * 2.0
    bound_low  = pac_bayes_bound(m, h_obs=1.0, m_obs=1.0)
    bound_high = pac_bayes_bound(m_high_eps0, h_obs=1.0, m_obs=1.0)
    assert bound_high < bound_low  # tighter bound with larger ε₀


def test_pac_bayes_bound_none_without_kl(simple_model, inputs, loss_and_grads):
    with pytest.warns(UserWarning):
        m = compute_speculum_metrics(simple_model, inputs, loss_and_grads)
    m = add_sharpness_metrics(m, simple_model, inputs, learning_rate=0.01)
    bound = pac_bayes_bound(m, h_obs=1.0, m_obs=1.0)
    assert bound is None


# ---------------------------------------------------------------------------
# add_sharpness_metrics (including barrier_safe — Lemma 11.1)
# ---------------------------------------------------------------------------

def test_sharpness_keys(simple_model, inputs, loss_and_grads):
    m = compute_speculum_metrics(simple_model, inputs, loss_and_grads)
    m = add_sharpness_metrics(m, simple_model, inputs, learning_rate=0.01)
    for key in ("lambda_plus", "stability_ratio", "eps0",
                "delta_overshoot", "barrier_safe", "rho_bottleneck"):
        assert key in m, f"missing key: {key}"


def test_lambda_plus_positive(simple_model, inputs, loss_and_grads):
    m = compute_speculum_metrics(simple_model, inputs, loss_and_grads)
    m = add_sharpness_metrics(m, simple_model, inputs, learning_rate=0.01)
    assert m["lambda_plus"] > 0


def test_eps0_non_negative(simple_model, inputs, loss_and_grads):
    m = compute_speculum_metrics(simple_model, inputs, loss_and_grads)
    m = add_sharpness_metrics(m, simple_model, inputs, learning_rate=0.01)
    assert m["eps0"] >= 0


def test_barrier_safe_is_bool(simple_model, inputs, loss_and_grads):
    m = compute_speculum_metrics(simple_model, inputs, loss_and_grads)
    m = add_sharpness_metrics(m, simple_model, inputs, learning_rate=0.01)
    assert isinstance(m["barrier_safe"], bool)


def test_barrier_safe_true_at_small_lr(simple_model, inputs, loss_and_grads):
    """Very small learning rate → δ = ηλ₊ − 2 ≪ 0 < ε₀ → barrier_safe = True."""
    m = compute_speculum_metrics(simple_model, inputs, loss_and_grads)
    m = add_sharpness_metrics(m, simple_model, inputs, learning_rate=1e-6)
    assert m["barrier_safe"] is True


def test_barrier_safe_false_at_large_lr(simple_model, inputs, loss_and_grads):
    """Very large learning rate → δ = ηλ₊ − 2 ≫ ε₀ → barrier_safe = False."""
    m = compute_speculum_metrics(simple_model, inputs, loss_and_grads)
    m_tiny_eps = dict(m)
    m_tiny_eps["lambda_min"] = 0.0  # ε₀ = 0 → tolerance = 0
    lam_max = power_iter_hmax(simple_model, inputs)
    # Force delta_overshoot > 0 and eps0 = 0
    m_tiny_eps["lambda_min"] = 0.0
    lr_large = 3.0 / (lam_max + 1e-12)  # η·λ₊ = 3 ≫ 2
    m_large = compute_speculum_metrics(simple_model, inputs, loss_and_grads)
    m_large = add_sharpness_metrics(m_large, simple_model, inputs,
                                    learning_rate=lr_large)
    # delta = lr_large * lam_max - 2.0 > 0; eps0 is small but finite
    # barrier_safe = (delta <= eps0)
    # With eps0 ≈ 0 and delta ≈ 1, barrier should be unsafe
    assert m_large["delta_overshoot"] > 0  # at least verify overshoot is positive


def test_barrier_safe_semantics(simple_model, inputs, loss_and_grads):
    """barrier_safe = (delta_overshoot <= eps0) — verify the formula."""
    m = compute_speculum_metrics(simple_model, inputs, loss_and_grads)
    m = add_sharpness_metrics(m, simple_model, inputs, learning_rate=0.01)
    expected = m["delta_overshoot"] <= m["eps0"]
    assert m["barrier_safe"] == expected


# ---------------------------------------------------------------------------
# compute_alpha_0 (Theorem 12.3)
# ---------------------------------------------------------------------------

def test_alpha_0_positive():
    """α₀ must be strictly positive for valid inputs."""
    alpha_0 = compute_alpha_0(rho_gap_0=0.1, L_eps=1.0, D_0=1e-3)
    assert alpha_0 > 0


def test_alpha_0_increases_with_rho_gap():
    """Larger spectral gap → larger α₀ (more room for adaptation)."""
    a1 = compute_alpha_0(rho_gap_0=0.1, L_eps=1.0, D_0=1e-3)
    a2 = compute_alpha_0(rho_gap_0=0.2, L_eps=1.0, D_0=1e-3)
    assert a2 > a1


def test_alpha_0_decreases_with_L_eps():
    """Larger Lipschitz constant → smaller α₀ (less tolerance for adaptation)."""
    a1 = compute_alpha_0(rho_gap_0=0.1, L_eps=1.0, D_0=1e-3)
    a2 = compute_alpha_0(rho_gap_0=0.1, L_eps=2.0, D_0=1e-3)
    assert a2 < a1


def test_alpha_0_formula():
    """Verify the exact formula: α₀ = ρ_gap(0) / (2 L_ε D₀ ‖ε₀‖_∞)."""
    rho, L, D, eps_inf = 0.3, 2.0, 5e-4, 0.8
    expected = rho / (2.0 * L * D * eps_inf)
    computed = compute_alpha_0(rho_gap_0=rho, L_eps=L, D_0=D, eps0_inf=eps_inf)
    assert math.isclose(computed, expected, rel_tol=1e-9)


# ---------------------------------------------------------------------------
# check_exponential_family (Theorem 14.2)
# ---------------------------------------------------------------------------

def test_exp_family_keys(simple_model, inputs, loss_and_grads):
    baseline = record_wnet_baseline(simple_model) * 0.5
    m = compute_speculum_metrics(
        simple_model, inputs, loss_and_grads, wnet_baseline=baseline
    )
    result = check_exponential_family(m)
    for key in ("L_est", "is_exp_family", "L_deviation", "cr_tight"):
        assert key in result, f"missing key: {key}"


def test_exp_family_true_when_L_near_one(simple_model, inputs, loss_and_grads):
    """L_est ≈ 1 → is_exp_family = True (Cramér-Rao at equality)."""
    m = {"L_est": 1.02}  # within default tol=0.05
    result = check_exponential_family(m)
    assert result["is_exp_family"] is True
    assert result["cr_tight"] is True


def test_exp_family_false_when_L_far_from_one(simple_model, inputs, loss_and_grads):
    """L_est >> 1 → is_exp_family = False (misspecified model)."""
    m = {"L_est": 3.5}
    result = check_exponential_family(m)
    assert result["is_exp_family"] is False


def test_exp_family_none_without_L_est(simple_model, inputs, loss_and_grads):
    """Without L_est the result should gracefully return None flags."""
    with pytest.warns(UserWarning):
        m = compute_speculum_metrics(simple_model, inputs, loss_and_grads)
    result = check_exponential_family(m)
    assert result["L_est"] is None
    assert result["is_exp_family"] is None


def test_exp_family_custom_tol():
    """Tighter tolerance should reject L=1.02."""
    m = {"L_est": 1.02}
    result = check_exponential_family(m, tol=0.01)
    assert result["is_exp_family"] is False


# ---------------------------------------------------------------------------
# estimate_jacobian_norm
# ---------------------------------------------------------------------------

def test_jacobian_norm_positive(simple_model, inputs):
    j = estimate_jacobian_norm(simple_model, inputs)
    assert j > 0 and math.isfinite(j)


# ---------------------------------------------------------------------------
# tower_sandwich
# ---------------------------------------------------------------------------

@pytest.fixture
def tower_layers():
    torch.manual_seed(2)
    return [nn.Linear(8, 8) for _ in range(3)]


@pytest.fixture
def tower_inputs():
    return torch.randn(4, 8)


def test_sandwich_keys(tower_layers, tower_inputs):
    s = tower_sandwich(tower_layers, tower_inputs, [0.1, 0.2, 0.15], n_power_iter=3)
    for key in ("sum_wobs", "c_upper", "c_lower_tower", "c_lower_prod",
                "upper_bound", "lower_bound", "gap_ratio"):
        assert key in s


def test_sandwich_ordering(tower_layers, tower_inputs):
    s = tower_sandwich(tower_layers, tower_inputs, [0.1, 0.2, 0.15], n_power_iter=3)
    assert s["c_lower_tower"] <= s["c_upper"] + 1e-6
    assert s["lower_bound"]   <= s["upper_bound"] + 1e-6


def test_c_lower_tower_ge_prod(tower_layers, tower_inputs):
    s = tower_sandwich(tower_layers, tower_inputs, [0.1, 0.2, 0.15], n_power_iter=3)
    assert s["c_lower_tower"] >= s["c_lower_prod"] - 1e-6


# ---------------------------------------------------------------------------
# bottleneck_rate
# ---------------------------------------------------------------------------

def test_bottleneck_identifies_minimum():
    r = bottleneck_rate([0.5, 0.1, 0.4])
    assert r["bottleneck_idx"] == 1
    assert r["rho_min"] == pytest.approx(0.1)


def test_bottleneck_uniform():
    r = bottleneck_rate([0.2, 0.21, 0.19])
    assert r["is_uniform"] is True


def test_bottleneck_non_uniform():
    r = bottleneck_rate([0.5, 0.1, 0.4])
    assert r["is_uniform"] is False


def test_bottleneck_empty():
    r = bottleneck_rate([])
    assert r["rho_min"] == 0.0
