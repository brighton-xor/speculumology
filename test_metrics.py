"""
tests/test_metrics.py
Unit tests for speculumology proxy hooks.

Run with: pytest tests/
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
    b = record_wnet_baseline(simple_model)
    assert b > 0


def test_record_wnet_baseline_consistent(simple_model):
    b1 = record_wnet_baseline(simple_model)
    b2 = record_wnet_baseline(simple_model)
    assert b1 == b2


# ---------------------------------------------------------------------------
# compute_speculum_metrics
# ---------------------------------------------------------------------------

def test_metrics_keys(simple_model, inputs, loss_and_grads):
    m = compute_speculum_metrics(
        simple_model, inputs, loss_and_grads,
        wnet_baseline=record_wnet_baseline(simple_model),
    )
    expected = {"z", "wnet", "wnet_norm", "lambda_min", "w_obs",
                "L_est", "grads_available", "ntk_trace",
                "ntk_lambda_max", "ntk_eps_proxy"}
    assert expected.issubset(m.keys())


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
    # Baseline lower than current wnet → delta > 0 → L_est defined
    baseline = record_wnet_baseline(simple_model) * 0.5  # artificially low
    m = compute_speculum_metrics(
        simple_model, inputs, loss_and_grads, wnet_baseline=baseline
    )
    assert m["L_est"] is not None
    assert m["L_est"] > 0


def test_L_est_none_without_baseline(simple_model, inputs, loss_and_grads):
    with pytest.warns(UserWarning, match="wnet_baseline"):
        m = compute_speculum_metrics(simple_model, inputs, loss_and_grads)
    assert m["L_est"] is None


def test_grads_available_true_after_backward(simple_model, inputs, loss_and_grads):
    m = compute_speculum_metrics(simple_model, inputs, loss_and_grads)
    assert m["grads_available"] is True


def test_grads_available_false_before_backward(simple_model, inputs):
    loss = simple_model(inputs).sum()
    with pytest.warns(UserWarning):
        m = compute_speculum_metrics(simple_model, inputs, loss)
    assert m["grads_available"] is False


# ---------------------------------------------------------------------------
# add_sharpness_metrics
# ---------------------------------------------------------------------------

def test_sharpness_keys(simple_model, inputs, loss_and_grads):
    m = compute_speculum_metrics(simple_model, inputs, loss_and_grads)
    m = add_sharpness_metrics(m, simple_model, inputs, learning_rate=0.01)
    for key in ["lambda_plus", "stability_ratio", "eps0",
                "delta_overshoot", "rho_bottleneck"]:
        assert key in m


def test_lambda_plus_positive(simple_model, inputs, loss_and_grads):
    m = compute_speculum_metrics(simple_model, inputs, loss_and_grads)
    m = add_sharpness_metrics(m, simple_model, inputs, learning_rate=0.01)
    assert m["lambda_plus"] > 0


def test_eps0_non_negative(simple_model, inputs, loss_and_grads):
    m = compute_speculum_metrics(simple_model, inputs, loss_and_grads)
    m = add_sharpness_metrics(m, simple_model, inputs, learning_rate=0.01)
    assert m["eps0"] >= 0


def test_stability_ratio_sensible(simple_model, inputs, loss_and_grads):
    D = 5e-3
    lr = 0.01
    m = compute_speculum_metrics(simple_model, inputs, loss_and_grads, noise_D=D)
    m = add_sharpness_metrics(m, simple_model, inputs, learning_rate=lr, noise_D=D)
    # stability_ratio = lambda_plus * D; should be some positive finite number
    assert 0 < m["stability_ratio"] < 1e6


# ---------------------------------------------------------------------------
# estimate_jacobian_norm
# ---------------------------------------------------------------------------

def test_jacobian_norm_positive(simple_model, inputs):
    j = estimate_jacobian_norm(simple_model, inputs)
    assert j > 0


def test_jacobian_norm_finite(simple_model, inputs):
    j = estimate_jacobian_norm(simple_model, inputs)
    assert math.isfinite(j)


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
    wobs = [0.1, 0.2, 0.15]
    s = tower_sandwich(tower_layers, tower_inputs, wobs, n_power_iter=3)
    for key in ["sum_wobs", "c_upper", "c_lower_tower", "c_lower_prod",
                "upper_bound", "lower_bound", "gap_ratio"]:
        assert key in s


def test_c_lower_tower_le_c_upper(tower_layers, tower_inputs):
    wobs = [0.1, 0.2, 0.15]
    s = tower_sandwich(tower_layers, tower_inputs, wobs, n_power_iter=3)
    # c_lower ≤ c_upper always (otherwise the sandwich would be empty)
    assert s["c_lower_tower"] <= s["c_upper"] + 1e-6


def test_c_lower_tower_ge_c_lower_prod(tower_layers, tower_inputs):
    wobs = [0.1, 0.2, 0.15]
    s = tower_sandwich(tower_layers, tower_inputs, wobs, n_power_iter=3)
    # σ_min^tower ≥ ∏ σ_min^(i)  by sub-multiplicativity
    assert s["c_lower_tower"] >= s["c_lower_prod"] - 1e-6


def test_lower_le_upper(tower_layers, tower_inputs):
    wobs = [0.1, 0.2, 0.15]
    s = tower_sandwich(tower_layers, tower_inputs, wobs, n_power_iter=3)
    assert s["lower_bound"] <= s["upper_bound"] + 1e-6


# ---------------------------------------------------------------------------
# bottleneck_rate
# ---------------------------------------------------------------------------

def test_bottleneck_identifies_minimum():
    rhos = [0.5, 0.1, 0.4]
    r = bottleneck_rate(rhos)
    assert r["bottleneck_idx"] == 1
    assert r["rho_min"] == pytest.approx(0.1)


def test_bottleneck_uniform_flag():
    rhos = [0.2, 0.21, 0.19]
    r = bottleneck_rate(rhos)
    assert r["is_uniform"] is True


def test_bottleneck_non_uniform():
    rhos = [0.5, 0.1, 0.4]
    r = bottleneck_rate(rhos)
    assert r["is_uniform"] is False


def test_bottleneck_empty():
    r = bottleneck_rate([])
    assert r["rho_min"] == 0.0
    assert r["bottleneck_idx"] == 0
