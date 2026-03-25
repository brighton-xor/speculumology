# Speculumology — PyTorch Training Diagnostics

**Version 0.56.0** · [Wallace 2026 v56 paper](https://github.com/brighton-xor/speculumology)

Real-time training diagnostics for PyTorch models. Tracks **self-consistency loss**,
**generalisation complexity**, **sharpness**, and **thermodynamic stability** — all
computable from standard gradients with no architecture changes required.

Three lines to add to any existing training loop:

```python
from speculumology import compute_speculum_metrics, record_wnet_baseline, add_sharpness_metrics

baseline = record_wnet_baseline(model)                         # once, before training

m = compute_speculum_metrics(model, inputs, loss,              # after loss.backward()
                             wnet_baseline=baseline)
m = add_sharpness_metrics(m, model, inputs, learning_rate=lr)

print(m["w_obs"])            # self-consistency loss
print(m["L_est"])            # generalisation ratio (1.0 = exponential family)
print(m["pac_bayes_complexity"])  # PAC-Bayes complexity term KL(Q‖P)
print(m["eps0"])             # curvature ratio (0 = fully convex, higher = harder)
print(m["barrier_safe"])     # False = reduce your learning rate now
```

---

## What's new in v56

Four new functions corresponding to results proved since the original upload:

| Function | Theorem | What it does |
|---|---|---|
| `barrier_safe` field in `add_sharpness_metrics` | Lem. 11.1 | Flags whether δ ≤ ε₀ (quasi-potential barrier intact) |
| `pac_bayes_complexity` field in `compute_speculum_metrics` | Thm. 14.1 | KL(Q‖P) = ΔW_net/D (the PAC-Bayes complexity term) |
| `pac_bayes_bound()` | Thm. 14.1 | Dynamical PAC-Bayes bound, strictly tighter than static in Regime B |
| `compute_alpha_0()` | Thm. 12.3 | Explicit α₀ threshold for ε₀-Adam exponential convergence |
| `check_exponential_family()` | Thm. 14.2 | Checks whether L ≈ 1 (Cramér-Rao at equality) |

Two new experiments:

- `experiments/eos_diagnostic.py` — Lemma 11.1 EoS barrier scan
- `experiments/pac_bayes_comparison.py` — Theorem 14.1 PAC-Bayes comparison

---

## Install

```bash
pip install -e .          # from repo root
pip install -e ".[dev]"   # with pytest + numpy
```

Requires Python ≥ 3.9 and PyTorch ≥ 2.0.

---

## Quick start

```python
from speculumology import (
    compute_speculum_metrics,
    record_wnet_baseline,
    add_sharpness_metrics,
    pac_bayes_bound,
    compute_alpha_0,
    check_exponential_family,
)

# Once at initialisation
baseline = record_wnet_baseline(model)

# Every training step (after loss.backward())
m = compute_speculum_metrics(model, inputs, loss,
                             noise_D=lr/2, wnet_baseline=baseline)
m = add_sharpness_metrics(m, model, inputs, learning_rate=lr)

# Core diagnostics
print(m["w_obs"])              # W_obs(F): observer mismatch
print(m["lambda_min"])         # λ_min: work-floor proxy (Thm 5.2)
print(m["L_est"])              # L = Z/ΔW_net: geometric-control ratio (Thm 6.1)
print(m["eps0"])               # ε₀: curvature ratio (Thm 7.5)
print(m["barrier_safe"])       # δ ≤ ε₀? True = attractor intact (Lem 11.1)
print(m["pac_bayes_complexity"])  # KL(Q‖P) = ΔW_net/D (Thm 14.1)

# PAC-Bayes dynamical bound (Theorem 14.1)
bound = pac_bayes_bound(m, h_obs=1.0, m_obs=running_max_wobs)
# Strictly tighter than static PAC-Bayes when ε₀ > 0

# α₀ threshold for ε₀-Adam (Theorem 12.3)
alpha_0 = compute_alpha_0(
    rho_gap_0=m["lambda_min"] / (lr/2),   # Poincaré constant proxy
    L_eps=m["lambda_plus"],                 # Weyl bound (conservative)
    D_0=lr/2,
)
# Use α < alpha_0 in ε₀-Adam to guarantee exponential convergence

# Cramér-Rao check (Theorem 14.2)
cr = check_exponential_family(m)
print(cr["is_exp_family"])     # True iff L ≈ 1 (exponential family)
print(cr["cr_tight"])          # True iff Cramér-Rao holds at equality
```

---

## Repository structure

```
speculumology/
│
├── speculumology/
│   ├── __init__.py          public API, __version__ = "0.56.0"
│   ├── metrics.py           all core hooks (430 lines)
│   └── tower.py             tower sandwich + bottleneck rate
│
├── experiments/
│   ├── xor_regime_a.py      Regime A reproduction (5 seeds)
│   ├── tower_sandwich_demo.py  sandwich verification
│   ├── eos_diagnostic.py    EoS barrier scan (Lemma 11.1) — NEW
│   └── pac_bayes_comparison.py PAC-Bayes comparison (Theorem 14.1) — NEW
│
├── tests/
│   └── test_metrics.py      38 unit tests (was 24)
│
├── pyproject.toml
└── .gitignore
```

---

## All public API functions

**Core hooks:**

| Function | Returns | Reference |
|---|---|---|
| `record_wnet_baseline(model)` | `float` | baseline for ΔW_net |
| `compute_speculum_metrics(model, inputs, loss, ...)` | `dict` | §2.3, Thm 5.2, 6.1, 7.5 |
| `add_sharpness_metrics(metrics, model, inputs, lr, ...)` | `dict` | P2 §8, Lem 11.1 |
| `power_iter_hmax(model, inputs, ...)` | `float` | λ_max(Hess W_net) |

**New in v56:**

| Function | Returns | Reference |
|---|---|---|
| `pac_bayes_bound(metrics, h_obs, m_obs)` | `float` | Thm 14.1 |
| `compute_alpha_0(rho_gap_0, L_eps, D_0, ...)` | `float` | Thm 12.3 |
| `check_exponential_family(metrics, tol)` | `dict` | Thm 14.2 |

**Jacobian hooks:**

| Function | Returns | Reference |
|---|---|---|
| `estimate_jacobian_norm(model, inputs, ...)` | `float` | σ_max(DF) |
| `estimate_sigma_min(model, inputs, ...)` | `float` | σ_min(DF) |
| `recursive_ntk(x1, x2, depth, ...)` | `Tensor` | Heuristic Phase-3 proxy |

**Tower functions:**

| Function | Returns | Reference |
|---|---|---|
| `transformer_tower_metrics(model, inputs, ...)` | `dict` | P2 Thm 7.18 |
| `tower_sandwich(layers, inputs, wobs, ...)` | `dict` | Companion Cor 7.12 |
| `bottleneck_rate(per_layer_rho)` | `dict` | Companion Thm 7.11 |

---

## Key fields returned by `compute_speculum_metrics`

| Field | Theory | Proxy |
|---|---|---|
| `z` | Z(F, G) | loss value |
| `wnet` | W_net | ℓ¹ param norm |
| `lambda_min` | λ_min (work floor) | D · E[‖∇W‖²] |
| `w_obs` | W_obs(F) | KL of self-composition |
| `L_est` | L = K/c | Z / ΔW_net |
| `pac_bayes_complexity` | KL(Q‖P) | ΔW_net / D |

After `add_sharpness_metrics`:

| Field | Theory | Proxy |
|---|---|---|
| `lambda_plus` | λ_max(Hess W_net) | power iteration |
| `eps0` | ε₀ = \|λ_min\|/λ_plus | lambda_min/lambda_plus |
| `delta_overshoot` | δ = ηλ₊ − 2 | direct formula |
| `barrier_safe` | δ ≤ ε₀ (Lem 11.1) | boolean flag |
| `stability_ratio` | r_t = λ₊D | lambda_plus × D |
| `rho_bottleneck` | ρ = λ₊ε₀/2 | lambda_plus × eps0 / 2 |

---

## Running the tests

```bash
pytest tests/ -v
```

38 tests covering all public functions, including the four new v56 results.

---

## Citation

Wallace, B. A. (2026). *An Exploratory Axiomatic Framework for Representation
Mismatch and Bounded Non-Equilibrium Stability in Representation Systems* (v56).
Independent preprint, March 24, 2026.
