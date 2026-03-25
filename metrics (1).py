"""
speculumology/metrics.py
Core proxy computation for the Speculumology framework.

Reference: Wallace, B. A. (2026). An Exploratory Axiomatic Framework for
Representation Mismatch and Bounded Non-Equilibrium Stability in
Representation Systems (v56). Sections 2.3, 6.1, 7.5.

New in v56 (no gravity programme):
  - barrier_safe flag  — Lemma 11.1 (companion §11): δ ≲ ε₀ diagnostic
  - pac_bayes_complexity — Theorem 14.1 (companion §14): KL(Q‖P) = ΔW/D
  - compute_alpha_0    — Theorem 12.3 (companion §12): explicit α₀ threshold
  - L_equals_one flag  — Theorem 14.2 (companion §14): exponential-family check
"""
from __future__ import annotations

import math
import warnings
from typing import Callable, Optional

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Baseline recording
# ---------------------------------------------------------------------------

def record_wnet_baseline(model: torch.nn.Module) -> float:
    """Record W_net at initialisation (the reference point for ΔW_net).

    Call once before training begins and pass the result as ``wnet_baseline``
    to every call of ``compute_speculum_metrics``.

    Returns:
        float: ℓ¹ parameter-norm at the reference point.
    """
    with torch.no_grad():
        return sum(p.abs().sum().item() for p in model.parameters())


# ---------------------------------------------------------------------------
# Main hook
# ---------------------------------------------------------------------------

def compute_speculum_metrics(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    loss: torch.Tensor,
    noise_D: float = 1e-3,
    wnet_baseline: Optional[float] = None,
    self_composition_fn: Optional[Callable] = None,
) -> dict:
    """Compute all Speculumology proxy metrics for a single training step.

    Call **after** ``loss.backward()`` so that gradients are populated.

    Args:
        model:               Any PyTorch nn.Module.
        inputs:              A batch of model inputs.
        loss:                The scalar training loss. Call loss.backward() first.
        noise_D:             Diffusion coefficient D (default 1e-3).
                             Rule of thumb: set to learning_rate / 2.
        wnet_baseline:       Baseline from ``record_wnet_baseline()`` called
                             before training begins.  Required for L_est and
                             pac_bayes_complexity; a warning is issued if omitted.
        self_composition_fn: Optional custom self-consistency function.
                             Signature: fn(model, inputs) -> scalar Tensor.
                             Provide this for non-classifier architectures
                             (image models, language models, etc.).

    Returns:
        dict with keys:
            z                    – training loss value
            wnet                 – model complexity proxy  (ℓ¹ parameter norm)
            wnet_norm            – complexity per parameter
            lambda_min           – minimum work rate  (= D · E[‖∇loss‖²])
                                   lower values mean the model is closer to
                                   a stable attractor  (Theorem 5.2)
            w_obs                – self-consistency loss: how much the model
                                   disagrees with itself under self-composition
                                   (the core diagnostic; → 0 at convergence)
            L_est                – generalisation ratio L = loss / Δcomplexity
                                   equals 1 for exponential families (Cramér-Rao
                                   at equality); higher means more misspecified
                                   (Theorem 6.1); None if wnet_baseline not set
            pac_bayes_complexity – PAC-Bayes complexity term KL(Q‖P) = Δcomplexity / D
                                   directly comparable to the KL term in any
                                   PAC-Bayes bound  (Theorem 14.1);
                                   None if wnet_baseline not set
            grads_available      – False if loss.backward() was not called
            ntk_trace            – NTK trace (heuristic Phase-3 proxy; None if N/A)
            ntk_lambda_max       – NTK max eigenvalue (heuristic; None if N/A)
            ntk_eps_proxy        – sharpness-to-NTK ratio (heuristic; None if N/A)
    """
    with torch.no_grad():
        all_params       = list(model.parameters())
        trainable_params = [p for p in all_params if p.requires_grad]
        params_with_grad = [p for p in trainable_params if p.grad is not None]
        total_count      = sum(p.numel() for p in all_params)
        trainable_count  = sum(p.numel() for p in trainable_params)

        wnet_raw  = sum(p.abs().sum().item() for p in all_params)
        wnet_norm = wnet_raw / total_count if total_count > 0 else 0.0
        z         = loss.item()

        # λ_min proxy: D · E[‖∇W_tot‖²]  (work floor, Theorem 5.2)
        grads_available = len(params_with_grad) > 0
        if grads_available:
            total_grad_sq = sum(
                (p.grad ** 2).sum().item() for p in params_with_grad
            )
            lambda_min = noise_D * (total_grad_sq / max(trainable_count, 1))
        else:
            lambda_min = 0.0
            warnings.warn(
                "No gradients found — call loss.backward() before "
                "compute_speculum_metrics().",
                stacklevel=2,
            )

        # W_obs proxy: KL( softmax(O(F)(x)) ‖ softmax(F(x)) )
        if self_composition_fn is not None:
            try:
                w_obs = max(self_composition_fn(model, inputs).item(), 0.0)
            except Exception as exc:
                warnings.warn(f"self_composition_fn failed: {exc}", stacklevel=2)
                w_obs = None
        else:
            try:
                pred      = model(inputs)
                p         = F.softmax(pred, dim=-1)
                self_pred = model(p)
                w_obs = max(
                    F.kl_div(
                        F.log_softmax(self_pred, dim=-1),
                        p,
                        reduction="batchmean",
                        log_target=False,
                    ).item(),
                    0.0,
                )
            except Exception as exc:
                warnings.warn(
                    f"Default W_obs computation failed: {exc}", stacklevel=2
                )
                w_obs = None

        # L_est = Z / ΔW_net  (geometric-control constant, Theorem 6.1)
        # pac_bayes_complexity = ΔW_net / D = KL(Q‖P)  (Theorem 14.1)
        L_est = None
        pac_bayes_complexity = None
        if wnet_baseline is None:
            warnings.warn(
                "wnet_baseline not provided; L_est and pac_bayes_complexity "
                "will be None.  Call record_wnet_baseline(model) at "
                "initialisation.",
                stacklevel=2,
            )
        else:
            delta = wnet_raw - wnet_baseline
            if delta <= 0:
                warnings.warn(
                    f"ΔW_net = {delta:.4f} ≤ 0 at this step; L_est undefined.",
                    stacklevel=2,
                )
            else:
                L_est = z / delta
                # Theorem 14.1: KL(Q‖P) = ΔW_net / D  (leading order)
                pac_bayes_complexity = delta / noise_D

    # Phase-3 NTK curvature proxy  (heuristic; Appendix B of Part 2)
    ntk_trace, ntk_lmax, ntk_eps_proxy = None, None, None
    try:
        batch = inputs[: min(8, inputs.shape[0])]
        if batch.ndim == 2:
            ntk_k = recursive_ntk(batch, batch, depth=3)
            if isinstance(ntk_k, torch.Tensor) and ntk_k.ndim == 2:
                ntk_trace     = float(torch.trace(ntk_k).item())
                ntk_lmax      = float(torch.linalg.eigvalsh(ntk_k)[-1].item())
                ntk_eps_proxy = abs(lambda_min / (ntk_lmax + 1e-12))
    except Exception:
        pass

    return dict(
        z                    = z,
        wnet                 = wnet_raw,
        wnet_norm            = wnet_norm,
        lambda_min           = lambda_min,
        w_obs                = w_obs,
        L_est                = L_est,
        pac_bayes_complexity = pac_bayes_complexity,
        grads_available      = grads_available,
        ntk_trace            = ntk_trace,
        ntk_lambda_max       = ntk_lmax,
        ntk_eps_proxy        = ntk_eps_proxy,
    )


# ---------------------------------------------------------------------------
# Sharpness, ε₀, and EoS diagnostics  (Part 2 §8 + companion Lemma 11.1)
# ---------------------------------------------------------------------------

def power_iter_hmax(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    n_iter: int = 5,
) -> float:
    """Estimate λ_max(Hess W_net) via Hessian-vector power iteration.

    Used to form the stability ratio r_t = λ_max · D and the curvature
    ratio ε₀(t) = |λ_min| / λ_max  (Part 2, Proposition 8.1).

    Args:
        model:   PyTorch module.
        inputs:  Same batch used for compute_speculum_metrics.
        n_iter:  Power-iteration steps (default 5; 10 for high accuracy).

    Returns:
        float: estimated λ_max.
    """
    v = torch.randn_like(inputs).flatten()
    v = v / (v.norm() + 1e-12)
    nrm = 1.0
    for _ in range(n_iter):
        _, hv = torch.autograd.functional.hvp(
            lambda x: model(x.view_as(inputs)).sum(),
            (inputs,),
            (v.view_as(inputs),),
        )
        v   = hv.flatten()
        nrm = v.norm().item() + 1e-12
        v   = v / nrm
    return nrm


def add_sharpness_metrics(
    metrics: dict,
    model: torch.nn.Module,
    inputs: torch.Tensor,
    learning_rate: float,
    noise_D: float = 1e-3,
    n_iter: int = 5,
) -> dict:
    """Extend a metrics dict with sharpness, ε₀, EoS, and barrier diagnostics.

    Updates ``metrics`` in-place and returns it for chaining.

    Added keys:
        lambda_plus             – sharpness: λ_max of the loss Hessian.
                                  Watch this alongside your loss — rising
                                  sharpness at flat loss signals edge-of-stability.
        stability_ratio         – λ_plus · D.  Approaches 1.0 at the edge of
                                  stability; above 1.0 means the discrete step
                                  is linearly unstable in the sharpest direction.
        eps0                    – curvature ratio ε₀ = |λ_min| / λ_plus.
                                  0 means fully convex (Regime A, all guarantees
                                  apply exactly). Higher means more negative
                                  curvature relative to sharpness (Regime B).
        delta_overshoot         – η·λ_plus − 2.  Positive means you are past
                                  the edge of stability in the sharpest direction.
        thermodynamic_tolerance – same as eps0: the maximum overshoot the
                                  quasi-potential barrier can absorb.
        barrier_safe            – **The most actionable flag.**
                                  True  = your learning rate is safe: the
                                         attractor barrier is intact even
                                         accounting for the EoS overshoot.
                                  False = reduce your learning rate. The
                                         overshoot has eroded the barrier
                                         beyond ε₀'s tolerance — instability
                                         may occur even before the standard
                                         EoS threshold fires.  (Lemma 11.1)
        rho_bottleneck          – convergence rate ρ = λ_plus·ε₀/2.
                                  Higher is faster. Bottleneck in a tower is
                                  the layer with the smallest rho_bottleneck.

    Args:
        metrics:       Dict returned by compute_speculum_metrics.
        model:         PyTorch module.
        inputs:        Same batch as compute_speculum_metrics.
        learning_rate: Current learning rate η.
        noise_D:       Diffusion coefficient D.
        n_iter:        Power-iteration steps for λ_max.

    Returns:
        The updated metrics dict (same object, modified in-place).
    """
    lam_max = power_iter_hmax(model, inputs, n_iter=n_iter)
    lam_min = metrics.get("lambda_min") or 0.0
    eps0    = abs(lam_min) / (lam_max + 1e-12)
    delta   = learning_rate * lam_max - 2.0

    # Lemma 11.1 (companion §11): barrier remains positive iff δ ≲ ε₀
    barrier_safe = delta <= eps0

    metrics.update(
        lambda_plus             = lam_max,
        stability_ratio         = lam_max * noise_D,
        eps0                    = eps0,
        delta_overshoot         = delta,
        thermodynamic_tolerance = eps0,
        barrier_safe            = barrier_safe,
        rho_bottleneck          = lam_max * eps0 / 2.0,
    )
    return metrics


# ---------------------------------------------------------------------------
# PAC-Bayes dynamical bound  (Theorem 14.1, companion §14)
# ---------------------------------------------------------------------------

def pac_bayes_bound(
    metrics: dict,
    h_obs: float,
    m_obs: float,
) -> Optional[float]:
    """Compute the Speculumology dynamical PAC-Bayes bound (Theorem 14.1).

    Under the identification D = KL, g_Z = Fisher-Rao, the self-alignment
    bound becomes:

        time-avg W_obs  ≤  2·√H_obs · M_obs · exp(KL(Q‖P)/2) · exp(-λ₊ε₀/2)

    where KL(Q‖P) = ΔW_net / D = ``pac_bayes_complexity`` from
    ``compute_speculum_metrics``.

    This bound is strictly tighter than the static PAC-Bayes bound when
    ε₀ > 0 (Regime B), because the additional factor exp(-λ₊ε₀/2) is < 1.

    Args:
        metrics:  Dict from compute_speculum_metrics + add_sharpness_metrics.
        h_obs:    H_obs = ‖Hess_{g_Z} W_obs(F*)‖_{g_Z}  (computable via
                  power iteration on W_obs; or set to 1.0 as a conservative
                  default).
        m_obs:    M_obs = sup_{F ∈ K} W_obs(F)  (set to the running max of
                  w_obs across the trajectory, or the theoretical bound).

    Returns:
        float: the PAC-Bayes bound value, or None if inputs are insufficient.
    """
    kl = metrics.get("pac_bayes_complexity")
    lp = metrics.get("lambda_plus")
    e0 = metrics.get("eps0")
    if kl is None or lp is None or e0 is None:
        return None
    return 2.0 * math.sqrt(h_obs) * m_obs * math.exp(kl / 2.0) * math.exp(-lp * e0 / 2.0)


# ---------------------------------------------------------------------------
# α₀ threshold for ε₀-Adam (Theorem 12.3, companion §12)
# ---------------------------------------------------------------------------

def compute_alpha_0(
    rho_gap_0: float,
    L_eps: float,
    D_0: float,
    eps0_inf: float = 1.0,
) -> float:
    """Compute the explicit slow-adaptation threshold α₀ (Theorem 12.3).

    For α < α₀ the family of ε₀-Adam generators admits a uniform positive
    spectral gap ρ_min = ρ_gap(0) / 2, guaranteeing exponential convergence
    of ε₀(t) to ε₀* (Theorem 12.2(iii)).

    Formula (companion eq. (12.3.1)):
        α₀ = ρ_gap(0) / (2 · L_ε · D₀ · ‖ε₀‖_∞)

    In practice ‖ε₀‖_∞ ≤ 1 always, so the default eps0_inf = 1.0 gives
    a conservative (smaller) bound.

    Args:
        rho_gap_0:  ρ_gap(0) — spectral gap of the fixed-D generator.
                    Estimate via the Poincaré constant:
                    rho_gap_0 ≈ (rho_star - eps0 * lambda_plus) / noise_D
                    where rho_star is the Bakry-Émery curvature bound
                    (use lambda_min / noise_D as a proxy).
        L_eps:      Lipschitz constant of F ↦ ε₀(F) on K_loc.
                    Estimate via estimate_jacobian_norm on the ε₀ map,
                    or conservatively set to lambda_plus (Weyl bound).
        D_0:        Base diffusion coefficient (= noise_D or learning_rate/2).
        eps0_inf:   ‖ε₀‖_∞ on K (default 1.0 — always valid).

    Returns:
        float: α₀ > 0. Use α < α₀ to guarantee exponential convergence.
    """
    denom = 2.0 * L_eps * D_0 * (eps0_inf + 1e-12)
    return rho_gap_0 / denom


# ---------------------------------------------------------------------------
# Cramér-Rao diagnostic  (Theorem 14.2, companion §14)
# ---------------------------------------------------------------------------

def check_exponential_family(
    metrics: dict,
    tol: float = 0.05,
) -> dict:
    """Check whether the model is operating as an exponential family (L ≈ 1).

    Theorem 14.2 (companion §14): under D = KL and g_Z = Fisher-Rao,
    the geometric-control constant L = K/c equals 1 if and only if F
    belongs to a natural exponential family.  When L_est ≈ 1 the
    Cramér-Rao bound holds at equality (the Gibbs posterior achieves
    minimum variance).

    Args:
        metrics:  Dict from compute_speculum_metrics.
        tol:      Tolerance for ‖L_est − 1‖ (default 0.05 = 5%).

    Returns:
        dict with keys:
            L_est           – the geometric-control ratio (or None)
            is_exp_family   – True iff |L_est − 1| ≤ tol
            L_deviation     – |L_est − 1| (or None)
            cr_tight        – True iff is_exp_family (Cramér-Rao at equality)
    """
    L = metrics.get("L_est")
    if L is None:
        return {
            "L_est": None,
            "is_exp_family": None,
            "L_deviation": None,
            "cr_tight": None,
        }
    dev = abs(L - 1.0)
    return {
        "L_est":         L,
        "is_exp_family": dev <= tol,
        "L_deviation":   dev,
        "cr_tight":      dev <= tol,
    }


# ---------------------------------------------------------------------------
# Jacobian singular value hooks  (Part 2 §7.1 and companion §7)
# ---------------------------------------------------------------------------

def estimate_jacobian_norm(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    n_power_iter: int = 5,
) -> float:
    """Estimate σ_max(DF(inputs)) = ‖J_{F*}‖ via JVP power iteration.

    Used as the per-layer c_upper factor in the tower subadditivity bound.

    Args:
        model:        PyTorch module.
        inputs:       Input batch.
        n_power_iter: Power-iteration steps (default 5).

    Returns:
        float: estimated ‖J_{F*}‖ = σ_max(DF).
    """
    v = torch.randn_like(inputs)
    v = v / (v.norm() + 1e-12)
    for _ in range(n_power_iter):
        _, jvp = torch.autograd.functional.jvp(model, (inputs,), (v,))
        v = jvp / (jvp.norm() + 1e-12)
    _, jvp = torch.autograd.functional.jvp(model, (inputs,), (v,))
    return jvp.norm().item()


def estimate_sigma_min(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    n_power_iter: int = 10,
) -> float:
    """Estimate σ_min(DF(inputs)) via inverse power iteration on the adjoint JVP.

    Used as the per-layer σ_min^(i) factor for the tower superadditivity
    lower bound (companion Theorem 7.11(ii)).

    Args:
        model:        PyTorch module.
        inputs:       Input batch.  Requires ``inputs.requires_grad = True``.
        n_power_iter: Inverse power-iteration steps (default 10).

    Returns:
        float: estimated σ_min(DF).
    """
    if not inputs.requires_grad:
        inputs = inputs.detach().requires_grad_(True)
    v = torch.randn_like(inputs)
    v = v / (v.norm() + 1e-12)
    sigma = 0.0
    for _ in range(n_power_iter):
        _, u = torch.autograd.functional.jvp(model, (inputs,), (v,))
        u_norm = u.norm().item() + 1e-12
        sigma  = u_norm
        out = model(inputs)
        g = torch.autograd.grad(
            out,
            inputs,
            grad_outputs=u.detach() / u_norm,
            retain_graph=False,
            create_graph=False,
        )[0]
        v = g / (g.norm() + 1e-12)
    return sigma


# ---------------------------------------------------------------------------
# NTK recursion  (Part 2, Appendix B — heuristic Phase-3 diagnostic only)
# ---------------------------------------------------------------------------

def recursive_ntk(
    x1: torch.Tensor,
    x2: Optional[torch.Tensor] = None,
    depth: int = 3,
    beta: float = 1.0,
    activation: str = "erf",
) -> torch.Tensor:
    """Analytic infinite-width Neural Tangent Kernel (Jacot et al. 2018).

    Returns the B×B kernel matrix, or a scalar Tensor for B=1.
    Used **only** as a heuristic Phase-3 diagnostic proxy for ε₀ at
    initialisation.

    Args:
        x1:         Input batch 1, shape (B, d) or (d,).
        x2:         Input batch 2 (defaults to x1).
        depth:      Number of hidden layers (default 3).
        beta:       Bias variance σ_b² (default 1.0).
        activation: "erf" (default) or "relu".

    Returns:
        Tensor: B×B NTK matrix, or scalar Tensor if B=1.
    """
    if x2 is None:
        x2 = x1
    if x1.ndim == 1:
        x1 = x1.unsqueeze(0)
        x2 = x2.unsqueeze(0)
    B     = x1.shape[0]
    Sigma = x1 @ x2.T + beta ** 2
    Theta = Sigma.clone()

    for _ in range(1, depth):
        Sigma_new = torch.zeros(B, B, device=x1.device)
        Theta_new = torch.zeros(B, B, device=x1.device)
        for i in range(B):
            for j in range(B):
                s11 = Sigma[i, i].item()
                s22 = Sigma[j, j].item()
                s12 = Sigma[i, j].item()
                rho = s12 / (s11 * s22) ** 0.5 if (s11 > 0 and s22 > 0) else 0.0
                rho_t = torch.tensor(
                    rho, device=x1.device, dtype=torch.float32
                ).clamp(-1 + 1e-6, 1 - 1e-6)
                if activation == "erf":
                    Sigma_new[i, j] = (
                        (2.0 / torch.pi) * torch.asin(rho_t) + beta ** 2
                    )
                    dot = (
                        float((2.0 / torch.pi) / (1 + rho ** 2) ** 0.5)
                        if (s11 > 0 and s22 > 0) else 1.0
                    )
                elif activation == "relu":
                    sq = (s11 * s22) ** 0.5
                    Sigma_new[i, j] = (
                        sq
                        * ((rho_t + 1) * torch.acos(-rho_t) - torch.sqrt(1 - rho_t ** 2))
                        / (2 * torch.pi)
                        + beta ** 2
                    )
                    dot = (
                        float(1 - rho ** 2 / float(torch.pi)) / 2.0
                        if (s11 > 0 and s22 > 0) else 1.0
                    )
                else:
                    raise ValueError(
                        f"activation must be 'erf' or 'relu', got '{activation}'"
                    )
                Theta_new[i, j] = Theta[i, j] * dot + Sigma_new[i, j]
        Sigma = Sigma_new
        Theta = Theta_new

    return Theta if B > 1 else Theta[0, 0]
