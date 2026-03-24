"""
speculumology/metrics.py
Core proxy computation for the Speculumology framework.

Reference: Wallace, B. A. (2026). An Exploratory Axiomatic Framework for
Representation Mismatch and Bounded Non-Equilibrium Stability in
Representation Systems (v54). Sections 2.3, 6.1, 7.5.

All proxies are computable from standard PyTorch hooks without modifying
model architecture. Call record_wnet_baseline() at initialisation and pass
the result to every subsequent call to compute_speculum_metrics().
"""
from __future__ import annotations

import warnings
from typing import Callable, Optional

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Baseline recording
# ---------------------------------------------------------------------------

def record_wnet_baseline(model: torch.nn.Module) -> float:
    """Record W_net at initialisation (the reference point for ΔW_net).

    Must be called before training begins.  The returned value should be
    stored and passed as ``wnet_baseline`` to every call of
    ``compute_speculum_metrics``.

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
        model:               PyTorch module (the frame F : W → R).
        inputs:              Batch of world-state inputs.
        loss:                Scalar training loss (proxy for Z).
        noise_D:             Diffusion coefficient D (default 1e-3).
                             Set to learning_rate / 2 for edge-of-stability
                             calibration (Part 2, Proposition 8.1).
        wnet_baseline:       W_net at initialisation from
                             ``record_wnet_baseline()``.  Required for
                             L_est; a warning is issued if omitted.
        self_composition_fn: Optional custom O(F)(x) function.
                             Signature: fn(model, inputs) -> scalar Tensor.
                             Defaults to softmax self-composition via KL.

    Returns:
        dict with keys:
            z               – mismatch proxy Z (= loss value)
            wnet            – W_net proxy (ℓ¹ parameter norm)
            wnet_norm       – W_net / parameter count
            lambda_min      – work-floor proxy λ_min  (Theorem 5.2)
            w_obs           – observer mismatch W_obs(F) = Z(F, O(F))
            L_est           – geometric-control ratio L = Z / ΔW_net
                              (Theorem 6.1); None if wnet_baseline not set
            grads_available – True if gradients are populated
            ntk_trace       – NTK trace (Phase-3 heuristic; None if N/A)
            ntk_lambda_max  – NTK max eigenvalue (heuristic; None if N/A)
            ntk_eps_proxy   – |λ_min_Hess| / λ_max_NTK (heuristic; None)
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
                warnings.warn(f"Default W_obs computation failed: {exc}", stacklevel=2)
                w_obs = None

        # L_est = Z / ΔW_net  (geometric-control constant, Theorem 6.1)
        L_est = None
        if wnet_baseline is None:
            warnings.warn(
                "wnet_baseline not provided; L_est will be None.  "
                "Call record_wnet_baseline(model) at initialisation.",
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

    # Phase-3 NTK curvature proxy  (Appendix B, Part 2 — heuristic only)
    # ntk_eps_proxy = |λ_min_Hess| / λ_max_NTK.
    # Equals ε₀ exactly in the infinite-width NTK regime at initialisation;
    # approximates it heuristically during training in finite-width networks.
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
        pass  # NTK is optional; skip silently if inputs are unsuitable

    return dict(
        z               = z,
        wnet            = wnet_raw,
        wnet_norm       = wnet_norm,
        lambda_min      = lambda_min,
        w_obs           = w_obs,
        L_est           = L_est,
        grads_available = grads_available,
        ntk_trace       = ntk_trace,
        ntk_lambda_max  = ntk_lmax,
        ntk_eps_proxy   = ntk_eps_proxy,
    )


# ---------------------------------------------------------------------------
# Sharpness and ε₀ extension  (Part 2, §8 — add after compute_speculum_metrics)
# ---------------------------------------------------------------------------

def power_iter_hmax(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    n_iter: int = 5,
) -> float:
    """Estimate λ_max(Hess W_net) via Hessian-vector power iteration.

    Used to form the stability ratio r_t = λ_max · D (→ 1 at the edge of
    stability) and the curvature ratio ε₀(t) = |λ_min| / λ_max.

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
    """Extend a metrics dict with sharpness, ε₀, and stability diagnostics.

    Updates ``metrics`` in-place and returns it for chaining.

    Added keys:
        lambda_plus             – λ_max(Hess W_net)  (sharpness)
        stability_ratio         – λ_plus · D  (→ 1.0 at edge of stability)
        eps0                    – |λ_min| / λ_plus  (curvature ratio ε₀)
        delta_overshoot         – η · λ_plus − 2  (> 0 past EoS)
        thermodynamic_tolerance – ε₀ (heuristic max allowable overshoot δ)
        rho_bottleneck          – λ_plus · ε₀ / 2  (self-alignment rate ρ)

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
    metrics.update(
        lambda_plus             = lam_max,
        stability_ratio         = lam_max * noise_D,
        eps0                    = eps0,
        delta_overshoot         = learning_rate * lam_max - 2.0,
        thermodynamic_tolerance = eps0,
        rho_bottleneck          = lam_max * eps0 / 2.0,
    )
    return metrics


# ---------------------------------------------------------------------------
# Jacobian singular value hooks  (Part 2, §7.1 and companion §7)
# ---------------------------------------------------------------------------

def estimate_jacobian_norm(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    n_power_iter: int = 5,
) -> float:
    """Estimate σ_max(DF(inputs)) = ‖J_{F*}‖ via JVP power iteration.

    This is the per-layer ``c_upper`` factor in the tower subadditivity
    upper bound (Part 2, Cor. 7.17 / companion Cor. 7.6):

        W_obs(F_tower) ≤ (∏_i ‖J_{F_i*}‖) · Σ_i W_obs(F_i) + O(ε₀).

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

    This is the per-layer ``σ_min^(i)`` factor for the tower superadditivity
    lower bound (companion Theorem 7.11(ii)):

        W_obs(F_tower) ≥ (∏_i σ_min^(i))² · Σ_i W_obs(F_i) − O(ε₀).

    For the tighter ``σ_min^tower`` bound (companion Thm 7.11(iii)), call
    ``estimate_sigma_min_tower`` with the composed model instead.

    Args:
        model:        PyTorch module.
        inputs:       Input batch.  Requires ``inputs.requires_grad = True``.
        n_power_iter: Inverse power-iteration steps (default 10; more stable
                      than σ_max because smallest singular vector is harder
                      to isolate).

    Returns:
        float: estimated σ_min(DF).
    """
    if not inputs.requires_grad:
        inputs = inputs.detach().requires_grad_(True)
    v = torch.randn_like(inputs)
    v = v / (v.norm() + 1e-12)
    sigma = 0.0
    for _ in range(n_power_iter):
        # Forward JVP: u = J v
        _, u = torch.autograd.functional.jvp(model, (inputs,), (v,))
        u_norm = u.norm().item() + 1e-12
        sigma  = u_norm
        # Backward (adjoint) JVP: v_new = J^T (u / ‖u‖)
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

    **This function is a heuristic Phase-3 diagnostic proxy only.**
    No claim is made that Speculumology derives from or subsumes NTK theory.
    The ntk_eps_proxy field equals ε₀ exactly in the infinite-width NTK
    regime at initialisation and approximates it heuristically at convergence.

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
                    Sigma_new[i, j] = (2.0 / torch.pi) * torch.asin(rho_t) + beta ** 2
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
