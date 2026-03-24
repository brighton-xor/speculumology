# Speculumology: An Axiomatic Framework for Representation Mismatch and Non-Equilibrium Stability

**Brighton A. Wallace** — Independent Researcher, Schertz, Texas  
**Version 54** — March 24, 2026

---

## Overview

This repository contains the complete source (`.tex`) and compiled (`.pdf`) files for
the Speculumology research programme — a formal axiomatic treatment of systems that
maintain viability far from thermodynamic equilibrium through imperfect internal
representations.

The central object is a **frame** `F : W → R`, mapping world states to representations.
A divergence `D` and set of admissible reparametrisations `Ψ` induce a **mismatch cost**
`Z(F, G) = inf_{ψ ∈ Ψ} D(G ∘ ψ, F)`. Total stabilisation work is decomposed into
internal, external, coordination, and environmental components. The theory develops
convergence guarantees for frame dynamics under an explicit curvature ratio `ε₀`, a
gravitational realisation fixing the diffusion coefficient from first principles, and
a complete tower theory for hierarchical and multi-agent systems.

---

## Repository Contents

| File | Description | Pages |
|------|-------------|-------|
| `speculumology_v54_submit.pdf` / `.tex` | **Main paper (Part 1)** — core axioms, theorems, experiments | 38 pp |
| `speculumology_part2_v2.pdf` / `.tex` | **Part 2** — tightenings, thermodynamics, towers, diagnostics | 30 pp |
| `speculumology_proofs_v53.pdf` / `.tex` | **Companion proof document** — all complete proofs + additions | 39 pp |
| `speculumology_reference_v2.pdf` / `.tex` | **Reference sheet** — compact glossary, theorems, proxy hooks | 5 pp |

> The companion is labelled `v53` in the filename for historical continuity; its content
> is the v54 release (see the title page).

---

## Core Results

### Main Paper (Part 1)

**Theorem 4.2 — Mismatch Minimisation (deterministic).** Under A1–A7, the gradient flow
of `W_net` drives `Z(F_t, ψ*) → 0`.

**Theorem 5.1 — Stochastic Convergence.** Under A1–A9, the frame SDE is ergodic with
Gibbs invariant measure `π ∝ exp(−W_net/D)`; mismatch converges in probability.

**Theorem 5.2 — Conditional Work Floor.** Under A1–A9,
```
λ_min = D · inf_C tr_{g_Z}(Hess_{g_Z} W_tot) > 0.
```
The system must continuously dissipate at least `λ_min` per unit time.

**Theorem 5.4 — Diffusion from DeWitt–BW/KMS.** In the gravitational setting with
DeWitt supermetric and local baryon acceleration `g_bar`,
```
D = ℏ g_bar / (2π c).
```
The de Sitter noise floor satisfies `D ≥ ℏ H₀ / (2π)`. Both results are
mass-independent (Sewell 1982).

**Theorem 6.1 — Geometric Control.** Under A1–A7,
```
Z(F_i, F_j) ≤ L · ΔW_net,    L = K/c.
```

**Theorem 7.5 — Asymptotic Self-Alignment.** Under A1–A9 + E(ε₀),
```
limsup_{T→∞} (1/T) ∫₀ᵀ W_obs(F_t) dt  ≤  2√(H_obs M_obs C(K,D)) · exp(−λ₊ ε₀/2).
```
The rate is explicit and computable; Corollary 7.7 tightens the prefactor to
`2L√(λ_min · ΔW_net^diam)`.

**Theorem 7.11 — Local Self-Alignment.** Same bound under *local* Lipschitz/coercivity
only (A5–A6 not required globally). Radius `r = √(D/λ₊)`. Key for deep networks.

---

### Part 2 Extensions

**Fluctuation theorems** (§7.1–7.2): Gallavotti–Cohen symmetry for `W_obs` and
`W_net` fluctuations under the frame SDE.

**Tower subadditivity** (§7.3, Cors. 7.9–7.17): For a tower
`F_tower = F_n ∘ ··· ∘ F_1`,
```
W_obs(F_tower)  ≤  (∏ ‖J_{F_i*}‖) · Σᵢ W_obs(F_i)  +  O(ε₀).
```

**Explicit tower convergence rate** (§7.3, Thm. 7.18): Let `ρᵢ = λ₊⁽ⁱ⁾ε₀⁽ⁱ⁾/2` and
`ρ_min = min_i ρᵢ` (bottleneck layer). Then
```
𝔼[W_obs(F_tower(t))]  ≤  n L₀ⁿ⁻¹ max_i Cᵢ · exp(−ρ_min t).
```

**Sharp lower bound on tower rate** (companion §7, Thm. `thm:tower_rate_lower`):
The bottleneck is *exact*:
```
𝔼[W_obs(F_tower(t))]  ≥  (σ_min^tower)² C'_k · exp(−ρ_min t).
```
The rate `exp(−ρ_min t)` cannot be improved. `C'_k` is explicit.

**Tower superadditivity and sandwich** (Thm. 7.19, Cor. 7.20):
```
(σ_min^tower)² Σᵢ W_obs(F_i) − O(ε₀)
    ≤  W_obs(F_tower)
    ≤  (∏ ‖J_{F_i*}‖) · Σᵢ W_obs(F_i),
```
where `σ_min^tower = σ_min(J_{F_n*} ··· J_{F_1*})` is the min singular value of the
full tower Jacobian product (computable via one inverse power iteration). The sandwich
collapses to equality for isometric layers.

**Edge of Stability** (§8, Prop. 8.1): At `λ₊ ≈ 1/D`, the self-alignment rate becomes
`exp(−ε₀/(2D²))`, detectable via the stability ratio `r_t = λ₊ D ≈ 1`.

---

## Diagnostics and Proxy Hooks

The function `compute_speculum_metrics(model, inputs, loss)` returns all computable
quantities. Key fields:

| Hook field | Theory | Proxy |
|------------|--------|-------|
| `w_obs` | `W_obs(F) = Z(F, O(F))` | KL of self-composition |
| `wnet` | `W_net` | ℓ¹ parameter norm |
| `lambda_min` | Work floor `λ_min` | `D · 𝔼[‖∇W_tot‖²]` |
| `lambda_plus` | Sharpness `λ₊` | Power iteration on Hess `W_net` |
| `eps0` | `ε₀(t)` | `\|lambda_min\| / lambda_plus` |
| `L_est` | `L = K/c` | `Z / ΔW_net` |
| `rho_i` | Per-layer rate `ρᵢ = λ₊⁽ⁱ⁾ε₀⁽ⁱ⁾/2` | `lambda_plus × eps0 / 2` |
| `sigma_min_tower` | `σ_min^tower` | Inverse power iter. on composed JVP |
| `tower_w_obs` | `W_obs^(n)(F)` | Stacked KL self-compositions |
| `r_t` | Stability ratio `λ₊ D` | `lambda_plus × D` |

Full implementation is in the main paper Appendix A and Part 2 Appendix B.

---

## Open Problems (Companion §10–12)

Three open problems are formally recorded with partial progress:

**§10 — Discrete quasi-potential and EoS overshoot bound.** Does the escape rate of the
Euler–Maruyama chain inherit the continuous `ε₀` exponent? Part (A) is established
(pending literature verification of one step); Part (B) — connecting escape rate to
overshoot `δ ≲ ε₀` — is the remaining gap.

**§11 — Pointwise exponential convergence of `ε₀(t)`.** Does
`ε₀(t) → ε₀*` exponentially in probability? An approach via the Fokker–Planck
eigenvalue problem is outlined; the PDE step remains open.

**§12 — The de Sitter noise floor and the 2π gap.** Does the Speculumology SDE, with
noise floor `D = ℏg_bar/(2πc)`, reproduce Verlinde's MOND transition
`g_dark = √(a₀ g_bar)` as an island replica phase transition at `r_MOND = √(πr_s r_H)`?
The structural `2π` gap between the Speculumology diffusion-floor transition and the
observed dynamical MOND transition is identified but unresolved.

---

## Compiling from Source

Each document is self-contained. Requires a standard LaTeX distribution (TeXLive or
MiKTeX) with `amsmath`, `amsthm`, `natbib`, `hyperref`, `booktabs`, `enumitem`,
`thmtools`, `mdframed`, and `geometry`.

```bash
# Three passes to settle cross-references
pdflatex speculumology_v54_submit.tex
pdflatex speculumology_v54_submit.tex
pdflatex speculumology_v54_submit.tex

# Repeat for each other document
pdflatex speculumology_part2_v2.tex && pdflatex speculumology_part2_v2.tex && pdflatex speculumology_part2_v2.tex
pdflatex speculumology_proofs_v53.tex && pdflatex speculumology_proofs_v53.tex && pdflatex speculumology_proofs_v53.tex
pdflatex speculumology_reference_v2.tex && pdflatex speculumology_reference_v2.tex
```

Expected output: 0 errors, 0 undefined references across all four documents.

---

## Document Map

```
speculumology_v54_submit      ← Primary submission (Part 1)
  │  cites companion for all complete proofs
  │  cites Part 2 for extensions
  │
  ├── speculumology_part2_v2   ← Part 2 (extensions, towers, diagnostics)
  │     └── proofs in companion §5–8
  │
  ├── speculumology_proofs_v53 ← Companion proof document
  │     §1–2   Notation, basin geometry
  │     §3–5   Deterministic, stochastic, geometric control proofs
  │     §6     Self-alignment: complete 5-step proof + gravitational D
  │     §7     Tower proofs: subadditivity, convergence rate (upper+lower),
  │            superadditivity, two-sided sandwich
  │     §8     New results: dynamic ε₀, metric compatibility, local Lipschitz
  │     §9     Auxiliary lemmas
  │     §10–12 Open problems
  │
  └── speculumology_reference_v2  ← 5-page reference sheet
        Definitions, all theorems with assumption tags,
        proxy hook table, ε₀ hierarchy, open problem list
```

---

## Version History (abbreviated)

| Version | Key additions |
|---------|--------------|
| v31–v45 | Core axioms, deterministic/stochastic convergence, work floor, geometric control |
| v46–v52 | Self-alignment theorem (Thm 7.5), ε₀ calibration, experiments 1–7, Part 2 drafts |
| v53 | Gravitational realisation (D = ℏg/2πc), tower subadditivity proofs, theorem audit |
| **v54** | Solo authorship (Brighton A. Wallace); lower bound on tower convergence rate (sharp bottleneck); tighter c_lower via σ_min^tower; explicit C'_k; citation audit; conclusion updated |

---

## License

© 2026 Brighton A. Wallace. All rights reserved.  
Preprint — not yet peer reviewed. Please cite as:

> Wallace, B. A. (2026). *An Exploratory Axiomatic Framework for Representation Mismatch
> and Bounded Non-Equilibrium Stability in Representation Systems* (v54).
> Independent preprint, March 24, 2026.
