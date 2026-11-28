# Geometric Stability Criterion in Extended 5D Entropy-Phase Space

[![License: MIT](https://shields.io)](LICENSE)
[![Python 3.10+](https://shields.io)](https://python.org)
[![ORCID](https://shields.io)](https://orcid.org/0009-0002-4093-5399)


Supplementary code and numerical verification for the manuscript:
> **N. V. Proshin**, *"Geometric Stability Criterion for Multi-Component Reaction-Diffusion Systems in Extended Entropy-Phase Space"*, submitted to *Journal of Non-Equilibrium Thermodynamics* (De Gruyter).

## Overview

This repository provides a self-contained analytical and numerical verification of lifting multi-component reaction-diffusion PDEs from standard 4D spacetime $(\mathbf{r}, t)$ into a 5D entropy-phase space $(\mathbf{r}, t, S)$, where $S(\mathbf{c})$ is the local thermodynamic entropy density.

Using the Riemannian metric $G_{ij}(S) = \frac{R}{2 c_i^*(S)} \delta_{ij}$ induced by the negative second variation of entropy ($-\delta^2 S > 0$), the general non-self-adjoint linear stability operator $\hat{\mathbf{L}}(S, k^2) = -k^2 \mathbf{D} + \mathbf{J}(S)$ is decomposed into a **symmetrized Hermitian thermodynamic operator** $\hat{\mathbf{H}}(S, k^2)$ and a **skew-symmetric rotational component** $\mathbf{\Omega}(S)$:

$$\hat{\mathbf{H}}(S, k^2) = k^2 \mathbf{G}(S)\mathbf{D} - \frac{1}{2}\Big(\mathbf{G}(S)\mathbf{J}(S) + \mathbf{J}^T(S)\mathbf{G}(S)\Big)$$

The critical hypersurface $\det \hat{\mathbf{H}}(S, k^2) = 0$ defines the exact outer thermodynamic envelope of instability (via the Bromwich–Bendixson spectral bound) and precisely captures stationary spatial self-organization thresholds.

## Verification Results

Running `verify_stability.py` evaluates the criterion on the open two-component **Schnakenberg** reaction-diffusion model and generates `jnet_stability_verification.png`:

![Numerical Verification](jnet_stability_verification.png)

- **Panel (a):** Dispersion curves confirming the Bromwich--Bendixson spectral bound $\max\,\mathrm{Re}(\lambda(\hat{\mathbf{L}})) \le -\mu_{\min}(\hat{\mathbf{H}}) / \max G_{ii}$ (for $\mu_{\min} > 0$) and $-\mu_{\min}(\hat{\mathbf{H}}) / \min G_{ii}$ (for $\mu_{\min} \le 0$) across all spatial wavenumbers $k$, explicitly isolating the skew-symmetric gap ($\mathbf{\Omega}(S) \neq 0$).

- **Panel (b):** Stability phase diagram in the $(D_v / D_u, S)$ plane showing the thermodynamic envelope $\det \hat{\mathbf{H}} = 0$ alongside the exact linear instability boundary $\mathrm{Re}(\lambda) = 0$.

## Quick Start

```bash
git clone https://github.com/nickitkaproshin-lab/entropy-phase-stability.git
cd entropy-phase-stability
pip install -r requirements.txt
python verify_stability.py
```

## Citation

If you use this code or framework in your research, please cite:

```bibtex
@article{Proshin2026JNET,
  author  = {Proshin, Nikita Vladimirovich},
  title   = {Geometric Stability Criterion for Multi-Component Reaction-Diffusion Systems in Extended Entropy-Phase Space},
  journal = {Journal of Non-Equilibrium Thermodynamics},
  year    = {2026},
  note    = {ORCID: 0009-0002-4093-5399}
}
```
