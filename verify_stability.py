"""Numerical Verification of the Geometric Stability Criterion in 5D Entropy-Phase Space.

Supplementary code for:
'Geometric Stability Criterion for Multi-Component Reaction-Diffusion Systems
in Extended Entropy-Phase Space' (submitted to Journal of Non-Equilibrium Thermodynamics).

Author: Nikita V. Proshin (ORCID: 0009-0002-4093-5399)
License: MIT
"""

from dataclasses import dataclass
from typing import Tuple
import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class SchnakenbergParameters:
    """Kinetic and transport parameters for the open Schnakenberg reaction-diffusion system."""

    a: float = 0.15  # Constant feed rate of species U
    b: float = 1.20  # Constant feed rate of species V
    D_u: float = 1.0  # Diffusion coefficient of activator U
    D_v: float = 20.0  # Diffusion coefficient of substrate V
    R_gas: float = 8.314462618  # Universal gas constant [J / (mol * K)]
    c_ref: float = 1.0  # Reference standard concentration


class EntropyPhaseStabilityAnalyzer:
    """Computes exact linear stability vs. symmetrized thermodynamic stability
    in the extended 5D entropy-phase space (x, y, z, t, S).
    """

    def __init__(self, params: SchnakenbergParameters):
        self.p = params

    def steady_state(self, b_val: float) -> Tuple[float, float]:
        """Analytical homogeneous steady state (u*, v*) for a given feed parameter b."""
        u_star = self.p.a + b_val
        v_star = b_val / (u_star**2)
        return u_star, v_star

    def entropy_density(self, u: float, v: float) -> float:
        """Ideal solution thermodynamic entropy density S(u, v) [J / (K * m^3)]."""
        c = np.array([u, v], dtype=float)
        return float(
            -self.p.R_gas * np.sum(c * (np.log(c / self.p.c_ref) - 1.0))
        )

    def jacobian_matrix(self, u: float, v: float) -> np.ndarray:
        """Kinetic Jacobian matrix J_ij = df_i / dc_j evaluated at (u, v)."""
        j11 = -1.0 + 2.0 * u * v
        j12 = u**2
        j21 = -2.0 * u * v
        j22 = -(u**2)
        return np.array([[j11, j12], [j21, j22]], dtype=float)

    def metric_tensor(self, u: float, v: float) -> np.ndarray:
        """Riemannian metric tensor G_ij(S) = (R / 2 c_i*) delta_ij induced by -d^2 S."""
        return np.diag(
            [self.p.R_gas / (2.0 * u), self.p.R_gas / (2.0 * v)]
        )
    def build_operators(
        self, b_val: float, k_sq: float, d_ratio: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Constructs full operator L, Hermitian operator H, and skew-symmetric Omega."""
        u, v = self.steady_state(b_val)
        J = self.jacobian_matrix(u, v)
        G = self.metric_tensor(u, v)
        D_mat = np.diag([self.p.D_u, self.p.D_u * d_ratio])

        L_full = -k_sq * D_mat + J
        GJ = G @ J
        H_sym = k_sq * (G @ D_mat) - 0.5 * (GJ + GJ.T)
        Omega_skew = 0.5 * (GJ - GJ.T)

        return L_full, H_sym, Omega_skew

    def evaluate_dispersion_curves(
        self, b_val: float, d_ratio: float, k_max: float = 3.0, n_k: int = 300
    ) -> dict:
        """Evaluates dispersion relations across spatial wavenumbers k in [0, k_max]."""
        k_vals = np.linspace(0.0, k_max, n_k)
        k_sq_vals = k_vals**2

        max_real_L = np.zeros(n_k)
        min_eig_H = np.zeros(n_k)
        bromwich_upper_bound = np.zeros(n_k)

        u, v = self.steady_state(b_val)
        G = self.metric_tensor(u, v)
        g_max = np.max(np.diag(G))
        g_min = np.min(np.diag(G))

        for idx, k_sq in enumerate(k_sq_vals):
            L_full, H_sym, _ = self.build_operators(b_val, k_sq, d_ratio)
            eig_L = np.linalg.eigvals(L_full)
            eig_H = np.linalg.eigvalsh(H_sym)

            max_real_L[idx] = np.max(np.real(eig_L))
            min_eig_H[idx] = np.min(eig_H)
            denom = g_max if min_eig_H[idx] > 0 else g_min
            bromwich_upper_bound[idx] = -min_eig_H[idx] / denom

        return {
            "k": k_vals,
            "max_real_L": max_real_L,
            "min_eig_H": min_eig_H,
            "bromwich_bound": bromwich_upper_bound,
            "entropy_S": self.entropy_density(u, v),
        }

    def compute_phase_diagram(
        self,
        b_grid: np.ndarray,
        d_grid: np.ndarray,
        k_sq_scan: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Maps critical instability boundaries in the (D_v/D_u, S) parameter plane."""
        n_b, n_d = len(b_grid), len(d_grid)
        S_axis = np.array(
            [self.entropy_density(*self.steady_state(b)) for b in b_grid]
        )

        exact_growth = np.zeros((n_b, n_d))
        thermo_instability = np.zeros((n_b, n_d))

        for i, b_val in enumerate(b_grid):
            for j, d_rat in enumerate(d_grid):
                best_L = -np.inf
                worst_H = np.inf
                for k_sq in k_sq_scan:
                    L_full, H_sym, _ = self.build_operators(b_val, k_sq, d_rat)
                    best_L = max(
                        best_L, float(np.max(np.real(np.linalg.eigvals(L_full))))
                    )
                    worst_H = min(
                        worst_H, float(np.min(np.linalg.eigvalsh(H_sym)))
                    )

                exact_growth[i, j] = best_L
                thermo_instability[i, j] = -worst_H

        return S_axis, exact_growth, thermo_instability
def generate_publication_figure(analyzer: EntropyPhaseStabilityAnalyzer) -> None:
    """Produces a two-panel publication-ready figure comparing:
    (a) Dispersion curves & Bromwich-Bendixson bound
    (b) Stability phase diagram in the (D_v / D_u, Entropy S) plane.
    """
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "legend.fontsize": 9.5,
            "xtick.direction": "in",
            "ytick.direction": "in",
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)

    # --- Panel (a): Dispersion relation & Bromwich-Bendixson inequality ---
    b_test = 1.15
    d_test = 25.0
    disp = analyzer.evaluate_dispersion_curves(
        b_test, d_test, k_max=2.5, n_k=250
    )

    ax1.axhline(0.0, color="black", lw=1.0, ls="-", alpha=0.6)
    ax1.plot(
        disp["k"],
        disp["max_real_L"],
        color="#1f77b4",
        lw=2.4,
        label=r"Exact growth rate $\max\,\mathrm{Re}(\lambda(\hat{\mathbf{L}}))$",
    )
    ax1.plot(
        disp["k"],
        disp["bromwich_bound"],
        color="#d62728",
        lw=2.2,
        ls="--",
        label=r"Thermodynamic bound (Eq. 10)",
    )
    ax1.fill_between(
        disp["k"],
        disp["max_real_L"],
        disp["bromwich_bound"],
        color="#ff9896",
        alpha=0.25,
        label=r"Skew-symmetric gap ($\mathbf{\Omega}(S) \neq 0$)",
    )

    ax1.set_title(
        f"(a) Dispersion & Bromwich Bound ($S = {disp['entropy_S']:.2f}$ J/K·m³)"
    )
    ax1.set_xlabel(r"Spatial wavenumber $k$")
    ax1.set_ylabel(r"Stability rate $\mathrm{Re}(\lambda)$")
    ax1.set_ylim(-1.2, 1.5)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="upper right", frameon=True)

    # --- Panel (b): Strictly monotonic entropy branch (b in [0.05, 0.42]) ---
    b_grid = np.linspace(0.05, 0.42, 100)
    d_grid = np.linspace(1.0, 35.0, 100)
    k_sq_scan = np.linspace(0.0, 6.0, 80)

    S_axis, exact_growth, thermo_inst = analyzer.compute_phase_diagram(
        b_grid, d_grid, k_sq_scan
    )
    D_mesh, S_mesh = np.meshgrid(d_grid, S_axis)

    cf = ax2.contourf(
        D_mesh,
        S_mesh,
        exact_growth,
        levels=np.linspace(-0.8, 0.8, 25),
        cmap="RdBu_r",
        extend="both",
    )
    cbar = plt.colorbar(cf, ax=ax2)
    cbar.set_label(r"Max exact eigenvalue $\max\,\mathrm{Re}(\lambda)$")

    ax2.contour(
        D_mesh,
        S_mesh,
        exact_growth,
        levels=[0.0],
        colors=["#08306b"],
        linewidths=2.5,
    )
    ax2.contour(
        D_mesh,
        S_mesh,
        thermo_inst,
        levels=[0.0],
        colors=["#b30000"],
        linewidths=2.5,
        linestyles="--",
    )

    ax2.plot(
        [],
        [],
        color="#08306b",
        lw=2.5,
        label=r"Exact boundary: $\mathrm{Re}(\lambda) = 0$",
    )
    ax2.plot(
        [],
        [],
        color="#b30000",
        lw=2.5,
        ls="--",
        label=r"Thermodynamic envelope: $\det\,\hat{\mathbf{H}}(S, k^2) = 0$",
    )

    ax2.set_title(r"(b) Stability Phase Diagram in $(D_v / D_u, S)$ Plane")
    ax2.set_xlabel(r"Diffusivity ratio $D_v / D_u$")
    ax2.set_ylabel(r"Entropy coordinate $S$ [J / (K·m³)]")
    ax2.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    plt.savefig("jnet_stability_verification.png", dpi=300)
    print("Saved publication figure: jnet_stability_verification.png")
    plt.show()


if __name__ == "__main__":
    params = SchnakenbergParameters()
    analyzer = EntropyPhaseStabilityAnalyzer(params)

    u_0, v_0 = analyzer.steady_state(b_val=1.15)
    L_op, H_op, Omega_op = analyzer.build_operators(
        b_val=1.15, k_sq=1.0, d_ratio=25.0
    )
    max_re_L = float(np.max(np.real(np.linalg.eigvals(L_op))))
    min_mu_H = float(np.min(np.linalg.eigvalsh(H_op)))
    g_diag = np.diag(analyzer.metric_tensor(u_0, v_0))
    denom = float(np.max(g_diag)) if min_mu_H > 0 else float(np.min(g_diag))
    bound = -min_mu_H / denom

    print("=== Numerical Verification Summary (Schnakenberg Model) ===")
    print(f"Steady state (u*, v*)         : ({u_0:.4f}, {v_0:.4f})")
    print(
        f"Entropy coordinate S          : {analyzer.entropy_density(u_0, v_0):.4f} J/(K*m^3)"
    )
    print(f"Skew-symmetric norm ||Omega|| : {np.linalg.norm(Omega_op):.4f}")
    print(f"Exact max Re(lambda)          : {max_re_L:.6f}")
    print(f"Bromwich upper bound          : {bound:.6f}")
    print(f"Inequality Re(lambda) <= bound: {max_re_L <= bound + 1e-12}")

    generate_publication_figure(analyzer)
