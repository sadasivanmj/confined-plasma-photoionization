import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from pathlib import Path
from joblib import Memory

from src.bound import solve_bound_state
from src.dipole import single_energy_cross_section

# ============================================================
# CACHE SETUP (MANUSCRIPT SAFE)
# ============================================================

CACHE_DIR = Path("plasma/manuscript/cache")
memory = Memory(CACHE_DIR, verbose=0)

# ============================================================
# STYLE (JOURNAL QUALITY)
# ============================================================

sns.set_theme(
    context="paper",
    style="white",
    font_scale=1.1,
    rc={
        "axes.linewidth": 1.2,
        "axes.edgecolor": "black",
        "xtick.direction": "in",
        "ytick.direction": "in",
        "legend.frameon": True,
        "legend.framealpha": 1.0,
        "legend.edgecolor": "black",
    }
)

# ============================================================
# COLORS
# ============================================================

COL_FREE   = "black"
COL_D030   = "#1f77b4"
COL_D056   = "#2ca02c"
COL_MU02   = "#ff7f0e"
COL_MU04   = "#9467bd"

# ============================================================
# PHYSICS PARAMETERS (HYDROGEN — CLEAN)
# ============================================================

SPECIES = "H"
XI = 0.0                 # NO spin–orbit for hydrogen
L_INIT = 0               # 1s
J_INIT = 0.5
N_R = 0                  # radial index for 1s

R_MAX = 80.0
E_GRID = np.logspace(-4, 0.3, 400)

# ============================================================
# CACHED SOLVERS
# ============================================================

@memory.cache
def cached_bound_state(species, l, j, n_r, xi, mu, depth, r_max):
    return solve_bound_state(
        species=species,
        l=l,
        j=j,
        radial_index=n_r,
        xi=xi,
        mu=mu,
        depth=depth,
        r_max=r_max,
    )


@memory.cache
def compute_sigma(mu=0.0, depth=None):
    """
    Compute total and partial photoionization cross section
    for a given (mu, depth) configuration.
    Cached per configuration.
    """

    r_b, u_b, E_b = cached_bound_state(
        SPECIES,
        L_INIT,
        J_INIT,
        N_R,
        XI,
        mu,
        depth,
        R_MAX,
    )

    sigma_tot = np.zeros_like(E_GRID)
    sigma_p   = np.zeros_like(E_GRID)

    for i, E in enumerate(E_GRID):
        s, det = single_energy_cross_section(
            E_pe=E,
            bound_data=(r_b, u_b, E_b),
            species=SPECIES,
            l_initial=L_INIT,
            j_initial=J_INIT,
            xi=XI,
            depth=depth,
            mu=mu,
        )
        sigma_tot[i] = s
        sigma_p[i]   = det.get("sigma_l1_j1.5", 0.0)

    return sigma_tot, sigma_p

# ============================================================
# DATA GENERATION (CACHED)
# ============================================================

# Free and confined (μ = 0)
sigma_free_tot, _ = compute_sigma(mu=0.0, depth=None)
sigma_d030_tot, _ = compute_sigma(mu=0.0, depth=0.30)
sigma_d056_tot, _ = compute_sigma(mu=0.0, depth=0.56)

# Plasma only (free atom)
sigma_mu02, _ = compute_sigma(mu=0.2, depth=None)
sigma_mu04, _ = compute_sigma(mu=0.4, depth=None)

# ============================================================
# PLOT 1 — FREE vs CONFINED
# ============================================================

fig1, ax1 = plt.subplots(figsize=(6.2, 4.6))

ax1.loglog(E_GRID, sigma_free_tot, lw=2.6, color=COL_FREE, label="Free H")
ax1.loglog(E_GRID, sigma_d030_tot, lw=2.2, color=COL_D030,
           label="GASW (Depth = 0.30)")
ax1.loglog(E_GRID, sigma_d056_tot, lw=2.2, ls="--", color=COL_D056,
           label="GASW (Depth = 0.56)")

ax1.set_xlabel(r"Photoelectron energy $E_{pe}$ (a.u.)")
ax1.set_ylabel(r"Photoionization cross section $\sigma$ (a.u.)")

ax1.legend(fontsize=9, loc="lower left")
ax1.tick_params(labelsize=10)
ax1.grid(False)

plt.tight_layout()
plt.savefig("Hydrogen_Free_vs_Confined.png", dpi=600, bbox_inches="tight")
plt.show()

# ============================================================
# PLOT 2 — FREE HYDROGEN UNDER PLASMA
# ============================================================

fig2, ax2 = plt.subplots(figsize=(6.2, 4.6))

ax2.loglog(E_GRID, sigma_free_tot, lw=2.6, color=COL_FREE, label=r"$\mu = 0$")
ax2.loglog(E_GRID, sigma_mu02, lw=2.2, color=COL_MU02, label=r"$\mu = 0.2$")
ax2.loglog(E_GRID, sigma_mu04, lw=2.2, color=COL_MU04, label=r"$\mu = 0.4$")

ax2.set_xlabel(r"Photoelectron energy $E_{pe}$ (a.u.)")
ax2.set_ylabel(r"Photoionization cross section $\sigma$ (a.u.)")

ax2.legend(fontsize=9, loc="lower left")
ax2.tick_params(labelsize=10)
ax2.grid(False)

plt.tight_layout()
plt.savefig("Hydrogen_Plasma_Screening.png", dpi=600, bbox_inches="tight")
plt.show()
