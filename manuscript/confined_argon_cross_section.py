import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import importlib

# ------------------------------------------------------------
# 1. IOP MASTER STYLE
# ------------------------------------------------------------
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 11,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 12,
})

# ------------------------------------------------------------
# RELOAD MODULES
# ------------------------------------------------------------
import src.bound
import src.dipole
importlib.reload(src.bound)
importlib.reload(src.dipole)

from src.bound import solve_bound_state
from src.dipole import single_energy_cross_section

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------
SPECIES = "Ar"
XI = 2.1602e-5      # Argon SAE spin–orbit
L_B = 1             # 3p
J_B = 1.5
RADIAL_INDEX = 1    # n_r = 1 for 3p

DEPTH = 0.30        # GASW confinement (Confined Case)
# Distinct Mu values for Confined Case
MU_VALUES = [0.0, 0.041, 0.056, 0.084]

E_GRID = np.logspace(-4, 0.5, 600)

# ------------------------------------------------------------
# CALCULATION ENGINE
# ------------------------------------------------------------
def compute_sigma_total(mu):
    r_b, u_b, E_b = solve_bound_state(
        species=SPECIES, l=L_B, j=J_B, radial_index=RADIAL_INDEX,
        mu=mu, depth=DEPTH, xi=XI, r_max=120.0, N=12000
    )

    sigma = np.full_like(E_GRID, np.nan)

    for i, E in enumerate(E_GRID):
        try:
            s_tot, _ = single_energy_cross_section(
                E_pe=E, bound_data=(r_b, u_b, E_b), species=SPECIES,
                l_initial=L_B, j_initial=J_B, xi=XI, depth=DEPTH, mu=mu,
            )
            sigma[i] = s_tot
        except Exception:
            sigma[i] = np.nan
    return sigma

# ------------------------------------------------------------
# DATA GENERATION
# ------------------------------------------------------------
print("Computing CONFINED argon photoionization...")
sigma_confined = {}
for mu in tqdm(MU_VALUES):
    sigma_confined[mu] = compute_sigma_total(mu)

# ------------------------------------------------------------
# IOP PLOTTING
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.9, 4.0))

# Aesthetic Choices:
# DISTINCT Colors from Free Argon (which was Blue/Orange/Red)
# We use a "Purple/Violet" progression for Confined Argon
colors = ["#2e003e", "#6a0dad", "#b57edc", "#e0b0ff"] # Dark Indigo -> Lavender
styles = ["-", "--", "-.", ":"]

for i, mu in enumerate(MU_VALUES):
    # Dynamic Labeling (No hardcoding typos)
    if mu == 0.0:
        label_str = r"Confined Ar"
    else:
        label_str = fr"$\mu={mu:.3f}$"
    
    ax.loglog(
        E_GRID, sigma_confined[mu],
        color=colors[i], 
        lw=1.5, 
        ls=styles[i],
        alpha=0.9,
        label=label_str
    )

# --- Feature Annotation: Cooper Minimum ---
# Even in confined Argon, the 3p Cooper minimum persists.

# --- Labels & Formatting ---
ax.set_xlabel(r"Photoelectron Energy $E$ (a.u.)")
ax.set_ylabel(r"Total Cross Section $\sigma$ (Mb)")

ax.set_xlim(E_GRID[0], E_GRID[-1])
# Crop bottom to remove empty whitespace
ax.set_ylim(bottom=1e-3, top=None) 

# Clean Legend
ax.legend(frameon=False, fontsize=10, loc="lower left", bbox_to_anchor=(0.0, 0.1))

# Grid
ax.minorticks_on()
ax.grid(True, which="major", ls="-", alpha=0.2)
ax.grid(True, which="minor", ls=":", alpha=0.1)

plt.tight_layout()
plt.savefig("fig6_Ar_sigma_total_confined_IOP.pdf", bbox_inches="tight")
plt.show()