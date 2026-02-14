import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import importlib
from matplotlib.lines import Line2D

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
    "legend.fontsize": 9,
    "figure.titlesize": 12,
    "axes.grid": False, # IOP usually prefers no grid, or very subtle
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
SPECIES = "H"
XI = 0.0             
L_B = 0              
J_B = 0.5
RADIAL_INDEX = 0     
DEPTH = 0.30         

# Distinct Mu Lists (Length = 5)
MU_VALUES_FREE = [0.0, 0.100, 0.115, 0.200, 0.222]
MU_VALUES_CAGE = [0.0, 0.100, 0.177, 0.200, 0.097]

# Photoelectron energy grid (a.u.)
E_GRID = np.logspace(-4, 0.5, 600)

# ------------------------------------------------------------
# CALCULATION ENGINE
# ------------------------------------------------------------
def compute_sigma_total(mu, depth):
    # Handle the "Free" case where depth might be None
    r_b, u_b, E_b = solve_bound_state(
        species=SPECIES, l=L_B, j=J_B, radial_index=RADIAL_INDEX,
        mu=mu, depth=depth, xi=XI, r_max=80.0, N=12000
    )

    sigma = np.full_like(E_GRID, np.nan)

    for i, E in enumerate(E_GRID):
        try:
            s_tot, _ = single_energy_cross_section(
                E_pe=E, bound_data=(r_b, u_b, E_b), species=SPECIES,
                l_initial=L_B, j_initial=J_B, xi=XI, depth=depth, mu=mu,
            )
            sigma[i] = s_tot
        except Exception:
            sigma[i] = np.nan
    return sigma

# ------------------------------------------------------------
# DATA GENERATION
# ------------------------------------------------------------
print("Computing FREE hydrogen...")
sigma_free = {}
for mu in tqdm(MU_VALUES_FREE):
    sigma_free[mu] = compute_sigma_total(mu=mu, depth=None)

print("Computing CONFINED hydrogen...")
sigma_gasw = {}
for mu in tqdm(MU_VALUES_CAGE):
    sigma_gasw[mu] = compute_sigma_total(mu=mu, depth=DEPTH)

# ------------------------------------------------------------
# IOP STANDARD PLOTTING
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.0, 4.5)) # Slightly larger for clear legend

# Colors
col_free = "black"      # Free case
col_gasw = "#D55E00"    # Confined case (Vermillion/Orange for contrast)

# Line Styles (Length = 4)
line_styles = ["-", "--", ":", "-."]

# --- Plot Free Hydrogen ---
for i, mu in enumerate(MU_VALUES_FREE):
    ls = line_styles[i % len(line_styles)] # Safe indexing
    
    ax.loglog(
        E_GRID, sigma_free[mu],
        color=col_free,
        lw=1.2,
        ls=ls,
        alpha=0.8
    )

# --- Plot GASW Confined Hydrogen ---
for i, mu in enumerate(MU_VALUES_CAGE):
    ls = line_styles[i % len(line_styles)] # Safe indexing
    
    ax.loglog(
        E_GRID, sigma_gasw[mu],
        color=col_gasw,
        lw=1.5,
        ls=ls,
        alpha=1.0,
        zorder=3
    )

# --- Labels & Formatting ---
ax.set_xlabel(r"Photoelectron Energy $\epsilon$ (a.u.)")
ax.set_ylabel(r"Total Cross Section $\sigma$ (Mb)") # Assuming atomic units -> Mb needs conversion factor typically, but a.u. is fine.

# Limits
ax.set_xlim(1e-4, 3.0)
ax.set_ylim(1e-2, 1e2) 

# --- Organized Legend ---
legend_elements = [
    # Header for Systems
    Line2D([0], [0], color=col_free, lw=2, label=r'\textbf{Free} ($V_0=0$)'),
    Line2D([0], [0], color=col_gasw, lw=2, label=r'\textbf{Confined} ($V_0=0.3$)'),
    
    Line2D([0], [0], color='white', label=' '), # Spacer
]

# Add Free entries with Safe Indexing
for i, mu in enumerate(MU_VALUES_FREE):
    ls = line_styles[i % len(line_styles)] # <--- FIXED HERE
    legend_elements.append(
        Line2D([0], [0], color=col_free, ls=ls, lw=1.2, label=fr"$\mu={mu:.3f}$")
    )

# Spacer for second column alignment
legend_elements.append(Line2D([0], [0], color='white', label=' ')) 

# Add Confined entries with Safe Indexing
for i, mu in enumerate(MU_VALUES_CAGE):
    ls = line_styles[i % len(line_styles)] # <--- FIXED HERE
    legend_elements.append(
        Line2D([0], [0], color=col_gasw, ls=ls, lw=1.2, label=fr"$\mu={mu:.3f}$")
    )

# Create the legend
# We use 2 columns: one for "Free" stack, one for "Confined" stack
ax.legend(
    handles=legend_elements,
    loc="lower left", 
    ncol=2, 
    frameon=False, 
    fontsize=9,
    columnspacing=1.0,
    handletextpad=0.5
)

# Ticks
ax.minorticks_on()
ax.tick_params(which='both', direction='in', top=True, right=True)

plt.tight_layout()
plt.savefig("fig4_H_sigma_total_IOP.pdf", bbox_inches="tight")
plt.show()