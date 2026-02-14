import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from tqdm import tqdm
import importlib
import os
from cycler import cycler

# ------------------------------------------------------------
# 1. IOP MASTER STYLE & SEABORN CONFIG
# ------------------------------------------------------------
# Set Seaborn context to "paper" (appropriate for journals)
sns.set_context("paper", font_scale=1.2)
sns.set_style("ticks")  # Ticks on axes, no background grid by default

# Colorblind-safe palette (Okabe-Ito subset)
CB_COLORS = [
    '#E69F00', # Orange
    '#56B4E9', # Sky Blue
    '#009E73', # Bluish Green
    '#F0E442', # Yellow
    '#0072B2', # Blue
    '#D55E00', # Vermilion
    '#CC79A7', # Reddish Purple
    '#000000'  # Black
]

# Update Matplotlib RC params for strict IOP compliance
plt.rcParams.update({
    "text.usetex": True,            # Use system LaTeX
    "font.family": "serif",         # IOP standard
    "font.serif": ["Computer Modern Roman"],
    "font.size": 11,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 12,
    "axes.prop_cycle": cycler(color=CB_COLORS),
    "xtick.direction": "in",        # Ticks point inwards
    "ytick.direction": "in",
    "xtick.top": True,              # Ticks on all sides
    "ytick.right": True,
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
XI = 2.1602e-5
L_B = 1
J_B = 1.5
RADIAL_INDEX = 1           # 3p
R_MAX = 120.0
N_POINTS = 12000

# Physics Scenarios
SCENARIOS = [
    ("Free", 0.0, [0.0, 0.125, 0.15, 0.20]),
    ("Confined", 0.30,  [0.0, 0.125, 0.15, 0.20])
]

# Energy grid (a.u.)
E_GRID = np.logspace(-4, 0.5, 600)

# Output files
CSV_OUT = "argon_sigma_combined_results.csv"
FIG_OUT = "fig5_Ar_Free_vs_Confined_NoGap.pdf"

# ------------------------------------------------------------
# CALCULATION ENGINE
# ------------------------------------------------------------
def compute_sigma_total(mu, depth):
    """Computes total cross section for a specific mu and confinement depth."""
    r_b, u_b, E_b = solve_bound_state(
        species=SPECIES,
        l=L_B,
        j=J_B,
        radial_index=RADIAL_INDEX,
        mu=mu,
        depth=depth,
        xi=XI,
        r_max=R_MAX,
        N=N_POINTS
    )

    sigma = np.full_like(E_GRID, np.nan)

    for i, E in enumerate(E_GRID):
        try:
            s_tot, _ = single_energy_cross_section(
                E_pe=E,
                bound_data=(r_b, u_b, E_b),
                species=SPECIES,
                l_initial=L_B,
                j_initial=J_B,
                xi=XI,
                depth=depth,
                mu=mu,
            )
            sigma[i] = s_tot
        except Exception:
            sigma[i] = np.nan

    return sigma

# ------------------------------------------------------------
# SMART DATA LOADING & GENERATION
# ------------------------------------------------------------
results = {}
data_modified = False

# 1. Try to load existing CSV
if os.path.exists(CSV_OUT):
    print(f"Found existing data file: {CSV_OUT}")
    df_cache = pd.read_csv(CSV_OUT)
else:
    print("No existing data file found. Starting fresh.")
    df_cache = pd.DataFrame({"E_au": E_GRID})

# 2. Iterate through requested scenarios
for label, depth, mu_values in SCENARIOS:
    if label not in results:
        results[label] = {}
        
    for mu in tqdm(mu_values, desc=f"Checking {label}"):
        # Construct column name
        col_name = f"{label}_mu_{mu:.3f}".replace(".", "p")
        
        # Check if data exists in loaded CSV
        if col_name in df_cache.columns:
            results[label][mu] = df_cache[col_name].values
        else:
            print(f"  > Computing missing data: {col_name}")
            sigma_values = compute_sigma_total(mu, depth)
            results[label][mu] = sigma_values
            
            # Add to DataFrame immediately
            df_cache[col_name] = sigma_values
            data_modified = True

# 3. Save updated CSV if we computed anything new
if data_modified:
    df_cache.to_csv(CSV_OUT, index=False)
    print(f"Updated data saved to {CSV_OUT}")
else:
    print("All data loaded from CSV. No computation needed.")

# ------------------------------------------------------------
# PLOTTING
# ------------------------------------------------------------
# 1x2 grid, sharing Y axis, using Seaborn style
# figsize=(width, height) in inches. IOP usually 1-column (~3.5in) or 2-column (~7in).
# We use ~7 inches for a side-by-side plot.
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.5), sharey=True)
plt.subplots_adjust(wspace=0) # Remove gap

# Line styles to distinguish mu values
linestyles = ["-", "--", "-.", ":"]

# Annotations (a) and (b)
panel_labels = ["(a)", "(b)"]

for idx, (label, depth, mu_values) in enumerate(SCENARIOS):
    ax = axes[idx]
    
    # Iterate over mu values
    for i, mu in enumerate(mu_values):
        style = linestyles[i % len(linestyles)]
        color = CB_COLORS[i % len(CB_COLORS)]
        
        if mu == 0.0:
            lbl = fr"$\mu=0.0$"
        else:
            lbl = fr"$\mu={mu:.3f}$"
            
        ax.loglog(
            E_GRID,
            results[label][mu],
            lw=1.5,
            ls=style,
            color=color,
            alpha=0.9,
            label=lbl
        )

    # Axis Labels
    ax.set_xlabel(r"Photoelectron Energy $E_{ph}$ (a.u.)")
    ax.set_xlim(1e-4, 3.0) # Adjusted based on typical range
    
    # Y-Label only on the left
    if idx == 0:
        ax.set_ylabel(r"Total Cross Section $\sigma$ (Mb)") # Assuming atomic units -> Mb needs conversion usually, but assuming a.u. here.
        # If output is purely atomic units, keep "a.u.". If converted to Mb, label Mb.
        # Keeping your original label:
        ax.set_ylabel(r"Total Cross Section $\sigma$ (a.u.)")
    
    # Legend (Top Left for readability usually, or bottom left)
    # Removing frame for cleaner look
    ax.legend(frameon=False, loc="lower left", handlelength=2.5)
    
    # Grid (IOP prefers subtle grids)
    ax.grid(True, which="major", ls="-", alpha=0.15, color='gray')
    ax.grid(True, which="minor", ls=":", alpha=0.1, color='gray')
    #ax.set_ylim(1e-4,1)
    
    # Annotation (a)/(b) on TOP RIGHT
    # transform=ax.transAxes puts coordinates in (0,0) to (1,1) relative to axes
    ax.text(
        0.20, 0.85, 
        panel_labels[idx], 
        transform=ax.transAxes, 
        ha="right", 
        va="top", 
        fontsize=12, 
        fontweight='bold'
    )

# Formatting tick labels
axes[1].yaxis.set_tick_params(labelleft=False) # Ensure no labels on right plot y-axis

# Final Polish
sns.despine(fig=fig, ax=axes[0], right=True) # Remove right spine of left plot? No, shared axis usually keeps box.
# For shared plots, keeping the box is safer for IOP. Re-enabling borders if seaborn removed them.
for ax in axes:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('black')
        spine.set_linewidth(0.8)

plt.tight_layout()
plt.subplots_adjust(wspace=0) # Re-assert no gap after tight_layout

plt.savefig(FIG_OUT, bbox_inches="tight", dpi=300)
plt.show()

print(f"Figure saved to {FIG_OUT}")