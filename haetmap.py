import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LogNorm
import importlib
import os

# ------------------------------------------------------------
# 1. STYLE CONFIG (IOP STANDARDS)
# ------------------------------------------------------------
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 10,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "figure.dpi": 300
})

# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------
CSV_CACHE = "argon_resonance_heatmap_data.csv"
if os.path.exists(CSV_CACHE):
    df_results = pd.read_csv(CSV_CACHE, index_col=0)
    df_results.columns = [float(c) for c in df_results.columns]
    # Sort
    df_results = df_results.sort_index(axis=0).sort_index(axis=1)
    
    mu_vals = df_results.index.values
    e_vals = df_results.columns.values
    sigma_matrix = df_results.values
else:
    raise FileNotFoundError("Run the previous script first to generate the CSV cache!")

# ------------------------------------------------------------
# PLOTTING: COMBINED FIGURE
# ------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.5))
plt.subplots_adjust(wspace=0.3) 

# --- PANEL (a): HEATMAP ---
ax0 = axes[0]
X, Y = np.meshgrid(e_vals, mu_vals)

# Using 'magma' for high contrast
c = ax0.pcolormesh(X, Y, sigma_matrix, shading='auto', 
                   norm=LogNorm(vmin=1.0, vmax=np.max(sigma_matrix)),
                   cmap='magma') 

ax0.set_xscale("log")
ax0.set_xlabel(r"Photoelectron Energy $E$ (a.u.)")
ax0.set_ylabel(r"Screening Parameter $\mu$ (a.u.)")
ax0.tick_params(axis='both', which='both', color='white', labelcolor='black')

# Zoom Limits
E_limit_right = e_vals[-80] if len(e_vals) > 80 else e_vals[-1]
Mu_limit_top = mu_vals[-2] if len(mu_vals) > 2 else mu_vals[-1]
ax0.set_xlim(e_vals[0], E_limit_right)
ax0.set_ylim(mu_vals[0], Mu_limit_top)

# Colorbar
cbar = plt.colorbar(c, ax=ax0, fraction=0.046, pad=0.04)
cbar.ax.minorticks_on()

# Annotation (a)
ax0.text(0.95, 0.95, "(a)", transform=ax0.transAxes, 
         color='white', fontweight='bold', ha='right', va='top')


# --- PANEL (b): LINE CUTS ---
ax1 = axes[1]

# Specific targets requested
target_mus = [0.098, 0.099, 0.100]

# Monochromatic Blue Gradient (Dark -> Medium -> Light)
# Using hex codes for precision control of "shades"
blue_shades = ['#08306b', '#2171b5', '#6baed6'] 

# Different line styles
line_styles = ['-', '--', ':'] 

for i, mu_target in enumerate(target_mus):
    # Find closest actual mu in our data
    idx = (np.abs(mu_vals - mu_target)).argmin()
    actual_mu = mu_vals[idx]
    
    # Extract row
    sigma_cut = sigma_matrix[idx, :]
    
    # Plot with specific shade and style
    ax1.loglog(e_vals, sigma_cut, 
               lw=1.5, 
               color=blue_shades[i], 
               ls=line_styles[i],
               label=fr"$\mu = {actual_mu:.3f}$")

ax1.set_xlabel(r"Photoelectron Energy $E$ (a.u.)")
ax1.set_ylabel(r"Cross Section $\sigma$ (a.u.)")
ax1.set_xlim(e_vals[0], E_limit_right)
ax1.set_ylim(1.0, np.max(sigma_matrix)*2.0) # Slightly more headroom for legend

# Legend settings
ax1.legend(frameon=False, fontsize=9, loc='upper right')

# Annotation (b)
ax1.text(0.05, 0.95, "(b)", transform=ax1.transAxes, 
         color='black', fontweight='bold', ha='left', va='top')

plt.savefig("fig_resonance_combined_monochrome.pdf", bbox_inches="tight", dpi=600)
plt.show()