import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import importlib
import os

# ------------------------------------------------------------
# 1. SETUP
# ------------------------------------------------------------
SPECIES = "Ar"
XI = 2.1602e-5
RADIAL_INDEX = 1  # 3p
DEPTH = None      # Free atom

# Units
EV_TO_AU = 1.0 / 27.2114
AU_TO_MB = 28.0028

# Files
CSV_THEORY = "argon_sigma_total_relativistic_sum.csv"
CSV_EXP    = "argon_data_marr_and_west.csv"
FIG_OUT    = "fig5_Ar_sigma_Calculated_IP.pdf"

# ------------------------------------------------------------
# 2. RELOAD MODULES
# ------------------------------------------------------------
import src.bound
importlib.reload(src.bound)
from src.bound import solve_bound_state

# ------------------------------------------------------------
# 3. CALCULATE IONIZATION POTENTIAL (The Magic Step)
# ------------------------------------------------------------
print("Calculating Ionization Potential from simulation...")

# Solve for Free Argon (mu=0) Ground State
# We typically use the j=3/2 state as the threshold
r_b, u_b, E_b_theory = solve_bound_state(
    species=SPECIES, l=1, j=1.5, radial_index=RADIAL_INDEX,
    mu=0.0, depth=DEPTH, xi=XI, r_max=120.0, N=12000
)

# IP is the energy cost to free the electron
IP_CALC_AU = -E_b_theory
IP_CALC_EV = IP_CALC_AU * 27.2114

print(f"-"*40)
print(f"Computed Bound Energy (E_b): {E_b_theory:.5f} a.u.")
print(f"Calculated IP (Theory):      {IP_CALC_AU:.5f} a.u. ({IP_CALC_EV:.3f} eV)")
print(f"Experimental IP (Ref):       0.579 a.u. (15.76 eV)")
print(f"-"*40)

# ------------------------------------------------------------
# 4. PLOTTING (Using Calculated IP)
# ------------------------------------------------------------
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 11,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
})

fig, ax = plt.subplots(figsize=(5.9, 4.0))

# --- A. Plot Theory ---
if os.path.exists(CSV_THEORY):
    df_theory = pd.read_csv(CSV_THEORY)
    E_GRID = df_theory["E_au"].values
    
    colors = ["black", "#1f77b4", "#ff7f0e", "#d62728", "#2ca02c", "#9467bd"]
    styles = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 2))]
    
    count = 0
    for col in df_theory.columns:
        if col.startswith("sigma_mu_"):
            mu_val = float(col.replace("sigma_mu_", "").replace("p", "."))
            label = r"Free Ar ($\mu=0$)" if mu_val == 0.0 else fr"$\mu={mu_val:.3f}$"
            
            ax.loglog(
                E_GRID, 
                df_theory[col].values, 
                color=colors[count % len(colors)], 
                ls=styles[count % len(styles)],
                lw=1.5, 
                label=label
            )
            count += 1

# --- B. Plot Experiment (Shifted by Calculated IP) ---
if os.path.exists(CSV_EXP):
    df_exp = pd.read_csv(CSV_EXP)
    
    # Load Columns
    col_y = next((c for c in df_exp.columns if "Mb" in c or "sigma" in c), df_exp.columns[-1])
    col_x = [c for c in df_exp.columns if c != col_y][0]
    X_raw, Y_raw = df_exp[col_x].values, df_exp[col_y].values
    
    # 1. Convert X to Photon Energy (a.u.)
    if np.mean(X_raw) > 100: omega_au = (12398.42 / X_raw) * EV_TO_AU
    elif np.mean(X_raw) > 10: omega_au = X_raw * EV_TO_AU
    else: omega_au = X_raw

    # 2. Subtract Calculated IP to get Photoelectron Energy
    E_pe_plot = omega_au - IP_CALC_AU

    # 3. Filter & Plot
    valid = E_pe_plot > 0.001
    sigma_plot = Y_raw[valid]
    if np.max(sigma_plot) < 10: sigma_plot *= AU_TO_MB

    ax.errorbar(
        E_pe_plot[valid], 
        sigma_plot, 
        yerr=sigma_plot * 0.05, 
        fmt="o", color="red", markersize=4, markerfacecolor="white", 
        label=r"Exp. (Shifted by $I_{p}^{calc}$)", zorder=5
    )

# --- Formatting ---
ax.set_xlabel(r"Photoelectron Energy $\epsilon$ (a.u.)")
ax.set_ylabel(r"Total Cross Section $\sigma$ (Mb)")
ax.set_xlim(1e-4, 5.0)
ax.set_ylim(0.1, 1000)

ax.legend(frameon=False, loc="upper right", ncol=2)
ax.minorticks_on()
ax.grid(True, which="major", alpha=0.2)
ax.grid(True, which="minor", ls=":", alpha=0.1)

# Annotate the IP value used
ax.text(0.02, 0.05, f"Calc. $I_p = {IP_CALC_EV:.2f}$ eV", 
        transform=ax.transAxes, fontsize=9, color='black')

plt.tight_layout()
plt.savefig(FIG_OUT, bbox_inches="tight")
plt.show()

print(f"Figure saved. Used calculated IP: {IP_CALC_EV:.3f} eV")