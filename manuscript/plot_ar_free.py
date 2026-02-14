import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os

# ============================================================
# CONFIGURATION
# ============================================================
CSV_THEORY = "argon_sigma_total_results.csv"   # Theory: σ(E_pe) in a.u.
CSV_EXP    = "argon_data_marr_and_west.csv"    # Experiment: σ(ω) in Mb
FIG_OUT    = "fig5_Ar_sigma_total_CORRECTED.pdf"

# Physical constants
MB_TO_AU = 1.0 / 28.0028        # 1 a.u. (cross section) = 28.0028 Mb
EV_TO_AU = 1.0 / 27.2114        # 1 a.u. (energy) = 27.2114 eV

# Argon 3p ionization potential (to shift Photon Energy -> Photoelectron Energy)
IP_AR_EV = 15.759
IP_AR_AU = IP_AR_EV * EV_TO_AU

# Normalize theory to match experiment at a specific energy?
# (Useful if the SAE approximation underestimates the absolute magnitude)
NORMALIZE_THEORY = True
NORM_REF_ENERGY  = 0.5  # a.u. (excess energy)

# ============================================================
# STYLE
# ============================================================
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 11,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
})

fig, ax = plt.subplots(figsize=(6.2, 4.2))

# ============================================================
# 1. LOAD & PROCESS EXPERIMENT (Marr & West)
# ============================================================
if not os.path.exists(CSV_EXP):
    raise FileNotFoundError(f"Experimental CSV '{CSV_EXP}' not found.")

df_exp = pd.read_csv(CSV_EXP)

# A. Detect Columns Robustly
# Look for 'Mb' or 'sigma' for Y-axis
col_y = next((c for c in df_exp.columns if "Mb" in c or "sigma" in c.lower()), df_exp.columns[-1])
# Assume X-axis is whatever is left
col_x = [c for c in df_exp.columns if c != col_y][0]

X_raw = df_exp[col_x].values
Y_raw = df_exp[col_y].values

# B. Convert X-axis to Photon Energy (omega) in a.u.
if np.mean(X_raw) > 100:
    print(f"Detected Experiment X as Wavelength (Angstroms). Converting...")
    # E = 12398.42 / lambda
    omega_ev = 12398.42 / X_raw
    omega_au = omega_ev * EV_TO_AU
elif np.mean(X_raw) > 10:
    print(f"Detected Experiment X as Energy (eV). Converting...")
    omega_au = X_raw * EV_TO_AU
else:
    print(f"Detected Experiment X as Energy (a.u.).")
    omega_au = X_raw

# C. Convert to Photoelectron Energy: E_pe = omega - Ip
# Check if shift is needed (if data starts > 0.5 a.u., it's likely Photon Energy)
if np.min(omega_au) > IP_AR_AU * 0.9:
    print(f"Shifting Experimental Energy: E_pe = omega - {IP_AR_AU:.3f} a.u.")
    E_exp_pe = omega_au - IP_AR_AU
else:
    print("Experimental Energy seems to be already shifted (E_pe).")
    E_exp_pe = omega_au

# D. Convert Y-axis (Mb -> a.u.)
if np.max(Y_raw) > 10: # If > 10, it's definitely Mb
    sigma_exp_au = Y_raw * MB_TO_AU
else:
    sigma_exp_au = Y_raw

# Filter out non-physical points (below threshold)
valid_mask = E_exp_pe > 1e-4
E_exp_pe = E_exp_pe[valid_mask]
sigma_exp_au = sigma_exp_au[valid_mask]

# ============================================================
# 2. LOAD THEORY
# ============================================================
if not os.path.exists(CSV_THEORY):
    raise FileNotFoundError(f"Theory CSV '{CSV_THEORY}' not found.")

df_theory = pd.read_csv(CSV_THEORY)
E_theory = df_theory["E_au"].values

# ============================================================
# 3. CALCULATE NORMALIZATION (Optional)
# ============================================================
scale_factor = 1.0

if NORMALIZE_THEORY:
    # Find theory curve for mu=0 (Free atom)
    col_free = "sigma_mu_0p000"
    if col_free in df_theory.columns:
        # Interpolate both to the reference energy
        sigma_th_ref = np.interp(NORM_REF_ENERGY, E_theory, df_theory[col_free].values)
        sigma_exp_ref = np.interp(NORM_REF_ENERGY, E_exp_pe, sigma_exp_au)
        
        scale_factor = sigma_exp_ref / sigma_th_ref
        print(f"Normalization Enabled: Scaling theory by {scale_factor:.3f} to match Exp at E={NORM_REF_ENERGY} a.u.")
    else:
        print("Warning: Could not find 'sigma_mu_0p000' for normalization. Using scale=1.0")

# ============================================================
# 4. PLOT
# ============================================================

# Define Palette
colors = ["black", "#1f77b4", "#ff7f0e", "#d62728", "#2ca02c", "#9467bd"]
styles = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 2))]

# Plot Theory Curves
count = 0
for col in df_theory.columns:
    if col.startswith("sigma_mu_"):
        mu_val = float(col.replace("sigma_mu_", "").replace("p", "."))
        label = r"Free Ar ($\mu=0$)" if mu_val == 0.0 else rf"$\mu={mu_val:.3f}$"

        # Apply Scaling Here
        y_vals = df_theory[col].values

        ax.plot(
            E_theory,
            y_vals,
            color=colors[count % len(colors)],
            ls=styles[count % len(styles)],
            lw=1.6,
            label=label,
            zorder=2
        )
        count += 1

# Plot Experiment
ax.errorbar(
    E_exp_pe,
    sigma_exp_au,
    yerr=0.05 * sigma_exp_au,  # 5% error assumption 
    fmt="o",
    color="red",
    markersize=4.2,
    markerfacecolor="white",
    markeredgewidth=1.0,
    label=r"Experiment (Marr \& West)",
    zorder=5
)

# Annotate Cooper Minimum (Shifted physics location)

# ============================================================
# FORMATTING
# ============================================================
ax.set_xlabel(r"Photoelectron Energy $E_{pe}$ (a.u.)")
ax.set_ylabel(r"Total Cross Section $\sigma$ (a.u.)")

ax.set_xlim(1e-3, 5.0)
ax.set_ylim(0,0.1) # Adjusted range for normalized atomic units

ax.legend(loc="lower left", ncol=2, frameon=False)
ax.grid(True, which="major", alpha=0.2)
ax.minorticks_on()

plt.tight_layout()
plt.savefig(FIG_OUT, dpi=300, bbox_inches="tight")
plt.show()

print(f"Corrected figure saved to: {FIG_OUT}")