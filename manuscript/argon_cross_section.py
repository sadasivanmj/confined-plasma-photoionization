import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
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
XI = 2.1602e-5
L_B = 1
J_B = 1.5
RADIAL_INDEX = 1          # 3p
DEPTH = None              # FREE ATOM

MU_VALUES = [0.0, 0.046, 0.065, 0.098, 0.1, 0.2]

# Energy grid (a.u.)
E_GRID = np.logspace(-4, 0.5, 600)

# Output files
CSV_OUT = "argon_sigma_total_results.csv"
FIG_OUT = "fig5_Ar_sigma_total_IOP.pdf"

# ------------------------------------------------------------
# CALCULATION ENGINE
# ------------------------------------------------------------
def compute_sigma_total(mu):
    r_b, u_b, E_b = solve_bound_state(
        species=SPECIES,
        l=L_B,
        j=J_B,
        radial_index=RADIAL_INDEX,
        mu=mu,
        depth=DEPTH,
        xi=XI,
        r_max=120.0,
        N=12000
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
                depth=DEPTH,
                mu=mu,
            )
            sigma[i] = s_tot
        except Exception:
            sigma[i] = np.nan

    return sigma

# ------------------------------------------------------------
# DATA GENERATION
# ------------------------------------------------------------
print("Computing Argon photoionization cross sections...")
sigma_argon = {}

for mu in tqdm(MU_VALUES):
    sigma_argon[mu] = compute_sigma_total(mu)

# ------------------------------------------------------------
# SAVE RESULTS TO CSV (FOR FUTURE RE-PLOTTING)
# ------------------------------------------------------------
df_out = pd.DataFrame({"E_au": E_GRID})

for mu in MU_VALUES:
    col = "sigma_mu_{:.3f}".format(mu).replace(".", "p")
    df_out[col] = sigma_argon[mu]

df_out.to_csv(CSV_OUT, index=False)
print(f"Saved computed data to {CSV_OUT}")

# ------------------------------------------------------------
# LOAD EXPERIMENTAL DATA (Marr & West)
# ------------------------------------------------------------
exp_data = pd.read_csv("argon_data_marr_and_west.csv")

# Assumes: column 0 = Energy (eV), column 1 = Sigma (Mb)
E_exp_eV = exp_data.iloc[:, 0].values
sigma_exp = exp_data.iloc[:, 1].values

# Convert eV → a.u.
E_exp_au = E_exp_eV / 27.2114

# ------------------------------------------------------------
# PLOTTING
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.9, 4.0))

BLUE = "#1f77b4"  # colorblind-safe blue
styles = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 2))]

for i, mu in enumerate(MU_VALUES):
    label_str = r"Free Ar" if mu == 0.0 else fr"$\mu={mu:.3f}$"

    ax.loglog(
        E_GRID,
        sigma_argon[mu],
        color=BLUE,
        lw=1.5,
        ls=styles[i % len(styles)],
        alpha=0.9,
        label=label_str
    )

# Experimental points
ax.loglog(
    E_exp_au,
    sigma_exp,
    "o",
    color="red",
    markersize=4,
    markerfacecolor="none",
    markeredgewidth=1.2,
    label="Experiment (Marr \& West)"
)

# Labels & limits
ax.set_xlabel(r"Photoelectron Energy $E$ (a.u.)")
ax.set_ylabel(r"Total Cross Section $\sigma$ (Mb)")
ax.set_xlim(E_GRID[0], E_GRID[-1])
ax.set_ylim(bottom=1e-3)

# Legend & grid
ax.legend(frameon=False, loc="lower left")
ax.minorticks_on()
ax.grid(True, which="major", ls="-", alpha=0.2)
ax.grid(True, which="minor", ls=":", alpha=0.1)

plt.tight_layout()
plt.savefig(FIG_OUT, bbox_inches="tight")
plt.show()

print(f"Figure saved to {FIG_OUT}")
