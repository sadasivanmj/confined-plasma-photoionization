import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from cycler import cycler

# ============================================================
# 0. MODULE IMPORTS
# ============================================================
try:
    from src.bound import solve_bound_state
    from src.dipole import single_energy_cross_section
except ImportError:
    raise ImportError("Could not import required modules. Ensure proper environment and file structure.")

# ============================================================
# 1. IOP-STYLED PLOTTING
# ============================================================
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 11,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.linewidth": 1.0,
    "lines.linewidth": 1.5,
    "lines.markersize": 5,
    "figure.dpi": 300,
    "axes.prop_cycle": cycler(color=['k', '#C41E3A']) 
})

# ============================================================
# 2. PHYSICAL PARAMETERS FOR ARGON
# ============================================================

SPECIES = "Ar"
XI = 2.1602e-5           # spin–orbit (SAE)

L_B = 1                  # 3p
J_B = 1.5
RADIAL_INDEX = 1

MU_VALUES = np.array([0.00, 0.01, 0.02, 0.03, 0.04,
                      0.05, 0.06, 0.07, 0.08, 0.09, 0.10])

E_GRID = np.linspace(0.75, 1.25, 500)  # photoelectron energy in a.u.

R_MAX = 120.0
N_GRID = 12000

# ============================================================
# 3. COOPER MINIMUM DETECTOR (with photon energy output)
# ============================================================

def cooper_minimum_photon(mu, depth):
    """
    Returns:
        E_photon_CM : photon energy where Cooper minimum occurs
        E_b         : bound state energy
    """
    r_b, u_b, E_b = solve_bound_state(
        species=SPECIES,
        l=L_B,
        j=J_B,
        radial_index=RADIAL_INDEX,
        xi=XI,
        mu=mu,
        depth=depth,
        r_max=R_MAX,
        N=N_GRID
    )

    sigma = []
    for E_pe in E_GRID:
        s_tot, _ = single_energy_cross_section(
            E_pe=E_pe,
            bound_data=(r_b, u_b, E_b),
            species=SPECIES,
            l_initial=L_B,
            j_initial=J_B,
            xi=XI,
            mu=mu,
            depth=depth
        )
        sigma.append(s_tot)

    sigma = np.array(sigma)
    idx = np.argmin(sigma)
    E_pe_min = E_GRID[idx]
    E_photon_min = E_pe_min + abs(E_b)

    return E_photon_min, E_pe_min

# ============================================================
# 4. SCAN OVER MU VALUES
# ============================================================

print("Extracting Cooper minima in photon energy...")

EC_free_ph, EC_conf_ph = [], []
EC_free_pe, EC_conf_pe = [], []

for mu in tqdm(MU_VALUES):
    # Free Ar
    E_ph_f, E_pe_f = cooper_minimum_photon(mu, depth=None)
    EC_free_ph.append(E_ph_f)
    EC_free_pe.append(E_pe_f)

    # Confined Ar
    E_ph_c, E_pe_c = cooper_minimum_photon(mu, depth=0.30)
    EC_conf_ph.append(E_ph_c)
    EC_conf_pe.append(E_pe_c)

EC_free_ph = np.array(EC_free_ph)
EC_conf_ph = np.array(EC_conf_ph)

# ============================================================
# 5. PLOT
# ============================================================

fig, ax = plt.subplots(figsize=(5.0, 4.0))

ax.plot(MU_VALUES, EC_free_ph, marker="o", linestyle="-", label="Free Ar")
ax.plot(MU_VALUES, EC_conf_ph, marker="s", linestyle="--", label=r"Confined ($V_{GASW}=0.3$)")

ax.set_xlabel(r"Screening parameter $\mu$ (a.u.)")
ax.set_ylabel(r"Cooper minimum photon energy $E_{\mathrm{ph}}$ (a.u.)")
ax.legend(frameon=False, loc="best")
ax.minorticks_on()

# ============================================================
# 6. SAVE AND SHOW
# ============================================================

fname = "Fig_Cooper_Minimum_PhotonEnergy"
plt.savefig(f"{fname}.pdf", bbox_inches="tight")
plt.savefig(f"{fname}.png", dpi=300, bbox_inches="tight")
plt.show()
,,,