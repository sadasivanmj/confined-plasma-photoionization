import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings

from src.bound import solve_bound_state
from src.dipole import single_energy_cross_section
from src.continuum import solve_continuum_raw
from src.delta import coulomb_phase_shift_from_two_points

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ------------------------------------------------------------------
# VISUAL STYLE
# ------------------------------------------------------------------
sns.set_theme(style="whitegrid", context="talk", font_scale=1.0)

# ------------------------------------------------------------------
# PHYSICAL PARAMETERS
# ------------------------------------------------------------------
SPECIES = "Ar"
XI      = 2.1602e-5
DEPTH   = 0.30
MU      = 0.10

# Bound states: (label, l, j, n_r, occupation)
BOUND_STATES = [
    ("3p3/2", 1, 1.5, 1, 4.0),
    ("3p1/2", 1, 0.5, 1, 2.0),
]

# Photoelectron energy grid
E_PE = np.logspace(-4, 0.5, 500)

# ------------------------------------------------------------------
# COOPER MINIMUM FINDER
# ------------------------------------------------------------------
def find_cooper_minimum(E, sigma, window=(0.8, 1.2)):
    mask = (E >= window[0]) & (E <= window[1])
    if np.sum(mask) < 5:
        return None
    idx = np.argmin(sigma[mask])
    return E[mask][idx], sigma[mask][idx]

# ------------------------------------------------------------------
# MAIN SIMULATION
# ------------------------------------------------------------------
def run_simulation():
    print(f"\n=== ARGON RUN: μ={MU}, depth={DEPTH} ===")

    # --------------------------------------------------------------
    # 1. Bound states
    # --------------------------------------------------------------
    bound_data = {}

    plt.figure(figsize=(7, 5))
    for name, l, j, n_r, occ in BOUND_STATES:
        r, u, E = solve_bound_state(
            species=SPECIES,
            l=l,
            j=j,
            radial_index=n_r,
            xi=XI,
            mu=MU,
            depth=DEPTH,
            r_max=80.0,
        )
        bound_data[name] = (r, u, E, l, j, occ)
        plt.plot(r, u, lw=2.5, label=f"{name} (E={E:.3f} a.u.)")

    plt.xlim(0, 15)
    plt.xlabel("r (a.u.)")
    plt.ylabel(r"$u(r)$")
    plt.title("Argon bound states")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # --------------------------------------------------------------
    # 2. Cross sections
    # --------------------------------------------------------------
    sigma_tot = np.zeros_like(E_PE)
    sigma_d52 = np.zeros_like(E_PE)

    for i, E in enumerate(tqdm(E_PE, desc="Cross sections")):
        for name, (rb, ub, Eb, l, j, occ) in bound_data.items():
            s, det = single_energy_cross_section(
                E_pe=E,
                bound_data=(rb, ub, Eb),
                species=SPECIES,
                l_initial=l,
                j_initial=j,
                xi=XI,
                mu=MU,
                depth=DEPTH,
            )
            sigma_tot[i] += occ * s
            if name == "3p3/2":
                sigma_d52[i] += occ * det.get("sigma_l2_j2.5", 0.0)

    # Cooper minimum
    cooper = find_cooper_minimum(E_PE, sigma_d52)
    if cooper:
        Ec, Sc = cooper
        print(f"[INFO] Cooper minimum near E ≈ {Ec:.3f} a.u.")

    # --------------------------------------------------------------
    # 3. Phase shifts
    # --------------------------------------------------------------
    phase = {
        "s1/2": [],
        "d3/2": [],
        "d5/2": [],
    }

    channels = [
        ("s1/2", 0, 0.5),
        ("d3/2", 2, 1.5),
        ("d5/2", 2, 2.5),
    ]

    Z_CALC = 0.0 if MU > 0 else 1.0

    for E in tqdm(E_PE, desc="Phase shifts"):
        for key, l, j in channels:
            try:
                r, u = solve_continuum_raw(
                    E=E, l=l, j=j,
                    species=SPECIES,
                    xi=XI, mu=MU, depth=DEPTH,
                    r_max=250.0, N=6000
                )
                d = coulomb_phase_shift_from_two_points(
                    r, u, E, l, Z=Z_CALC, mu=MU,
                    idx1=-200, idx2=-5
                )
            except:
                d = np.nan
            phase[key].append(d)

    for k in phase:
        phase[k] = np.unwrap(np.array(phase[k]))

    # --------------------------------------------------------------
    # 4. Final plot
    # --------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 13), sharex=True)

    ax1.loglog(E_PE, sigma_tot, lw=3, label=r"$\sigma_{total}$")
    ax1.loglog(E_PE, sigma_d52, lw=2.5, label=r"$\epsilon d_{5/2}$")

    if cooper:
        ax1.axvline(Ec, ls=":", lw=2)
        ax1.text(Ec, Sc*1.5, "Cooper minimum", rotation=90)

    ax1.set_ylabel("Cross section (a.u.)")
    ax1.set_title(f"Argon photoionization (μ={MU}, depth={DEPTH})")
    ax1.legend()

    ax2.set_xscale("log")
    ax2.plot(E_PE, phase["s1/2"], lw=2, ls="--", label=r"$\epsilon s_{1/2}$")
    ax2.plot(E_PE, phase["d3/2"], lw=2, ls=":", label=r"$\epsilon d_{3/2}$")
    ax2.plot(E_PE, phase["d5/2"], lw=2.5, label=r"$\epsilon d_{5/2}$")

    ax2.set_xlabel("Photoelectron energy (a.u.)")
    ax2.set_ylabel("Phase shift (rad)")
    ax2.legend()

    plt.tight_layout()
    plt.show()

# ------------------------------------------------------------------
if __name__ == "__main__":
    run_simulation()
