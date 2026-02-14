import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.bound import solve_bound_state
from src.dipole import single_energy_cross_section

# =============================================================================
# CONFIGURATION
# =============================================================================
SPECIES = "Ar"
XI = 2.1602e-5
DEPTH = 0.30
MU = 0.10

# Energy Grid
E_pe = np.logspace(-4, 0.5, 300)

def plot_partial_and_total_argon(E_pe):
    # 1. Bound state: Argon 3p_{3/2}
    print("Solving bound state...")
    r_b, u_b, E_b = solve_bound_state(
        species="Ar", l=1, j=1.5, radial_index=1,
        depth=DEPTH, mu=MU, xi=XI
    )

    sigma_d32 = []
    sigma_d52 = []
    sigma_s12 = []
    sigma_tot = []

    print("Calculating cross sections...")
    for E in tqdm(E_pe):
        sigma, details = single_energy_cross_section(
            E_pe=E,
            bound_data=(r_b, u_b, E_b),
            species="Ar",
            l_initial=1,
            j_initial=1.5,
            xi=XI,
            depth=DEPTH,
            mu=MU
        )

        # Retrieve using the new keys in dipole.py
        # Note: keys match the "following" code format now
        sd32 = details.get("sigma_l2_j3/2", 0.0)
        sd52 = details.get("sigma_l2_j5/2", 0.0)
        ss12 = details.get("sigma_l0_j1/2", 0.0)

        sigma_d32.append(sd32)
        sigma_d52.append(sd52)
        sigma_s12.append(ss12)
        sigma_tot.append(sigma)

    # Plot
    plt.figure(figsize=(8, 6), dpi=120)

    plt.loglog(E_pe, sigma_d32, lw=2, label=r"$\sigma(\varepsilon d_{3/2})$")
    plt.loglog(E_pe, sigma_d52, lw=2, label=r"$\sigma(\varepsilon d_{5/2})$")
    plt.loglog(E_pe, sigma_s12, lw=2, label=r"$\sigma(\varepsilon s_{1/2})$")
    
    # Total d-wave
    sigma_dtot = np.array(sigma_d32) + np.array(sigma_d52)
    plt.loglog(E_pe, sigma_dtot, lw=2, ls="--", label=r"$\sigma(\varepsilon d_{total})$")
    
    # Grand total
    plt.loglog(E_pe, sigma_tot, lw=3, color="black", label=r"$\sigma_{total}$")

    plt.xlabel("Photoelectron Energy (a.u.)")
    plt.ylabel("Photoionization Cross Section $\sigma$ (a.u.)")
    plt.title(f"Argon Photoionization (Confined)\n$V_{{GASW}}(r_c)={DEPTH:.2f}, \mu={MU:.2f}$")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.xlim(1e-4, 3.0)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_partial_and_total_argon(E_pe)