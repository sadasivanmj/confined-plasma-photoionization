import numpy as np
import matplotlib.pyplot as plt

from src.bound import solve_bound_state
from src.dipole import photoionization_spectrum


def find_separated_minima_with_total():
    # -------------------------------------------------------------------------
    # Numerical parameters
    # -------------------------------------------------------------------------
    N_GRID = 15000
    R_MAX = 80.0

    xi_ar = 0.0  # SAE + Pauli form
    E_pe_grid = np.linspace(0.80, 1.00, 120)

    plt.figure(figsize=(10, 6))

    # Store partial cross sections
    sigma_p12 = None
    sigma_p32 = None

    # -------------------------------------------------------------------------
    # Compute partial channels
    # -------------------------------------------------------------------------
    for j_val in (0.5, 1.5):
        label = rf"$3p_{{{int(2*j_val)}/2}}$"

        r_b, u_b, E_b = solve_bound_state(
            species="Ar",
            l=1,
            j=j_val,
            radial_index=1,
            xi=xi_ar,
            r_max=R_MAX,
            N=N_GRID,
        )

        sigma, _ = photoionization_spectrum(
            E_pe_array=E_pe_grid,
            bound_data=(r_b, u_b, E_b),
            species="Ar",
            l_initial=1,
            j_initial=j_val,
            xi=xi_ar,
            n_workers=4,
        )

        idx_min = np.argmin(sigma)
        E_min = E_pe_grid[idx_min]

        print(f"{label}: Cooper minimum at {E_min:.6f} a.u.")

        plt.plot(E_pe_grid, sigma, lw=2.0, label=f"{label}")

        if j_val == 0.5:
            sigma_p12 = sigma
        else:
            sigma_p32 = sigma

    # -------------------------------------------------------------------------
    # Total cross section (statistical average)
    # -------------------------------------------------------------------------
    sigma_total = (2.0/6.0) * sigma_p12 + (4.0/6.0) * sigma_p32

    idx_tot = np.argmin(sigma_total)
    E_tot = E_pe_grid[idx_tot]

    print(f"\nTotal σ Cooper minimum at {E_tot:.6f} a.u.")

    plt.plot(
        E_pe_grid,
        sigma_total,
        color="black",
        lw=3.0,
        label=rf"Total $\sigma$ (min = {E_tot:.4f})"
    )

    plt.axvline(E_tot, color="black", ls="--", alpha=0.5)

    # -------------------------------------------------------------------------
    # Plot formatting
    # -------------------------------------------------------------------------
    plt.title("Argon 3p Photoionization: Partial Channels and Total σ")
    plt.xlabel("Photoelectron Energy (a.u.)")
    plt.ylabel("Photoionization Cross Section (a.u.)")
    plt.yscale("log")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    find_separated_minima_with_total()
