import numpy as np
import matplotlib.pyplot as plt

from src.bound import solve_bound_state
from src.dipole import photoionization_spectrum

# =============================================================================
# GLOBAL CONFIGURATION
# =============================================================================

species     = "Ar"
l_initial   = 1
j_initial   = 1.5
xi          = 0.0

# Wide energy grid (needed for plasma + confinement)
E_grid = np.logspace(-4, np.log10(3.0), 260)

def continuum_rmax(E):
    k = np.sqrt(2 * E)
    return max(300.0, 30.0 / k)


# =============================================================================
# FIGURE 1: ARGON IN DEBYE PLASMA (μ-DEPENDENCE)
# =============================================================================

mu_values = [0.00, 0.02, 0.05, 0.10, 0.20]

plt.figure(figsize=(8, 6))

for mu in mu_values:
    print(f"Computing Debye plasma case: μ = {mu:.2f}")

    # ---- Bound state must be recomputed for each μ ----
    r_b, u_b, E_b = solve_bound_state(
        species=species,
        l=l_initial,
        j=j_initial,
        mu=mu
    )

    sigma, _ = photoionization_spectrum(
        E_grid,
        bound_data=(r_b, u_b, E_b),
        species=species,
        l_initial=l_initial,
        j_initial=j_initial,
        xi=xi,
        mu=mu,
        n_workers=1
    )

    plt.loglog(
        E_grid,
        sigma,
        lw=2,
        label=rf"$\mu={mu:.2f}$"
    )

plt.xlabel("Photoelectron Energy (a.u.)")
plt.ylabel("Photoionization Cross Section σ (a.u.)")
plt.title("Argon Photoionization Cross Section\nDebye Plasma Screening")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# =============================================================================
# FIGURE 2: FREE VS GASW-CONFINED ARGON
# =============================================================================

depths = [0.0, 0.30, 0.46, 0.56, 1.03]

plt.figure(figsize=(8, 6))

for D in depths:
    label = "Free Argon" if D == 0.0 else f"Confined (Depth={D})"
    print(f"Computing confinement case: {label}")

    r_b, u_b, E_b = solve_bound_state(
        species=species,
        l=l_initial,
        j=j_initial,
        depth=D
    )

    sigma, _ = photoionization_spectrum(
        E_grid,
        bound_data=(r_b, u_b, E_b),
        species=species,
        l_initial=l_initial,
        j_initial=j_initial,
        xi=xi,
        depth=D,
        n_workers=1
    )

    plt.loglog(
        E_grid,
        sigma,
        lw=2.5 if D == 0.0 else 2,
        label=label
    )

# Cooper minimum reference (free Ar)
plt.axvline(
    0.90,
    color="red",
    ls="--",
    lw=1.5,
    alpha=0.7,
    label="Cooper minimum (~0.90 a.u.)"
)

plt.xlabel("Photoelectron Energy (a.u.)")
plt.ylabel("Photoionization Cross Section σ (a.u.)")
plt.title("Argon Photoionization Cross Section\nFree vs Confined (GASW)")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
