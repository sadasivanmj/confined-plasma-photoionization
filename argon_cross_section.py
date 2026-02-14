import numpy as np
import matplotlib.pyplot as plt

from src.bound import solve_bound_state
from src.continuum import solve_continuum_raw
from src.normalization import energy_normalize_continuum
from src.dipole import dipole_matrix_element
from src.delta import coulomb_phase_shift_from_two_points

# =============================================================================
# CONFIGURATION
# =============================================================================

species = "Ar"
depth = 0.0
xi = 0.0

E_grid = np.linspace(0.75, 1.50, 160)

ALPHA = 1.0 / 137.035999
prefactor = lambda E_ph: (4.0 * np.pi**2 * ALPHA * E_ph) / 3.0

# =============================================================================
# HELPER: compute partial cross section
# =============================================================================

def partial_sigma(E_pe, r_b, u_b, E_b, l_f, j_f):
    r_c, u_raw = solve_continuum_raw(
        E=E_pe,
        l=l_f,
        species=species,
        j=j_f,
        depth=depth,
    )

    u_c, _ = energy_normalize_continuum(
        r_c, u_raw, E_pe, ell=l_f, mu=0.0
    )

    D = dipole_matrix_element(r_c, u_c, r_b, u_b)
    return prefactor(E_pe + abs(E_b)) * (D**2)

# =============================================================================
# 1. Bound states
# =============================================================================

# 3p1/2
r_b12, u_b12, E_b12 = solve_bound_state(
    species=species, l=1, j=0.5, depth=depth,radial_index = 1
)

# 3p3/2
r_b32, u_b32, E_b32 = solve_bound_state(
    species=species, l=1, j=1.5, depth=depth,radial_index = 1
)

# =============================================================================
# 2. Partial channels
# =============================================================================

sig_p12_s = []
sig_p12_d = []

sig_p32_s = []
sig_p32_d3 = []
sig_p32_d5 = []

for E in E_grid:

    # 3p1/2 → εs1/2
    sig_p12_s.append(partial_sigma(E, r_b12, u_b12, E_b12, 0, 0.5))

    # 3p1/2 → εd3/2
    sig_p12_d.append(partial_sigma(E, r_b12, u_b12, E_b12, 2, 1.5))

    # 3p3/2 → εs1/2
    sig_p32_s.append(partial_sigma(E, r_b32, u_b32, E_b32, 0, 0.5))

    # 3p3/2 → εd3/2
    sig_p32_d3.append(partial_sigma(E, r_b32, u_b32, E_b32, 2, 1.5))

    # 3p3/2 → εd5/2
    sig_p32_d5.append(partial_sigma(E, r_b32, u_b32, E_b32, 2, 2.5))

# Convert to arrays
sig_p12_s  = np.array(sig_p12_s)
sig_p12_d  = np.array(sig_p12_d)
sig_p32_s  = np.array(sig_p32_s)
sig_p32_d3 = np.array(sig_p32_d3)
sig_p32_d5 = np.array(sig_p32_d5)

# =============================================================================
# 3. Total cross section (statistical average)
# =============================================================================

sigma_total = (
    (2.0 / 6.0) * (sig_p12_s + sig_p12_d) +
    (4.0 / 6.0) * (sig_p32_s + sig_p32_d3 + sig_p32_d5)
)

idx_min = np.argmin(sigma_total)
E_cooper = E_grid[idx_min]

# =============================================================================
# 4. Plot
# =============================================================================

plt.figure(figsize=(9, 6))

plt.plot(E_grid, sig_p12_s,  label=r"$3p_{1/2}\to \varepsilon s_{1/2}$")
plt.plot(E_grid, sig_p12_d,  label=r"$3p_{1/2}\to \varepsilon d_{3/2}$")
plt.plot(E_grid, sig_p32_s,  label=r"$3p_{3/2}\to \varepsilon s_{1/2}$")
plt.plot(E_grid, sig_p32_d3, label=r"$3p_{3/2}\to \varepsilon d_{3/2}$")
plt.plot(E_grid, sig_p32_d5, label=r"$3p_{3/2}\to \varepsilon d_{5/2}$")

plt.plot(E_grid, sigma_total, "k", lw=3, label="Total $\sigma$")

plt.axvline(E_cooper, color="red", ls="--", lw=1.5, label="Cooper minimum")

plt.xlabel("Photoelectron Energy (a.u.)")
plt.ylabel("Photoionization Cross Section (a.u.)")
plt.title("Free Argon 3p Photoionization\nPartial Channels and Total Cross Section")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
