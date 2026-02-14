# reproduce_argon_comparison.py
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.bound import solve_bound_state
from src.dipole import single_energy_cross_section

# =============================================================================
# CONFIGURATION
# =============================================================================
SPECIES = "Ar"
XI = 2.1602e-5  # Spin-orbit coupling for Argon
MU = 0.0        # No screening for this specific comparison (per image context)
DEPTHS = [0.0, 0.30, 0.46, 0.56, 1.03]
LABELS = [
    "Free Argon",
    "Confined (Depth=0.3)",
    "Confined (Depth=0.46)",
    "Confined (Depth=0.56)",
    "Confined (Depth=1.03)"
]
COLORS = ["k", "tab:blue", "tab:orange", "tab:green", "tab:red"]

# Energy Grid: Logarithmic to capture low E behavior and wide range
# Range: 1e-4 to 3.0 a.u.
E_grid = np.logspace(-4, 0.5, 200)

def calculate_argon_average_sigma(energy_grid, depth, mu, xi):
    """
    Calculates the statistical average cross-section for Ar 3p:
    sigma_avg = (2 * sigma_j0.5 + 4 * sigma_j1.5) / 6
    """
    sigma_avg = np.zeros_like(energy_grid)
    
    # --- 1. Solve Bound States (j=0.5 and j=1.5) ---
    try:
        # 3p1/2
        r_b1, u_b1, E_b1 = solve_bound_state(
            species=SPECIES, l=1, j=0.5, radial_index=1, xi=xi, depth=depth, mu=mu
        )
        # 3p3/2
        r_b2, u_b2, E_b2 = solve_bound_state(
            species=SPECIES, l=1, j=1.5, radial_index=1, xi=xi, depth=depth, mu=mu
        )
    except Exception as e:
        print(f"  Failed to solve bound states for D={depth}: {e}")
        return np.full_like(energy_grid, np.nan)

    # --- 2. Iterate Energies ---
    # We use a shared continuum solver loop
    for i, E_pe in enumerate(energy_grid):
        # Calculate sigma for j=0.5
        s1, _ = single_energy_cross_section(
            E_pe, (r_b1, u_b1, E_b1), SPECIES, l_initial=1, j_initial=0.5, 
            xi=xi, depth=depth, mu=mu
        )
        
        # Calculate sigma for j=1.5
        s2, _ = single_energy_cross_section(
            E_pe, (r_b2, u_b2, E_b2), SPECIES, l_initial=1, j_initial=1.5, 
            xi=xi, depth=depth, mu=mu
        )
        
        # Weighted Average (per electron)
        # Weight 2/6 for j=1/2, 4/6 for j=3/2
        if np.isfinite(s1) and np.isfinite(s2):
            sigma_avg[i] = (2.0 * s1 + 4.0 * s2) / 6.0
        else:
            sigma_avg[i] = np.nan
            
    return sigma_avg

# =============================================================================
# MAIN LOOP & PLOTTING
# =============================================================================
plt.figure(figsize=(10, 8))

for depth, label, color in zip(DEPTHS, LABELS, COLORS):
    print(f"Calculating {label}...")
    sigmas = calculate_argon_average_sigma(E_grid, depth, MU, XI)
    
    # Plotting
    lw = 2.5 if depth == 0.0 else 2.0
    plt.loglog(E_grid, sigmas, label=label, color=color, linewidth=lw)

# Add Cooper Minimum Marker
plt.axvline(x=0.90, color='r', linestyle='--', alpha=0.7, label="Cooper minimum (~0.90 a.u.)")

# Styling
plt.xlabel("Photoelectron Energy (a.u.)", fontsize=14)
plt.ylabel(r"Photoionization Cross Section $\sigma$ (a.u.)", fontsize=14)
plt.title("Argon Photoionization Cross Section\nFree vs Confined (log-log scale)", fontsize=16)
plt.grid(True, which='both', linestyle='-', alpha=0.4)
plt.legend(fontsize=11)
plt.xlim(1e-4, 3.0)
plt.tight_layout()

# Save and Show
plt.savefig("argon_comparison_repro.png", dpi=300)
plt.show()
print("Comparison plot generated: argon_comparison_repro.png")

