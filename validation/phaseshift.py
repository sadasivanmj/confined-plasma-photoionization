import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# Import your physics modules
from src.continuum import solve_continuum_raw
from src.delta import coulomb_phase_shift_from_two_points

# =============================================================================
# CONFIGURATION
# =============================================================================
SPECIES = "Ar"
DEPTH = 0.00       # Confined Depth
MU = 0.00           # Plasma Screening
XI = 2.1602e-5      # Argon Spin-Orbit Strength

# *** Z_ASYMP = 0.0 for Plasma ***
# Since mu=0.10, the potential is screened (Yukawa-like).
# Asymptotically, the electron is free (Z_eff = 0).
Z_ASYMP = 0.0       

# Define the specific relativistic channels (l, j, Label)
CHANNELS = [
    (0, 0.5, r"$\epsilon s_{1/2}$"),
    (2, 1.5, r"$\epsilon d_{3/2}$"),
    (2, 2.5, r"$\epsilon d_{5/2}$")
]

# Energy Grid (a.u.)
E_grid = np.linspace(0.01, 2.0, 400)

OUTPUT_FILE = "PSdelta_frAr_Relativistic.out"

# =============================================================================
# MAIN LOOP
# =============================================================================
def main():
    print(f"Calculating Relativistic Phase Shifts for {SPECIES}")
    print(f"Condition: Depth={DEPTH}, Mu={MU}, Xi={XI}")
    
    # Dictionary to store results for plotting
    results = {label: [] for _, _, label in CHANNELS}
    
    # Open output file
    with open(OUTPUT_FILE, "w") as f:
        f.write(f"# Energy(au)    s1/2(rad)    d3/2(rad)    d5/2(rad)\n")
        
        # Loop over Energy
        for E in tqdm(E_grid, desc="Energy Loop"):
            
            row_data = [E]
            
            # Loop over specific channels
            for l, j, label in CHANNELS:
                try:    
                    # 1. Solve Continuum (with j and xi)
                    # Note: r_max=200 ensures we reach the asymptotic region where V -> 0
                    r, u_raw = solve_continuum_raw(
                        E=E, 
                        l=l, 
                        j=j,          # Pass j for Spin-Orbit
                        species=SPECIES, 
                        xi=XI,        # Pass Spin-Orbit strength
                        depth=DEPTH, 
                        mu=MU,
                        r_max=200.0, 
                        N=8000
                    )
                    
                    # 2. Compute Phase Shift
                    # We match to Z=0 (Spherical Bessel) at the edge
                    delta = coulomb_phase_shift_from_two_points(
                        r, u_raw, E, l, Z=Z_ASYMP, idx1=-200, idx2=-5
                    )
                except Exception:
                    delta = np.nan
                
                results[label].append(delta)
                row_data.append(delta)
            
            # Write row to file
            # Format: E  delta_s1/2  delta_d3/2  delta_d5/2
            f.write(f"{row_data[0]:12.6f}  " + "  ".join(f"{d:12.6f}" for d in row_data[1:]) + "\n")

    # =========================================================================
    # PLOTTING
    # =========================================================================
    plt.figure(figsize=(10, 7))
    
    for _, _, label in CHANNELS:
        deltas = np.array(results[label])
        
        # Filter NaNs
        mask = np.isfinite(deltas)
        E_clean = E_grid[mask]
        D_clean = deltas[mask]
        
        if len(D_clean) > 0:
            # Unwrap to remove vertical jump lines
            D_unwrapped = np.unwrap(D_clean)
            plt.plot(E_clean, D_unwrapped, lw=2, label=label)

    plt.xlabel("Photoelectron Energy (a.u.)", fontsize=12)
    plt.ylabel(r"Phase Shift $\delta$ (radians)", fontsize=12)
    plt.title(f"Argon Relativistic Phase Shifts\nDepth={DEPTH}, $\mu$={MU}, $\\xi$={XI:.2e}", fontsize=14)
    plt.grid(True, alpha=0.5)
    plt.legend(fontsize=12)
    plt.tight_layout()
    
    plt.savefig("argon_phase_shifts_relativistic.png", dpi=300)
    plt.show()
    print(f"Saved plot to argon_phase_shifts_relativistic.png")
    print(f"Saved data to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()