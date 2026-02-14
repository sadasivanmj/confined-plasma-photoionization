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
DEPTH = 0.30  # Correct potential depth (now interpreted as U)
MU = 0.10

# Energy Grid
E_log = np.logspace(-4, 0.5, 300)
E_res = np.linspace(0.0005, 0.003, 100) 
E_grid = np.sort(np.unique(np.concatenate([E_log, E_res])))

def get_cross_sections(E_grid):
    # 1. Solve Bound States (3p1/2 and 3p3/2)
    print("Solving bound states...")
    b_states = {}
    
    # FIX: Use explicit keyword arguments to avoid positional mismatch
    # Arguments: species, l, j, radial_index, xi, ...
    b_states['j0.5'] = solve_bound_state(
        species=SPECIES, 
        l=1, 
        j=0.5, 
        radial_index=1, 
        xi=XI, 
        mu=MU, 
        depth=DEPTH
    )
    
    b_states['j1.5'] = solve_bound_state(
        species=SPECIES, 
        l=1, 
        j=1.5, 
        radial_index=1, 
        xi=XI, 
        mu=MU, 
        depth=DEPTH
    )

    # Initialize data arrays
    results = {
        's1/2': np.zeros_like(E_grid),
        'd3/2': np.zeros_like(E_grid),
        'd5/2': np.zeros_like(E_grid),
        'total': np.zeros_like(E_grid)
    }

    print("Calculating cross sections...")
    for i, E in enumerate(tqdm(E_grid)):
        # --- Channel 1: 3p_1/2 Initial State ---
        # Weight = 2 electrons / 6 total = 1/3
        s_1, det_1 = single_energy_cross_section(
            E_pe=E, 
            bound_data=b_states['j0.5'], 
            species=SPECIES, 
            l_initial=1, 
            j_initial=0.5, 
            xi=XI, depth=DEPTH, mu=MU
        )
        
        # --- Channel 2: 3p_3/2 Initial State ---
        # Weight = 4 electrons / 6 total = 2/3
        s_2, det_2 = single_energy_cross_section(
            E_pe=E, 
            bound_data=b_states['j1.5'], 
            species=SPECIES, 
            l_initial=1, 
            j_initial=1.5, 
            xi=XI, depth=DEPTH, mu=MU
        )
        
        # --- AGGREGATION (Summing Sigmas directly) ---
        w_p12 = 2.0 / 6.0
        w_p32 = 4.0 / 6.0
        
        # Extract PRE-CALCULATED partial sigmas from details
        # 3p1/2 -> s1/2, d3/2
        sig_s12_from_p12 = det_1.get('sigma_l0_j0.5', 0.0)
        sig_d32_from_p12 = det_1.get('sigma_l2_j1.5', 0.0)

        # 3p3/2 -> s1/2, d3/2, d5/2
        sig_s12_from_p32 = det_2.get('sigma_l0_j0.5', 0.0)
        sig_d32_from_p32 = det_2.get('sigma_l2_j1.5', 0.0)
        sig_d52_from_p32 = det_2.get('sigma_l2_j2.5', 0.0)

        # Weighted Sums
        results['s1/2'][i] = (w_p12 * sig_s12_from_p12) + (w_p32 * sig_s12_from_p32)
        results['d3/2'][i] = (w_p12 * sig_d32_from_p12) + (w_p32 * sig_d32_from_p32)
        results['d5/2'][i] = (w_p32 * sig_d52_from_p32)
        
        # Total
        results['total'][i] = results['s1/2'][i] + results['d3/2'][i] + results['d5/2'][i]

    return results

# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    data = get_cross_sections(E_grid)

    plt.figure(figsize=(10, 8))

    # Plot Partials
    plt.loglog(E_grid, data['d3/2'], label=r"$\sigma(\epsilon d_{3/2})$", color="tab:blue", lw=2)
    plt.loglog(E_grid, data['d5/2'], label=r"$\sigma(\epsilon d_{5/2})$", color="tab:orange", lw=2)
    plt.loglog(E_grid, data['s1/2'], label=r"$\sigma(\epsilon s_{1/2})$", color="tab:green", lw=2)

    # Plot Total D
    d_total = data['d3/2'] + data['d5/2']
    plt.loglog(E_grid, d_total, label=r"$\sigma(\epsilon d_{total})$", color="tab:red", linestyle="--", lw=2)

    # Plot Total
    plt.loglog(E_grid, data['total'], label=r"$\sigma_{total}$", color="k", lw=3)

    plt.xlabel("Photoelectron Energy (a.u.)", fontsize=14)
    plt.ylabel(r"Cross Section $\sigma$ (a.u.)", fontsize=14)
    plt.title(f"Argon Photoionization (Confined)\n$V_{{GASW}}(r_c)={DEPTH:.2f}, \mu={MU:.2f}$", fontsize=16)
    plt.grid(True, which='both', linestyle='-', alpha=0.3)
    plt.legend(fontsize=12)
    plt.xlim(1e-4, 3.0)
    plt.tight_layout()

    plt.savefig("argon_corrected_threshold.png", dpi=300)
    plt.show()
    print("Plot saved to argon_corrected_threshold.png")    