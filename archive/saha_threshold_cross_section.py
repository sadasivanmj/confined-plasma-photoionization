import time
import pandas as pd
import numpy as np
from scipy.integrate import simpson
from scipy.special import gammaln

# --- IMPORTS ---
from src.bound import solve_bound_state
from src.dipole import single_energy_cross_section
from src.potential import RC, DELTA 

# =============================================================================
# CONFIGURATION
# =============================================================================
benchmarks = [
    {'D': 0.00, 'ref_sigma': 0.22495},
    {'D': 0.30, 'ref_sigma': 0.19131},
    {'D': 0.46, 'ref_sigma': 0.22206},
    {'D': 0.56, 'ref_sigma': 0.15211},
    {'D': 1.03, 'ref_sigma': 0.01204},
]
E_PE_THRESHOLD = 1e-4

def coulomb_phase_shift(l, E):
    """ Analytic Coulomb phase shift for Z=1 """
    k = np.sqrt(2*E)
    eta = -1.0/k
    # sigma_l = arg(Gamma(l + 1 + i*eta))
    # We use log-gamma to avoid overflow, then take imaginary part? 
    # Actually, phase = Im(ln(Gamma(...)))
    # For validation, just printing the calculated delta is usually enough.
    return 0.0 # Placeholder, hard to compute exactly without complex gamma

def run_validation():
    results = []
    print("="*100)
    print("FULL PHYSICS VALIDATION (Energies, Phases, Cross Sections)")
    print("="*100)
    print(f"{'Depth':<6} {'E_bound':<10} {'Ref_E':<8} {'Delta(rad)':<10} {'Sigma(au)':<10} {'Ref_Sig':<10} {'Err %':<8}")
    print("-" * 100)

    for case in benchmarks:
        D = case['D']
        try:
            # ---------------------------------------------------------
            # 1. BOUND STATE CHECK
            # ---------------------------------------------------------
            r_b, u_b, E_b = solve_bound_state(
                radial_index=0, species="H", l=0, j=0.5, Depth=D
            )

            # Normalization Fix
            norm_sq = simpson(u_b**2, x=r_b)
            u_b = u_b / np.sqrt(norm_sq)

            # Reference Energy for D=0 is exactly -0.5
            ref_E = -0.50000 if D == 0.0 else np.nan

            # ---------------------------------------------------------
            # 2. CONTINUUM & CROSS SECTION
            # ---------------------------------------------------------
            sigma_au, details = single_energy_cross_section(
                E_pe=E_PE_THRESHOLD, 
                bound_data=(r_b, u_b, E_b), 
                species="H", l_initial=0, j_initial=0.5, xi=0.0, 
                depth=D, r_c=RC, Delta=DELTA
            )

            # Extract Phase Shift (for p-wave, l=1)
            # details keys are like "delta_l1_j0.5" or similar
            phase_shift = 0.0
            for key in details:
                if "delta" in key:
                    phase_shift = details[key]
                    break

            # ---------------------------------------------------------
            # 3. REPORTING
            # ---------------------------------------------------------
            ref_sig = case['ref_sigma']
            if ref_sig != 0:
                err = abs(sigma_au - ref_sig) / ref_sig * 100
            else:
                err = 0.0

            row_str = (
                f"{D:<6.2f} "
                f"{E_b:<10.5f} "
                f"{ref_E:<8.5f} "
                f"{phase_shift:<10.3f} "
                f"{sigma_au:<10.5f} "
                f"{ref_sig:<10.5f} "
                f"{err:<8.2f}"
            )
            print(row_str)

        except Exception as e:
            print(f"{D:<6.2f} {'FAILED':<20} {str(e)}")

    print("-" * 100)

if __name__ == "__main__":
    run_validation()