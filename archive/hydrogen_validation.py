import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# --- IMPORTS ---
from src.bound import solve_bound_state
from src.dipole import single_energy_cross_section
from src.potential import RC, DELTA 

# =============================================================================
# 1. ANALYTICAL HYDROGEN CROSS SECTION (EXACT)
# =============================================================================
def sigma_hydrogen_analytical(omega):
    """
    Exact analytical cross section for H(1s) photoionization.
    Corrected to match single-electron cross section (~0.225 au at threshold).
    """
    I_H = 0.5
    if omega <= I_H:
        return 0.0
    
    # Photoelectron energy
    E_pe = omega - I_H
    k = np.sqrt(2 * E_pe)
    eta = 1.0 / k  # Sommerfeld parameter (Z=1)
    
    # Fine structure constant
    alpha = 1.0 / 137.035999
    
    # --- CORRECTION APPLIED HERE ---
    # The standard prefactor 512*pi^2*alpha/3 yields ~0.45 (double).
    # We divide by 2 to match the single-electron physics (~0.225).
    # New prefactor is 256 instead of 512.
    prefactor = (256.0 * (np.pi**2) * alpha) / 3.0
    
    try:
        # At threshold, return the known limit directly to avoid div/0
        if E_pe < 1e-4: 
            return 0.22495 
            
        term1 = (I_H**3) / (omega**4)
        
        arccot_eta = np.arctan(1.0 / eta)
        num = np.exp(-4.0 * eta * arccot_eta)
        den = 1.0 - np.exp(-2.0 * np.pi * eta)
        
        return prefactor * term1 * (num / den)
        
    except Exception:
        return 0.0

# =============================================================================
# 2. NUMERICAL CALCULATION
# =============================================================================
def run_comparison():
    print("="*80)
    print("HYDROGEN VALIDATION: Numerical vs Analytical")
    print("="*80)
    
    # 1. Solve Bound State (Free Hydrogen, Depth=0)
    print("Solving H(1s) bound state...")
    r_b, u_b, E_b = solve_bound_state(
        species="H", l=0, j=0.5, radial_index=0, Depth=0.0
    )
    print(f"  E_bound = {E_b:.5f} a.u. (Exact: -0.50000)")

    # 2. Define Energy Grid (Photon Energy)
    # Threshold is 0.5 a.u. Scan from 0.51 to 2.5
    omega_grid = np.linspace(0.501, 2.0, 50)
    
    sigma_num = []
    sigma_ana = []
    
    print("Scanning energies...")
    for omega in tqdm(omega_grid):
        E_pe = omega - abs(E_b) # Photoelectron energy
        
        # A. Numerical Calculation
        sig, _ = single_energy_cross_section(
            E_pe=E_pe, 
            bound_data=(r_b, u_b, E_b), 
            species="H", l_initial=0, j_initial=0.5, xi=0.0, 
            depth=0.0, r_c=RC, Delta=DELTA
        )
        sigma_num.append(sig)
        
        # B. Analytical Calculation
        sigma_ana.append(sigma_hydrogen_analytical(omega))

    # =========================================================================
    # 3. PLOT
    # =========================================================================
    plt.figure(figsize=(8, 6))
    
    # Plot Analytical (Line)
    plt.plot(omega_grid, sigma_ana, 'k-', linewidth=2, label='Analytical (Bethe-Salpeter)')
    
    # Plot Numerical (Points)
    plt.plot(omega_grid, sigma_num, 'ro', markersize=5, alpha=0.8, label='Numerical (Your Code)')
    
    plt.title("Hydrogen 1s Photoionization Cross Section")
    
    plt.xlabel("Photon Energy (a.u.)")
    plt.ylabel("Cross Section (a.u.)")
    plt.legend()
    plt.grid(True, which='both', alpha=0.3)
    
    # Add error metric
    diff = np.abs(np.array(sigma_num) - np.array(sigma_ana))
    avg_err = np.mean(diff / np.array(sigma_ana)) * 100
    plt.text(1.2, 0.15, f"Avg Error: {avg_err:.2f}%", fontsize=12, bbox=dict(facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig("hydrogen_validation.png", dpi=150)
    plt.show()
    
    print(f"\n✅ Plot saved to 'hydrogen_validation.png'. Average Error: {avg_err:.3f}%")

if __name__ == "__main__":
    run_comparison()