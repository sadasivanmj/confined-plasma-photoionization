import numpy as np
import matplotlib.pyplot as plt
from src.continuum import solve_continuum_raw

def validate_continuum_waves():
    """
    Validates that the raw continuum solver produces oscillating solutions
    with the correct asymptotic wavelength lambda = 2*pi / sqrt(2*E).
    """
    
    # 1. Test Parameters
    species = "H"
    l = 0       # s-wave
    E_au = 0.5  # Energy in atomic units (approx 13.6 eV)
    
    print(f"\nRunning Continuum Validation for {species} (l={l}) @ E={E_au} a.u.")
    
    # 2. Solve Raw Continuum
    r, u_raw = solve_continuum_raw(
        E=E_au,
        l=l,
        species=species,
        r_max=100.0,
        N=5000
    )
    
    # 3. Analyze Asymptotic Region (last 30% of grid)
    mask = r > 70.0
    r_far = r[mask]
    u_far = u_raw[mask]
    
    # Find zero crossings to estimate wavelength
    # A zero crossing happens when sign of u changes
    zero_crossings = np.where(np.diff(np.sign(u_far)))[0]
    
    if len(zero_crossings) < 2:
        print("Error: Not enough oscillations detected. Increase r_max or Energy.")
        return

    # Calculate average distance between nodes (half-wavelength)
    node_locs = r_far[zero_crossings]
    half_lambda_avg = np.mean(np.diff(node_locs))
    lambda_sim = 2 * half_lambda_avg
    
    # 4. Theory Check
    # k = sqrt(2*E)
    # lambda = 2*pi / k
    k_theory = np.sqrt(2 * E_au)
    lambda_theory = 2 * np.pi / k_theory
    
    error_pct = abs(lambda_sim - lambda_theory) / lambda_theory * 100
    
    print("-" * 50)
    print(f"Theory k       : {k_theory:.4f} a.u.^-1")
    print(f"Theory lambda  : {lambda_theory:.4f} a.u.")
    print(f"Simulated lambda: {lambda_sim:.4f} a.u.")
    print(f"Discrepancy    : {error_pct:.2f}%")
    print("-" * 50)
    
    if error_pct < 1.0:
        print("SUCCESS: Numerical wavelength matches theory.")
    else:
        print("WARNING: Wavelength mismatch. Check potential or grid resolution.")

    # 5. Visual Check
    plt.figure(figsize=(10, 5))
    plt.plot(r, u_raw, label=f"Raw u(r) E={E_au} au")
    plt.title(f"Continuum Wavefunction (Raw) - {species} l={l}")
    plt.xlabel("r (a.u.)")
    plt.ylabel("Amplitude (arb. units)")
    plt.xlim(0, 100)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()

if __name__ == "__main__":
    validate_continuum_waves()