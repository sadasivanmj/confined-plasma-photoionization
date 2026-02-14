import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import simpson, odeint

# ==========================================
# 1. PHYSICAL CONSTANTS (Atomic Units)
# ==========================================
# In a.u.: h_bar = m_e = e = 1
# c = 137.036
# Energy is in Hartree (1 Ha = 27.211 eV)
# Length is in Bohr (1 a0 = 5.29e-11 m)
PI = np.pi
C_LIGHT = 137.035999   # Speed of light in a.u.
ALPHA = 1.0 / C_LIGHT  # Fine structure constant
IP_H = 0.5             # Ionization potential of H (0.5 Ha = 13.6 eV)

# Conversion factors for plotting
HA_TO_EV = 27.211386
BOHR_SQ_TO_MB = 28.0028  # 1 a.u. area = 28 Mb (Megabarns)

# ==========================================
# 2. ANALYTICAL SOLUTION (The Benchmark)
# ==========================================
def get_analytical_h_1s_cross_section(photon_energy_ha):
    """
    Calculates the exact H(1s) photoionization cross-section 
    using the Stobbe formula.
    """
    omega = photon_energy_ha
    
    # Kinetic energy of photoelectron
    E_k = omega - IP_H
    
    # If below threshold, sigma is 0
    if E_k <= 0:
        return 0.0
    
    # Sommerfeld parameter (eta)
    k = np.sqrt(2 * E_k)
    eta = 1.0 / k 
    
    # The Stobbe Formula factor
    # Use exp/log to avoid overflow/underflow at threshold
    factor = np.exp(-4 * eta * np.arctan(1/eta))
    denominator = 1 - np.exp(-2 * PI * eta)
    
    sigma_au = (2**9 * PI**2 / 3) * ALPHA * (IP_H / omega)**4 * (factor / denominator)
    
    return sigma_au * BOHR_SQ_TO_MB

# ==========================================
# 3. NUMERICAL SOLVER (To Test Against)
# ==========================================
def potential(r):
    """Hydrogen potential V(r) = -1/r"""
    # Small cutoff to avoid division by zero at r=0
    r_safe = np.where(r < 1e-10, 1e-10, r)
    return -1.0 / r_safe

def radial_schrodinger(y, r, E, l):
    """
    Radial SE: d2u/dr2 = [2(V(r) - E) + l(l+1)/r^2] * u
    y = [u, u']
    """
    u, u_prime = y
    
    # Effective potential term
    V_eff = 2 * (potential(r) - E) + l*(l+1)/(r**2)
    
    dudr = u_prime
    du_primedr = V_eff * u
    return [dudr, du_primedr]

def solve_continuum_wavefunction(r_grid, E_k, l=1):
    """
    Solves for the continuum wavefunction at energy E_k.
    Returns the energy-normalized wavefunction u_E(r).
    """
    # Initial conditions near r=0 (u ~ r^(l+1))
    r_start = r_grid[0]
    u0 = r_start**(l+1)
    up0 = (l+1) * r_start**l
    y0 = [u0, up0]
    
    # Solve differential equation
    sol = odeint(radial_schrodinger, y0, r_grid, args=(E_k, l))
    u_raw = sol[:, 0]
    
    # --- NORMALIZATION (Crucial Step) ---
    # Asymptotically, u(r) ~ A * sin(kr - ...).
    # We need to scale it to match energy normalization: sqrt(2/(pi*k)) * sin(...)
    
    k = np.sqrt(2 * E_k)
    
    # Look at the last portion of the grid where V(r) ~ 0
    # We fit the amplitude of the oscillation
    tail_idx = int(len(r_grid) * 0.8)
    u_tail = u_raw[tail_idx:]
    
    # Estimate amplitude A by taking standard deviation or max of tail
    # (Quick heuristic: Amplitude ~ sqrt(2) * RMS)
    amplitude_raw = np.sqrt(2) * np.std(u_tail)
    
    # The target amplitude for energy normalization is sqrt(2 / (pi * k))
    amplitude_target = np.sqrt(2 / (PI * k))
    
    norm_factor = amplitude_target / amplitude_raw
    return u_raw * norm_factor

# ==========================================
# 4. MAIN EXECUTION
# ==========================================

# A. Setup Grid
# Use a dense grid for accuracy
r_max = 100.0
points = 3000
r = np.linspace(1e-4, r_max, points)
dr = r[1] - r[0]

# B. Define Initial State (Analytic 1s)
# u_1s(r) = r * R_1s(r) = 2 * r * exp(-r)
psi_initial = 2.0 * r * np.exp(-r)

# C. Define Energy Range (Photon energy in eV)
# Scan from just above threshold (13.6 eV) to 50 eV
photon_energies_ev = np.linspace(13.7, 50.0, 20)
results_analytic = []
results_numeric = []

print(f"{'Photon (eV)':<15} | {'Analytic (Mb)':<15} | {'Numeric (Mb)':<15} | {'Diff (%)'}")
print("-" * 65)

for hw_ev in photon_energies_ev:
    hw_au = hw_ev / HA_TO_EV
    E_k = hw_au - IP_H # Kinetic energy of electron
    
    # 1. Analytic Check
    sigma_exact = get_analytical_h_1s_cross_section(hw_au)
    results_analytic.append(sigma_exact)
    
    # 2. Numerical Calculation
    # Dipole selection rule: 1s (l=0) -> p-wave (l=1)
    psi_continuum = solve_continuum_wavefunction(r, E_k, l=1)
    
    # Dipole matrix element D = <psi_f | r | psi_i>
    # Note: psi arrays here are u(r) = r*R(r), and dipole op is r.
    # Integral is dr * u_f * r * u_i  (Wait! Careful with definitions)
    # Standard radial integral: Int( R_f * r * R_i * r^2 dr )
    # Since u = rR, this becomes: Int( u_f * r * u_i dr )
    integrand = psi_continuum * r * psi_initial
    dipole_moment = simpson(integrand, x=r)
    
    # Cross section formula: sigma = 4 * pi^2 * alpha * omega * |D|^2
    # (Factor of 1/3 comes from averaging over initial m states, 
    # but for 1s->p, simple formula often includes the factor implicitly.
    # The explicit formula is 4/3 * pi^2 * alpha * omega * |D|^2 for Length form)
    sigma_num_au = (4.0 / 3.0) * PI**2 * ALPHA * hw_au * (dipole_moment**2)
    sigma_num_mb = sigma_num_au * BOHR_SQ_TO_MB
    results_numeric.append(sigma_num_mb)
    
    # Report
    diff = abs(sigma_num_mb - sigma_exact)/sigma_exact * 100
    print(f"{hw_ev:<15.2f} | {sigma_exact:<15.4f} | {sigma_num_mb:<15.4f} | {diff:.2f}%")

# ==========================================
# 5. PLOTTING
# ==========================================
plt.figure(figsize=(8, 6))
plt.plot(photon_energies_ev, results_analytic, label='Exact Analytical (Stobbe)', color='black', linewidth=2)
plt.plot(photon_energies_ev, results_numeric, 'ro', label='Numerical Solver', markersize=6, alpha=0.8)

plt.title('Hydrogen Photoionization Cross-Section Validation')
plt.xlabel('Photon Energy (eV)')
plt.ylabel('Cross Section (Mb)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()