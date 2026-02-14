# validate.py
import numpy as np
np.seterr(under='ignore')
import matplotlib.pyplot as plt
from tqdm import tqdm

# Ensure these modules are available in your src directory
from src.bound import solve_bound_state
from src.dipole import single_energy_cross_section, dipole_matrix_element
from src.continuum import solve_continuum_raw
from src.normalization import energy_normalize_continuum

# =============================================================================
# 1. ANALYTIC HYDROGEN CROSS SECTION
# =============================================================================
def sigma_hydrogen_analytical(omega):
    I_H = 0.5
    if omega <= I_H:
        return 0.0

    E_pe = omega - I_H
    if E_pe < 1e-6:
        return 0.22495

    k = np.sqrt(2 * E_pe)
    eta = 1.0 / k
    alpha = 1.0 / 137.035999

    prefactor = (256.0 * np.pi**2 * alpha) / 3.0
    term1 = (I_H**3) / (omega**4)

    arccot_eta = np.arctan(1.0 / eta)
    num = np.exp(-4.0 * eta * arccot_eta)
    den = 1.0 - np.exp(-2.0 * np.pi * eta)

    return prefactor * term1 * (num / den)

# =============================================================================
# 2. HYDROGEN FREE-SPACE VALIDATION
# =============================================================================
def validate_hydrogen_free():
    print("\n=== Hydrogen free-space validation ===")

    r_b, u_b, E_b = solve_bound_state(
        species="H", l=0, j=0.5, radial_index=0, depth=0.0
    )
    print(f"H(1s) energy: {E_b:.8f} a.u. (exact -0.5)")

    omega_grid = np.linspace(0.501, 2.0, 60)
    sigma_num, sigma_ana = [], []

    for omega in tqdm(omega_grid, desc="H(1s) Loop"):
        E_pe = omega - abs(E_b)

        sig, _ = single_energy_cross_section(
            E_pe=E_pe,
            bound_data=(r_b, u_b, E_b),
            species="H",
            l_initial=0,
            j_initial=0.5,
            xi=0.0,
            depth=0.0,
        )
        sigma_num.append(sig)
        sigma_ana.append(sigma_hydrogen_analytical(omega))

    sigma_num = np.array(sigma_num)
    sigma_ana = np.array(sigma_ana)

    avg_err = np.mean(np.abs(sigma_num - sigma_ana) / sigma_ana) * 100
    print(f"Average relative error: {avg_err:.2f}%")

    plt.figure(figsize=(8, 6))
    plt.plot(omega_grid, sigma_ana, "k-", lw=2, label="Analytical")
    plt.plot(omega_grid, sigma_num, "ro", label="Numerical")
    plt.legend()
    plt.xlabel("Photon energy (a.u.)")
    plt.ylabel("Cross section (Mb)")
    plt.title("Hydrogen 1s Photoionization Validation")
    plt.grid(True, alpha=0.3)
    plt.show()

# =============================================================================
# 3. CONFINED HYDROGEN THRESHOLD VALIDATION
# =============================================================================
def validate_hydrogen_confined():
    print("\n=== Confined hydrogen threshold validation ===")

    benchmarks = [
        (0.00, 0.22495),
        (0.30, 0.19131),
        (0.46, 0.22206),
        (0.56, 0.15211),
        (1.03, 0.01204),
    ]

    E_pe = 1e-4

    print(f"{'depth':>6} {'σ(num)':>10} {'σ(ref)':>10} {'Err %':>8}")
    for D, ref in benchmarks:
        r_b, u_b, E_b = solve_bound_state(
            species="H", l=0, j=0.5, radial_index=0, depth=D
        )

        sig, _ = single_energy_cross_section(
            E_pe=E_pe,
            bound_data=(r_b, u_b, E_b),
            species="H",
            l_initial=0,
            j_initial=0.5,
            xi=0.0,
            depth=D,
        )

        err = abs(sig - ref) / ref * 100
        print(f"{D:6.2f} {sig:10.5f} {ref:10.5f} {err:8.2f}")

# =============================================================================
# 4. ARGON COOPER MINIMUM VALIDATION
# =============================================================================
def validate_argon_cooper():
    print("\n=== Argon Cooper minimum validation ===")

    E_pe_grid = np.linspace(0.80, 1.00, 60)
    xi = 2.1602e-5
    
    # Store results to plot later
    results = {}

    plt.figure(figsize=(10, 6))

    for j_val in (0.5, 1.5):
        print(f"Calculating Ar 3p_{int(2*j_val)}/2 ...")
        
        # Solve bound state for this j
        r_b, u_b, E_b = solve_bound_state(
            species="Ar",
            l=1,
            j=j_val,
            radial_index=1,
            xi=xi,
        )
        
        # Calculate spectrum
        sigma_list = []
        for E in tqdm(E_pe_grid, desc=f"Ar 3p_{int(2*j_val)}/2", leave=False):
            s, _ = single_energy_cross_section(
                E_pe=E,
                bound_data=(r_b, u_b, E_b),
                species="Ar",
                l_initial=1,
                j_initial=j_val,
                xi=xi
            )
            sigma_list.append(s)
        
        sigma = np.array(sigma_list)
        results[j_val] = sigma
        
        idx = np.argmin(sigma)
        print(f" -> Minimum at {E_pe_grid[idx]:.6f} a.u.")
        plt.plot(E_pe_grid, sigma, label=f"3p_{int(2*j_val)}/2")

    # Weighted Average Cross Section (Per Electron)
    # Statistical weights: (2j+1)/6 -> 1/3 for j=1/2, 2/3 for j=3/2.
    sigma_avg = (2.0/6.0)*results[0.5] + (4.0/6.0)*results[1.5]
    
    idx_tot = np.argmin(sigma_avg)
    print(f"Total Average σ minimum at {E_pe_grid[idx_tot]:.6f} a.u.")

    plt.plot(E_pe_grid, sigma_avg, "k", lw=3, label="Weighted Avg σ")
    plt.yscale("log")
    plt.legend()
    plt.xlabel("Photoelectron energy (a.u.)")
    plt.ylabel("Cross section (a.u.)")
    plt.title("Argon Cooper Minimum Check")
    plt.grid(True, alpha=0.3)
    plt.show()

# =============================================================================
# 5. TABLE 2 VALIDATION (FIXED ENERGY, GASW ONLY)
# =============================================================================
def validate_saha_table2_gasw():
    """
    Reproduce Saha et al. Table 2 (GASW values only)
    by evaluating dipole matrix elements at a FIXED energy.
    E = 0.914286 a.u.
    """

    species = "Ar"
    xi = 0.0
    mu = 0.0

    # --- FIXED ENERGY ---
    E_PE = 0.914286

    # Depths reported in Table 2
    depths = [0.00, 0.30, 0.56]

    print("=" * 78)
    print("Table 2 validation (GASW only)")
    print("Dipole matrix elements at fixed E = 0.914286 a.u.")
    print("=" * 78)
    print(f"{'Depth':>6}  {'<3p|r|εs>':>14}  {'<3p|r|εd>':>14}")
    print("-" * 78)

    for D in depths:
        # Bound state: Argon 3p (j = 1.5 implicit for non-relativistic, but explicit is good)
        r_b, u_b, E_b = solve_bound_state(
            species=species,
            l=1,
            j=1.5,
            xi=xi,
            depth=D,
            radial_index=1
        )

        # εs channel (l=0)
        r_s, u_raw_s = solve_continuum_raw(
            E=E_PE, l=0, j=0.5, species=species, 
            xi=xi, mu=mu, depth=D
        )
        u_s, _ = energy_normalize_continuum(r_s, u_raw_s, E_PE, ell=0, mu=mu)
        D_s = dipole_matrix_element(r_s, u_s, r_b, u_b)

        # εd channel (l=2)
        r_d, u_raw_d = solve_continuum_raw(
            E=E_PE, l=2, j=1.5, species=species, 
            xi=xi, mu=mu, depth=D
        )
        u_d, _ = energy_normalize_continuum(r_d, u_raw_d, E_PE, ell=2, mu=mu)
        D_d = dipole_matrix_element(r_d, u_d, r_b, u_b)

        print(f"{D:6.2f}  {abs(D_s):14.6f}  {abs(D_d):14.6f}")

    print("=" * 78)

# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    # Run ALL validations
    validate_hydrogen_free()
    validate_hydrogen_confined()
    validate_argon_cooper()
    validate_saha_table2_gasw()