import numpy as np
import matplotlib.pyplot as plt
from src.normalization import energy_normalize_continuum
from src.continuum import solve_continuum_raw

def test_normalization():
    print("="*60)
    print("NORMALIZATION MODULE VALIDATION")
    print("="*60)

    # -------------------------------------------------------------------------
    # TEST 1: SCREENED POTENTIAL (Plane Wave Limit)
    # -------------------------------------------------------------------------
    print("\n[TEST 1] Screened Potential (Yukawa mu=1.0) -> Plane Wave Fit")
    
    E_test = 0.5  # a.u.
    k_theory = np.sqrt(2*E_test)
    l_test = 0
    
    # 1. Solve raw (unnormalized)
    # Using mu=1.0 makes V(r) die off fast -> becomes free particle
    r, u_raw = solve_continuum_raw(E_test, l_test, species="H", mu=1.0, r_max=100.0)
    
    # 2. Normalize
    u_norm, info = energy_normalize_continuum(r, u_raw, E_test, l_test, mu=1.0)
    
    # 3. Verify Amplitude
    # Theory: Asymptotic amplitude = sqrt(2 / (pi * k))
    amp_theory = np.sqrt(2.0 / (np.pi * k_theory))
    
    # Measure amplitude of normalized wave in the tail
    tail_region = u_norm[r > 80]
    amp_sim = (np.max(tail_region) - np.min(tail_region)) / 2.0
    
    err = abs(amp_sim - amp_theory) / amp_theory * 100
    
    print(f"Theory Amplitude : {amp_theory:.6f}")
    print(f"Simulated Amp    : {amp_sim:.6f}")
    print(f"Method Used      : {info['method']}")
    print(f"Error            : {err:.4f}%")
    
    if err < 1.0 and info['method'] == 'plane_wave':
        print("✅ PASS: Plane wave normalization successful.")
    else:
        print("❌ FAIL: Plane wave normalization failed.")

    # -------------------------------------------------------------------------
    # TEST 2: UNSCREENED COULOMB (Coulomb Functions)
    # -------------------------------------------------------------------------
    print("\n[TEST 2] Unscreened Hydrogen (mu=0.0) -> Coulomb Fit (Fortran)")
    
    # 1. Solve raw (unnormalized)
    # mu=0.0 means pure Coulomb tail (-1/r)
    r, u_raw = solve_continuum_raw(E_test, l_test, species="H", mu=0.0, r_max=100.0)
    
    # 2. Normalize
    # This should trigger the _fit_to_coulomb path using coul90lib
    try:
        u_norm, info = energy_normalize_continuum(r, u_raw, E_test, l_test, mu=0.0, Z=1.0)
        
        # 3. Verify Amplitude
        # Even for Coulomb, energy normalization convention sets amplitude to sqrt(2/pi*k)
        # The "distortion" is in the phase, not the asymptotic envelope amplitude.
        tail_region = u_norm[r > 80]
        amp_sim = (np.max(tail_region) - np.min(tail_region)) / 2.0
        
        err = abs(amp_sim - amp_theory) / amp_theory * 100
        
        print(f"Theory Amplitude : {amp_theory:.6f}")
        print(f"Simulated Amp    : {amp_sim:.6f}")
        print(f"Method Used      : {info['method']}")
        print(f"Error            : {err:.4f}%")
        
        if err < 1.0 and info['method'] == 'coulomb_fortran':
            print("✅ PASS: Coulomb normalization successful.")
        else:
            print("❌ FAIL: Coulomb normalization failed.")
            
    except Exception as e:
        print(f"❌ CRITICAL FAIL: {e}")
        print("Did you compile the Fortran module?")

    # -------------------------------------------------------------------------
    # VISUAL CHECK
    # -------------------------------------------------------------------------
    plt.figure(figsize=(10, 6))
    plt.plot(r, u_norm, label=f'Normalized H(E={E_test} au)')
    plt.axhline(amp_theory, color='r', linestyle='--', alpha=0.5, label='Theory Amp (+)')
    plt.axhline(-amp_theory, color='r', linestyle='--', alpha=0.5, label='Theory Amp (-)')
    plt.title("Visual Check: Normalized Continuum Wavefunction")
    plt.xlabel("r (a.u.)")
    plt.ylabel("u(r)")
    plt.xlim(0, 100)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

if __name__ == "__main__":
    test_normalization()