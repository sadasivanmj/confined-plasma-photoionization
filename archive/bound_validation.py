import numpy as np
import matplotlib.pyplot as plt

# --- IMPORTS ---
from src.bound import solve_bound_state
from src.potential import RC, DELTA 

EV_PER_AU = 27.211386245988

def xenon_precision_validation():
    """
    Validates Xenon levels against NIST using high-density matrix solver.
    Focuses on the impact of grid resolution on excited states.
    """
    xi_xe = 2.1602e-5  
    
    # Label: (l, j, radial_index, NIST_energy_eV)
    XENON_LEVELS = {
        "5p1/2": (1, 0.5, 3, -13.4363),
        "5p3/2": (1, 1.5, 3, -12.1298),
        "6s1/2": (0, 0.5, 5, -3.7690),
        "6p3/2": (1, 1.5, 4, -2.3957),
        "5d5/2": (2, 2.5, 2, -2.0540),
    }
    
    print("\n" + "="*90)
    print("XENON BOUND-STATE VALIDATION: Matrix Method Convergence")
    print("="*90)
    print(f"{'Level':<8} {'NIST(eV)':<10} {'N=4k (eV)':<12} {'N=15k (eV)':<12} {'Δ (eV)':<10} {'Status'}")
    print("-" * 90)
    
    for label, (l, j, rad_idx, E_nist) in XENON_LEVELS.items():
        try:
            # 1. Standard Resolution
            _, _, E_4k = solve_bound_state(
                species="Xe", l=l, radial_index=rad_idx, j=j, 
                xi=xi_xe, N=4000
            )
            
            # 2. High Resolution (Converged)
            _, _, E_15k = solve_bound_state(
                species="Xe", l=l, radial_index=rad_idx, j=j, 
                xi=xi_xe, N=15000
            )
            
            E_4k_eV = E_4k * EV_PER_AU
            E_15k_eV = E_15k * EV_PER_AU
            error = E_15k_eV - E_nist
            
            # Status based on proximity to NIST (SAE models usually within 0.5 eV for excited states)
            status = "✔ Good" if abs(error) < 0.5 else "⚠ Shifted"
            
            print(f"{label:<8} {E_nist:<10.4f} {E_4k_eV:<12.5f} {E_15k_eV:<12.5f} {error:<10.4f} {status}")

        except Exception as e:
            print(f"{label:<8} {'FAILED':<10} {str(e)}")

    print("-" * 90)
    print("Note: Δ (Delta) represents the deviation of the converged SAE model from NIST experiment.")


def hydrogen_confinement_precision():
    """
    Validates H(1s) energy under GASW confinement.
    Specifically checks if N=15000 resolves the Free H limit of -0.5 a.u.
    """
    print("\n" + "="*85)
    print("CONFINED HYDROGEN: Matrix Convergence & Wavefunction Evolution")
    print("="*85)
    
    Depths = [0.0, 0.30, 0.56, 1.03]
    colors = plt.cm.plasma(np.linspace(0, 0.8, len(Depths)))
    
    print(f"{'Depth':<6} {'N=4k (a.u.)':<15} {'N=15k (a.u.)':<15} {'Refinement'}")
    print("-" * 70)

    plt.figure(figsize=(10, 6))
    
    for i, D in enumerate(Depths):
        # 1. Low Res
        _, _, E_4k = solve_bound_state(
            species="H", l=0, radial_index=0, j=0.5, Depth=D, N=4000
        )
        
        # 2. High Res
        r, u, E_15k = solve_bound_state(
            species="H", l=0, radial_index=0, j=0.5, Depth=D, N=15000
        )
        
        refinement = E_15k - E_4k
        print(f"{D:<6.2f} {E_4k:<15.8f} {E_15k:<15.8f} {refinement:+.2e}")
        
        lbl = f"Free H" if D==0 else f"D={D}"
        plt.plot(r, u, color=colors[i], label=f"{lbl} (E={E_15k:.5f})", linewidth=2)

    # C60 Cage Markers
    plt.axvline(RC, color='k', linestyle='--', alpha=0.6, label="Cage Center (RC)")
    plt.axvspan(RC - DELTA/2, RC + DELTA/2, color='gray', alpha=0.15, label="C60 Shell")

    plt.title("H(1s) Radial Wavefunction Evolution (N=15000 Matrix Solution)")
    
    plt.xlabel("Radial Distance r (a.u.)")
    plt.ylabel(r"Radial Wavefunction $u(r)$")
    plt.xlim(0, 12)
    plt.ylim(0, 0.8)
    plt.legend(frameon=True, loc='upper right')
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig("hydrogen_bound_validation.png", dpi=200)
    plt.show()

if __name__ == "__main__":
    xenon_precision_validation()
    hydrogen_confinement_precision()