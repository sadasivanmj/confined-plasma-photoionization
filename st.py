import numpy as np
from scipy.optimize import brentq
import src.bound as bound

def get_binding_energy(delta, species, n, l):
    """
    Returns the binding energy E for a given screening length delta.
    """
    mu = 1.0 / delta
    n_r = n - l - 1  # Radial quantum number
    
    # Grid: High N required to resolve Argon's deep core
    r_max = 500.0 + (n * 50.0) 
    N = 30000 
    
    try:
        # CRITICAL FIX: Passing xi=0.0 prevents the "Spin-orbit requires j" error
        r, u, E = bound.solve_bound_state(
            species=species, 
            l=l, 
            radial_index=n_r,
            mu=mu, 
            r_max=r_max, 
            N=N,
            xi=0.0 
        )
        return E
    except RuntimeError:
        # Solver worked but state is unbound (E >= 0) or doesn't exist
        return 1.0
    except ValueError as e:
        # Catch configuration errors specifically
        print(f"    DEBUG: Config error at delta={delta:.1f}: {e}")
        return 1.0

def find_critical_delta(species, n, l, bracket_min=0.1, bracket_max=200.0):
    label = f"{species} {n}{'spdfgh'[l]}"
    print(f"Scanning {label}...")
    
    # 1. Check Weak Screening Limit (Large Delta -> Should be Bound / Negative Energy)
    E_weak = get_binding_energy(bracket_max, species, n, l)
    if E_weak > 0:
        print(f"  FAIL: State {label} is unbound at delta={bracket_max}.")
        print(f"        (Potential might be too shallow or r_max too small)")
        return None

    # 2. Check Strong Screening Limit (Small Delta -> Should be Unbound / Positive Energy)
    E_strong = get_binding_energy(bracket_min, species, n, l)
    if E_strong < 0:
        print(f"  FAIL: State {label} is still bound at delta={bracket_min}.")
        print(f"        (Need smaller bracket_min)")
        return None
        
    # 3. Find Root
    try:
        delta_c = brentq(
            get_binding_energy, 
            bracket_min, bracket_max, 
            args=(species, n, l), 
            xtol=1e-4
        )
        return delta_c
    except Exception as e:
        print(f"  Error finding root: {e}")
        return None

# --- Main Execution ---
target_states = [
    (4, 0), # 4s
    (3, 2), # 3d
    (4, 3), # 4f
    (5, 0), # 5s
    (5, 2), # 5d
]

print(f"{'State':<6} {'n_r':<4} {'Critical Delta (a.u.)':<25}")
print("-" * 40)

for n, l in target_states:
    state_label = f"{n}{'spdfgh'[l]}"
    n_r = n - l - 1
    
    dc = find_critical_delta("Ar", n, l)
    
    if dc:
        print(f"{state_label:<6} {n_r:<4} {dc:.5f}")
    else:
        print(f"{state_label:<6} {n_r:<4} Not found")