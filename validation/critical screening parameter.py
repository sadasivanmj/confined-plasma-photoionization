import numpy as np
from tabulate import tabulate

from src.bound import solve_bound_state

# ============================================================
# GLOBAL NUMERICAL SETTINGS
# ============================================================

XI = 0.0               # Explicitly NO spin–orbit
R_MAX = 400.0          # Large box for near-threshold states
MU_MIN = 1e-4
MU_MAX = 10.0
TOL = 1e-6
MAX_BISECT = 80

# ============================================================
# REFERENCE VALUES (From Image)
# ============================================================
# Format: {n: {l: critical_screening_length_delta}}
# We will convert these to mu (1/delta) during printing.
REF_LENGTHS = {
    1: {0: 0.839907},
    2: {0: 3.222559, 1: 4.540956},
    3: {0: 7.171737, 1: 8.872221, 2: 10.947492},
    4: {0: 12.686441, 1: 14.730720, 2: 17.210209, 3: 20.067784},
    5: {0: 19.770154, 1: 22.130652, 2: 24.984803, 3: 28.257063, 4: 31.904492},
    6: {0: 28.427266, 1: 31.080167, 2: 34.285790, 3: 37.949735, 4: 42.018401, 5: 46.458584}
}

# ============================================================
# GENERIC CRITICAL MU FINDER
# ============================================================

def find_critical_mu(species, l, n_r, depth=None):
    """
    Finds μ_c such that bound-state energy crosses E = 0
    Returns μ_c or None if state never ionizes
    """

    # --- Check existence at very weak screening ---
    try:
        _, _, E0 = solve_bound_state(
            species=species,
            l=l,
            j=l + 0.5,
            radial_index=n_r,
            xi=XI,
            mu=MU_MIN,
            depth=depth,
            r_max=R_MAX,
        )
    except Exception:
        return None

    if E0 >= 0:
        return None # Already unbound at minimal screening

    mu_low = MU_MIN
    mu_high = MU_MAX

    # --- Ensure unbinding occurs ---
    unbound_found = False
    for _ in range(30):
        try:
            _, _, E = solve_bound_state(
                species=species,
                l=l,
                j=l + 0.5,
                radial_index=n_r,
                xi=XI,
                mu=mu_high,
                depth=depth,
                r_max=R_MAX,
            )
            if E >= 0:
                unbound_found = True
                break
            mu_high *= 1.5
        except Exception:
            # If calculation fails (e.g. cannot find bound state), assume unbound
            unbound_found = True
            break

    if not unbound_found:
        return None

    # --- Bisection ---
    for _ in range(MAX_BISECT):
        mu_mid = 0.5 * (mu_low + mu_high)
        try:
            _, _, E = solve_bound_state(
                species=species,
                l=l,
                j=l + 0.5,
                radial_index=n_r,
                xi=XI,
                mu=mu_mid,
                depth=depth,
                r_max=R_MAX,
            )
        except Exception:
            # Treat solver failure near threshold as unbound/continuum
            mu_high = mu_mid
            continue

        if E < 0:
            mu_low = mu_mid
        else:
            mu_high = mu_mid

        if abs(mu_high - mu_low) < TOL:
            break

    return 0.5 * (mu_low + mu_high)

# ============================================================
# 1. HYDROGEN VALIDATION TABLE (Compare with Refs)
# ============================================================

def hydrogen_table():
    SPECIES = "H"
    Z = 1.0
    N_MAX = 6
    L_MAX = 5

    table = []
    # Header format
    headers = ["n \\ l"] + [f"l={l}" for l in range(L_MAX + 1)]

    print(f"\nComputing Critical Screening Parameters for Free {SPECIES}...")
    print("Format: μ_calc (Len_calc) [μ_ref (Len_ref)]\n")

    for n in range(1, N_MAX + 1):
        row = [str(n)]
        for l in range(L_MAX + 1):
            n_r = n - l - 1
            if n_r < 0:
                row.append("—")
                continue

            # Calculate our value
            mu_c = find_critical_mu(SPECIES, l, n_r, depth=None)
            
            if mu_c is None:
                cell_str = "No Ioniz."
            else:
                len_c = 1.0 / mu_c
                # Format calculated part
                calc_str = f"{mu_c:.5f} ({len_c:.3f})"
                
                # Fetch reference if available
                if n in REF_LENGTHS and l in REF_LENGTHS[n]:
                    ref_len = REF_LENGTHS[n][l]
                    ref_mu = 1.0 / ref_len
                    ref_str = f"[{ref_mu:.5f} ({ref_len:.3f})]"
                    cell_str = f"{calc_str}\n{ref_str}"
                else:
                    cell_str = calc_str

            row.append(cell_str)
        table.append(row)

    print("\nFREE HYDROGEN RESULTS")
    print(tabulate(table, headers=headers, tablefmt="grid"))

# ============================================================
# 2. CONFINED HYDROGEN TABLE (Depth = 0.3)
# ============================================================

def confined_hydrogen_table():
    SPECIES = "H"
    DEPTH = 0.30
    N_MAX = 4
    L_MAX = 3

    table = []
    headers = ["n \\ l"] + [f"l={l}" for l in range(L_MAX + 1)]

    print(f"\nComputing Critical Screening Parameters for Confined {SPECIES} (Depth={DEPTH})...")
    print("Format: μ_calc (Len_calc)\n")

    for n in range(1, N_MAX + 1):
        row = [str(n)]
        for l in range(L_MAX + 1):
            n_r = n - l - 1
            if n_r < 0:
                row.append("—")
                continue

            # Calculate confined value
            mu_c = find_critical_mu(SPECIES, l, n_r, depth=DEPTH)
            
            if mu_c is None:
                row.append("No Ioniz.")
            else:
                len_c = 1.0 / mu_c
                row.append(f"{mu_c:.5f} ({len_c:.3f})")
        table.append(row)

    print(f"\nCONFINED HYDROGEN RESULTS (Depth={DEPTH})")
    print(tabulate(table, headers=headers, tablefmt="grid"))

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    hydrogen_table()
    confined_hydrogen_table()