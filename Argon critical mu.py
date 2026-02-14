import numpy as np
import traceback
from tabulate import tabulate
from src.bound import solve_bound_state

# ============================================================
# GLOBAL SETTINGS
# ============================================================
XI = 0.0                    # Non-relativistic
R_MAX = 400.0               # Safe box size (prevents grid overflow for high n)
MU_MIN = 1e-4
MU_MAX = 5.0
TOL = 1e-6
MAX_BISECT = 100

# ============================================================
# REFERENCE DATA: Qi Table I (Full n=1 to 6)
# ============================================================
QI_REF = {
    # n=1
    "1s": 0.839907,
    # n=2
    "2s": 3.222559, "2p": 4.540956,
    # n=3
    "3s": 7.171737, "3p": 8.872221, "3d": 10.947492,
    # n=4
    "4s": 12.686441, "4p": 14.730720, "4d": 17.210209, "4f": 20.067784,
    # n=5
    "5s": 19.770154, "5p": 22.130652, "5d": 24.984803, "5f": 28.257063, "5g": 31.904492,
    # n=6
    "6s": 28.427266, "6p": 31.080167, "6d": 34.285790, "6f": 37.949735, "6g": 42.018401, "6h": 46.458584
}

# ============================================================
# DYNAMIC STATE SCANNER (GHOST FILTER)
# ============================================================
def find_physical_radial_index(species, l, j, valence_idx, e_cutoff):
    """
    Scans radial indices n_r = 0..15 at mu=0.
    Returns the 'valence_idx'-th state that has Energy > e_cutoff.
    """
    valid_states = []
    
    # Scan a broad range of radial nodes
    for nr_scan in range(15):
        try:
            _, _, E_scan = solve_bound_state(
                species=species, l=l, j=j, radial_index=nr_scan,
                xi=XI, mu=0.0, depth=None, r_max=R_MAX
            )
            if E_scan > e_cutoff:
                valid_states.append((nr_scan, E_scan))
        except Exception:
            pass 
            
    if valence_idx < len(valid_states):
        return valid_states[valence_idx] # Returns (n_r, E)
    else:
        return None, None

def find_critical_mu(species, l, j, n_r):
    """
    Finds μ_c using strict keyword arguments and error handling.
    """
    # 1. Check existence at MU_MIN
    try:
        _, _, E0 = solve_bound_state(
            species=species, l=l, j=j, radial_index=n_r,
            xi=XI, mu=MU_MIN, depth=None, r_max=R_MAX
        )
    except Exception:
        return None

    if E0 >= 0: return None

    # 2. Find Ionization Bound
    mu_low = MU_MIN
    mu_high = MU_MAX
    ionized = False
    
    for _ in range(30):
        try:
            _, _, E = solve_bound_state(
                species=species, l=l, j=j, radial_index=n_r,
                xi=XI, mu=mu_high, depth=None, r_max=R_MAX
            )
            if E >= 0:
                ionized = True
                break
            mu_high *= 1.5
        except Exception:
            ionized = True
            break
    
    if not ionized: return None

    # 3. Bisection
    for _ in range(MAX_BISECT):
        mu_mid = 0.5 * (mu_low + mu_high)
        try:
            _, _, E = solve_bound_state(
                species=species, l=l, j=j, radial_index=n_r,
                xi=XI, mu=mu_mid, depth=None, r_max=R_MAX
            )
            if E < 0: mu_low = mu_mid
            else: mu_high = mu_mid
        except:
            mu_high = mu_mid
        
        if abs(mu_high - mu_low) < TOL:
            break

    return 0.5 * (mu_low + mu_high)

# ============================================================
# PART 1: HYDROGEN VERIFICATION (FULL n=1 to 6)
# ============================================================
print("\n" + "="*80)
print(" PART 1: HYDROGEN VERIFICATION (n=1 to n=6)")
print(" Comparing calculated δ_c against Qi Table I")
print("="*80 + "\n")

h_table = []
H_CUTOFF = -0.9 
L_MAP = {0:'s', 1:'p', 2:'d', 3:'f', 4:'g', 5:'h'}

# Generate all states n=1..6
H_REQUESTS = []
for n in range(1, 7):
    for l in range(n):
        label = f"{n}{L_MAP[l]}"
        # For H, the valence index is just n - l - 1
        # e.g., 1s (n=1, l=0) -> idx 0
        #       2s (n=2, l=0) -> idx 1
        v_idx = n - l - 1
        H_REQUESTS.append((label, l, 0.5, v_idx))

for label, l, j, v_idx in H_REQUESTS:
    # 1. Filter Check
    n_r_found, E_zero = find_physical_radial_index("H", l, j, v_idx, H_CUTOFF)
    
    if n_r_found is not None:
        mu_c = find_critical_mu("H", l, j, n_r_found)
        
        # Validation Logic
        n_principal = int(label[0])
        nr_theory = n_principal - l - 1
        status = "OK" if n_r_found == nr_theory else "IDX Err"
        
        if mu_c is not None:
            delta_c = 1.0/mu_c
            ref = QI_REF.get(label, 0.0)
            
            # Formatting
            if ref > 0:
                diff = abs(delta_c - ref)
                err = 100 * diff / ref
                err_str = f"{err:.4f}%"
                match_grade = "★★★★★" if err < 0.05 else ("★★★" if err < 0.5 else "★")
            else:
                err_str = "No Ref"
                match_grade = ""

            h_table.append([
                label, 
                f"{E_zero:.4f}", 
                f"{n_r_found}", 
                f"{delta_c:.5f}", 
                f"{ref:.5f}", 
                err_str,
                match_grade
            ])
        else:
            h_table.append([label, f"{E_zero:.4f}", f"{n_r_found}", "FAIL", "-", "-", "-"])
    else:
        h_table.append([label, "—", "—", "—", "—", "—", "—"])

print(tabulate(h_table, headers=["State", "E(μ=0)", "n_r", "Calc δ_c", "Ref δ_c", "% Err", "Grade"], tablefmt="fancy_grid"))

# ============================================================
# PART 2: ARGON VERIFICATION (SAE)
# ============================================================
print("\n" + "="*80)
print(" PART 2: ARGON CRITICAL PARAMETERS (Validated)")
print("="*80 + "\n")

# ============================================================
# UPDATED ARGON REQUEST LIST (Including 6p)
# ============================================================

# Valence Index Mapping for Argon p-states:
# 0 -> 3p (Ground)
# 1 -> 4p
# 2 -> 5p
# 3 -> 6p

AR_REQUESTS = [
    # --- Ground State ---
    ("3p1/2", 1, 0.5, 0), 
    ("3p3/2", 1, 1.5, 0),

    # --- Excited s-states ---
    ("4s1/2", 0, 0.5, 0),  # Index 0 (lowest valid s, ghosts filtered)
    ("5s1/2", 0, 0.5, 1),
    ("6s1/2", 0, 0.5, 2),

    # --- Excited p-states (Added 5p and 6p) ---
    ("4p1/2", 1, 0.5, 1),  # Previously labeled 5p
    ("5p1/2", 1, 0.5, 2),  # New
    ("6p1/2", 1, 0.5, 3),  # New

    # --- Excited d-states ---
    ("3d3/2", 2, 1.5, 0),
    ("4d3/2", 2, 1.5, 1),
    ("5d3/2", 2, 1.5, 2),
    ("6d5/2", 2, 2.5, 3),
]


ar_table = []
AR_CUTOFF = -0.9

for label, l, j, v_idx in AR_REQUESTS:
    n_r_found, E_zero = find_physical_radial_index("Ar", l, j, v_idx, AR_CUTOFF)
    
    if n_r_found is not None:
        mu_c = find_critical_mu("Ar", l, j, n_r_found)
        if mu_c:
            delta_c = 1.0/mu_c
            ar_table.append([label, l, j, n_r_found, f"{E_zero:.4f}", f"{mu_c:.5f}", f"{delta_c:.4f}"])
        else:
            ar_table.append([label, l, j, n_r_found, f"{E_zero:.4f}", "FAIL", "FAIL"])
    else:
        ar_table.append([label, l, j, "-", "-", "-", "-"])

print(tabulate(ar_table, headers=["State", "l", "j", "n_r", "E(μ=0)", "μ_c", "δ_c"], tablefmt="fancy_grid"))