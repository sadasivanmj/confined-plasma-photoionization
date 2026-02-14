import numpy as np
from tqdm import tqdm

from src.bound import solve_bound_state

# ============================================================
# PHYSICAL PARAMETERS — ARGON (CONFINED)
# ============================================================

SPECIES = "Ar"
XI = 2.1602e-5            # SAE spin–orbit
DEPTH = 0.30              # GASW confinement depth

# Allowed dipole channels from 3p
CHANNELS = {
    "s": {"l": 0, "j": 0.5},
    "d": {"l": 2, "j": 1.5},
}

# Higher excited states
RADIAL_INDICES = {
    "s": [0, 1, 2, 3, 4,5,6,7,8,9],       # 3s, 4s, 5s
    "d": [0, 1, 2, 3,4,5,6,7,8,9],       # 3d, 4d, 5d
}

MU_GRID = np.linspace(0.0, 0.15, 31)

R_MAX = 150.0
N_GRID = 14000

# ============================================================
# STORAGE
# ============================================================

results_confined = []

# ============================================================
# SCAN EXCITED STATES
# ============================================================

print("Scanning excited s and d states for confined argon...\n")

for chan, info in CHANNELS.items():
    l = info["l"]
    j = info["j"]

    for n_r in RADIAL_INDICES[chan]:

        energies = []

        for mu in MU_GRID:
            try:
                _, _, E = solve_bound_state(
                    species=SPECIES,
                    l=l,
                    j=j,
                    radial_index=n_r,
                    mu=mu,
                    depth=DEPTH,     # <-- CONFINEMENT HERE
                    xi=XI,
                    r_max=R_MAX,
                    N=N_GRID
                )
                energies.append(E)
            except Exception:
                energies.append(np.nan)

        energies = np.array(energies)

        bound_mask = energies < 0.0

        if not np.any(bound_mask):
            continue

        last_bound_idx = np.where(bound_mask)[0][-1]

        mu_bound = MU_GRID[last_bound_idx]
        E_bound = energies[last_bound_idx]

        mu_quasi = (
            MU_GRID[last_bound_idx + 1]
            if last_bound_idx + 1 < len(MU_GRID)
            else None
        )

        results_confined.append({
            "channel": chan,
            "radial_index": n_r,
            "mu_bound": mu_bound,
            "E_bound": E_bound,
            "mu_quasi": mu_quasi,
        })

# ============================================================
# PRINT TABLE-READY OUTPUT
# ============================================================

print("\n=== Plasma-Induced Excited-State Quasi-Bound Channels (Argon, GASW depth = 0.30) ===\n")
print(f"{'Channel':<8} {'n_r':<5} {'μ_bound':<10} {'E(μ_bound)':<14} {'μ_quasi':<10}")
print("-" * 60)

for r in results_confined:
    print(
        f"{r['channel']:<8} "
        f"{r['radial_index']:<5d} "
        f"{r['mu_bound']:<10.3f} "
        f"{r['E_bound']:<14.4e} "
        f"{str(r['mu_quasi']):<10}"
    )
