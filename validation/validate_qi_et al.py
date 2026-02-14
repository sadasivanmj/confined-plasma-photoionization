# validate_qi.py
import numpy as np
import matplotlib.pyplot as plt
import time
from math import sqrt

from src.bound import solve_bound_state
from src.dipole import single_energy_cross_section

# try tqdm for progress if available
try:
    from tqdm import tqdm
    _have_tqdm = True
except Exception:
    _have_tqdm = False

A0_CM = 0.529177e-8
AU_TO_1E16_CM2 = (A0_CM ** 2) * 1e16
RY_TO_AU = 0.5

# Parameters from Qi et al. (2009)
deltas = [np.inf, 50.0, 20.0, 12.6, 8.86, 5.0, 4.52, 1.0]
# Note: In Qi et al, these are screening lengths D. 
# Our code uses mu = 1/D. 
# Here we loop over deltas to compute mu.

labels = [
    "no screening",
    r"$\delta=50a_0$",
    r"$\delta=20a_0$",
    r"$\delta=12.6a_0$",
    r"$\delta=8.86a_0$",
    r"$\delta=5a_0$",
    r"$\delta=4.52a_0$",
    r"$\delta=1a_0$",
]

# Energy grid (Qi)
E_Ry_log = np.logspace(-6, 1.2, 320)
E_dense_1 = np.linspace(1.7e-5, 2.0e-5, 60)
E_dense_2 = np.linspace(2.4e-4, 2.8e-4, 60)
E_Ry = np.unique(np.concatenate([E_Ry_log, E_dense_1, E_dense_2]))
E_au = E_Ry * RY_TO_AU

print(f"Energy points per curve: {len(E_Ry)}")

results = {}

for delta, label in zip(deltas, labels):
    if delta == np.inf:
        mu = 0.0
    else:
        mu = 1.0 / delta

    print(f"\nProcessing {label}  (μ = {mu:.4f})")
    t0 = time.time()
    
    # 1. Solve Bound State
    try:
        # H 1s state (l=0, j=0.5 implicit for single electron, but safe to specify)
        r_b, u_b, E_b = solve_bound_state(
            species="H", 
            l=0, 
            radial_index=0, 
            mu=mu,
            j=0.5 # Explicitly provide j
        )
    except Exception as ex:
        print("  Bound solver failed:", ex)
        continue

    if E_b > -1e-6:
        print("  Bound state lost (critical screening)")
        continue

    print(f"  Bound energy: {E_b:.6f} a.u.")

    sigma_vals = np.empty_like(E_au)
    sigma_vals[:] = np.nan

    # 2. Progress Iterator
    iterator = enumerate(E_au)
    if _have_tqdm:
        iterator = enumerate(tqdm(E_au, desc=f"μ={mu:.4f}", leave=False))

    # Diagnostics counters
    method_count = {}

    # 3. Loop over energies
    for i, E in iterator:
        k = np.sqrt(2.0 * E)
        # Heuristic for r_max: ensure we capture oscillations
        r_max = max(300.0, int(40.0 / k) if k > 0 else 3000)
        r_max = min(r_max, 30000) # Cap to prevent memory overflow

        sigma, info = single_energy_cross_section(
            E_pe=E,
            bound_data=(r_b, u_b, E_b),
            species="H",
            l_initial=0,
            j_initial=0.5,
            mu=mu,
            r_max=r_max,
            N=None
        )

        sigma_vals[i] = sigma

        # Track normalization methods
        if isinstance(info, dict):
            # Info is a dict of dicts (one per channel) in the new dipole.py
            # But single_energy_cross_section usually returns details dict
            # Let's inspect the keys
            for key, val in info.items():
                if "norm_info" in key and isinstance(val, dict):
                    m = val.get("method", "unknown")
                    method_count[m] = method_count.get(m, 0) + 1

    # Report diagnostics
    nan_frac = np.isnan(sigma_vals).sum() / len(sigma_vals)
    print(f"  Time: {time.time()-t0:.1f}s  NaN fraction: {nan_frac:.3f}  Norm methods: {method_count}")

    results[label] = sigma_vals * AU_TO_1E16_CM2

# Plot
plt.figure(figsize=(8, 9))
for label, sigma in results.items():
    mask = np.isfinite(sigma) & (sigma > 0.0)
    plt.loglog(E_Ry[mask], sigma[mask], lw=2, label=label)

plt.xlim(1e-6, 20)
plt.ylim(1e-4, 300)
plt.xlabel("Scaled photoelectron energy (Ry)")
plt.ylabel(r"$Z^2 \sigma$ ($10^{-16}$ cm$^2$)")
plt.title("Hydrogen Photoionization in Debye Plasma\nQi et al. (2009) – Fig. 8(a)")
plt.grid(True, which="both", alpha=0.3)
plt.legend(fontsize=9)
plt.tight_layout()
plt.show()