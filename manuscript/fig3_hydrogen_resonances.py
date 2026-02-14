import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.continuum import solve_continuum_raw
from src.delta import coulomb_phase_shift_from_two_points

# ============================================================
# GLOBAL SETTINGS
# ============================================================

SPECIES = "Ar"
XI = 2.1602e-5
DEPTH = 0.0

R_MAX = 300.0
N_GRID = 9000

# μ and E grids
MU_GRID = np.linspace(0.01, 0.39, 40)
E_GRID  = np.logspace(-4, 0.2, 350)

# Phase derivative threshold (≈ π jump)
PHASE_THRESHOLD = 2.5

# Channels to analyze
CHANNELS = {
    "εs1/2": (0, 0.5),
    "εd3/2": (2, 1.5),
    "εd5/2": (2, 2.5),
}

# ============================================================
# PHASE SHIFT δ(E; μ)
# ============================================================

def phase_shift(E, mu, l, j):
    r, u = solve_continuum_raw(
        E=E,
        l=l,
        j=j,
        species=SPECIES,
        xi=XI,
        depth=DEPTH,
        mu=mu,
        r_max=R_MAX,
        N=N_GRID,
    )

    return coulomb_phase_shift_from_two_points(
        r, u, E, l,
        Z=0.0,
        mu=mu,
        idx1=-250,
        idx2=-20,
    )

# ============================================================
# RESONANCE DETECTOR (ENERGY DOMAIN ONLY)
# ============================================================

def detect_resonance_for_mu(mu, l, j):
    delta = np.array([phase_shift(E, mu, l, j) for E in E_GRID])
    delta = np.unwrap(delta)

    # derivative w.r.t log(E) = physically meaningful
    ddelta = np.gradient(delta, np.log(E_GRID))

    idx = np.argmax(np.abs(ddelta))
    peak = np.abs(ddelta[idx])

    if peak > PHASE_THRESHOLD:
        return True, E_GRID[idx], peak
    else:
        return False, None, peak

# ============================================================
# μ–E RESONANCE SWEEP
# ============================================================

results = []

print("\nSweeping μ and detecting true resonances...\n")

for mu in tqdm(MU_GRID):
    for label, (l, j) in CHANNELS.items():
        try:
            has_res, E_res, strength = detect_resonance_for_mu(mu, l, j)
        except Exception:
            continue

        if has_res:
            results.append({
                "mu": mu,
                "E_res": E_res,
                "channel": label,
                "strength": strength
            })

# ============================================================
# SAVE TABLE
# ============================================================

df = pd.DataFrame(results)
print("\nDETECTED TRUE RESONANCES\n")
print(df)

df.to_csv("argon_mu_E_resonances.csv", index=False)

# ============================================================
# ACADEMIC μ–E RESONANCE MAP
# ============================================================

plt.figure(figsize=(7, 5))

markers = {"εs1/2": "o", "εd3/2": "^", "εd5/2": "s"}

for ch in CHANNELS:
    sub = df[df.channel == ch]
    if len(sub) == 0:
        continue

    plt.scatter(
        sub.mu,
        sub.E_res,
        s=30 + 15 * sub.strength,
        marker=markers[ch],
        label=ch,
        alpha=0.9,
        edgecolors="k",
    )

plt.yscale("log")
plt.xlabel(r"Screening parameter $\mu$")
plt.ylabel(r"Resonance energy $E_r$ (a.u.)")
plt.title("Argon (SAE): μ–E Resonance Map")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("argon_mu_E_resonance_map.png", dpi=300)
plt.show()
