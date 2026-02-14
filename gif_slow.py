# ============================================================
# ARGON RESONANCE SCAN — DEPTH = 0.0 ONLY
# Adaptive μ sampling + temporal slowdown near resonances
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import imageio.v2 as imageio
from tqdm import tqdm
import multiprocessing as mp
import os

# --- Physics imports ---
from src.bound import solve_bound_state
from src.dipole import single_energy_cross_section
from src.continuum import solve_continuum_raw
from src.delta import coulomb_phase_shift_from_two_points

# ============================================================
# CONFIGURATION
# ============================================================

DEPTH = 0.0
SPECIES = "Ar"
XI = 2.1602e-5

# Resonance μ values (free argon)
RESONANCE_MU = [0.046, 0.065, 0.098, 0.145]

# Energy grid
E_GRID = np.logspace(-4, 0.5, 400)

# Output
FRAME_DIR = "frames_mu_scan"
os.makedirs(FRAME_DIR, exist_ok=True)
GIF_NAME = "argon_resonance_scan_depth_0.0.gif"

# Plot style
sns.set_theme(style="whitegrid", context="talk", font_scale=0.9)
COLORS = sns.color_palette("bright", 3)

# ============================================================
# ADAPTIVE μ GRID (THIS IS THE KEY)
# ============================================================

def build_mu_grid():
    mu_coarse = np.arange(0.0, 0.50, 0.004)

    mu_fine = []
    for mu0 in RESONANCE_MU:
        mu_fine.append(np.arange(mu0 - 0.01, mu0 + 0.01, 0.0005))

    mu_all = np.unique(np.concatenate([mu_coarse] + mu_fine))
    mu_all = mu_all[(mu_all >= 0.0) & (mu_all <= 0.5)]
    return mu_all


# ============================================================
# FRAME DURATION CONTROL (TRUE SLOWDOWN)
# ============================================================

def frame_duration(mu):
    for mu0 in RESONANCE_MU:
        if abs(mu - mu0) < 0.004:
            return 0.12  # slow near resonance
    return 0.04          # normal elsewhere


# ============================================================
# WORKER FUNCTION (MUST BE TOP-LEVEL)
# ============================================================

def calculate_single_frame(args):
    mu, idx = args

    try:
        r_b, u_b, E_b = solve_bound_state(
            species=SPECIES,
            l=1,
            j=1.5,
            radial_index=1,
            mu=mu,
            depth=DEPTH,
            xi=XI
        )
    except Exception:
        return None

    sigma_tot = []
    sigma_d52 = []
    phases = {"s": [], "d3": [], "d5": []}

    Z_CALC = 0.0 if mu > 1e-10 else 1.0

    for E in E_GRID:
        s, det = single_energy_cross_section(
            E_pe=E,
            bound_data=(r_b, u_b, E_b),
            species=SPECIES,
            l_initial=1,
            j_initial=1.5,
            xi=XI,
            mu=mu,
            depth=DEPTH
        )

        sigma_tot.append(s)
        sigma_d52.append(det.get("sigma_l2_j5/2", 0.0))

        for name, l, j in [("s", 0, 0.5), ("d3", 2, 1.5), ("d5", 2, 2.5)]:
            try:
                r, u = solve_continuum_raw(
                    E=E, l=l, j=j,
                    species=SPECIES,
                    xi=XI,
                    mu=mu,
                    depth=DEPTH,
                    r_max=250.0,
                    N=6000
                )
                d = coulomb_phase_shift_from_two_points(
                    r, u, E, l,
                    Z=Z_CALC,
                    mu=mu,
                    idx1=-200,
                    idx2=-5
                )
            except Exception:
                d = np.nan
            phases[name].append(d)

    # unwrap π jumps
    for k in phases:
        x = np.array(phases[k])
        mask = np.isfinite(x)
        if np.any(mask):
            y = x[mask]
            corr = np.zeros_like(y)
            c = 0.0
            for i, d in enumerate(np.diff(y)):
                if d < -2.0:
                    c += np.pi
                elif d > 2.0:
                    c -= np.pi
                corr[i+1] = c
            x[mask] = y + corr
        phases[k] = x

    return {
        "mu": mu,
        "idx": idx,
        "sigma_tot": np.array(sigma_tot),
        "sigma_d52": np.array(sigma_d52),
        "phases": phases
    }


# ============================================================
# PLOTTING
# ============================================================

def render_frame(data):
    mu = data["mu"]
    idx = data["idx"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12), sharex=True)

    ax1.loglog(E_GRID, data["sigma_tot"], color="0.7", lw=6, alpha=0.5)
    ax1.loglog(E_GRID, data["sigma_d52"], color=COLORS[1], lw=2.8)

    ax1.set_ylabel("Cross section (Mb)")
    ax1.set_title(f"Argon resonance scan (depth = 0.0)\nμ = {mu:.4f}")

    for mu0 in RESONANCE_MU:
        if abs(mu - mu0) < 0.002:
            ax1.text(
                0.02, 0.9,
                "Resonant μ",
                transform=ax1.transAxes,
                color="crimson",
                fontsize=14,
                fontweight="bold"
            )

    ax1.set_ylim(1e-4, 50)
    ax1.grid(True)

    ax2.set_xscale("log")
    ax2.plot(E_GRID, data["phases"]["s"], "--", color=COLORS[0], lw=2, label=r"$\epsilon s_{1/2}$")
    ax2.plot(E_GRID, data["phases"]["d3"], ":", color=COLORS[1], lw=2, label=r"$\epsilon d_{3/2}$")
    ax2.plot(E_GRID, data["phases"]["d5"], "-", color=COLORS[2], lw=2.5, label=r"$\epsilon d_{5/2}$")

    ax2.set_ylabel("Phase shift (rad)")
    ax2.set_xlabel("Energy (a.u.)")
    ax2.set_ylim(-2*np.pi, 2*np.pi)
    ax2.legend()
    ax2.grid(True)

    fname = os.path.join(FRAME_DIR, f"frame_{idx:04d}.png")
    plt.tight_layout()
    plt.savefig(fname, dpi=120)
    plt.close()
    return fname


# ============================================================
# MAIN
# ============================================================

def main():
    mu_values = build_mu_grid()
    print(f"Total μ frames: {len(mu_values)}")

    args = [(mu, i) for i, mu in enumerate(mu_values)]

    with mp.Pool(max(1, int(mp.cpu_count() * 0.8))) as pool:
        results = list(tqdm(pool.imap(calculate_single_frame, args), total=len(args)))

    results = [r for r in results if r is not None]
    results.sort(key=lambda x: x["idx"])

    print("Rendering frames...")
    frames = []
    for r in tqdm(results):
        frames.append(render_frame(r))

    print("Creating GIF...")
    with imageio.get_writer(GIF_NAME, mode="I") as writer:
        for r, f in zip(results, frames):
            writer.append_data(
                imageio.imread(f),
                {"duration": frame_duration(r["mu"])}
            )

    print(f"Done → {GIF_NAME}")


if __name__ == "__main__":
    main()
