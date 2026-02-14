import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import importlib

# Reload libraries to ensure fresh physics
import src.continuum
import src.dipole
import src.bound
import src.delta
importlib.reload(src.continuum)
importlib.reload(src.dipole)
importlib.reload(src.bound)
importlib.reload(src.delta)

from src.bound import solve_bound_state
from src.dipole import single_energy_cross_section
from src.continuum import solve_continuum_raw
from src.delta import coulomb_phase_shift_from_two_points

def run_paper_simulation(mu_val):
    # =============================================================================
    # 1. VISUAL STYLE CONFIGURATION (SEABORN)
    # =============================================================================
    # "Paper" context scales fonts; "whitegrid" is clean for journals.
    sns.set_theme(style="whitegrid", context="talk", font_scale=1.1)
    
    # High contrast colors: Blue, Orange, Green
    colors = sns.color_palette("bright", 3) 
    c_s = colors[0] # Blue
    c_d3 = colors[1] # Orange
    c_d5 = colors[2] # Green

    # =============================================================================
    # 2. PHYSICS CONFIGURATION
    # =============================================================================
    SPECIES = "Ar"
    XI = 2.1602e-5
    DEPTH = 0.00
    MU = 0.098
    filename = f"argon_mu_{MU:.2f}_paper_plot.png"
    
    print(f"\n=== PAPER PLOT RUN: MU = {MU} ===")
    
    # High resolution grid for smooth curves
    E_grid = np.logspace(-4, 0.5, 500) 
    
    # =============================================================================
    # 3. CALCULATIONS
    # =============================================================================
    print("--- Calculating Physics ---")
    
    r_b, u_b, E_b = solve_bound_state(
        species="Ar", l=1, j=1.5, radial_index=1,
        depth=DEPTH, mu=MU, xi=XI
    )
    
    sigma_d32, sigma_d52, sigma_s12, sigma_tot = [], [], [], []
    
    # Helper for robust key extraction
    def get_val(d, key_variations):
        for k in key_variations:
            if k in d: return d[k]
        return 0.0

    for E in tqdm(E_grid, desc="Cross Sections"):
        s_tot, det = single_energy_cross_section(
            E_pe=E, bound_data=(r_b, u_b, E_b), species="Ar",
            l_initial=1, j_initial=1.5, xi=XI, depth=DEPTH, mu=MU
        )
        sigma_d32.append(get_val(det, ["sigma_l2_j3/2", "sigma_l2_j1.5"]))
        sigma_d52.append(get_val(det, ["sigma_l2_j5/2", "sigma_l2_j2.5"]))
        sigma_s12.append(get_val(det, ["sigma_l0_j1/2", "sigma_l0_j0.5"]))
        sigma_tot.append(s_tot)
        
    # Phase Shifts
    channels_ps = [
        (0, 0.5, r"$\epsilon s_{1/2}$", c_s, "--"),   # Dashed Blue
        (2, 1.5, r"$\epsilon d_{3/2}$", c_d3, "--"),   # Dotted Orange
        (2, 2.5, r"$\epsilon d_{5/2}$", c_d5, ":")    # Solid Green
    ]
    ps_data = {label: [] for _, _, label, _, _ in channels_ps}
    
    Z_CALC = 0.0 if MU > 1e-10 else 1.0

    for E in tqdm(E_grid, desc="Phase Shifts"):
        for l, j, label, _, _ in channels_ps:
            try:
                r, u_raw = solve_continuum_raw(
                    E=E, l=l, j=j, species=SPECIES, 
                    xi=XI, depth=DEPTH, mu=MU, r_max=300.0, N=8000
                )
                delta = coulomb_phase_shift_from_two_points(
                    r, u_raw, E, l, Z=Z_CALC, mu=MU, idx1=-200, idx2=-5
                )
            except:
                delta = np.nan
            ps_data[label].append(delta)

    # Unwrap Phase Logic (Pi-jump fix)
    for k in ps_data:
        clean = np.array(ps_data[k])
        mask = np.isfinite(clean)
        if np.any(mask):
            seg = clean[mask]
            diff = np.diff(seg)
            corr = np.zeros_like(seg)
            cum_corr = 0.0
            for i, d in enumerate(diff):
                if d < -2.0: cum_corr += np.pi
                elif d > 2.0: cum_corr -= np.pi
                corr[i+1] = cum_corr
            clean[mask] = seg + corr
        ps_data[k] = clean

    # =============================================================================
    # 4. PLOTTING (PAPER READY)
    # =============================================================================
    # Large Figure Size
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 16), sharex=True)
    
    # --- PANEL 1: CROSS SECTIONS ---
    # Total Cross Section (Thick Shadow)
    ax1.loglog(E_grid, sigma_tot, color='0.6', lw=8, alpha=0.4, label=r"$\sigma_{total}$", zorder=1)
    
    # Partials
    ax1.loglog(E_grid, sigma_d52, color=c_d5, lw=3, label=r"$\epsilon d_{5/2}$", zorder=2)
    ax1.loglog(E_grid, sigma_d32, color=c_d3, lw=3, ls='--', label=r"$\epsilon d_{3/2}$", zorder=3) # Dashed to see overlap
    ax1.loglog(E_grid, sigma_s12, color=c_s,  lw=3, label=r"$\epsilon s_{1/2}$", zorder=4)

    ax1.set_ylabel(r"Cross Section $\sigma$ (Mb)")
    ax1.set_title(f"Argon Photoionization Cross-Section ($\mu={MU}$, Depth={DEPTH})", pad=15, fontweight='bold')
    ax1.legend(loc="upper right", frameon=True, framealpha=1.0, edgecolor='black')
    ax1.grid(True, which="major", alpha=0.5, color='0.8')
    ax1.grid(True, which="minor", alpha=0.2, color='0.9')

    # --- PANEL 2: PHASE SHIFTS ---
    ax2.set_xscale("log")
    
    for _, _, label, color, style in channels_ps:
        # Plot each channel with its specific style
        ax2.plot(E_grid, ps_data[label], color=color, ls=style, lw=3, label=label)

    ax2.set_xlabel("Photoelectron Energy (a.u.)")
    ax2.set_ylabel(r"Phase Shift $\delta$ (radians)")
    ax2.set_title("Scattering Phase Shifts", pad=15, fontweight='bold')
    
    # Legend with opaque background to hide gridlines
    ax2.legend(loc="upper right", frameon=True, framealpha=1.0, edgecolor='black')
    
    # Specific Grid styling
    ax2.grid(True, which="major", alpha=0.5, color='0.8')
    ax2.grid(True, which="minor", alpha=0.2, color='0.9')

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight') # High DPI for paper
    plt.show()
    # --- NEW SNIPPET: FIND RESONANCE PEAK ---
    # Convert list to array for searching
    sigma_arr = np.array(sigma_tot)
    
    # Find the index where sigma is maximum
    idx_max = np.argmax(sigma_arr)
    
    # Retrieve the corresponding Energy
    E_resonance = E_grid[idx_max]
    sigma_max_val = sigma_arr[idx_max]
    
    print(f"\n=== RESONANCE ANALYSIS ===")
    print(f"Maximum Cross-Section: {sigma_max_val:.4f} Mb")
    print(f"Resonance Energy (Photoelectron): {E_resonance:.5f} a.u.")
    print(f"Paper-ready plot saved to: {filename}")

if __name__ == "__main__":
    run_paper_simulation(0.084)