import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import importlib
from cycler import cycler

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
    # 1. VISUAL STYLE CONFIGURATION (IOP COMPLIANT - REFINED TICKS)
    # =============================================================================
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "font.size": 11,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.grid": False, 
        "figure.dpi": 300,
        "axes.prop_cycle": cycler(color=['#0072B2', '#D55E00', '#009E73']),
        
        # --- REFINED TICK SETTINGS ---
        "xtick.major.size": 3,      # Reduced from default ~3.5-4
        "xtick.major.width": 0.5,   # Thinner
        "xtick.minor.size": 1.5,    # Very small minor ticks
        "xtick.minor.width": 0.4,   # Very thin
        "xtick.minor.visible": True, # Explicitly ON
        
        "ytick.major.size": 3,
        "ytick.major.width": 0.5,
        "ytick.minor.size": 1.5,
        "ytick.minor.width": 0.4,
        "ytick.minor.visible": True
    })
    
    # Colors
    c_s = '#0072B2'   # Blue
    c_d3 = '#D55E00'  # Vermilion/Orange
    c_d5 = '#009E73'  # Bluish Green

    # =============================================================================
    # 2. PHYSICS CONFIGURATION
    # =============================================================================
    SPECIES = "Ar"
    XI = 2.1602e-5
    DEPTH = 0.00
    MU = mu_val
    filename = f"argon_mu_{MU:.3f}_IOP_refined_ticks.pdf"
    
    print(f"\n=== PAPER PLOT RUN: MU = {MU} ===")
    
    # Grid
    E_grid = np.logspace(-4, 0.5, 500) 
    
    # =============================================================================
    # 3. CALCULATIONS
    # =============================================================================
    print("--- Calculating Physics ---")
    
    try:
        r_b, u_b, E_b = solve_bound_state(
            species="Ar", l=1, j=1.5, radial_index=1,
            depth=DEPTH, mu=MU, xi=XI
        )
    except Exception as e:
        print(f"Bound state calculation failed: {e}")
        return
    
    sigma_d32, sigma_d52, sigma_s12, sigma_tot = [], [], [], []
    
    def get_val(d, key_variations):
        for k in key_variations:
            if k in d: return d[k]
        return 0.0

    for E in tqdm(E_grid, desc="Cross Sections"):
        try:
            s_tot, det = single_energy_cross_section(
                E_pe=E, bound_data=(r_b, u_b, E_b), species="Ar",
                l_initial=1, j_initial=1.5, xi=XI, depth=DEPTH, mu=MU
            )
            if isinstance(det, dict):
                 sigma_d32.append(get_val(det, ["sigma_l2_j3/2", "sigma_l2_j1.5", 2]))
                 sigma_d52.append(get_val(det, ["sigma_l2_j5/2", "sigma_l2_j2.5"]))
                 sigma_s12.append(get_val(det, ["sigma_l0_j1/2", "sigma_l0_j0.5", 0]))
            else:
                 sigma_d32.append(0); sigma_d52.append(0); sigma_s12.append(0)
            sigma_tot.append(s_tot)
        except:
            sigma_d32.append(np.nan); sigma_d52.append(np.nan); sigma_s12.append(np.nan); sigma_tot.append(np.nan)
        
    # Phase Shifts
    channels_ps = [
        (0, 0.5, r"$\epsilon s_{1/2}$", c_s, "--"),   
        (2, 1.5, r"$\epsilon d_{3/2}$", c_d3, "--"),   
        (2, 2.5, r"$\epsilon d_{5/2}$", c_d5, ":")     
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
    # 4. PLOTTING (REFINED TICKS, NO CM)
    # =============================================================================
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 6), sharex=True,
                                   gridspec_kw={'height_ratios': [3, 1]})
    
    plt.subplots_adjust(hspace=0)
    
    # --- PANEL 1: CROSS SECTIONS (TOP) ---
    ax1.loglog(E_grid, sigma_tot, color='k', lw=1.5, label=r"Total $\sigma$")
    ax1.loglog(E_grid, sigma_d52, color=c_d5, lw=1.2, ls='-', label=r"$\epsilon d_{5/2}$")
    ax1.loglog(E_grid, sigma_d32, color=c_d3, lw=1.2, ls='--', label=r"$\epsilon d_{3/2}$")
    ax1.loglog(E_grid, sigma_s12, color=c_s,  lw=1.2, ls=':', label=r"$\epsilon s_{1/2}$")

    ax1.set_ylabel(r"Cross Section $\sigma$ (a.u.)")
    
    # NO CM Annotation
    
    # Ticks are already handled by rcParams globally, but we double check minor logic
    ax1.minorticks_on()
    
    ax1.legend(loc="upper right", frameon=False, fontsize=9)
    # ax1.text(0.05, 0.92, fr"(a) $\mu = {MU}$", transform=ax1.transAxes, fontweight='bold')
    
    # --- PANEL 2: PHASE SHIFTS (BOTTOM) ---
    ax2.set_xscale("log") 
    
    for _, _, label, color, style in channels_ps:
        ax2.plot(E_grid, ps_data[label], color=color, ls=style, lw=1.2, label=label)

    ax2.set_xlabel(r"Photoelectron Energy $E_{ph}$ (a.u.)")
    ax2.set_ylabel(r"$\delta$ (rad)")
    
    ax2.minorticks_on()
    
    # Hide bottom labels of top plot
    ax1.tick_params(axis='x', which='both', bottom=False, labelbottom=False) 
    
    ax2.legend(loc="lower left", frameon=False, fontsize=8, ncol=3)

    plt.savefig(filename, bbox_inches='tight')
    print(f"Refined plot saved to: {filename}")
    plt.show()

if __name__ == "__main__":
    for mu in [0.098, 0.15]:
        run_paper_simulation(mu)