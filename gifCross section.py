import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import imageio.v2 as imageio
from tqdm import tqdm
import multiprocessing
from functools import partial
import os

# --- Import your physics modules ---
# Ensure these are in your python path
from src.bound import solve_bound_state
from src.dipole import single_energy_cross_section
from src.continuum import solve_continuum_raw
from src.delta import coulomb_phase_shift_from_two_points

# =============================================================================
# 1. CONFIGURATION
# =============================================================================
MU_START = 0.0
MU_STOP  = 0.50   # Range where resonance moves most dynamically
MU_STEP  = 0.001  # Very smooth increments

DEPTHS_TO_RUN = [0.00, 0.30]

# Grid Configuration
E_GRID = np.logspace(-4, 0.5, 400) # 400 points is good balance for speed/smoothness

# Visual Style
sns.set_theme(style="whitegrid", context="talk", font_scale=0.9)
COLORS = sns.color_palette("bright", 3) # Blue, Orange, Green

# Output Folders
FRAME_DIR = "gif_frames"
os.makedirs(FRAME_DIR, exist_ok=True)

# =============================================================================
# 2. WORKER FUNCTION (Run in Parallel)
# =============================================================================
def calculate_single_frame(mu, depth):
    """
    Calculates one full physics frame (Cross Sections + Phases) for a given mu/depth.
    Returns a dictionary of results.
    """
    # Constants
    SPECIES = "Ar"
    XI = 2.1602e-5
    
    # 1. Solve Bound State
    try:
        r_b, u_b, E_b = solve_bound_state(
            species=SPECIES, l=1, j=1.5, radial_index=1,
            depth=depth, mu=mu, xi=XI
        )
    except Exception:
        # If bound state disappears (ionization), return empty
        return None

    # 2. Initialize Arrays
    sigma_tot = []
    # Only need total for the main line, but let's grab partials for the d-wave
    sigma_d52 = [] 
    
    phases = {
        "s1/2": [],
        "d3/2": [],
        "d5/2": []
    }

    # Helper for dictionary extraction
    def get_val(d, key_vars):
        for k in key_vars:
            if k in d: return d[k]
        return 0.0

    # 3. Physics Loop (Energy Grid)
    # Z logic for phase shifts
    Z_CALC = 0.0 if mu > 1e-10 else 1.0
    
    for E in E_GRID:
        # --- Cross Section ---
        s, det = single_energy_cross_section(
            E_pe=E, bound_data=(r_b, u_b, E_b), species=SPECIES,
            l_initial=1, j_initial=1.5, xi=XI, depth=depth, mu=mu
        )
        sigma_tot.append(s)
        sigma_d52.append(get_val(det, ["sigma_l2_j5/2", "sigma_l2_j2.5"]))

        # --- Phase Shifts ---
        # Calculate for s1/2 (l=0, j=0.5), d3/2 (l=2, j=1.5), d5/2 (l=2, j=2.5)
        # Note: We do simplified logic here to keep it fast inside the worker
        channel_configs = [
            ("s1/2", 0, 0.5),
            ("d3/2", 2, 1.5),
            ("d5/2", 2, 2.5)
        ]
        
        for name, l, j in channel_configs:
            try:
                r, u_raw = solve_continuum_raw(
                    E=E, l=l, j=j, species=SPECIES,
                    xi=XI, depth=depth, mu=mu, r_max=250.0, N=6000
                )
                delta = coulomb_phase_shift_from_two_points(
                    r, u_raw, E, l, Z=Z_CALC, mu=mu, idx1=-200, idx2=-5
                )
            except:
                delta = np.nan
            phases[name].append(delta)

    # 4. Post-Process Phases (Unwrap Pi-Jumps)
    for k in phases:
        data = np.array(phases[k])
        mask = np.isfinite(data)
        if np.any(mask):
            seg = data[mask]
            diff = np.diff(seg)
            corr = np.zeros_like(seg)
            cum = 0.0
            for i, d in enumerate(diff):
                if d < -2.0: cum += np.pi
                elif d > 2.0: cum -= np.pi
                corr[i+1] = cum
            data[mask] = seg + corr
        phases[k] = data

    return {
        "mu": mu,
        "depth": depth,
        "Eb": E_b,
        "sigma_tot": np.array(sigma_tot),
        "sigma_d52": np.array(sigma_d52),
        "phases": phases
    }

# =============================================================================
# 3. RENDERING FUNCTION
# =============================================================================
def plot_frame(data, frame_idx):
    """
    Generates a PNG file for a single data frame.
    """
    if data is None: return None
    
    mu = data['mu']
    depth = data['depth']
    
    # Setup Figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12), sharex=True)
    
    # --- Plot 1: Cross Sections ---
    # Shadow Total
    ax1.loglog(E_GRID, data['sigma_tot'], color='0.7', lw=6, alpha=0.5, label=r"$\sigma_{total}$", zorder=1)
    # Highlight d5/2 (The Resonance Driver)
    ax1.loglog(E_GRID, data['sigma_d52'], color=COLORS[1], lw=2.5, label=r"$\epsilon d_{5/2}$", zorder=2)
    
    ax1.set_ylabel(r"Cross Section (Mb)")
    ax1.set_title(f"Argon Resonance Scan\nDepth={depth}, $\mu={mu:.3f}$", fontweight='bold')
    ax1.legend(loc="upper right")
    ax1.grid(True, which="both", alpha=0.3)
    
    # Dynamic Limits to keep GIF stable
    ax1.set_ylim(1e-4, 50)
    
    # --- Plot 2: Phase Shifts ---
    ax2.set_xscale("log")
    
    # s1/2 (Blue Dashed)
    ax2.plot(E_GRID, data['phases']['s1/2'], color=COLORS[0], ls="--", lw=2, label=r"$\epsilon s_{1/2}$")
    # d3/2 (Orange Dotted)
    ax2.plot(E_GRID, data['phases']['d3/2'], color=COLORS[1], ls=":", lw=2, label=r"$\epsilon d_{3/2}$")
    # d5/2 (Green Solid)
    ax2.plot(E_GRID, data['phases']['d5/2'], color=COLORS[2], ls="-", lw=2.5, label=r"$\epsilon d_{5/2}$")
    
    ax2.set_ylabel("Phase Shift (rad)")
    ax2.set_xlabel("Energy (a.u.)")
    ax2.set_ylim(-np.pi*2, np.pi*2) # Fixed Y-limit for smoothness
    ax2.legend(loc="upper right")
    ax2.grid(True, which="both", alpha=0.3)
    
    # Save
    fname = os.path.join(FRAME_DIR, f"frame_{depth}_{frame_idx:04d}.png")
    plt.tight_layout()
    plt.savefig(fname, dpi=100)
    plt.close()
    return fname

# =============================================================================
# 4. MAIN PIPELINE
# =============================================================================
def main():
    # Generate Mu List
    mu_values = np.arange(MU_START, MU_STOP, MU_STEP)
    print(f"Total Frames per Depth: {len(mu_values)}")
    
    # Use roughly 80% of available cores
    num_cores = max(1, int(multiprocessing.cpu_count() * 0.8))
    print(f"Spinning up pool with {num_cores} workers...")

    for depth in DEPTHS_TO_RUN:
        print(f"\n=== Processing Depth {depth} ===")
        
        # Prepare arguments for map
        # We need a list of (mu, depth) tuples, but map takes one arg usually.
        # We use partial or a helper.
        
        # 1. PARALLEL CALCULATION
        with multiprocessing.Pool(processes=num_cores) as pool:
            # Create a partial function that freezes 'depth'
            worker = partial(calculate_single_frame, depth=depth)
            
            # Map returns results in order
            results = list(tqdm(pool.imap(worker, mu_values), total=len(mu_values), desc="Calculating Physics"))

        # 2. SERIAL PLOTTING (Matplotlib is not thread-safe)
        # We could use multiprocessing for plotting too, but it often crashes backends.
        # Let's do it sequentially or use a simpler pool for IO if needed. 
        # For safety, let's just loop. It's fast enough.
        print("Rendering Frames...")
        filenames = []
        for i, res in enumerate(tqdm(results, desc="Plotting")):
            if res is not None:
                fname = plot_frame(res, i)
                filenames.append(fname)

        # 3. CREATE GIF
        print("Stitching GIF...")
        gif_name = f"argon_scan_depth_{depth}.gif"
        with imageio.get_writer(gif_name, mode='I', fps=30) as writer:
            for filename in filenames:
                image = imageio.imread(filename)
                writer.append_data(image)
        
        print(f"Done! Saved {gif_name}")
        
        # Optional: Cleanup frames
        # for f in filenames: os.remove(f)

if __name__ == "__main__":
    main()