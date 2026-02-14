import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from src.bound import solve_bound_state

# ------------------------------------------------------------
# 1. IOP MASTER STYLE
# ------------------------------------------------------------
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 11,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.titlesize": 12,
})

sns.set_context("paper", rc={"lines.linewidth": 1.5})
sns.set_style("ticks", {
    "axes.linewidth": 1.2, 
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.size": 6,   "ytick.major.size": 6,
    "xtick.minor.size": 3,   "ytick.minor.size": 3,
})

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------
SPECIES = "H"
XI = 0.0
DEPTH_CONFINED = 0.30
R_MAX = 200.0

# EXPANDED State List to test "Selective Trapping"
STATES = [
    # n=1
    (0, 0, "1s"), 
    # n=2
    (0, 1, "2s"), (1, 0, "2p"),
    # n=3 (Critical for checking ionization)
    (0, 2, "3s"), (1, 1, "3p"), (2, 0, "3d"),
]

# Color/Style Mapping
COLORS = {"s": "#1f77b4", "p": "#ff7f0e", "d": "#2ca02c"}
LINESTYLES = {"1": "-", "2": "--", "3": ":"} # Style by Quantum Number n

MU_GRID = np.linspace(0.0, 5, 60) # Stop at 1.2 to focus on transition

# ------------------------------------------------------------
# CALCULATION LOGIC
# ------------------------------------------------------------
def get_energy_curve(depth, mu_grid):
    curves = {}
    print(f"Computing energy curves for depth={depth}...")
    
    for l, n_r, label in STATES:
        energies = []
        mus = []
        
        # Determine styling
        orbital = label[-1] # s, p, d
        n_shell = label[0]  # 1, 2, 3
        
        for mu in mu_grid:
            try:
                _, _, E = solve_bound_state(
                    species=SPECIES, l=l, j=l+0.5, radial_index=n_r,
                    xi=XI, depth=depth, mu=mu, r_max=R_MAX
                )
                
                # If unbound, stop tracking
                if E >= 0:
                    # Record one positive point to show the crossing, then stop
                    energies.append(0.01) 
                    mus.append(mu)
                    break
                    
                energies.append(E)
                mus.append(mu)
                
            except Exception:
                break
        
        curves[label] = {
            "mu": np.array(mus),
            "E": np.array(energies),
            "color": COLORS[orbital],
            "ls": LINESTYLES[n_shell]
        }
        
    return curves

# Run calculations
curves_free = get_energy_curve(depth=None, mu_grid=MU_GRID)
curves_confined = get_energy_curve(depth=DEPTH_CONFINED, mu_grid=MU_GRID)

# ------------------------------------------------------------
# PLOTTING
# ------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.9, 3.2), sharey=True, dpi=300, gridspec_kw={"wspace": 0.0})

def plot_panel(ax, curves, title):
    ax.axhline(0, color="gray", lw=0.5, alpha=0.5) # Zero line
    
    for label, data in curves.items():
        # Clean label for legend (only plot if it has data)
        if len(data["E"]) > 0:
            ax.plot(
                data["mu"], data["E"],
                color=data["color"],
                ls=data["ls"],
                label=label
            )

    ax.set_xlabel(r"Screening Parameter $\mu$ (a.u.)")
    ax.set_ylim(-0.6, 0.05)
    ax.set_xlim(0, 5)
    ax.minorticks_on()
    ax.set_title(title, fontsize=11)

# --- Panel (a) ---
plot_panel(ax1, curves_free, r"\textbf{(a)} Free Hydrogen")
ax1.set_ylabel(r"Binding Energy $E$ (a.u.)")

# --- Panel (b) ---
plot_panel(ax2, curves_confined, r"\textbf{(b)} Confined Hydrogen ($V_c=0.3$)")

# --- Custom Unified Legend (Placed at Bottom Center) ---
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], color='black', ls='-', label='$n=1$'),
    Line2D([0], [0], color='black', ls='--', label='$n=2$'),
    Line2D([0], [0], color='black', ls=':', label='$n=3$'),
    Line2D([0], [0], color=COLORS['s'], lw=2, label='$s$-orbitals'),
    Line2D([0], [0], color=COLORS['p'], lw=2, label='$p$-orbitals'),
    Line2D([0], [0], color=COLORS['d'], lw=2, label='$d$-orbitals'),
]

# Put legend below the figure
fig.legend(handles=legend_elements, loc='lower center', 
           bbox_to_anchor=(0.5, -0.05), ncol=6, frameon=False, fontsize=9)

plt.tight_layout()
plt.subplots_adjust(bottom=0.18) # Make room for legend
plt.savefig("fig3_Energy_Levels_Stability.pdf", bbox_inches="tight")
plt.show()