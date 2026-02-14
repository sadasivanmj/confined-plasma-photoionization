import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.bound import solve_bound_state

# ------------------------------------------------------------
# IOP MASTER STYLE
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

sns.set_context("paper", rc={"lines.linewidth": 1.5}) # Slightly thinner lines to accommodate markers
sns.set_style("ticks", {
    "axes.linewidth": 1.2, 
    "xtick.direction": "in", 
    "ytick.direction": "in",
    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "xtick.minor.size": 3,
    "ytick.minor.size": 3,
})

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------
colors = sns.color_palette("colorblind")
COLORS = {
    "free": "black",
    0.30: colors[0],  # blue
    0.46: colors[1],  # orange
    0.56: colors[2],  # green
}

SPECIES = "H"
XI = 0.0
R_MAX = 80.0
R_PLOT_MAX = 15.0
MU_VALUES = np.linspace(0.0, 1.0, 30)

# ------------------------------------------------------------
# FIGURE LAYOUT
# ------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(
    1, 2,
    figsize=(5.9, 2.8),
    dpi=300
)

# ============================================================
# PANEL (a): WAVEFUNCTIONS
# ============================================================

# 1. Free H
r, u, _ = solve_bound_state(SPECIES, l=0, j=0.5, radial_index=0, 
                            xi=XI, depth=None, mu=0.0, r_max=R_MAX)
ax1.plot(r, u, lw=1.5, color=COLORS["free"], label="Free H")

# 2. GASW Baselines (μ = 0)
# We plot these with distinct linestyles
for depth, ls in [(0.30, "--"), (0.56, ":")]:
    r, u, _ = solve_bound_state(SPECIES, l=0, j=0.5, radial_index=0, 
                                xi=XI, depth=depth, mu=0.0, r_max=R_MAX)
    
    # UPDATE: Added ", \mu=0" to the label
    label = r"$V_{\mathrm{GASW}}(r_c) = " + f"{depth:.2f}" + r", \mu=0$"
    ax1.plot(r, u, lw=1.5, ls=ls, color=COLORS[depth], label=label)

# 3. Plasma Case (μ = 0.50)
r, u, _ = solve_bound_state(SPECIES, l=0, j=0.5, radial_index=0, 
                            xi=XI, depth=0.30, mu=0.50, r_max=R_MAX)

ax1.plot(r, u, lw=2.0, ls="-", color=COLORS[0.30], 
         label=r"$V_{\mathrm{GASW}}(r_c) = 0.30, \mu=0.5$")

ax1.set_xlim(0, R_PLOT_MAX)
ax1.set_ylim(0, 0.79) 
ax1.set_xlabel(r"$r$ (a.u.)")
ax1.set_ylabel(r"Radial Wavefunction $u_{1s}(r)$")

ax1.text(0.90, 0.90, r"\textbf{(a)}", transform=ax1.transAxes)
ax1.legend(loc="upper right", frameon=False, handlelength=2.5)

# ============================================================
# PANEL (b): LOCALIZATION
# ============================================================

# Define configurations: (Depth, LineStyle, Marker)
# Circle ('o'), Triangle ('^'), Star ('*')
configs = [
    (0.30, "-", "o"), 
    (0.46, "--", "^"), 
    (0.56, ":", "*")
]

for depth, ls, marker in configs:
    r_mean = []
    for mu in MU_VALUES:
        r, u, _ = solve_bound_state(SPECIES, l=0, j=0.5, radial_index=0, 
                                    xi=XI, depth=depth, mu=mu, r_max=R_MAX)
        prob = u**2
        r_mean.append(np.trapz(r * prob, r) / np.trapz(prob, r))

    label = f"{depth:.2f}" 
    
    # UPDATE: Added marker, markersize (ms), and markevery
    # markevery=4 prevents the symbols from overcrowding the line
    ax2.plot(MU_VALUES, r_mean, 
             lw=1.5, 
             ls=ls, 
             marker=marker, 
             ms=5,              # Marker size
             markevery=4,       # Draw symbol every 4th point
             color=COLORS[depth], 
             label=label)

ax2.set_xlabel(r"$\mu$ (a.u.)")
ax2.set_ylabel(r"Expectation Value $\langle r \rangle$ (a.u.)")

ax2.text(0.05, 0.90, r"\textbf{(b)}", transform=ax2.transAxes)

# Consolidated Legend
ax2.legend(
    title=r"$V_{\mathrm{GASW}}(r_c)$ (a.u.)",
    loc="lower right", 
    frameon=False,
    handlelength=2.5
)

# ------------------------------------------------------------
# FINAL POLISH
# ------------------------------------------------------------
for ax in (ax1, ax2):
    ax.minorticks_on()
    ax.grid(False)

plt.tight_layout(pad=0.5)
plt.savefig("Figure_2_IOP_Compliant_Symbols.pdf", bbox_inches="tight")
plt.show()