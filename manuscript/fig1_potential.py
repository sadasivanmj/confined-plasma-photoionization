import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.potential import gasw_potential, asw_potential, atomic_sae_potential

# ------------------------------------------------------------
# 1. STYLE SETTINGS (High-Contrast Journal Style)
# ------------------------------------------------------------
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"], # Force the standard LaTeX look
    "font.size": 11,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
})

# We manually override some seaborn defaults to get "crisp" lines
sns.set_context("paper", rc={"lines.linewidth": 2.0})
sns.set_style("ticks", {
    "axes.linewidth": 1.2, 
    "xtick.direction": "in", 
    "ytick.direction": "in",
})

palette = sns.color_palette("colorblind")
r = np.linspace(0.01, 15.0, 2000)
SPECIES = "H"

# Calculate potentials
V_gasw_030 = gasw_potential(r, depth=0.30)
V_asw_154  = asw_potential(r, U=0.30)
V_mu_0  = atomic_sae_potential(r, SPECIES, mu=0.00) + gasw_potential(r, 0.30)  
V_mu_01 = atomic_sae_potential(r, SPECIES, mu=0.10) + gasw_potential(r, 0.30)  
V_mu_02 = atomic_sae_potential(r, SPECIES, mu=0.20) + gasw_potential(r, 0.30)  

# ------------------------------------------------------------
# 2. FIGURE LAYOUT
# ------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(
    1, 2,
    figsize=(5.9, 2.5),  # 5.9 inches width
    sharey=True,
    gridspec_kw={"wspace": 0.0}
)

# ------------------------------------------------------------
# 3. PLOTTING
# ------------------------------------------------------------
# THICKER LINES for professional weight
LINE_WIDTH = 2.0 

# --- PANEL (a) ---
ax1.plot(r, V_gasw_030, lw=LINE_WIDTH, color=palette[0], label="GASW")
ax1.plot(r, V_asw_154, lw=LINE_WIDTH, ls="--", color=palette[1], label="ASW")

ax1.set_xlim(0, 15)
ax1.set_ylim(-0.495, 0.05)
ax1.set_xlabel(r"$r$ (a.u.)")  # Concise label
ax1.set_ylabel(r"Effective Potential (a.u.)")

ax1.text(0.06, 0.80, r"\textbf{(a)}", transform=ax1.transAxes, fontsize=12)
ax1.legend(loc="lower left", frameon=False, handlelength=2.5) 

# CRITICAL FIX: Hide the last tick label (15) on the left panel to avoid collision
ax1.xaxis.get_major_ticks()[-1].label1.set_visible(False)


# --- PANEL (b) ---
ax2.plot(r, V_mu_0, lw=LINE_WIDTH, color=palette[0], label=r"$\mu = 0.00$")
ax2.plot(r, V_mu_01, lw=LINE_WIDTH, ls="--", color=palette[2], label=r"$\mu = 0.10$")
ax2.plot(r, V_mu_02, lw=LINE_WIDTH, ls=":", color=palette[3], label=r"$\mu = 0.20$")

ax2.set_xlim(0, 15)
ax2.set_xlabel(r"$r$ (a.u.)") # Concise label

ax2.text(0.06, 0.80, r"\textbf{(b)}", transform=ax2.transAxes, fontsize=12)
ax2.legend(loc="lower right", frameon=False, handlelength=2.5)

# Clean up y-axis on right panel
ax2.tick_params(axis="y", which="both", left=True, labelleft=False)


# ------------------------------------------------------------
# 4. FINAL POLISH (The "Pro" Touch)
# ------------------------------------------------------------
for ax in (ax1, ax2):
    ax.axhline(0.0, color="black", lw=0.5, alpha=0.5)
    
    # ENABLE MINOR TICKS (The key to looking professional)
    ax.minorticks_on()
    ax.tick_params(which='major', length=6, width=1.2) # Big ticks
    ax.tick_params(which='minor', length=3, width=0.8) # Small ticks

plt.tight_layout(pad=0.5) 
plt.savefig("Figure_1_Professional.pdf", bbox_inches="tight")
plt.show()