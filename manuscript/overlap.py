import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.bound import solve_bound_state
from src.continuum import solve_continuum_raw

# ============================================================
# CONFIGURATION
# ============================================================
SPECIES = "Ar"
L_BOUND, J_BOUND = 1, 1.5   # 3p
L_CONT, J_CONT   = 2, 2.5   # d-wave

# Physics Parameters
MU_OFF = 0.01       # Off-resonance
MU_RES = 0.098    # Critical Screening (Resonance)
E_THRESH = 0.00017     # Threshold

R_MAX = 15.0
N_GRID = 5000
r = np.linspace(1e-4, R_MAX, N_GRID)

# ============================================================
# SOLVER LOGIC
# ============================================================
def get_physics_components(mu, norm_method='tail'):
    """
    Solves bound and continuum states with visualization-friendly normalization.
    norm_method: 'tail' (fix incoming flux) or 'peak' (fix max amplitude)
    """
    # 1. Bound State
    _, u_b, _ = solve_bound_state(SPECIES, l=L_BOUND, j=J_BOUND, radial_index=1, mu=mu, r_max=R_MAX, N=N_GRID)
    u_b = np.interp(r, np.linspace(1e-6, R_MAX, N_GRID), u_b)

    # 2. Continuum State
    _, u_raw = solve_continuum_raw(E_THRESH, l=L_CONT, j=J_CONT, species=SPECIES, mu=mu, r_max=300.0, N=30000)
    u_interp = np.interp(r, np.linspace(1e-4, 300.0, 30000), u_raw)
    
    # --- VISUALIZATION SCALING ---
    if norm_method == 'tail':
        # Normalize so the tail (outside barrier) has amplitude ~0.4
        # Used for Off-Resonance to show the tail exists but core is empty
        tail_region = np.where(np.linspace(1e-4, 300.0, 30000) > 50.0)
        tail_amp = np.max(np.abs(u_raw[tail_region]))
        scale = 0.4 / tail_amp
    else:
        # Normalize so the Global Peak (inside barrier) has amplitude ~1.0
        # Used for Resonance to show the trapped shape fits the bound state
        peak_amp = np.max(np.abs(u_interp))
        scale = 1.0 / peak_amp

    u_c = u_interp * scale

    # 3. Phase Alignment (Flip sign if needed for visual comparison)
    idx_peak = np.argmax(np.abs(u_b))
    if np.sign(u_c[idx_peak]) != np.sign(u_b[idx_peak]):
        u_c *= -1.0

    # 4. Integrand
    integrand = u_b * r * u_c
    
    return u_b, u_c, integrand

# ============================================================
# PLOTTING
# ============================================================
sns.set_theme(style="whitegrid", context="paper", font_scale=1.4)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10), sharex=True)

# --- PANEL 1: OFF-RESONANCE (Normalize by Tail) ---
ub1, uc1, int1 = get_physics_components(MU_OFF, norm_method='tail')

ax1.plot(r, ub1, 'k-', lw=2.5, label=r"Bound $3p$ ($u_i$)")
ax1.plot(r, uc1, '-', color='#D55E00', lw=2, alpha=0.6, label=r"Continuum $\epsilon d$ ($u_f$)")
ax1.fill_between(r, int1, 0, color='gray', alpha=0.1)

ax1.set_title(r"(a) Off-Resonance ($\mu=0.1$): Wave Excluded", loc='left', fontweight='bold')
ax1.set_ylim(-1.2, 1.5)
ax1.text(7, 0.6, "Continuum blocked\nby centrifugal barrier", color='#D55E00', fontsize=12, fontweight='bold')
ax1.legend(loc="upper right", frameon=True, framealpha=1.0)

# --- PANEL 2: RESONANCE (Normalize by Peak) ---
ub2, uc2, int2 = get_physics_components(MU_RES, norm_method='peak')

ax2.plot(r, ub2, 'k-', lw=2.5, label=r"Bound $3p$ ($u_i$)")
ax2.plot(r, uc2, '-', color='#D55E00', lw=2, alpha=0.8, label=r"Continuum $\epsilon d$ ($u_f$)")

# Plot Integrand (Scaled down slightly for visibility)
scale_int = 1.0 / np.max(np.abs(int2)) # Fit integrand to plot
ax2.fill_between(r, int2 * scale_int, 0, color='#E69F00', alpha=0.4, label="Overlap Integrand")

ax2.set_title(rf"(b) Resonance ($\mu \approx \mu_c$): Centrifugal Trapping", loc='left', fontweight='bold')
ax2.set_xlabel("Radial Distance $r$ (a.u.)")
ax2.set_ylim(-1.2, 1.5)
ax2.set_xlim(0, 15)

# Annotation describing