import numpy as np
import matplotlib.pyplot as plt
from src.potential import gasw_potential, RC, DELTA, SIGMA

# Saha Fig. 1 parameters
A = -3.59  # Gaussian amplitude
r = np.linspace(0.0, 14.0, 4000)

# --- ASW ---
V_asw = np.zeros_like(r)
mask = (r >= RC - DELTA/2) & (r <= RC + DELTA/2)
V_asw[mask] = -1.50

# --- Gaussian only ---
V_gauss = (A / (np.sqrt(2*np.pi) * SIGMA)) * np.exp(
    -((r - RC)**2) / (2*SIGMA**2)
)

# --- GASW ---
V_gasw = gasw_potential(r, Depth=.15)

# --- Plot ---
plt.figure(figsize=(6, 5))
plt.plot(r, V_asw, 'b--', lw=2, label=r'$V_{\mathrm{ASW}}$')
plt.plot(r, V_gauss, 'k:', lw=2, label='Gaussian shell')
plt.plot(r, V_gasw, 'r', lw=2.5, label=r'$V_{\mathrm{GASW}}$')

plt.axvline(RC, color='k', lw=1)
plt.text(RC+0.1, -0.9, r'$r_c$', fontsize=12)

plt.xlabel("Radial distance $r$ (a.u.)")
plt.ylabel(r"$V_c(r)$ (a.u.)")
plt.xlim(0, 14)
plt.ylim(-1.7, 0.05)

plt.legend(frameon=False)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
