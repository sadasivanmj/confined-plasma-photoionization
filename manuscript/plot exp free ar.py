import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

# ---------- constants ----------
EV_TO_AU = 1.0 / 27.211386
MB_TO_AU = 1.0 / 28.00285

# ---------- user inputs ----------
THEORY_CSV = "argon_mu_0.00_data_au.csv"    # must contain Energy_au, Sigma_au (a.u.)
EXP_CSV    = "argon_data_marr_and_west.csv" # columns: energy (eV or A or au), sigma (Mb)
TRUE_IP_AU = 0.5790  # if you want to use true Ip (example). Set None if unknown.
ALIGN_MODE = "peak"  # "peak" or "true_ip"  (peak uses exp peak as zero)

# ---------- helpers ----------
def load_theory(csv):
    df = pd.read_csv(csv)
    E_th = df["Energy_au"].values
    sigma_th = df["Sigma_Total_au"].values   # a0^2 units
    # Remove non-physical points if any
    mask = (E_th >= 0) & (sigma_th >= 0)
    return E_th[mask], sigma_th[mask]

def load_experiment(csv):
    df = pd.read_csv(csv)
    # auto-detect columns
    col_sigma = next(c for c in df.columns if "Mb" in c or "sigma" in c.lower())
    col_energy = next(c for c in df.columns if c != col_sigma)
    X_raw = df[col_energy].values
    Y_raw = df[col_sigma].values

    # detect units for X_raw
    if np.mean(X_raw) > 100:
        # assume wavelengths in Angstroms
        omega_exp_au = (12398.42 / X_raw) * EV_TO_AU
    elif np.mean(X_raw) > 10:
        # assume eV
        omega_exp_au = X_raw * EV_TO_AU
    else:
        # assume already a.u.
        omega_exp_au = X_raw

    # sigma: assume Mb if values > 1
    sigma_exp_au = Y_raw * MB_TO_AU
    return omega_exp_au, sigma_exp_au

# ---------- load ----------
E_th, sigma_th = load_theory(THEORY_CSV)
omega_exp, sigma_exp = load_experiment(EXP_CSV)

# ---------- choose energy zero ----------
if ALIGN_MODE == "peak":
    # experimental photon energy at maximum sigma
    peak_idx = np.nanargmax(sigma_exp)
    IP_exp_au = omega_exp[peak_idx]
    print("Using experimental peak as zero:", IP_exp_au, "a.u.")
elif ALIGN_MODE == "true_ip":
    if TRUE_IP_AU is None:
        raise ValueError("TRUE_IP_AU must be set for ALIGN_MODE='true_ip'")
    IP_exp_au = TRUE_IP_AU
    print("Using true IP as zero:", IP_exp_au, "a.u.")
else:
    raise ValueError("ALIGN_MODE must be 'peak' or 'true_ip'")

# photoelectron energies (a.u.)
E_exp_pe = omega_exp - IP_exp_au

# keep only physical positive PE
mask = E_exp_pe >= 0.0
E_exp_pe = E_exp_pe[mask]
sigma_exp = sigma_exp[mask]

# ---------- interpolation: put experiment onto theory grid or vice versa ----------
# choose a comparison grid (use theory grid, restricted to the experiment range)
E_min = max(E_th.min(), E_exp_pe.min())
E_max = min(E_th.max(), E_exp_pe.max())
comp_mask = (E_th >= E_min) & (E_th <= E_max)
E_comp = E_th[comp_mask]
sigma_th_comp = sigma_th[comp_mask]

# interpolate experiment onto E_comp
interp_exp = interp1d(E_exp_pe, sigma_exp, bounds_error=False, fill_value=np.nan)
sigma_exp_on_th = interp_exp(E_comp)

# drop nan points
valid = ~np.isnan(sigma_exp_on_th)
E_comp = E_comp[valid]
sigma_th_comp = sigma_th_comp[valid]
sigma_exp_on_th = sigma_exp_on_th[valid]

# ---------- least-squares scaling ----------
s = np.sum(sigma_th_comp * sigma_exp_on_th) / np.sum(sigma_exp_on_th**2)
sigma_exp_scaled = s * sigma_exp_on_th
print("Least-squares scale factor s =", s)

# ---------- metrics ----------
# assume 5% fractional error if none provided
sigma_err = 0.05 * sigma_exp_on_th
dof = max(1, len(E_comp) - 1)
chi2_red = np.sum(((sigma_th_comp - sigma_exp_scaled) / sigma_err)**2) / dof
print("Reduced chi-square (approx):", chi2_red)

# ---------- plotting ----------
plt.figure(figsize=(7,5))
plt.plot(E_th, sigma_th, lw=2, color='k', label='Theory (a.u.)')
plt.scatter(E_exp_pe, sigma_exp, color='C1', edgecolor='k', label='Experiment (a.u.)', zorder=3)
# plot scaled experiment on comparison energy grid
plt.plot(E_comp, sigma_exp_scaled, linestyle='--', color='C1', label=f'Exp (scaled by {s:.3f})')

plt.xlim(0.0, 2.0)
plt.ylim(0.0, 10.0)
plt.xlabel('Photoelectron energy (a.u.)')
plt.ylabel('Cross section')
plt.legend()
plt.grid(alpha=0.25)
plt.title('Theory vs Experiment (photoelectron energy, a.u.)')
plt.show()


