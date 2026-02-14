import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# ------------------------------------------------------------
# 1. LOAD DATA ROBUSTLY
# ------------------------------------------------------------
csv_filename = "argon_data_marr_and_west.csv"
if not os.path.exists(csv_filename):
    print(f"Error: {csv_filename} not found.")
    exit()

df = pd.read_csv(csv_filename)
print(f"Detected columns: {df.columns.tolist()}")

# ------------------------------------------------------------
# 2. SMART COLUMN MAPPING
# ------------------------------------------------------------
# Auto-detect Y-axis (Cross Section) by name
col_y = None
for col in df.columns:
    if "Mb" in col or "cross" in col.lower() or "sigma" in col.lower():
        col_y = col
        break

# Fallback: If no label found, assume it's the last column
if col_y is None:
    col_y = df.columns[-1]

# Auto-detect X-axis (Wavelength or Energy)
# We assume it's the FIRST column that isn't the Y-axis
col_x = [c for c in df.columns if c != col_y][0]

print(f"Mapping: X='{col_x}', Y='{col_y}'")

X_raw = df[col_x].values
Y_raw = df[col_y].values

# ------------------------------------------------------------
# 3. UNIT DETECTION & CONVERSION
# ------------------------------------------------------------
mean_x = np.mean(X_raw)

# Threshold logic to distinguish Angstroms vs eV vs a.u.
if mean_x > 100:
    print(f"Detected '{col_x}' as WAVELENGTH (Angstroms). Converting...")
    # E(au) = (12398.42 / lambda) / 27.211
    E_au = (12398.42 / X_raw) / 27.211
elif mean_x > 10:
    print(f"Detected '{col_x}' as ENERGY (eV). Converting...")
    E_au = X_raw / 27.211
else:
    print(f"Detected '{col_x}' as ENERGY (a.u.). No conversion.")
    E_au = X_raw

# ------------------------------------------------------------
# 4. IOP PLOTTING
# ------------------------------------------------------------
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 11,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 12,
})

fig, ax = plt.subplots(figsize=(5.9, 4.0))

ax.errorbar(
    E_au, 
    Y_raw, 
    yerr=Y_raw * 0.05, 
    fmt='s', 
    color='darkred', 
    ecolor='gray', 
    markersize=4,
    elinewidth=1.0,
    capsize=2,
    label=r"Exp. (Marr and West 1976)"
)

# Formatting
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(r"Photoelectron Energy $E$ (a.u.)")
ax.set_ylabel(r"Total Cross Section $\sigma$ (Mb)")

ax.set_xlim(0.5, 5.0)
ax.set_ylim(0.1, 100)
ax.legend(frameon=False, loc="upper right")
ax.minorticks_on()
ax.grid(True, which="major", ls="-", alpha=0.2)
ax.grid(True, which="minor", ls=":", alpha=0.1)

plt.tight_layout()
plt.show()