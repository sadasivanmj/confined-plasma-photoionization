# validate_qi_2.py
import numpy as np
import pandas as pd

from src.bound import solve_bound_state
from src.dipole import single_energy_cross_section

# ============================================================
# Constants
# ============================================================

ALPHA_FS = 1 / 137.035999084
A0_CM = 0.529177e-8
AU_TO_1E16_CM2 = (A0_CM ** 2) * 1e16

# ============================================================
# Qi et al. reference table
# ============================================================

qi_table = {
    5.0: {   # δ = 5 a0
        "omega": [0.338, 0.340, 0.453, 0.455, 1.0, 10.0],
        "sigma_ref": [0.14603, 0.14674, 0.07272, 0.07190, 0.00861, 7.78001e-6],
    },
    20.0: {  # δ = 20 a0
        "omega": [0.453, 0.455, 1.0, 10.0],
        "sigma_ref": [0.08233, 0.08022, 0.00926, 8.18091e-6],
    }
}

# ============================================================
# Validation loop
# ============================================================

rows = []

for delta, data in qi_table.items():

    mu = 1.0 / delta
    print("\n" + "=" * 80)
    print(f"Qi et al. validation: δ = {delta:.1f} a0   (μ = {mu:.5f})")
    print("=" * 80)

    # --------------------------------------------------------
    # Bound state: solve ONCE per μ
    # --------------------------------------------------------
    r_b, u_b, E_b = solve_bound_state(
        species="H",
        l=0,
        radial_index=0,
        mu=mu,
        j=0.5 # Explicitly provided
    )

    Ip = abs(E_b)  # ionization potential
    print(f"H(1s) binding energy: {E_b:.6f} a.u.")

    # --------------------------------------------------------
    # Loop over photon energies
    # --------------------------------------------------------
    for omega, sigma_ref in zip(data["omega"], data["sigma_ref"]):

        E_pe = omega - Ip
        if E_pe <= 0.0:
            sigma_calc = np.nan
        else:
            sigma_au, info = single_energy_cross_section(
                E_pe=E_pe,
                bound_data=(r_b, u_b, E_b),
                species="H",
                l_initial=0,
                j_initial=0.5,
                mu=mu,
                xi=0.0
            )
            # Convert atomic units to 10^-16 cm^2
            sigma_calc = sigma_au * AU_TO_1E16_CM2

        abs_err = sigma_calc - sigma_ref
        rel_err = abs_err / sigma_ref * 100.0

        rows.append({
            "delta (a0)": delta,
            "omega (a.u.)": omega,
            "sigma_ref": sigma_ref,
            "sigma_calc": sigma_calc,
            "abs_error": abs_err,
            "rel_error (%)": rel_err,
        })

        print(
            f"ω={omega:6.3f} | "
            f"Ref={sigma_ref:10.6e} | "
            f"Calc={sigma_calc:10.6e} | "
            f"Err={rel_err:7.2f}%"
        )

# ============================================================
# Summary tables
# ============================================================

df = pd.DataFrame(rows)

print("\n" + "=" * 80)
print("SUMMARY TABLE")
print("=" * 80)
print(df.to_string(index=False))

print("\n" + "=" * 80)
print("ERROR STATISTICS")
print("=" * 80)
print(df.groupby("delta (a0)")["rel_error (%)"].agg(["mean", "max", "min"]))