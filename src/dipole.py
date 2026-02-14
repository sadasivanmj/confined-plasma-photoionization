# src/dipole.py
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.integrate import simpson
from typing import Tuple, Dict, List

from src.continuum import solve_continuum_raw
from src.normalization import energy_normalize_continuum

ALPHA_FS = 1.0 / 137.035999084

def allowed_channels(l_initial: int, j_initial: float) -> List[Dict]:
    """
    Determines allowed relativistic dipole channels.
    """
    channels = []
    if l_initial == 0:  # s -> p
        channels.append({"l": 1, "j": 0.5, "weight": 1.0 / 3.0})
        channels.append({"l": 1, "j": 1.5, "weight": 2.0 / 3.0})
    elif l_initial == 1:  # p -> s, d
        w_s = 1.0 / 3.0
        w_d = 2.0 / 3.0
        if abs(j_initial - 1.5) < 1e-8:  # p3/2 -> d3/2, d5/2, s1/2
            # For j=1.5 initial, we split to j=1.5 and j=2.5
            channels.append({"l": 2, "j": 1.5, "weight": 0.1 * w_d})
            channels.append({"l": 2, "j": 2.5, "weight": 0.9 * w_d})
            channels.append({"l": 0, "j": 0.5, "weight": w_s})
        else:  # p1/2 -> d3/2, s1/2
            channels.append({"l": 2, "j": 1.5, "weight": w_d})
            channels.append({"l": 0, "j": 0.5, "weight": w_s})
    else:
        channels.append({"l": l_initial + 1, "j": l_initial + 0.5, "weight": 1.0})
    
    return channels

def dipole_matrix_element(r_c: np.ndarray, u_c: np.ndarray, r_b: np.ndarray, u_b: np.ndarray) -> float:
    # Cubic Spline Interpolation for bound state
    cs_b = CubicSpline(r_b, u_b, bc_type='natural', extrapolate=False)
    u_b_interp = cs_b(r_c)
    u_b_interp = np.nan_to_num(u_b_interp, nan=0.0)
    
    integrand = u_c * r_c * u_b_interp
    D = simpson(integrand, x=r_c)
    return float(D)

def single_energy_cross_section(
    E_pe: float,
    bound_data: Tuple[np.ndarray, np.ndarray, float],
    species: str,
    l_initial: int,
    j_initial: float,
    xi: float = 0.0,
    depth: float = None,
    mu: float = 0.0,
    r_max: float = 300.0,
    N: int = None,
    **kwargs
) -> Tuple[float, Dict]:
    
    if E_pe <= 0.0:
        return 0.0, {}

    r_b, u_b, E_b = bound_data
    # Correct Physics: E_ph is calculated LOCALLY using the specific bound state energy
    E_ph = E_pe + abs(E_b)
    
    # Cross section prefactor
    prefactor = (4.0 * np.pi ** 2 * ALPHA_FS * E_ph) / 3.0

    amp_by_l = {}
    details = {}

    channels = allowed_channels(l_initial, j_initial)

    for ch in channels:
        l_f = ch["l"]
        j_f = ch["j"]
        w = ch["weight"]
        
        # 1. Solve Continuum
        try:
            r_cg, u_raw = solve_continuum_raw(
                E=E_pe, l=l_f, j=j_f, species=species, 
                xi=xi, depth=depth, mu=mu, r_max=r_max, N=N
            )
            # 2. Normalize
            u_c, info = energy_normalize_continuum(r_cg, u_raw, E_pe, ell=l_f, mu=mu)
        except Exception as err:
            details[f"error_l{l_f}_j{j_f}"] = str(err)
            continue

        # 3. Dipole Matrix Element
        D_L = dipole_matrix_element(r_cg, u_c, r_b, u_b)
        
        # --- THE FIX: Calculate Sigma HERE, fully weighted and normalized ---
        # sigma_partial = prefactor * statistical_weight * |D|^2
        sigma_partial = prefactor * w * (abs(D_L) ** 2)
        
        # Store clean, consumable API keys
        # Key format: "sigma_l{L}_j{J}" (e.g., sigma_l2_j1.5)
        details[f"sigma_l{l_f}_j{j_f}"] = float(sigma_partial)
        
        # Also store D_L for pure debugging, but NOT for calculation
        details[f"D_L_l{l_f}_j{j_f}"] = float(D_L)

        # Accumulate total by L (summing partial cross sections directly)
        amp_by_l.setdefault(l_f, 0.0)
        amp_by_l[l_f] += sigma_partial

    # Sum total
    sigma_total = sum(amp_by_l.values())
    
    # Store L-totals
    for l_f, sig_l in amp_by_l.items():
        details[f"sigma_total_l{l_f}"] = float(sig_l)

    return float(sigma_total), details