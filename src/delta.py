import numpy as np
import warnings

# Try to import the Fortran library if available, otherwise handle gracefully
try:
    import coul90lib
    _have_coul90 = True
except ImportError:
    coul90lib = None
    _have_coul90 = False

def coulomb_phase_shift_from_two_points(
    r: np.ndarray,
    u: np.ndarray,
    E: float,
    ell: int,
    Z: float = 1.0,
    mu: float = 0.0,   # <--- ADDED ARGUMENT
    idx1: int = -200,
    idx2: int = -5,
):
    """
    Computes scattering phase shift using the Two-Point Method.
    Automatically handles Pure Coulomb (mu=0) vs Screened (mu>0) asymptotics.

    Parameters
    ----------
    r : radial grid
    u : radial wavefunction
    E : photoelectron energy (a.u.)
    ell : angular momentum l
    Z : residual charge (Z=1.0 for photoionization of neutrals). Only used if mu=0.
    mu : screening parameter. If mu > 0, assumes short-range potential (free particle at infinity).
    idx1, idx2 : array indices for r1 and r2 (must be in asymptotic region)
    """
    if not _have_coul90:
        raise RuntimeError("coul90lib is required for this specific Fortran-like calculation.")

    if E <= 0:
        return np.nan

    k = np.sqrt(2.0 * E)
    
    # --- CRITICAL FIX ---
    # Case A: Screened Potential (mu > 0)
    # The potential decays exponentially. At large r, V -> 0.
    # The electron is a "Free Particle". We match to Bessel functions (eta=0).
    if mu > 1e-14:
        eta = 0.0
        
    # Case B: Pure Coulomb (mu = 0)
    # The potential decays as -1/r. At large r, electron still feels the ion.
    # We match to Coulomb functions (eta = -Z/k).
    else:
        eta = -Z / k
    # --------------------

    # 1. Select Asymptotic Points
    # Ensure indices are valid
    if idx1 >= len(r) or idx2 >= len(r):
        raise ValueError(f"Indices {idx1}, {idx2} out of bounds for array size {len(r)}")

    r1 = r[idx1]
    r2 = r[idx2]
    U1 = u[idx1]
    U2 = u[idx2]

    # Check for zeros to avoid division errors
    if abs(U1) < 1e-14 or abs(U2) < 1e-14:
        warnings.warn(f"Wavefunction vanishes at r={r1:.1f} or r={r2:.1f}. Cannot compute phase.")
        return np.nan

    rho1 = k * r1
    rho2 = k * r2

    # 2. Buffers for COUL90
    fc = np.zeros(101)
    gc = np.zeros(101)
    fcp = np.zeros(101)
    gcp = np.zeros(101)

    # 3. Call COUL90 for r1
    # Arguments: X, ETA, XLMIN, LRANGE, FC, GC, FCP, GCP, KFN, IFAIL
    ifail = 0
    res1 = coul90lib.coul90(rho1, eta, 0.0, ell, fc, gc, fcp, gcp, 0, ifail)
    F1 = res1[0][ell]
    G1 = res1[1][ell]

    # 4. Call COUL90 for r2
    res2 = coul90lib.coul90(rho2, eta, 0.0, ell, fc, gc, fcp, gcp, 0, ifail)
    F2 = res2[0][ell]
    G2 = res2[1][ell]

    # 5. The Formula (Matches COUL90_S.FOR)
    # solves: tan(delta) = (K*F1 - F2) / (G2 - K*G1) where K = U2/U1
    Z_ratio = U2 / U1
    
    numerator = (Z_ratio * F1) - F2
    denominator = G2 - (Z_ratio * G1)
    
    if abs(denominator) < 1e-14:
        return np.nan

    tan_delta = numerator / denominator
    delta = np.arctan(tan_delta)

    return delta