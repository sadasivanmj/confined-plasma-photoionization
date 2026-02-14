import numpy as np
import warnings

# Try to import the Fortran library if available
try:
    import coul90lib
    _have_coul90 = True
except ImportError:
    coul90lib = None
    _have_coul90 = False

# Configuration
_MIN_TAIL_FRACTION = 0.10
_MIN_K = 1e-8


# -------------------------------------------------------------------------
# Coulomb F/G evaluation (Fortran-backed)
# -------------------------------------------------------------------------
def _coulomb_fg_fortran(ell, eta, rho):
    """
    Wraps the COUL90 Fortran library to calculate F and G functions.
    """
    if not _have_coul90:
        raise RuntimeError("coul90lib is missing. Cannot perform Coulomb fit.")

    ell = int(ell)
    n = len(rho)

    F = np.zeros(n)
    G = np.zeros(n)

    # COUL90 workspace arrays
    fc = np.zeros(101)
    gc = np.zeros(101)
    fcp = np.zeros(101)
    gcp = np.zeros(101)

    # Loop over the radial grid (rho = k*r)
    # Note: coul90 is a scalar function, so we loop.
    for i, x in enumerate(rho):
        if x < 1e-8:
            F[i] = 0.0
            G[i] = 0.0
            continue
            
        # Arguments: X, ETA, XLMIN, LRANGE, FC, GC, FCP, GCP, KFN, IFAIL
        ifail = 0
        res = coul90lib.coul90(x, eta, 0.0, ell, fc, gc, fcp, gcp, 0, ifail)
        
        # Extract the solution for the requested L (index ell)
        F[i] = res[0][ell]
        G[i] = res[1][ell]

    return F, G


# -------------------------------------------------------------------------
# Coulomb fit (Corrected: No DC offset, No sparsification)
# -------------------------------------------------------------------------
def _fit_to_coulomb(r_fit, u_fit, k, ell, Z=1.0):
    """
    Fits u(r) = A * F_l(eta, kr) + B * G_l(eta, kr)
    """
    eta = -Z / k
    rho = k * r_fit

    # Calculate analytical Coulomb functions for the entire tail
    F, G = _coulomb_fg_fortran(ell, eta, rho)

    # Least Squares Fit
    # Model: u = a*F + b*G
    # We do NOT subtract the mean (u0) because wavefunctions oscillate around 0.
    coeffs, _, _, _ = np.linalg.lstsq(
        np.column_stack((F, G)), u_fit, rcond=None
    )

    a, b = coeffs
    amp = np.hypot(a, b)

    if amp < 1e-25:
        raise RuntimeError("Coulomb fit amplitude vanished (numerical zero).")

    # Target Amplitude for Energy Normalization: sqrt(2 / pi / k)
    # Current Amplitude: amp
    norm = np.sqrt(2.0 / (np.pi * k)) / amp

    return float(norm), {
        "method": "coulomb",
        "a": float(a),
        "b": float(b),
        "eta": eta
    }


# -------------------------------------------------------------------------
# Plane-wave fit (Corrected: No DC offset)
# -------------------------------------------------------------------------
def _fit_to_planewave(r_fit, u_fit, k, ell):
    """
    Fits u(r) = A * sin(kr - l*pi/2) + B * cos(kr - l*pi/2)
    Used for Screened Potentials (mu > 0) where V -> 0 asymptotically.
    """
    # Phase offset for angular momentum l
    phase_l = ell * np.pi / 2.0
    arg = k * r_fit - phase_l

    # Basis functions
    S = np.sin(arg)
    C = np.cos(arg)
    
    M = np.column_stack((S, C))

    # Least Squares Fit
    # We do NOT subtract the mean.
    coeffs, _, _, _ = np.linalg.lstsq(M, u_fit, rcond=None)
    
    a, b = coeffs
    amp = np.hypot(a, b)

    if amp < 1e-25:
        raise RuntimeError("Plane-wave fit amplitude vanished.")

    norm = np.sqrt(2.0 / (np.pi * k)) / amp

    return float(norm), {
        "method": "planewave",
        "a": float(a),
        "b": float(b),
    }


# -------------------------------------------------------------------------
# Public API
# -------------------------------------------------------------------------
def energy_normalize_continuum(r, u_raw, E, ell, mu, Z=1.0):
    """
    Calculates the normalization factor for a continuum wavefunction.
    
    Parameters
    ----------
    r : np.ndarray
        Radial grid.
    u_raw : np.ndarray
        Unnormalized wavefunction u(r).
    E : float
        Photoelectron energy (must be > 0).
    ell : int
        Angular momentum quantum number.
    mu : float
        Screening parameter. 
        If mu > 0, assumes short-range potential (fits to Plane Waves).
        If mu = 0, assumes long-range Coulomb (fits to Coulomb Functions).
    Z : float, optional
        Residual charge for Coulomb fit (default 1.0). Ignored if mu > 0.
        
    Returns
    -------
    u_norm : np.ndarray
        Normalized wavefunction.
    info : dict
        Diagnostics about the fit.
    """
    if E <= 0.0:
        raise ValueError(f"Energy must be positive for continuum normalization. Got E={E}")

    k = np.sqrt(max(2.0 * E, _MIN_K))
    N = len(r)

    # --- Dynamic tail selection ---
    # Ensure we fit at least 1 full wavelength, but default to last 10%
    wavelength = 2.0 * np.pi / k
    tail_len_10 = r[-1] - r[int((1.0 - _MIN_TAIL_FRACTION) * N)]

    if tail_len_10 < wavelength:
        # If 10% is too short (low energy), take the last 50%
        i_tail = int(0.5 * N)
    else:
        # Otherwise standard 10%
        i_tail = int((1.0 - _MIN_TAIL_FRACTION) * N)

    r_tail = r[i_tail:]
    u_tail = u_raw[i_tail:]

    # Sanity check: tail must not be numerically dead
    if np.all(np.abs(u_tail) < 1e-14):
        warnings.warn(
            "Continuum tail is numerically zero; normalization unreliable.",
            RuntimeWarning,
        )
        return u_raw, {
            "method": "failed_tail",
            "i_tail": i_tail,
            "k": k,
        }

    try:
        # --- SELECT FIT METHOD BASED ON PHYSICS ---
        if abs(mu) < 1e-10:
            # Pure Coulomb Case (Long Range)
            norm, info = _fit_to_coulomb(r_tail, u_tail, k, ell, Z=Z)
        else:
            # Screened Case (Short Range -> Free Particle)
            norm, info = _fit_to_planewave(r_tail, u_tail, k, ell)

    except Exception as err:
        warnings.warn(
            f"Normalization fit failed ({err}); using RMS fallback.",
            RuntimeWarning,
        )
        # Fallback: RMS normalization (Approximate, assumes sine wave)
        tail_norm = np.sqrt(
            np.trapz(u_tail ** 2, r_tail) / (r_tail[-1] - r_tail[0])
        )
        
        # Target RMS for energy normalized wave is 1/sqrt(pi*k)
        target_rms = 1.0 / np.sqrt(np.pi * k)
        
        norm = target_rms / tail_norm if tail_norm > 0 else 0.0
        info = {"method": "fallback_rms"}

    info.update({
        "i_tail": i_tail,
        "tail_length": r[-1] - r[i_tail],
        "k": k,
    })

    return u_raw * norm, info