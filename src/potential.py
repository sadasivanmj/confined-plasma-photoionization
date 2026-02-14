import numpy as np
from typing import NamedTuple, Optional

# =============================================================================
# 1. PARAMETERS & CONSTANTS
# =============================================================================

# --- Tong–Lin SAE Parameters ---
class TongLinParams(NamedTuple):
    Z_c: float
    a1: float; a2: float
    a3: float; a4: float
    a5: float; a6: float

SAE_PARAMS = {
    # Hydrogen: Z_c=1, others 0
    "H":  TongLinParams(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    # Argon (Tong & Lin, J. Phys. B 38, 2593)
    "Ar": TongLinParams(1.0, 16.039, 2.007, -25.543, 4.525, 0.961, 0.443),
    # Xenon (Tong & Lin)
    "Xe": TongLinParams(1.0, 54.50584, 4.4941, -92.7753, 7.0344, 8.2042, 0.8308),
}

# --- C60 Geometry (Saha et al.) ---
RC    = 6.7   # Cage radius (a.u.)
DELTA = 2.8   # Shell thickness (a.u.)
SIGMA = 1.70  # Gaussian width parameter (a.u.)


# =============================================================================
# 2. CORE ATOMIC POTENTIALS
# =============================================================================

def atomic_sae_potential(r, species="H", mu=0.0):
    """
    Calculates the Single Active Electron (SAE) model potential.
    V(r) = -Z(r)/r * exp(-mu*r)
    """
    r = np.asarray(r, dtype=float)
    # Avoid division by zero
    r_safe = np.where(r < 1e-12, 1e-12, r)
    
    if species not in SAE_PARAMS:
        raise ValueError(f"Species '{species}' not found in SAE_PARAMS.")

    p = SAE_PARAMS[species]

    # Effective charge Z(r)
    Z = (
        p.Z_c
        + p.a1 * np.exp(-p.a2 * r_safe)
        + p.a3 * r_safe * np.exp(-p.a4 * r_safe)
        + p.a5 * np.exp(-p.a6 * r_safe)
    )

    V = -Z / r_safe
    
    # Optional Yukawa screening (if mu > 0)
    if mu != 0.0:
        V *= np.exp(-mu * r_safe)
        
    return V


def d_atomic_sae_dr(r, species="H"):
    """
    Calculates the radial derivative dV/dr of the atomic potential.
    Used for the Spin-Orbit Coupling term.
    """
    r = np.asarray(r, dtype=float)
    r_safe = np.where(r < 1e-12, 1e-12, r)
    
    if species not in SAE_PARAMS:
        raise ValueError(f"Species '{species}' not found in SAE_PARAMS.")

    p = SAE_PARAMS[species]

    # Pre-calculate exponentials
    e1 = np.exp(-p.a2 * r_safe)
    e2 = np.exp(-p.a4 * r_safe)
    e3 = np.exp(-p.a6 * r_safe)

    # Z(r) and dZ/dr
    Z = p.Z_c + p.a1*e1 + p.a3*r_safe*e2 + p.a5*e3
    
    # Derivative dZ/dr (Chain rule applied to Z equation above)
    dZ = -p.a1*p.a2*e1 + p.a3*e2*(1 - p.a4*r_safe) - p.a5*p.a6*e3

    # V' = (-Z/r)' = -(rZ' - Z)/r^2
    # Note: This returns the gradient. Check sign conventions in your Hamiltonian.
    return -(r_safe*dZ + Z) / r_safe**2


def spin_orbit_potential(r, l, j, xi, species="H"):
    """
    Calculates the Spin-Orbit Coupling potential: V_SO(r).
    V_SO ~ xi * <L.S> * (1/r * dV/dr)
    """
    if l <= 0 or j is None or abs(xi) < 1e-14:
        return np.zeros_like(r)
        
    # Expectation value <L.S>
    # s = 1/2 always for single electron
    ls_factor = 0.5 * (j*(j+1) - l*(l+1) - 0.75)
    
    # The term is usually: (1/2c^2) * (1/r) * (dV/dr) * <L.S>
    # Here 'xi' absorbs the constants (1/2c^2).
    # We clip r to avoid 1/r singularity at origin
    r_safe = np.clip(r, 1e-12, None)
    
    dv_dr = d_atomic_sae_dr(r, species)
    
    # The negative sign is often needed depending on dV/dr sign convention
    # If dV/dr is positive (attractive potential slope), L.S>0 raises energy.
    return -xi * ls_factor * dv_dr / r_safe


# =============================================================================
# 3. CONFINEMENT POTENTIALS (C60)
# =============================================================================

def asw_potential(r, U):
    """
    Annular Square Well (ASW) potential.
    """
    r = np.asarray(r)
    V = np.zeros_like(r)
    
    # Define well region
    r_inner = RC - DELTA/2
    r_outer = RC + DELTA/2
    
    mask = (r >= r_inner) & (r <= r_outer)
    V[mask] = -U
    return V


def gaussian_shell(r, A):
    """
    Gaussian shell potential centered at RC.
    Numerically safe against underflow.
    """
    r = np.asarray(r, dtype=float)

    exponent = -((r - RC)**2) / (2.0 * SIGMA**2)

    # ---- Numerical safety ----
    # exp(-700) ~ 5e-305 → effectively zero in double precision
    exponent = np.clip(exponent, -700.0, 0.0)

    return (
        A / (np.sqrt(2.0 * np.pi) * SIGMA)
        * np.exp(exponent)
    )


def gasw_potential(r, depth):
    """
    Generates the GASW (Gaussian + ASW) potential based on a target Depth.
    
    Implements the Saha et al. ratio where Gaussian Peak = 1.2 * ASW Depth.
    Total Depth at minimum approx = U + 1.2*U = 2.2*U.
    """
    if depth <= 0:
        return np.zeros_like(r)

    NORM_FACTOR = np.sqrt(2 * np.pi) * SIGMA
    
    # 1. Solve for U (ASW depth component)
    # Total_Depth = 2.2 * U
    U = depth / 2.2
    
    # 2. Solve for Gaussian Peak Height
    # The Gaussian well is attractive (negative), so the peak is negative.
    peak_height = -1.2 * U
    
    # 3. Convert Peak Height to Parameter A (Area under curve)
    A = peak_height * NORM_FACTOR
    
    return asw_potential(r, U) + gaussian_shell(r, A)


# =============================================================================
# 4. MASTER EFFECTIVE POTENTIAL
# =============================================================================

def total_effective_potential(
    r, species, l, j=None, xi=0.0, 
    depth=None, mu=0.0
):
    """
    Constructs the full V_eff(r) used in the radial Schrodinger equation.
    
    Components:
    1. Atomic Core (Tong-Lin SAE)
    2. Confinement (GASW)
    3. Spin-Orbit Coupling (Optional)
    
    NOTE: The Centrifugal term l(l+1)/2r^2 is intentionally OMITTED here.
          It is typically added in the solver (bound.py/continuum.py) 
          or explicitly if your solver expects it pre-calculated.
    """
    # 1. Base Atomic Potential
    V = atomic_sae_potential(r, species, mu)
    
    # 2. Confinement Potential (GASW)
    if depth is not None and depth > 0:
        V += gasw_potential(r, depth)
        
    # 3. Spin-Orbit Potential
    if xi != 0.0 and j is not None and l > 0:
        V += spin_orbit_potential(r, l, j, xi, species)
        
    return V