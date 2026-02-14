# src/continuum.py
import numpy as np
import warnings
from typing import Tuple

# Numerov implementation (pure numpy loop)
def _numerov_integrate(u: np.ndarray, k2: np.ndarray, h2_12: float) -> None:
    """
    In-place Numerov. u is pre-initialized with u[0], u[1].
    """
    N = u.size
    for n in range(1, N - 1):
        u[n + 1] = (
            2.0 * (1.0 - 5.0 * h2_12 * k2[n]) * u[n]
            - (1.0 + h2_12 * k2[n - 1]) * u[n - 1]
        ) / (1.0 + h2_12 * k2[n + 1])


def solve_continuum_raw(
    E: float,
    l: int,
    species: str = "H",
    j: float = None,
    xi: float = 0.0,
    depth: float = None,
    mu: float = 0.0,
    r_max: float = 300.0,
    N: int = None,
    r_min: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Solve the radial Schrödinger equation for a continuum state (unnormalized).

    Parameters
    ----------
    E : continuum kinetic energy (a.u.), must be > 0
    l : orbital angular momentum
    species : species key for SAE potential (used by potential.total_effective_potential)
    j, xi, depth, mu : passed through to potential
    r_max : outer radius (a.u.). Minimum recommended 300. For very low E we automatically scale up.
    N : number of grid points. If None, picks N proportional to r_max but capped.
    r_min : starting radius to avoid singularity

    Returns
    -------
    r, u_raw : numpy arrays
    """
    if E <= 0.0:
        raise ValueError("Continuum energy must be positive.")

    # make sure r_max is at least 300 (user requested)
    r_max = float(r_max)
    if r_max < 300.0:
        r_max = 300.0

    # adaptive r_max if E is extremely small (to get oscillations):
    k = np.sqrt(2.0 * E)
    # 40/k is a heuristic to include several wavelengths; cap growth to avoid infinite grids
    if k > 0:
        suggested = int(40.0 / k)
        if suggested > r_max:
            # only increase if necessary
            r_max = float(suggested)

    # choose N proportional to r_max with caps
    if N is None:
        N = int(6000 * (r_max / 300.0))  # base 6000 for r_max=300
        N = max(2000, min(N, 60000))     # at least 2000, at most 60000
    else:
        N = int(N)

    # radial grid
    r = np.linspace(r_min, r_max, N)
    dr = r[1] - r[0]
    h2_12 = (dr * dr) / 12.0

    # total_effective_potential must be available from your potential module
    try:
        from src.potential import total_effective_potential
    except Exception as e:
        raise RuntimeError("Could not import total_effective_potential from src.potential") from e

    # build effective potential (NOTE: centrifugal term is added here)
    V = total_effective_potential(r, species=species, l=l, j=j, xi=xi, depth=depth, mu=mu)
    r_safe = np.where(r < 1e-12, 1e-12, r)
    V_eff = V + l * (l + 1.0) / (2.0 * r_safe ** 2)

    k2 = 2.0 * (E - V_eff)

    # boundary conditions (regular behaviour near zero: u ~ r^{l+1})
    u = np.zeros_like(r)
    u[0] = r[0] ** (l + 1)
    u[1] = r[1] ** (l + 1)

    # check for pathological k2 at early points; if classically forbidden region extends to outer grid,
    # warn user (not blocking)
    if np.all(k2 <= 0):
        warnings.warn("Continuum solver: classically forbidden everywhere on grid (k2 <= 0).", RuntimeWarning)

    # integrate
    _numerov_integrate(u, k2, h2_12)

    return r, u
