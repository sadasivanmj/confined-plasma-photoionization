import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.integrate import simpson
import warnings

# --- Internal Imports ---
from src.potential import (
    atomic_sae_potential,
    spin_orbit_potential,
    gasw_potential,
)

from src.atom_data import ATOMIC_DATA


def solve_bound_state(
    species: str,
    l: int = None,
    radial_index: int = None,
    j: float = None,
    xi: float = None,
    mu: float = 0.0,
    r_max: float = 80.0,
    N: int = 15000,
    depth: float = None,
    method: str = "matrix",
):
    """
    Solves the radial Schrödinger equation using finite-difference
    matrix diagonalization.

    Returns
    -------
    r : ndarray
        Radial grid
    u : ndarray
        Normalized reduced radial wavefunction
    E : float
        Bound-state energy (a.u.)
    """

    # -------------------------------------------------------------------------
    # 0. Resolve atomic metadata
    # -------------------------------------------------------------------------
    ref_energy = None

    if species in ATOMIC_DATA:
        meta = ATOMIC_DATA[species]

        if xi is None:
            xi = meta.xi

        if radial_index is None:
            if l is None or j is None:
                raise ValueError(
                    "For multi-electron atoms, l and j must be specified."
                )

            matched = None
            for state in meta.states.values():
                if state.l == l and abs(state.j - j) < 1e-6:
                    matched = state
                    break

            if matched is None:
                raise ValueError(
                    f"No atomic state found for {species} with l={l}, j={j}"
                )

            radial_index = matched.n_r
            ref_energy = matched.energy_au

    # Hydrogen fallback (explicit and harmless)
    if species == "H" and radial_index is None:
        radial_index = 0

    if radial_index is None:
        raise ValueError("radial_index could not be resolved.")

    # -------------------------------------------------------------------------
    # 1. Radial grid
    # -------------------------------------------------------------------------
    r = np.linspace(1e-6, r_max, N)
    dr = r[1] - r[0]
    r_safe = np.where(r < 1e-12, 1e-12, r)

    # -------------------------------------------------------------------------
    # 2. Potential
    # -------------------------------------------------------------------------
    V = atomic_sae_potential(r, species, mu)

    if depth is not None and depth > 0.0:
        V += gasw_potential(r, depth)

    if xi != 0.0:
        if j is None:
            raise ValueError("Spin–orbit coupling requires j.")
        V += spin_orbit_potential(r, l, j, xi, species)

    V_eff = V + l * (l + 1.0) / (2.0 * r_safe**2)

    # -------------------------------------------------------------------------
    # 3. Finite-difference Hamiltonian
    # -------------------------------------------------------------------------
    k = 1.0 / (2.0 * dr**2)
    diag = 2.0 * k + V_eff[1:-1]
    off = -k * np.ones(len(diag) - 1)

    # -------------------------------------------------------------------------
    # 4. Diagonalization
    # -------------------------------------------------------------------------
    try:
        E_vals, U_vals = eigh_tridiagonal(
            diag,
            off,
            select="i",
            select_range=(0, radial_index + 2),
        )
    except Exception:
        E_vals, U_vals = eigh_tridiagonal(diag, off)

    if len(E_vals) <= radial_index:
        raise RuntimeError(
            f"State index {radial_index} not found. "
            f"Found only {len(E_vals)} bound states."
        )

    E = E_vals[radial_index]
    u_inner = U_vals[:, radial_index]

    if E >= 0.0:
        raise RuntimeError("Selected state is not bound.")

    # -------------------------------------------------------------------------
    # 5. Wavefunction reconstruction
    # -------------------------------------------------------------------------
    u = np.zeros_like(r)
    u[1:-1] = u_inner

    # Phase convention
    if u[np.argmax(np.abs(u))] < 0:
        u *= -1.0

    # Normalization
    norm = simpson(u**2, x=r)
    if norm < 1e-14:
        raise RuntimeError("Normalization failed.")

    u /= np.sqrt(norm)

    # -------------------------------------------------------------------------
    # 6. Sanity check (non-fatal)
    # -------------------------------------------------------------------------
    if ref_energy is not None:
        if abs(E - ref_energy) > 0.1:
            warnings.warn(
                f"{species} bound energy deviates from reference: "
                f"{E:.4f} au vs {ref_energy:.4f} au"
            )

    return r, u, E
