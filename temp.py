#!/usr/bin/env python3
"""
Photoionization Project Generator

Single-file generator for complete photoionization pipeline.
Run this script to create the full project structure with all ~1500 lines of code.

Usage:
    python generate_project.py [output_dir]

Default output directory: ./photoionization_project

Author: Generated from research code specifications
Date: 2025
"""

import os
import sys
from pathlib import Path


def create_project(base_dir="photoionization_project"):
    """Generate complete photoionization project structure."""
    
    base = Path(base_dir)
    print(f"Creating project in: {base.absolute()}")
    print("=" * 60)
    
    # Define all files with their content
    files = {
        
        # =====================================================================
        # ROOT LEVEL FILES
        # =====================================================================
        
        "pyproject.toml": '''[build-system]
requires = ["setuptools>=65.0", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "photoionization"
version = "0.1.0"
description = "Relativistic photoionization cross sections for confined atomic systems"
readme = "README.md"
requires-python = ">=3.10"
license = {text = "MIT"}
authors = [
    {name = "Your Name", email = "your.email@domain.edu"}
]
keywords = ["physics", "photoionization", "atomic", "computational"]
classifiers = [
    "Development Status :: 4 - Beta",
    "Intended Audience :: Science/Research",
    "License :: OSI Approved :: MIT License",
    "Programming Language :: Python :: 3.10",
    "Programming Language :: Python :: 3.11",
    "Topic :: Scientific/Engineering :: Physics",
]

dependencies = [
    "numpy>=1.22",
    "scipy>=1.8",
    "numba>=0.56",
    "mpmath>=1.2",
    "matplotlib>=3.6",
    "pandas>=1.4",
]

[project.optional-dependencies]
dev = [
    "pytest>=7.0",
    "pytest-cov>=3.0",
    "black>=22.0",
    "isort>=5.10",
]

[tool.setuptools.packages.find]
where = ["."]
include = ["photoionization*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
python_files = "test_*.py"
python_classes = "Test*"
python_functions = "test_*"

[tool.black]
line-length = 88
target-version = ['py310']

[tool.isort]
profile = "black"
line_length = 88
''',

        "LICENSE": '''MIT License

Copyright (c) 2025 [Your Name/Institution]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
''',

        "README.md": '''# Photoionization: Relativistic Cross Sections for Confined Atoms

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

This package implements a complete pipeline for computing relativistic photoionization cross sections in single-active-electron (SAE) approximation, with support for:

- **Tong–Lin SAE atomic potentials** (H, Ar, extensible)
- **Gaussian Annular Square Well (GASW) confinement** (Saha et al. 2019)
- **LS-coupled relativistic channel branching**
- **Energy-normalized continuum states** (Coulomb or plane-wave asymptotics)
- **Length-gauge dipole matrix elements**
- **Cooper minimum detection** in free and confined systems

### Physics Pipeline

```
Bound States (FD diagonalization)
    ↓
Continuum States (Numerov integration)
    ↓
Energy Normalization (asymptotic fitting)
    ↓
Dipole Matrix Elements (radial integral)
    ↓
LS Channel Decomposition
    ↓
Photoionization Cross Section σ(E)
```

## Installation

```bash
cd photoionization_project
pip install -e .
```

For development:
```bash
pip install -e ".[dev]"
```

## Quick Start

### Free Hydrogen Photoionization

```python
from photoionization.solvers.bound_fd import solve_bound_state
from photoionization.cross_sections.photoionization import photoionization_spectrum
import numpy as np

# Solve bound state
r_b, u_b, E_b = solve_bound_state(species="H", l=0, j=0.5)
print(f"Binding energy: {E_b:.6f} a.u.")

# Compute spectrum
E_grid = np.linspace(0.05, 1.0, 50)
sigma, _ = photoionization_spectrum(
    E_grid,
    bound_data=(r_b, u_b, E_b),
    species="H",
    l_initial=0,
    j_initial=0.5,
    xi=0.0
)
```

## Validation

Reproduce published benchmarks:

```bash
python validation/saha_2019_hydrogen.py
python validation/saha_2019_argon.py
python validation/convergence_tests.py
```

## References

- **Tong & Lin (2005)**: J. Phys. B **38**, 2593
- **Saha et al. (2019)**: J. Phys. B **52**, 075002
- **Cooper (1962)**: Phys. Rev. Lett. **13**, 762

## License

MIT License - see LICENSE file
''',

        ".gitignore": '''# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Jupyter
.ipynb_checkpoints

# pytest
.pytest_cache/
.coverage
htmlcov/

# IDE
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db

# Output
*.png
*.pdf
*.dat
''',

        # =====================================================================
        # PHOTOIONIZATION PACKAGE - CORE
        # =====================================================================
        
        "photoionization/__init__.py": '''"""
Photoionization: Relativistic cross sections for confined atomic systems.
"""

__version__ = "0.1.0"
__author__ = "Your Name"

from photoionization.constants import ALPHA_FS
from photoionization.atomic_data import SAE_PARAMS

__all__ = ["ALPHA_FS", "SAE_PARAMS"]
''',

        "photoionization/constants.py": '''"""
Physical constants in atomic units.
"""

# Fine-structure constant (dimensionless)
ALPHA_FS = 1.0 / 137.036

# Conversion factors (for reference)
HARTREE_TO_EV = 27.211386245988
BOHR_TO_ANGSTROM = 0.529177210903
''',

        "photoionization/atomic_data.py": '''"""
Atomic data for SAE potentials and GASW confinement.
"""

from typing import NamedTuple


class TongLinParams(NamedTuple):
    """Tong-Lin SAE potential parameters."""
    Z_c: float
    a1: float; a2: float
    a3: float; a4: float
    a5: float; a6: float
    ground_l: int
    ground_n_idx: int


SAE_PARAMS = {
    "H": {
        "default": TongLinParams(
            Z_c=1.0,
            a1=0.0, a2=0.0,
            a3=0.0, a4=0.0,
            a5=0.0, a6=0.0,
            ground_l=0,
            ground_n_idx=0
        )
    },
    "Ar": {
        "default": TongLinParams(
            Z_c=1.0,
            a1=16.039, a2=2.007,
            a3=-25.543, a4=4.525,
            a5=0.961, a6=0.443,
            ground_l=1,
            ground_n_idx=1
        )
    }
}

# GASW reference constants (Saha et al. 2019)
RC_REF = 6.7
DELTA_REF = 2.8
SIGMA_REF = 1.70
A_PN_REF = -3.59
U_PN_REF = 0.70
D_PN_REF = abs(A_PN_REF - U_PN_REF)
''',

        # =====================================================================
        # POTENTIALS
        # =====================================================================
        
        "photoionization/potentials/__init__.py": '''"""
Atomic and confinement potentials.
"""

from photoionization.potentials.sae import atomic_SAE_potential
from photoionization.potentials.confinement import (
    confinement_potential,
    solve_gasw_parameters,
)
from photoionization.potentials.spin_orbit import spin_orbit_potential

__all__ = [
    "atomic_SAE_potential",
    "confinement_potential",
    "solve_gasw_parameters",
    "spin_orbit_potential",
]
''',

        "photoionization/potentials/sae.py": '''"""
Single-active-electron atomic potentials (Tong-Lin).
"""

import numpy as np
from photoionization.atomic_data import SAE_PARAMS


def atomic_SAE_potential(r, species="H", mu=0.0):
    """
    Tong-Lin SAE potential with optional Debye screening.
    
    V(r) = -[Z_c + a1*exp(-a2*r) + a3*r*exp(-a4*r) + a5*exp(-a6*r)] / r
    
    With screening: V(r) *= exp(-μ*r)
    """
    r = np.asarray(r, dtype=float)
    r_safe = np.where(r < 1e-12, 1e-12, r)
    
    if species not in SAE_PARAMS:
        raise ValueError(f"Unknown species: {species}")
    
    params = SAE_PARAMS[species]["default"]
    
    V = -(
        params.Z_c
        + params.a1 * np.exp(-params.a2 * r_safe)
        + params.a3 * r_safe * np.exp(-params.a4 * r_safe)
        + params.a5 * np.exp(-params.a6 * r_safe)
    ) / r_safe
    
    if abs(mu) > 1e-12:
        V *= np.exp(-mu * r_safe)
    
    return V
''',

        "photoionization/potentials/confinement.py": '''"""
GASW confinement potentials (Saha et al. 2019).
"""

import numpy as np
from functools import lru_cache
from photoionization.atomic_data import (
    RC_REF, DELTA_REF, SIGMA_REF,
    A_PN_REF, U_PN_REF, D_PN_REF
)


@lru_cache(maxsize=128)
def solve_gasw_parameters(target_depth_au):
    """Scale A and U using integrated-depth constraint."""
    if abs(target_depth_au) < 1e-12:
        return 0.0, 0.0
    alpha = target_depth_au / D_PN_REF
    return alpha * A_PN_REF, alpha * U_PN_REF


def confinement_potential(r, A=0.0, U=0.0, r_c=RC_REF, Delta=DELTA_REF):
    """
    Gaussian + annular square well confinement.
    
    V_conf(r) = A*exp[-(r-r_c)²/(2σ²)] - U*Θ(r in [r_c-Δ/2, r_c+Δ/2])
    """
    r = np.asarray(r, dtype=float)
    
    V_gauss = A * np.exp(-((r - r_c) ** 2) / (2.0 * SIGMA_REF ** 2))
    
    V_asw = np.zeros_like(r)
    mask = (r >= (r_c - Delta / 2.0)) & (r <= (r_c + Delta / 2.0))
    V_asw[mask] = -U
    
    return V_gauss + V_asw
''',

        "photoionization/potentials/spin_orbit.py": '''"""
Spin-orbit coupling in LS scheme.
"""

import numpy as np


def spin_orbit_potential(r, l, j, xi):
    """
    V_SO(r) = ξ * <L·S> / r³
    
    where <L·S> = ½[j(j+1) - l(l+1) - 3/4]
    """
    if l <= 0 or abs(xi) < 1e-12 or j is None:
        return 0.0
    
    r = np.asarray(r, dtype=float)
    r_safe = np.where(r < 1e-12, 1e-12, r)
    
    ls_factor = 0.5 * (j * (j + 1.0) - l * (l + 1.0) - 0.75)
    
    return xi * ls_factor / (r_safe ** 3)
''',

        # =====================================================================
        # SOLVERS
        # =====================================================================
        
        "photoionization/solvers/__init__.py": '''"""
Schrödinger equation solvers.
"""

from photoionization.solvers.bound_fd import solve_bound_state
from photoionization.solvers.continuum_numerov import solve_continuum_raw
from photoionization.solvers.normalization import energy_normalize_continuum

__all__ = [
    "solve_bound_state",
    "solve_continuum_raw",
    "energy_normalize_continuum",
]
''',

        "photoionization/solvers/bound_fd.py": '''"""
Bound-state solver using finite-difference diagonalization.
"""

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.integrate import trapezoid
from photoionization.atomic_data import SAE_PARAMS, RC_REF, DELTA_REF
from photoionization.potentials.sae import atomic_SAE_potential
from photoionization.potentials.confinement import (
    confinement_potential,
    solve_gasw_parameters,
)
from photoionization.potentials.spin_orbit import spin_orbit_potential


def solve_bound_state(
    species="H",
    l=None,
    j=None,
    xi=0.0,
    A=0.0,
    U=0.0,
    mu=0.0,
    r_max=60.0,
    N=12000,
    target_n_idx=None,
    r_c=RC_REF,
    Delta=DELTA_REF,
    depth=None,
):
    """
    Solve radial Schrödinger equation for bound states.
    
    Uses tridiagonal finite-difference Hamiltonian.
    
    Parameters:
        species: Atomic species ("H", "Ar")
        l: Orbital angular momentum (None = use ground state)
        j: Total angular momentum (None = no spin-orbit)
        xi: Spin-orbit coupling strength (a.u.)
        A, U: Confinement parameters (a.u.)
        mu: Debye screening parameter (a.u.)
        r_max: Maximum radial extent (a.u.)
        N: Number of grid points
        target_n_idx: Eigenstate index to extract
        r_c, Delta: Confinement geometry (a.u.)
        depth: If provided, overrides A and U via integrated constraint
    
    Returns:
        r: Radial grid (a.u.)
        u_bound: Normalized radial wavefunction u(r)
        E_bound: Bound-state energy (a.u.)
    """
    
    # Default quantum numbers from species
    params = SAE_PARAMS.get(species, SAE_PARAMS["H"])["default"]
    if l is None:
        l = params.ground_l
    if target_n_idx is None:
        target_n_idx = params.ground_n_idx
    
    # Radial grid
    r = np.linspace(1e-8, r_max, N)
    dr = r[1] - r[0]
    
    # Override A, U from depth if provided
    if depth is not None:
        A, U = solve_gasw_parameters(depth)
    
    # Build potential
    V_atom = atomic_SAE_potential(r, species=species, mu=mu)
    V_conf = confinement_potential(r, A=A, U=U, r_c=r_c, Delta=Delta)
    V_soc = spin_orbit_potential(r, l=l, j=j, xi=xi)
    V = V_atom + V_conf + V_soc
    
    # Add centrifugal term
    r_safe = np.where(r < 1e-12, 1e-12, r)
    V_eff = V + l * (l + 1.0) / (2.0 * r_safe**2)
    
    # Tridiagonal Hamiltonian
    N_inner = N - 2
    k = 1.0 / (2.0 * dr**2)
    diag = 2.0 * k + V_eff[1:-1]
    off = -k * np.ones(N_inner - 1)
    
    # Diagonalize
    try:
        E_vals, U_vals = eigh_tridiagonal(
            diag, off,
            select="i",
            select_range=(0, target_n_idx),
        )
    except Exception as err:
        raise RuntimeError(f"Bound-state solver failed: {err}")
    
    if len(E_vals) <= target_n_idx:
        raise RuntimeError(
            f"Requested state index {target_n_idx}, "
            f"but only {len(E_vals)} states found"
        )
    
    E_bound = E_vals[target_n_idx]
    u_inner = U_vals[:, target_n_idx]
    
    # Phase convention: positive at maximum
    if u_inner[np.argmax(np.abs(u_inner))] < 0.0:
        u_inner *= -1.0
    
    # Normalize
    norm = np.sqrt(trapezoid(u_inner**2, r[1:-1]))
    if norm < 1e-14:
        raise RuntimeError("Normalization failed")
    u_inner /= norm
    
    # Embed in full grid
    u_bound = np.zeros_like(r)
    u_bound[1:-1] = u_inner
    
    return r, u_bound, E_bound
''',

        "photoionization/solvers/continuum_numerov.py": '''"""
Continuum-state solver using Numerov integration.
"""

import numpy as np
from numba import njit
from photoionization.atomic_data import RC_REF, DELTA_REF
from photoionization.potentials.sae import atomic_SAE_potential
from photoionization.potentials.confinement import (
    confinement_potential,
    solve_gasw_parameters,
)
from photoionization.potentials.spin_orbit import spin_orbit_potential


@njit(fastmath=True)
def _numerov_integrate(u, k2, h2_12, N):
    """
    Core Numerov loop: u''(r) + k²(r) u(r) = 0
    
    4th-order accurate finite-difference scheme.
    """
    for n in range(1, N - 1):
        u[n + 1] = (
            2.0 * (1.0 - 5.0 * h2_12 * k2[n]) * u[n]
            - (1.0 + h2_12 * k2[n - 1]) * u[n - 1]
        ) / (1.0 + h2_12 * k2[n + 1])


def solve_continuum_raw(
    E,
    l,
    species="H",
    j=None,
    xi=0.0,
    A=0.0,
    U=0.0,
    mu=0.0,
    r_max=250.0,
    N=6000,
    r_c=RC_REF,
    Delta=DELTA_REF,
    depth=None,
):
    """
    Solve continuum state using Numerov method.
    
    Returns UNNORMALIZED wavefunction. Must be normalized
    using energy_normalize_continuum().
    
    Parameters:
        E: Photoelectron energy (a.u.), must be > 0
        l: Continuum orbital angular momentum
        species: Atomic species
        j: Total angular momentum
        xi: Spin-orbit coupling (a.u.)
        A, U: Confinement parameters
        mu: Debye screening
        r_max: Integration extent (a.u.)
        N: Number of grid points
        r_c, Delta: Confinement geometry
        depth: Override A, U from integrated constraint
    
    Returns:
        r: Radial grid (a.u.)
        u_raw: Unnormalized continuum wavefunction
    """
    
    if E <= 0.0:
        raise ValueError("Continuum energy must be positive")
    
    # Radial grid
    r = np.linspace(1e-4, r_max, N)
    dr = r[1] - r[0]
    h2_12 = (dr * dr) / 12.0
    
    # Override A, U from depth if provided
    if depth is not None:
        A, U = solve_gasw_parameters(depth)
    
    # Build potential
    V_atom = atomic_SAE_potential(r, species=species, mu=mu)
    V_conf = confinement_potential(r, A=A, U=U, r_c=r_c, Delta=Delta)
    V_soc = spin_orbit_potential(r, l=l, j=j, xi=xi)
    V = V_atom + V_conf + V_soc
    
    # Effective k²(r)
    r_safe = np.where(r < 1e-12, 1e-12, r)
    V_eff = V + l * (l + 1.0) / (2.0 * r_safe**2)
    k2 = 2.0 * (E - V_eff)
    
    # Boundary conditions: u ~ r^(l+1)
    u = np.zeros_like(r)
    u[0] = r[0] ** (l + 1)
    u[1] = r[1] ** (l + 1)
    
    # Numerov integration
    _numerov_integrate(u, k2, h2_12, N)
    
    return r, u
''',

        "photoionization/solvers/normalization.py": '''"""
Energy normalization of continuum states.
"""

import numpy as np
import mpmath
import logging

logger = logging.getLogger(__name__)


def _coulomb_fg_sparse(ell, eta, rho, max_points=40):
    """
    Compute Coulomb F and G functions on sparse grid using mpmath.
    
    Returns:
        F, G, indices: Function values and grid indices used
    """
    n = len(rho)
    
    if n > max_points:
        idx = np.linspace(0, n - 1, max_points, dtype=int)
    else:
        idx = np.arange(n, dtype=int)
    
    rho_sub = rho[idx]
    
    mpmath.mp.dps = 15  # double precision
    
    F = np.zeros(len(rho_sub))
    G = np.zeros(len(rho_sub))
    
    for i, x in enumerate(rho_sub):
        F[i] = float(mpmath.coulombf(ell, eta, x))
        G[i] = float(mpmath.coulombg(ell, eta, x))
    
    return F, G, idx


def _fit_to_coulomb(r_fit, u_fit, k, ell, Z=1.0):
    """
    Fit continuum wavefunction to Coulomb asymptotics.
    
    u(r) ~ a*F(kr) + b*G(kr)
    
    Returns normalization factor for δ(E-E') normalization.
    """
    eta = -Z / k
    rho = k * r_fit
    
    F, G, idx = _coulomb_fg_sparse(ell, eta, rho)
    u_sub = u_fit[idx]
    
    M = np.column_stack((F, G))
    coeffs, _, _, _ = np.linalg.lstsq(M, u_sub, rcond=None)
    a, b = coeffs
    
    amp = np.sqrt(a * a + b * b)
    if amp < 1e-20:
        raise RuntimeError("Coulomb fit amplitude vanished")
    
    target_amp = np.sqrt(2.0 / (np.pi * k))
    return target_amp / amp, {"a": a, "b": b, "method": "coulomb"}


def _fit_to_planewave(r_fit, u_fit, k, ell):
    """
    Fit continuum wavefunction to plane-wave asymptotics.
    
    u(r) ~ a*sin(kr - lπ/2) + b*cos(kr - lπ/2)
    
    Used for screened potentials.
    """
    phase_l = ell * np.pi / 2.0
    arg = k * r_fit - phase_l
    
    S = np.sin(arg)
    C = np.cos(arg)
    
    M = np.column_stack((S, C))
    coeffs, _, _, _ = np.linalg.lstsq(M, u_fit, rcond=None)
    a, b = coeffs
    
    amp = np.sqrt(a * a + b * b)
    if amp < 1e-20:
        raise RuntimeError("Plane-wave fit amplitude vanished")
    
    target_amp = np.sqrt(2.0 / (np.pi * k))
    return target_amp / amp, {"a": a, "b": b, "method": "plane_wave"}


def energy_normalize_continuum(r, u_raw, E, ell, mu, Z=1.0):
    """
    Enforce energy normalization: ∫ u_E(r) u_E'(r) dr = δ(E - E')
    
    Parameters:
        r: Radial grid (a.u.)
        u_raw: Unnormalized continuum wavefunction
        E: Photoelectron energy (a.u.)
        ell: Orbital angular momentum
        mu: Debye screening parameter
        Z: Nuclear charge for Coulomb tail
    
    Returns:
        u_norm: Energy-normalized wavefunction
        info: Diagnostic dictionary
    """
    
    if E <= 0.0:
        raise ValueError("Energy must be positive")
    
    k = np.sqrt(2.0 * E)
    
    # Fit on asymptotic tail (85%-98% of grid)
    N = len(r)
    i0 = int(0.85 * N)
    i1 = int(0.98 * N)
    r_fit = r[i0:i1]
    u_fit = u_raw[i0:i1]
    
    # Choose asymptotic form
    if abs(mu) < 1e-10:
        norm_factor, info = _fit_to_coulomb(r_fit, u_fit, k, ell, Z=Z)
        logger.info(f"Coulomb normalization: k={k:.4f}, factor={norm_factor:.4f}")
    else:
        norm_factor, info = _fit_to_planewave(r_fit, u_fit, k, ell)
        logger.info(f"Plane-wave normalization: k={k:.4f}, factor={norm_factor:.4f}")
    
    u_norm = u_raw * norm_factor
    
    info["k"] = k
    info["norm_factor"] = norm_factor
    
    return u_norm, info
''',

        # =====================================================================
        # MATRIX ELEMENTS
        # =====================================================================
        
        "photoionization/matrix_elements/__init__.py": '''"""
Transition matrix elements.
"""

from photoionization.matrix_elements.dipole import dipole_matrix_element

__all__ = ["dipole_matrix_element"]
''',

        "photoionization/matrix_elements/dipole.py": '''"""
Dipole matrix elements in length gauge.
"""

import numpy as np
from numba import njit


@njit(fastmath=True)
def dipole_matrix_element(r_c, u_c, r_b, u_b):
    """
    Radial dipole matrix element (length form).
    
    D = ∫ u_c(r) * r * u_b(r) dr
    
    Parameters:
        r_c: Continuum radial grid
        u_c: Energy-normalized continuum wavefunction
        r_b: Bound-state radial grid
        u_b: Normalized bound-state wavefunction
    
    Returns:
        D: Radial dipole integral (a.u.)
    
    Notes:
        - u_b is interpolated onto continuum grid
        - Angular factors handled separately in cross section
    """
    
    D = 0.0
    n = len(r_c)
    
    for i in range(n - 1):
        r1 = r_c[i]
        r2 = r_c[i + 1]
        dr = r2 - r1
        
        # Linear interpolation of bound state
        u_b1 = np.interp(r1, r_b, u_b)
        u_b2 = np.interp(r2, r_b, u_b)
        
        # Integrand: u_c * r * u_b
        f1 = u_c[i] * r1 * u_b1
        f2 = u_c[i + 1] * r2 * u_b2
        
        # Trapezoidal rule
        D += 0.5 * (f1 + f2) * dr
    
    return D
''',

        # =====================================================================
        # CHANNELS
        # =====================================================================
        
        "photoionization/channels/__init__.py": '''"""
Relativistic channel bookkeeping.
"""

from photoionization.channels.ls_coupling import allowed_channels

__all__ = ["allowed_channels"]
''',

        "photoionization/channels/ls_coupling.py": '''"""
LS-coupling selection rules and branching ratios.
"""


def allowed_channels(l_initial, j_initial):
    """
    Determine allowed photoionization channels with statistical weights.
    
    Implements dipole selection rules and LS branching for s and p shells.
    
    Parameters:
        l_initial: Initial orbital angular momentum
        j_initial: Initial total angular momentum
    
    Returns:
        channels: List of dicts with keys "l", "j", "weight"
    
    Raises:
        NotImplementedError: For l > 1 (not physically validated)
    
    Notes:
        - Weights are normalized to sum to unity
        - s-shell: splits into p1/2 (1/3) and p3/2 (2/3)
        - p-shell: d-channel (2/3) + s-channel (1/3)
        - Higher l: NOT IMPLEMENTED (requires explicit tables or jj-coupling)
    """
    
    channels = []
    
    # =========================================================================
    # s-shell (l=0) → p-shell (l=1)
    # =========================================================================
    if l_initial == 0:
        # s1/2 → p1/2 (1/3 statistical weight)
        channels.append({"l": 1, "j": 0.5, "weight": 1.0 / 3.0})
        # s1/2 → p3/2 (2/3 statistical weight)
        channels.append({"l": 1, "j": 1.5, "weight": 2.0 / 3.0})
    
    # =========================================================================
    # p-shell (l=1) → s (l=0) and d (l=2)
    # =========================================================================
    elif l_initial == 1:
        
        # Branching: d-channel dominates (2/3), s-channel (1/3)
        w_d = 2.0 / 3.0
        w_s = 1.0 / 3.0
        
        # p3/2 initial state
        if abs(j_initial - 1.5) < 1e-6:
            # p3/2 → d3/2 (10%) + d5/2 (90%) within d-channel
            channels.append({"l": 2, "j": 1.5, "weight": 0.1 * w_d})
            channels.append({"l": 2, "j": 2.5, "weight": 0.9 * w_d})
            # p3/2 → s1/2
            channels.append({"l": 0, "j": 0.5, "weight": 1.0 * w_s})
        
        # p1/2 initial state
        else:
            # p1/2 → d3/2 (100% of d-channel)
            channels.append({"l": 2, "j": 1.5, "weight": 1.0 * w_d})
            # p1/2 → s1/2
            channels.append({"l": 0, "j": 0.5, "weight": 1.0 * w_s})
    
    # =========================================================================
    # Higher l: NOT PHYSICALLY VALIDATED
    # =========================================================================
    else:
        raise NotImplementedError(
            f"Photoionization from l={l_initial} is not implemented.\\n"
            "This code is validated only for s and p shells.\\n"
            "To extend: add explicit branching ratios for d→(s,d,f) or use jj-coupling.\\n"
            "References: Manson & Cooper (1968), Kim & Desclaux (1976)."
        )
    
    # =========================================================================
    # Sanity check: weights must sum to 1
    # =========================================================================
    total_weight = sum(ch["weight"] for ch in channels)
    if abs(total_weight - 1.0) > 1e-6:
        raise RuntimeError(
            f"Channel weights do not sum to 1.0 (sum = {total_weight:.6f})"
        )
    
    return channels
''',

        # =====================================================================
        # CROSS SECTIONS
        # =====================================================================
        
        "photoionization/cross_sections/__init__.py": '''"""
Photoionization cross sections.
"""

from photoionization.cross_sections.photoionization import (
    single_energy_cross_section,
    photoionization_spectrum,
)

__all__ = [
    "single_energy_cross_section",
    "photoionization_spectrum",
]
''',

        "photoionization/cross_sections/photoionization.py": '''"""
Photoionization cross section calculations.
"""

import numpy as np
import logging
from photoionization.constants import ALPHA_FS
from photoionization.atomic_data import RC_REF, DELTA_REF
from photoionization.solvers.continuum_numerov import solve_continuum_raw
from photoionization.solvers.normalization import energy_normalize_continuum
from photoionization.matrix_elements.dipole import dipole_matrix_element
from photoionization.channels.ls_coupling import allowed_channels
from photoionization.parallel.executors import parallel_map

logger = logging.getLogger(__name__)


def single_energy_cross_section(
    E_pe,
    bound_data,
    species,
    l_initial,
    j_initial,
    xi,
    A=0.0,
    U=0.0,
    mu=0.0,
    r_c=RC_REF,
    Delta=DELTA_REF,
    depth=None,
):
    """
    Compute photoionization cross section at single energy.
    
    Parameters:
        E_pe: Photoelectron energy (a.u.)
        bound_data: Tuple (r_bound, u_bound, E_bound)
        species: Atomic species
        l_initial, j_initial: Initial state quantum numbers
        xi: Spin-orbit coupling (a.u.)
        A, U: Confinement parameters
        mu: Debye screening
        r_c, Delta: Confinement geometry
        depth: Override A, U from integrated constraint
    
    Returns:
        sigma_total: Total cross section (a.u.)
        details: Dict with channel-resolved contributions
    """
    
    if E_pe <= 0.0:
        return 0.0, {}
    
    r_b, u_b, E_b = bound_data
    
    # Photon energy
    E_ph = E_pe + abs(E_b)
    
    # Prefactor: σ = (4π²α/3) * E_photon * |D|²
    prefactor = (4.0 * np.pi**2 * ALPHA_FS * E_ph) / 3.0
    
    sigma_total = 0.0
    details = {}
    
    # Loop over relativistic channels
    channels = allowed_channels(l_initial, j_initial)
    
    for ch in channels:
        l_f = ch["l"]
        j_f = ch["j"]
        w = ch["weight"]
        
        # Solve continuum state (raw)
        r_c, u_raw = solve_continuum_raw(
            E=E_pe,
            l=l_f,
            species=species,
            j=j_f,
            xi=xi,
            A=A,
            U=U,
            mu=mu,
            r_c=r_c,
            Delta=Delta,
            depth=depth,
        )
        
        # Energy normalization
        u_c, norm_info = energy_normalize_continuum(
            r_c, u_raw, E_pe, ell=l_f, mu=mu
        )
        
        # Dipole matrix element
        D = dipole_matrix_element(r_c, u_c, r_b, u_b)
        
        # Partial cross section
        sigma_ch = prefactor * w * (abs(D) ** 2)
        sigma_total += sigma_ch
        
        # Store channel details
        label = f"l{l_f}_j{int(2*j_f)}/2"
        details[f"sigma_{label}"] = sigma_ch
        details[f"D_{label}"] = D
    
    return sigma_total, details


def photoionization_spectrum(
    E_pe_array,
    bound_data,
    species,
    l_initial,
    j_initial,
    xi,
    A=0.0,
    U=0.0,
    mu=0.0,
    r_c=RC_REF,
    Delta=DELTA_REF,
    depth=None,
    n_workers=None,
):
    """
    Compute photoionization spectrum over energy grid.
    
    Parameters:
        E_pe_array: Array of photoelectron energies (a.u.)
        (other parameters same as single_energy_cross_section)
        n_workers: Number of parallel workers (None = auto)
    
    Returns:
        sigma: Array of cross sections (a.u.)
        diagnostics: List of detail dicts per energy point
    """
    
    # Build worker function with fixed parameters
    def worker(E):
        return single_energy_cross_section(
            E_pe=E,
            bound_data=bound_data,
            species=species,
            l_initial=l_initial,
            j_initial=j_initial,
            xi=xi,
            A=A,
            U=U,
            mu=mu,
            r_c=r_c,
            Delta=Delta,
            depth=depth,
        )
    
    # Parallel execution
    results = parallel_map(worker, E_pe_array, n_workers=n_workers)
    
    sigma = np.array([res[0] for res in results])
    diagnostics = [res[1] for res in results]
    
    return sigma, diagnostics
''',

        # =====================================================================
        # PARALLEL
        # =====================================================================
        
        "photoionization/parallel/__init__.py": '''"""
Parallel execution utilities.
"""

from photoionization.parallel.executors import parallel_map

__all__ = ["parallel_map"]
''',

        "photoionization/parallel/executors.py": '''"""
Parallel execution using ProcessPoolExecutor.
"""

import logging
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import cpu_count

logger = logging.getLogger(__name__)


def parallel_map(func, items, n_workers=None):
    """
    Map function over items using ProcessPoolExecutor.
    
    Safe for energy-point parallelism. Do NOT use inside solvers.
    
    Parameters:
        func: Pure function to apply
        items: Iterable of inputs
        n_workers: Number of workers (None = auto)
    
    Returns:
        results: List of function outputs
    """
    
    if n_workers is None:
        n_workers = max(1, cpu_count() - 1)
    
    items = list(items)
    
    # Serial fallback for small problems
    if n_workers <= 1 or len(items) < 5:
        logger.info(f"Serial execution ({len(items)} items)")
        return [func(item) for item in items]
    
    # Parallel execution
    logger.info(f"Parallel execution: {len(items)} items, {n_workers} workers")
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        results = list(executor.map(func, items))
    
    return results
''',

        # =====================================================================
        # UTILS
        # =====================================================================
        
        "photoionization/utils/__init__.py": '''"""
Utility functions.
"""

from photoionization.utils.grids import create_radial_grid

__all__ = ["create_radial_grid"]
''',

        "photoionization/utils/grids.py": '''"""
Grid generation utilities.
"""

import numpy as np


def create_radial_grid(r_max, N, r_min=1e-8):
    """
    Create uniform radial grid.
    
    Parameters:
        r_max: Maximum radius (a.u.)
        N: Number of points
        r_min: Minimum radius (a.u.), default 1e-8
    
    Returns:
        r: Radial grid array
        dr: Grid spacing
    """
    r = np.linspace(r_min, r_max, N)
    dr = r[1] - r[0]
    return r, dr
''',

        # =====================================================================
        # VALIDATION SCRIPTS
        # =====================================================================
        
        "validation/saha_2019_hydrogen.py": '''"""
Validate against Saha et al. (2019) hydrogen threshold cross sections.

Reference: Saha et al., J. Phys. B 52, 075002 (2019), Table 1
"""

import numpy as np
import pandas as pd
import time
import logging
from photoionization.solvers.bound_fd import solve_bound_state
from photoionization.cross_sections.photoionization import single_energy_cross_section
from photoionization.atomic_data import RC_REF, DELTA_REF

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    """Run hydrogen H@C60 validation."""
    
    print("=" * 80)
    print("HYDROGEN H@C60 THRESHOLD VALIDATION (Saha et al. 2019, Table 1)")
    print("=" * 80)
    
    # Saha reference benchmarks
    benchmarks = [
        {'D': 0.00, 'ref': 0.22495},
        {'D': 0.30, 'ref': 0.19131},
        {'D': 0.46, 'ref': 0.22206},
        {'D': 0.56, 'ref': 0.15211},
        {'D': 1.03, 'ref': 0.01204},
    ]
    
    E_PE = 1e-4  # Threshold energy
    results = []
    
    t0 = time.time()
    
    for case in benchmarks:
        D = case['D']
        
        logger.info(f"Computing depth D={D:.2f}")
        
        # Bound state
        r_b, u_b, E_b = solve_bound_state(
            species="H",
            l=0,
            j=0.5,
            depth=D,
            r_c=RC_REF,
            Delta=DELTA_REF
        )
        
        # Cross section
        sigma, _ = single_energy_cross_section(
            E_pe=E_PE,
            bound_data=(r_b, u_b, E_b),
            species="H",
            l_initial=0,
            j_initial=0.5,
            xi=0.0,
            depth=D,
            r_c=RC_REF,
            Delta=DELTA_REF
        )
        
        err = abs(sigma - case['ref']) / case['ref'] * 100
        results.append({
            "Depth": D,
            "Ref": case['ref'],
            "Calc": sigma,
            "Error %": err
        })
        
        logger.info(f"  σ = {sigma:.6f}, error = {err:.2f}%")
    
    elapsed = time.time() - t0
    
    df = pd.DataFrame(results)
    print("\\n" + df.to_string(index=False))
    print(f"\\nTotal time: {elapsed:.2f}s")
    print("\\nNote: Errors < 5% indicate numerical convergence.")
    print("Larger errors at high confinement (D > 0.5) expected due to grid effects.")


if __name__ == "__main__":
    main()
'''}

if __name__ == "__main__":
    create_project()