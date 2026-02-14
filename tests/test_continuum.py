import numpy as np
from src.continuum import solve_continuum_raw
from src.normalization import energy_normalize_continuum

def test_continuum_is_finite():
    r, u = solve_continuum_raw(
        E=1.0,
        l=1,
        species="H"
    )
    u_n, _ = energy_normalize_continuum(
        r, u, E=1.0, ell=1, mu=0.0
    )
    assert np.isfinite(u_n).all()
