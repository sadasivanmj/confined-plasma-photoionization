import numpy as np
from src.bound import solve_bound_state

def test_hydrogen_ground_state_energy():
    r, u, E = solve_bound_state(
        species="H",
        l=0,
        j=0.5
    )
    assert abs(E + 0.5) < 1e-4
