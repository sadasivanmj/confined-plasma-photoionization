from src.bound import solve_bound_state
from src.dipole import dipole_matrix_element

def test_dipole_linear_scaling():
    r, u, _ = solve_bound_state(species="H", l=0, j=0.5)
    D1 = dipole_matrix_element(r, u, r, u)
    D2 = dipole_matrix_element(r, 2*u, r, u)
    assert abs(D2 - 2*D1) < 1e-6

