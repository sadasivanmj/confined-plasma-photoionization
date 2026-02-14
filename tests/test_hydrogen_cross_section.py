from src.bound import solve_bound_state
from src.dipole import single_energy_cross_section

def test_hydrogen_threshold_cross_section():
    r, u, E = solve_bound_state(
        species="H",
        l=0,
        j=0.5
    )

    sigma, _ = single_energy_cross_section(
        E_pe=1e-4,
        bound_data=(r, u, E),
        species="H",
        l_initial=0,
        j_initial=0.5,
        xi=0.0
    )

    assert abs(sigma - 0.22495) / 0.22495 < 0.01
