# first line: 78
@memory.cache
def compute_sigma(mu=0.0, depth=None):
    """
    Compute total and partial photoionization cross section
    for a given (mu, depth) configuration.
    Cached per configuration.
    """

    r_b, u_b, E_b = cached_bound_state(
        SPECIES,
        L_INIT,
        J_INIT,
        N_R,
        XI,
        mu,
        depth,
        R_MAX,
    )

    sigma_tot = np.zeros_like(E_GRID)
    sigma_p   = np.zeros_like(E_GRID)

    for i, E in enumerate(E_GRID):
        s, det = single_energy_cross_section(
            E_pe=E,
            bound_data=(r_b, u_b, E_b),
            species=SPECIES,
            l_initial=L_INIT,
            j_initial=J_INIT,
            xi=XI,
            depth=depth,
            mu=mu,
        )
        sigma_tot[i] = s
        sigma_p[i]   = det.get("sigma_l1_j1.5", 0.0)

    return sigma_tot, sigma_p
