# first line: 64
@memory.cache
def cached_bound_state(species, l, j, n_r, xi, mu, depth, r_max):
    return solve_bound_state(
        species=species,
        l=l,
        j=j,
        radial_index=n_r,
        xi=xi,
        mu=mu,
        depth=depth,
        r_max=r_max,
    )
