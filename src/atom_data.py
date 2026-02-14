from dataclasses import dataclass, field
from typing import Dict

# --- 1. Data Structures ---
@dataclass
class StateMeta:
    l: int              # Orbital angular momentum
    j: float            # Total angular momentum
    n_r: int            # Radial quantum number / Node count (previously radial_index)
@dataclass
class SpeciesMeta:
    xi: float           # Effective SOC strength
    states: Dict[str, StateMeta] = field(default_factory=dict)

ATOMIC_DATA = {

    "H": SpeciesMeta(
        xi=0.0,
        states={
            "1s1/2": StateMeta(
                l=0,
                j=0.5,
                n_r=0,
            ),
        }
    ),

    "Ar": SpeciesMeta(
        xi=2.1602e-5,  # SOC strength (approximate for all states)
        states={
            # Existing 3p states
            "3p3/2": StateMeta(l=1, j=1.5, n_r=1),
            "3p1/2": StateMeta(l=1, j=0.5, n_r=1),

            # --- NEW STATES ---
            # 4s states (j = 1/2 only)
            "4s1/2": StateMeta(l=0, j=0.5, n_r=3),

            # 3d states (j = 3/2 and 5/2)
            # Note: n_r is 0 because 3d is the first d-shell
            "3d3/2": StateMeta(l=2, j=1.5, n_r=0),
            "3d5/2": StateMeta(l=2, j=2.5, n_r=0),

            # 4d states (j = 3/2 and 5/2)
            "4d3/2": StateMeta(l=2, j=1.5, n_r=1),
            "4d5/2": StateMeta(l=2, j=2.5, n_r=1),
        }
    ),

    "Xe": SpeciesMeta(
        xi=1.3000e-4,
        states={
            "5p1/2": StateMeta(
                l=1,
                j=0.5,
                n_r=2,
            ),
            "5p3/2": StateMeta(
                l=1,
                j=1.5,
                n_r=2,
            ),
        }
    ),
}


# --- 3. Your Helper Function ---
def get_state_params(species, state_label):
    """Helper to unpack parameters."""
    if species not in ATOMIC_DATA:
        raise ValueError(f"Unknown species: {species}")
    
    s_meta = ATOMIC_DATA[species]
    if state_label not in s_meta.states:
        raise ValueError(f"Unknown state '{state_label}' for {species}")
    
    state = s_meta.states[state_label]
    # Now state.n_r exists and matches the dataclass field
    return state.l, state.j, state.n_r, s_meta.xi