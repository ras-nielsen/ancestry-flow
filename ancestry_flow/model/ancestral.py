"""Deep panmictic tail, deeper than ``T_spatial``.

Absorbs the bulk of deep pairwise coalescence mass so the spatial phase is not
forced to explain it by inventing ancient population structure.

The tail has its own time bins. With a single catch-all bin every pair surviving
the spatial phase would land there with probability one regardless of ``N_anc``,
making the gradient with respect to ``N_anc`` identically zero.

Because the phase is panmictic, all pairs entering it are exchangeable, so this
module produces one vector over bins that is broadcast across all ``(i, j)``.
"""

from __future__ import annotations

import jax.numpy as jnp

from .time_grid import TimeGrid
from .transition import coalescence_prob


def ancestral_bin_mass(log_N_anc: jnp.ndarray, grid: TimeGrid) -> jnp.ndarray:
    """(n_bins,) coalescence probability per bin for a pair entering the tail.

    Sums to exactly one: the catch-all takes whatever survives ``T_ancestral``.
    Spatial-bin entries are zero -- nothing that reaches the ancestral phase can
    be assigned to a bin more recent than it.
    """
    c = coalescence_prob(log_N_anc, jnp.asarray(grid.dt_anc))  # (T_anc,)
    surv_before = jnp.concatenate([jnp.ones(1, c.dtype), jnp.cumprod(1.0 - c)[:-1]])
    mass = surv_before * c  # (T_anc,) mass contributed by each ancestral step

    out = jnp.zeros(grid.n_bins, dtype=c.dtype)
    out = out.at[jnp.asarray(grid.bin_of_anc_step)].add(mass)
    return out.at[grid.catchall].set(jnp.prod(1.0 - c))
