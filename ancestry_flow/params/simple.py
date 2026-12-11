"""Hand-built model instances with known answers.

These are not parameterisations to be fitted -- they are fixtures for the
acceptance tests and for the msprime cross-checks, where the whole point is that
``(N, D)`` is specified exactly and the truth is known analytically or by
simulation.
"""

from __future__ import annotations

import numpy as np

from ..grid.base import Grid
from ..model.time_grid import TimeGrid
from ..model.transition import Stencil

# exp(-690) underflows to ~1e-300, so this is an exact zero in the softmax while
# staying finite for autodiff
PROPENSITY_FLOOR = np.exp(-690.0)


def constant_size(grid: Grid, time: TimeGrid, Ne: float) -> np.ndarray:
    """(T+1, K) log sizes, flat in space and time."""
    return np.full((time.n_steps + 1, grid.n_cells), np.log(Ne))


def dispersal_from_backward(M_per_step: np.ndarray, equal_sizes: bool = True) -> np.ndarray:
    """Dense ``log_D[t, j, i]`` reproducing a target backward matrix.

    Only valid when sizes are equal across pixels, in which case
    ``M[i, j] = D[j, i] / sum_l D[l, i]`` and a column-stochastic ``D`` in
    ``[j, i]`` orientation gives ``M`` exactly.  This lets a test state its
    intent as "migration probability m per step" without having to reason
    backwards through the normalisation.
    """
    if not equal_sizes:
        raise ValueError(
            "this shortcut assumes equal N across pixels; with unequal sizes the "
            "backward matrix is not a pure function of D and you must build D directly"
        )
    D = np.swapaxes(np.asarray(M_per_step), -1, -2)  # [t, j, i]
    # Floor rather than allow -inf. softmax maps -inf to an exact zero, which is
    # what we want numerically, but its gradient is 0 * -inf = nan and that
    # poisons every finite entry in the same row under reverse mode.
    return np.log(np.maximum(D, PROPENSITY_FLOOR))


def island_migration(grid: Grid, time: TimeGrid, m_per_generation: float) -> np.ndarray:
    """Symmetric island model: every pixel exchanges with every other.

    Migration probability per *step* is ``m * dt[t]``, so the continuous-time
    rate is held fixed as the grid is refined. Requires a uniform time grid deep
    enough that ``m * dt < 1/(K-1)``; raises otherwise rather than silently
    producing a non-stochastic matrix.
    """
    K, T = grid.n_cells, time.n_steps
    m_step = m_per_generation * time.dt  # (T,)
    if np.any(m_step * (K - 1) >= 1.0):
        raise ValueError(
            f"m*dt*(K-1) reaches {float((m_step * (K - 1)).max()):.3g}; "
            "use a finer or uniform time grid"
        )
    M = np.zeros((T, K, K))
    off = np.ones((K, K)) - np.eye(K)
    M += m_step[:, None, None] * off[None]
    M += (1.0 - m_step[:, None, None] * (K - 1)) * np.eye(K)[None]
    return dispersal_from_backward(M)


def stepping_stone(grid: Grid, time: TimeGrid, m_per_generation: float) -> np.ndarray:
    """Nearest-neighbour migration on the grid's adjacency, rows renormalised."""
    K, T = grid.n_cells, time.n_steps
    adj = np.zeros((K, K))
    for i, nb in enumerate(grid.neighbours):
        adj[i, nb] = 1.0

    m_step = m_per_generation * time.dt
    deg = adj.sum(1)
    if np.any(m_step[:, None] * deg[None, :] >= 1.0):
        raise ValueError("m*dt*degree >= 1; use a finer time grid")

    M = m_step[:, None, None] * adj[None] + (
        1.0 - m_step[:, None, None] * deg[None, :, None]
    ) * np.eye(K)[None]
    return dispersal_from_backward(M)


def to_sparse_log_D(log_D_dense: np.ndarray, stencil: Stencil) -> np.ndarray:
    """Gather a dense ``[t, j, i]`` field onto the destination-indexed stencil.

    Only meaningful when ``log_D_dense`` is already supported on the stencil;
    :func:`check_stencil_supported` verifies that.
    """
    T = log_D_dense.shape[0]
    K, s = stencil.idx.shape
    out = np.full((T, K, s), -690.0)  # padded slots; masked out downstream anyway
    for i in range(K):
        for a in range(s):
            if stencil.mask[i, a]:
                out[:, i, a] = log_D_dense[:, stencil.idx[i, a], i]
    return out


def check_stencil_supported(log_D_dense: np.ndarray, stencil: Stencil, tol: float = -50.0) -> None:
    """Raise if the dense field has appreciable mass off the stencil.

    Guards the dense-vs-sparse equivalence test: the two paths agree only when the
    dispersal field is actually stencil-supported, and it is easy to build a test
    fixture that quietly is not.
    """
    K = stencil.n_cells
    on = np.zeros((K, K), dtype=bool)
    for i in range(K):
        for a in range(s := stencil.width):
            if stencil.mask[i, a]:
                on[stencil.idx[i, a], i] = True
    off_mass = log_D_dense[:, ~on]
    if off_mass.size and np.any(off_mass > tol):
        raise ValueError(
            f"dense dispersal field has off-stencil entries up to log D = "
            f"{float(off_mass.max()):.3g}; the sparse path cannot represent it"
        )
