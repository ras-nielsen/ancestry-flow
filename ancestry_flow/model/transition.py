"""Forward parameters -> backward migration matrix and within-step coalescence.

The backward (coalescent) migration matrix is always derived from a forward
dispersal field and the population sizes, never a free parameter (a free ``M``
would let ancestry flow out of empty pixels).

    M[t, i, j] = N[t+1, j] * D[t, j, i] / sum_l N[t+1, l] * D[t, l, i]

Read this as: a lineage in pixel ``i`` during step ``t`` had its parent in pixel
``j``, with probability proportional to the number of candidate parents there
(``N[t+1, j]``) times their propensity to place offspring in ``i``
(``D[t, j, i]``).  Rows of ``M[t]`` sum to one and pixels with ``N -> 0``
contribute no ancestry automatically.

Array conventions
-----------------
``log_N``   (T+1, K)   log effective size; ``log_N[T]`` is the boundary value
                       handed to the ancestral phase.
``log_D``   (T, K, K)  ``log_D[t, j, i]`` is source ``j`` -> destination ``i``.
``M``       (T, K, K)  ``M[t, i, j]`` is destination ``i`` -> source ``j``,
                       i.e. already transposed relative to ``D``. Row-stochastic.

Sparse form.  ``log_D_sp`` has shape ``(T, K, s)`` and is *destination indexed*:
``log_D_sp[t, i, a]`` is the propensity from ``stencil.idx[i, a]`` into ``i``.
This is the orientation the backward matrix needs, so no transpose is required
in the hot loop.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np


# ---------------------------------------------------------------------------
# within-step coalescence
# ---------------------------------------------------------------------------


def _series_threshold(dtype) -> float:
    """Crossover ``u = r*dt`` below which the series beats the closed form.

    The closed form ``1/u - 1/(e^u - 1)`` subtracts two quantities of size ``1/u``
    to get an answer of size ``1/2``, so it loses ``log10(2/u)`` digits.  The
    series truncated after ``u^5`` has relative error ``~u^7 / 6e5``.  Balancing
    the two gives the crossover below, which lands at ~0.04 in float64 and ~0.7
    in float32.
    """
    eps = float(np.finfo(dtype).eps)
    return float((6.0e5 * eps) ** (1.0 / 7.0))


def coalescence_prob(
    log_N: jnp.ndarray, dt: jnp.ndarray, log_pi: jnp.ndarray | None = None
) -> jnp.ndarray:
    """``c[t, k]``: probability two lineages in pixel ``k`` coalesce during step ``t``.

    ``c = pi * (1 - exp(-dt / (2N)))``, with ``expm1`` so it stays accurate when the
    exponent is small, which it is for every recent step.

    Occupancy ``pi`` and size ``N`` are separate: ``pi`` says whether anyone is
    there, ``N`` how many given occupancy. (Depopulating via ``N -> 0`` would
    instead drive the coalescence probability to one.)

    Parameters
    ----------
    log_N : (T, K) or (K,)
        Log size *given occupancy*.
    dt : (T,) or scalar
    log_pi : (T, K) or (K,), optional
        Log occupancy. ``None`` means fully occupied everywhere.
    """
    r = jnp.exp(-jnp.log(2.0) - log_N)  # 1 / (2N)
    u = r * jnp.asarray(dt)[..., None] if jnp.ndim(log_N) == 2 else r * dt
    c = -jnp.expm1(-u)
    return c if log_pi is None else c * jnp.exp(log_pi)


def ancestral_weight(
    log_N_next: jnp.ndarray, log_pi_next: jnp.ndarray | None = None
) -> jnp.ndarray:
    """Log weight a pixel carries as a source of ancestry: ``log(pi * N)``.

    An empty pixel has no potential parents whatever its notional size, so it must
    contribute exactly nothing to the backward matrix. Because the backward matrix
    is a softmax, a very negative log weight gives an exactly-negligible
    contribution without any special-casing.
    """
    return log_N_next if log_pi_next is None else log_N_next + log_pi_next


def conditional_mean_time(log_N: jnp.ndarray, dt: jnp.ndarray) -> jnp.ndarray:
    """``tau[t, k] = E[time of coalescence | it happened during step t]``.

    For ``X ~ Exp(r)``,
    ``E[X | X < dt] = 1/r - dt*exp(-r*dt)/(1 - exp(-r*dt)) = dt*(1/u - 1/(e^u - 1))``
    with ``u = r*dt``. Two branches, selected by :func:`_series_threshold`; both
    are exercised by the unit tests against high-precision quadrature.

    The double-``where`` is deliberate: a single ``where`` still evaluates the
    unselected branch, and its gradient at ``u = 0`` is ``nan``, which poisons the
    selected branch under reverse mode.
    """
    r = jnp.exp(-jnp.log(2.0) - log_N)
    dt_b = jnp.asarray(dt)[..., None] if jnp.ndim(log_N) == 2 else jnp.asarray(dt)
    u = r * dt_b

    u0 = _series_threshold(u.dtype)
    small = u < u0

    u_safe_big = jnp.where(small, u0, u)
    exact = 1.0 / u_safe_big - 1.0 / jnp.expm1(u_safe_big)

    u_safe_small = jnp.where(small, u, 0.0)
    u2 = u_safe_small * u_safe_small
    # 1/2 - u/12 + u^3/720 - u^5/30240
    series = 0.5 - u_safe_small / 12.0 + u_safe_small * u2 / 720.0 - u_safe_small * u2 * u2 / 30240.0

    return dt_b * jnp.where(small, series, exact)


# ---------------------------------------------------------------------------
# spatial stencil
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Stencil:
    """Fixed sparsity pattern for the dispersal operator.

    ``idx[i, a]`` is the ``a``-th potential source pixel for destination ``i``,
    padded to a uniform width ``s``; ``mask[i, a]`` marks the real entries.
    Padding exists because H3 has twelve pentagons and land masking makes the
    degree non-uniform, and JAX wants rectangular arrays.

    The stencil must be *symmetric* (``j`` is a source for ``i`` iff ``i`` is a
    source for ``j``) so that the same index array serves both contractions in
    ``M W M^T``.  Enforced at construction.
    """

    idx: np.ndarray  # (K, s) int
    mask: np.ndarray  # (K, s) bool
    n_cells: int

    @property
    def width(self) -> int:
        return int(self.idx.shape[1])

    def __post_init__(self) -> None:
        pairs = {
            (i, int(j))
            for i in range(self.n_cells)
            for a, j in enumerate(self.idx[i])
            if self.mask[i, a]
        }
        missing = {(i, j) for (i, j) in pairs if (j, i) not in pairs}
        if missing:
            raise ValueError(
                f"stencil is not symmetric; {len(missing)} one-way edges, e.g. {sorted(missing)[:3]}"
            )

    @staticmethod
    def from_neighbours(neighbours: list[list[int]], include_self: bool = True) -> "Stencil":
        """Build from a per-cell neighbour list, padding to the maximum degree."""
        K = len(neighbours)
        rows = []
        for i, nb in enumerate(neighbours):
            row = ([i] if include_self else []) + [j for j in nb if j != i]
            rows.append(row)
        s = max(len(r) for r in rows)
        idx = np.zeros((K, s), dtype=np.int64)
        mask = np.zeros((K, s), dtype=bool)
        for i, r in enumerate(rows):
            idx[i, : len(r)] = r
            mask[i, : len(r)] = True
        return Stencil(idx=idx, mask=mask, n_cells=K)


# ---------------------------------------------------------------------------
# backward migration matrix
# ---------------------------------------------------------------------------


def backward_matrix_dense(log_N_next: jnp.ndarray, log_D: jnp.ndarray) -> jnp.ndarray:
    """``M[i, j]`` for a single step. ``log_N_next`` is (K,), ``log_D`` is (K, K) as [j, i]."""
    logits = log_N_next[None, :] + log_D.T  # [i, j]
    return jax.nn.softmax(logits, axis=1)


def backward_matrix_sparse(
    log_N_next: jnp.ndarray, log_D_sp: jnp.ndarray, stencil: Stencil
) -> jnp.ndarray:
    """``(K, s)`` row-stochastic weights over each destination's source slots.

    ``out[i, a]`` is the probability that a lineage in ``i`` descends from
    ``stencil.idx[i, a]``. Masked slots receive exactly zero.
    """
    idx = jnp.asarray(stencil.idx)
    mask = jnp.asarray(stencil.mask)
    logits = log_N_next[idx] + log_D_sp
    logits = jnp.where(mask, logits, -jnp.inf)
    return jax.nn.softmax(logits, axis=1)


def sparse_to_dense_D(log_D_sp: jnp.ndarray, stencil: Stencil, fill: float = -1e30) -> jnp.ndarray:
    """Scatter a destination-indexed sparse field into a dense ``(K, K)`` [j, i] field.

    Only used to check the dense and sparse recursions against each other; it is
    not on any hot path.
    """
    K = stencil.n_cells
    mask = jnp.asarray(stencil.mask).reshape(-1)
    dest = jnp.repeat(jnp.arange(K), stencil.width)
    # Padded slots carry index 0, which collides with a real self-transition and
    # would overwrite it -- scatter order among duplicate indices is unspecified.
    # Send them to a scratch row instead and drop it.
    src = jnp.where(mask, jnp.asarray(stencil.idx).reshape(-1), K)
    dense = jnp.full((K + 1, K), fill, dtype=log_D_sp.dtype)
    return dense.at[src, dest].set(log_D_sp.reshape(-1))[:K]


def all_backward_matrices(log_N: jnp.ndarray, log_D: jnp.ndarray) -> jnp.ndarray:
    """``(T, K, K)``, dense. Materialising all of these is only sane at toy sizes."""
    return jax.vmap(backward_matrix_dense)(log_N[1:], log_D)
