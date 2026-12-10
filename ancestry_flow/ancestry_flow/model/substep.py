"""Cut the timeline *at* the colonisation times instead of rounding them onto it.

With per-step fractional occupancy, the objective has a crease each time an
arrival crosses a step edge. Here the fixed step edges and the arrival times are
merged into one sorted list of boundaries, so within every sub-interval a deme is
either present throughout or absent throughout (occupancy exactly 0 or 1).
Moving an arrival only changes sub-interval lengths, smoothly.

* **The count is static**: ``T + K`` sub-intervals from ``T + 1 + K``
  boundaries; only the lengths depend on the parameters. Zero-length
  sub-intervals are legitimate and contribute nothing.
* **The gradient is carried by the lengths**: occupancy is a hard indicator.

Cost is about ``(T + K) / T``, doubled with the founding pulse on (the default),
since each sub-interval then applies migration plus the founding admixtures at
its deep boundary (see :func:`founding_pulse`).
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .time_grid import TimeGrid


class SubGrid(NamedTuple):
    """A time grid whose boundaries include the arrival times.

    Attributes
    ----------
    dt : (T + K,)
        Sub-interval lengths. Some are exactly zero, by construction.
    parent : (T + K,) int
        Index of the original step containing each sub-interval, for gathering
        anything defined per step -- sizes, migration rates, bin membership.
    occupied : (T + K + 1, K)
        1 where the deme exists, 0 where it does not, and nothing between. Carries
        one extra row so it has the same ``(n + 1, K)`` layout the recursions
        already consume: entry ``i`` is occupancy during sub-interval ``i`` and the
        last row is the deep boundary.
    edges : (T + K + 1,)
        The merged boundaries themselves, ascending into the past.
    """

    dt: jnp.ndarray
    parent: jnp.ndarray
    occupied: jnp.ndarray
    edges: jnp.ndarray


COINCIDENT = 1e-9
"""Fraction of the spatial phase within which two boundaries are the same instant.

The length between two boundaries that should coincide is a cancellation
(exactly 0 or ~1e-12 depending on rounding), and ``params.edge_migration.to_log_D``
switches on ``mu*dt > 0`` between the leave probability and the log floor, so
rounding noise would cause large jumps (and eager vs compiled disagreement).
Tied boundaries are common: an isotropic front founds whole distance classes at
once. Boundaries closer than ``COINCIDENT * t_spatial`` are therefore snapped to
one value, giving an exactly zero-length interval. Snapping boundaries rather
than clamping ``dt`` keeps total elapsed time exact (lengths telescope).
"""


def _snap(m: jnp.ndarray, tol: float) -> jnp.ndarray:
    """Collapse each run of boundaries within ``tol`` onto the run's first value.

    ``m`` must be ascending. A running maximum over the run-start values is
    exactly the forward fill, because the starts are themselves ascending.
    """
    starts = jnp.concatenate([jnp.ones((1,), bool), (m[1:] - m[:-1]) >= tol])
    return jax.lax.cummax(jnp.where(starts, m, -jnp.inf))


def build(time: TimeGrid, arrival: jnp.ndarray) -> SubGrid:
    """Merge ``time``'s step edges with ``arrival`` into sub-intervals.

    ``arrival[k]`` is when deme ``k`` came into existence, in generations before
    the present, so deme ``k`` exists at times *more recent* than ``arrival[k]``.
    Arrivals are clipped into ``[0, t_spatial]``: one deeper than the spatial phase
    means occupied throughout, one at or below zero means never occupied, and both
    are represented exactly by a clipped boundary with a zero-length interval.
    """
    edges = jnp.asarray(time.edges, dtype=jnp.result_type(float))
    a = jnp.clip(jnp.asarray(arrival, dtype=edges.dtype), 0.0, edges[-1])
    T = time.n_steps

    vals = jnp.concatenate([edges, a])
    is_edge = jnp.concatenate([jnp.ones_like(edges), jnp.zeros_like(a)])
    order = jnp.argsort(vals)
    merged, from_edge = _snap(vals[order], COINCIDENT * float(time.edges[-1])), is_edge[order]
    # Arrivals move with their snapped boundaries, so later comparisons against
    # a boundary are exact. See COINCIDENT.
    a = merged[jnp.argsort(order)[edges.shape[0]:]]

    # Original step containing each sub-interval: number of step edges at or
    # before its left boundary, minus one (no comparison of traced boundaries).
    parent = jnp.clip(jnp.cumsum(from_edge).astype(int) - 1, 0, T - 1)[:-1]

    dt = merged[1:] - merged[:-1]
    # Present during a sub-interval iff the arrival is at least its deep boundary.
    occ = (a[None, :] >= merged[1:, None]).astype(edges.dtype)
    # Deep boundary: occupied iff the deme predates the spatial phase (the
    # origin; arrivals are clipped at t_spatial).
    boundary = (a >= edges[-1]).astype(edges.dtype)[None, :]
    return SubGrid(dt=dt, parent=parent,
                   occupied=jnp.concatenate([occ, boundary], axis=0), edges=merged)


def founding_pulse(sub: SubGrid) -> jnp.ndarray:
    """``(T + K, K)``: 1 where deme ``k``'s founding sits at the deep end of
    sub-interval ``t`` -- occupied during ``t``, gone during ``t + 1``.

    The founding is applied as an instantaneous admixture at its own boundary
    rather than folded into the interval's migration matrix; folding it in makes
    the criterion discontinuous in the arrival times when an arrival crosses a
    step edge. The pulse weights are the direction softmax over ``pi N D``, from
    which the interval length cancels.
    """
    occ = sub.occupied
    return ((occ[:-1] > 0.0) & (occ[1:] <= 0.0)).astype(sub.dt.dtype)


PULSE_TOL = 1.0
"""Generations by which a founding source must predate the founding it feeds.

The model is discontinuous at exact simultaneity of founding times, and
isotropic fronts produce near-ties (up to soft-min fuzz of a fraction of a
generation), so floating-point tie-breaking would cause random jumps. A founding
at instant ``b`` may draw only from demes founded at least ``PULSE_TOL`` before
``b``: far below the step length, far above float jitter and soft-min fuzz.
Simultaneously founded demes thus never source each other, matching msprime,
where simultaneous splits draw from common ancestors.
"""


def pulse_source_occupancy(sub: SubGrid, arrival: jnp.ndarray,
                           tol: float = PULSE_TOL) -> jnp.ndarray:
    """``(T + K, K)``: 1 where deme ``j`` may source a founding pulse at the
    deep boundary of sub-interval ``t`` -- founded at least ``tol`` earlier.

    Use as the occupancy behind the pulse rows (``pulse_log_pi``) in place of
    the next interval's occupancy, whose comparisons flip at floating-point
    granularity when foundings tie. See :data:`PULSE_TOL`.
    """
    a = jnp.clip(jnp.asarray(arrival, dtype=sub.edges.dtype), 0.0, sub.edges[-1])
    b = sub.edges[1:]  # the instant of any pulse at interval t's deep end
    return (a[None, :] >= b[:, None] + tol).astype(sub.dt.dtype)


def edge_indicator(sub: SubGrid, times: jnp.ndarray) -> jnp.ndarray:
    """``(len(times), T + K)``: 1 exactly at the sub-interval whose *recent*
    boundary is each time, 0 elsewhere.

    Maps step-edge times (e.g. sampling times) onto sub-intervals by boundary
    value, since the boundary's index is traced. On ties (an arrival clipped to
    0 or exactly on a step edge) the first occurrence wins, i.e. the state before
    any zero-length interval's founding pulse.
    """
    e = sub.edges[:-1]  # recent boundary of each sub-interval
    eq = e[None, :] == jnp.asarray(times, dtype=sub.edges.dtype)[:, None]
    first = jnp.cumsum(eq, axis=1) == 1
    return (eq & first).astype(sub.dt.dtype)


def bin_indicator(time: TimeGrid, sub: SubGrid) -> jnp.ndarray:
    """``(n_bins, T + K)`` one-hot bin membership, inherited from the parent step.

    The assignment jumps when an arrival crosses a step edge, but the affected
    sub-interval then has zero length, so the criterion stays continuous.
    """
    bin_of_step = jnp.asarray(time.bin_of_step)
    b = bin_of_step[sub.parent]
    return (b[None, :] == jnp.arange(time.n_bins)[:, None]).astype(sub.dt.dtype)


def gather(per_step: jnp.ndarray, sub: SubGrid) -> jnp.ndarray:
    """Expand anything defined per step onto the sub-intervals."""
    return jnp.asarray(per_step)[sub.parent]


def gather_edges(per_edge: jnp.ndarray, sub: SubGrid) -> jnp.ndarray:
    """Expand an ``(T + 1, ...)`` per-step-edge quantity onto ``(T + K + 1, ...)``.

    Sizes are carried per step *edge*. A sub-interval takes its parent step's
    value, and the extra final row repeats the deep boundary.
    """
    x = jnp.asarray(per_edge)
    return jnp.concatenate([x[sub.parent], x[-1:]], axis=0)


def check(time: TimeGrid, sub: SubGrid, atol: float = 1e-8) -> dict:
    """Structural invariants, for tests and for eyeballing a new scenario."""
    dt = np.asarray(sub.dt)
    occ = np.asarray(sub.occupied)
    return {
        "n_sub": int(dt.shape[0]),
        "expected": int(time.n_steps + occ.shape[1]),
        "spans_phase": bool(abs(dt.sum() - float(time.edges[-1])) < atol),
        "no_negative": bool((dt >= -atol).all()),
        "occupancy_is_binary": bool(np.all((occ == 0.0) | (occ == 1.0))),
        "n_zero_length": int((dt <= atol).sum()),
        "monotone_occupancy": bool(np.all(np.diff(occ, axis=0) <= atol)),
    }
