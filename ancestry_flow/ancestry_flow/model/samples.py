"""Samples (including ancient DNA) and prediction for observed pairs.

A sample is a ``(pixel, time_step)`` pair. Distinct combinations are *cells*; a
few thousand at most, and every genome sharing a cell has the same prediction.

Two passes, running in opposite temporal directions, which is why they cannot be
fused into one scan:

``U`` -- from the **backward** scan (deep past toward the present).
    ``U[c][:, k]`` is the bin distribution for a pair with one lineage in pixel
    ``k`` and the other at cell ``c``'s pixel, both at cell ``c``'s step. Read out
    of the pair state as it passes each sampling step; storage ``(C, B, K)``,
    which is small.

``V`` -- from the **forward** scan (present toward the past).
    ``V[c][s, k]`` is the probability that cell ``c``'s single lineage sits in
    pixel ``k`` at step ``s >= step_c``. No coalescence happens during this
    stretch, because the older sample's lineage does not exist yet, so the single
    lineage propagation is exact.

For a pair ``(a, b)`` with ``step_a <= step_b`` (``a`` the more recent sample)::

    pred[a, b, :] = sum_k V[a][step_b, k] * U[b][:, k]

Sampling at the same step is the special case ``V[a][step_a] = delta_{pixel_a}``,
which reduces the contraction to a lookup and must reproduce the same-step
(modern-only) answer exactly (tested).

Memory: ``V`` is stored at every distinct sampling step, ``C x S x K``; with
modern samples only ``S = 1``, but it grows quickly with a rich aDNA design.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .recursion_binned import Tap
from .transition import (
    Stencil,
    ancestral_weight,
    backward_matrix_dense,
    backward_matrix_sparse,
)


@dataclass(frozen=True)
class SampleCells:
    """Distinct ``(pixel, step)`` combinations in the dataset.

    ``step`` indexes the spatial-phase time grid, with 0 the present. Samples
    deeper than the spatial phase are not representable and are rejected here
    rather than silently clamped.
    """

    pixel: np.ndarray  # (C,) int
    step: np.ndarray  # (C,) int
    n_pixels: int
    n_steps: int

    def __post_init__(self) -> None:
        if np.any(self.step < 0) or np.any(self.step >= self.n_steps):
            raise ValueError("sample steps must lie inside the spatial phase")
        if np.any(self.pixel < 0) or np.any(self.pixel >= self.n_pixels):
            raise ValueError("sample pixels out of range")
        seen = set(zip(self.pixel.tolist(), self.step.tolist()))
        if len(seen) != len(self.pixel):
            raise ValueError("sample cells must be distinct; group duplicates first")

    @property
    def n_cells(self) -> int:
        return int(len(self.pixel))

    @property
    def sampled_steps(self) -> np.ndarray:
        """Distinct sampling steps, ascending (present first)."""
        return np.unique(self.step)

    @property
    def step_slot(self) -> np.ndarray:
        """(C,) index of each cell's step within :attr:`sampled_steps`."""
        return np.searchsorted(self.sampled_steps, self.step)

    @staticmethod
    def from_samples(pixel, step, n_pixels: int, n_steps: int):
        """Group raw per-genome ``(pixel, step)`` into cells.

        Returns ``(cells, cell_of_sample)`` so callers can map genomes back.
        """
        pixel = np.asarray(pixel, dtype=np.int64)
        step = np.asarray(step, dtype=np.int64)
        key = np.stack([pixel, step], axis=1)
        uniq, inverse = np.unique(key, axis=0, return_inverse=True)
        cells = SampleCells(
            pixel=uniq[:, 0], step=uniq[:, 1], n_pixels=n_pixels, n_steps=n_steps
        )
        return cells, inverse


# ---------------------------------------------------------------------------
# backward pass: read the pair state at each sampling step
# ---------------------------------------------------------------------------


def column_tap(cells: SampleCells, n_bins: int, hits: jnp.ndarray | None = None) -> Tap:
    """Accumulate ``U``: the pair-state columns at each cell's own sampling step.

    Storing the whole pair state at every step would cost ``T x B x K^2``. This
    keeps only the ``C`` columns actually needed, at ``C x B x K``.

    ``hits`` -- ``(C, T)``, optional -- overrides the ``step == t`` test with a
    per-cell per-step indicator. This is how sampling survives the sub-grid,
    where a cell's step index is not its sub-interval index: pass
    :func:`model.substep.edge_indicator` of the cells' sampling times. May be
    traced (on the sub-grid it depends on the arrivals).
    """
    pixel = jnp.asarray(cells.pixel)
    step = jnp.asarray(cells.step)
    init = jnp.zeros((cells.n_cells, n_bins, cells.n_pixels))

    def update(acc, W, t):
        # W is (B, K, K); take the columns for every cell's pixel -> (C, B, K)
        cols = jnp.moveaxis(W[:, :, pixel], -1, 0)
        hit = jnp.where(step == t, 1.0, 0.0) if hits is None else hits[:, t]
        return acc + hit[:, None, None] * cols

    return Tap(init=init, update=update)


# ---------------------------------------------------------------------------
# forward pass: propagate each sample's single lineage into the past
# ---------------------------------------------------------------------------


def lineage_locations(
    log_N: jnp.ndarray,
    log_D: jnp.ndarray,
    cells: SampleCells,
    stencil: Stencil | None = None,
    log_pi: jnp.ndarray | None = None,
    founding_pulse: jnp.ndarray | None = None,
    pulse_log_pi: jnp.ndarray | None = None,
    hits: tuple[jnp.ndarray, jnp.ndarray] | None = None,
    dt: jnp.ndarray | None = None,
    remat: bool = False,
    split=None,
) -> jnp.ndarray:
    """``V`` of shape ``(C, S, K)`` -- lineage location distributions.

    ``V[c, s]`` is where cell ``c``'s lineage sits at ``sampled_steps[s]``. It is
    identically zero for steps more recent than the cell's own sampling step,
    since the lineage does not exist yet.

    ``founding_pulse`` must match what the pair recursion was given -- see
    :func:`model.recursion_binned.binned_coalescence`. The single lineage takes
    the same event-driven transitions: migrate among the demes alive during the
    step, then the founding admixtures at the step's deep boundary.

    ``hits`` -- ``(cell_hits (C, T), sampled_hits (S, T))``, optional -- replaces
    the ``step == t`` tests on the sub-grid, where step indices and scan indices
    differ; see :func:`column_tap` and :func:`model.substep.edge_indicator`.

    ``dt`` -- ``(T,)``, optional -- makes a zero-length interval's migration
    exactly the identity, as the pair recursion does. Pass it whenever the grid
    can contain zero-length intervals (any sub-grid); without it the two passes
    disagree there. See ``binned_coalescence``'s ``timed`` gate.

    ``remat`` checkpoints the backward pass exactly as the pair recursion does
    (the carry here is ``(C, K)`` rather than ``(B, K, K)``).

    ``split`` -- as in the pair recursion: step ``t``'s migration is applied
    ``split[t]`` times, and ``log_D`` is the field for one part. Must match
    what the pair recursion was given.
    """
    if founding_pulse is not None and log_pi is None:
        raise ValueError("founding_pulse requires log_pi")
    C, K = cells.n_cells, cells.n_pixels
    sampled = jnp.asarray(cells.sampled_steps)
    S = len(cells.sampled_steps)

    pixel = jnp.asarray(cells.pixel)
    step = jnp.asarray(cells.step)
    onehot = jax.nn.one_hot(pixel, K, dtype=log_N.dtype)  # (C, K)
    idx = jnp.asarray(stencil.idx) if stencil is not None else None
    if stencil is not None:
        self_slot = jnp.asarray(
            (stencil.idx == np.arange(stencil.n_cells)[:, None]) & stencil.mask
        ).astype(log_N.dtype)

    def push(V, w):
        """One backward transition of the location distribution, sparse form."""
        # V[c, j] <- sum_a w[i, a] V[c, i] for j = idx[i, a]: a scatter, done
        # as a gather on the transpose to stay inside XLA's fast path
        return sum(
            jnp.zeros_like(V).at[:, idx[:, a]].add(w[:, a][None, :] * V)
            for a in range(idx.shape[1])
        )

    def body(carry, xs):
        V, rec = carry
        src_w, log_D_t, t = xs["main"]
        live = None if dt is None else (xs["dt"] > 0.0)

        # a cell's lineage appears at its own sampling step
        born = ((step == t) if hits is None else (hits[0][:, t] > 0.0))[:, None]
        V = jnp.where(born, onehot, V)

        # record before propagating, so a pair sampled at the same step sees the
        # delta and the contraction degenerates to a lookup
        hit = jnp.where(sampled == t, 1.0, 0.0) if hits is None else hits[1][:, t]
        rec = rec + hit[None, :, None] * V[:, None, :]

        if stencil is None:
            M = backward_matrix_dense(src_w, log_D_t)
            if live is not None:
                M = jnp.where(live, M, jnp.eye(K, dtype=M.dtype))
            move = lambda X: X @ M  # noqa: E731
        else:
            w = backward_matrix_sparse(src_w, log_D_t, stencil)
            if live is not None:
                w = jnp.where(live, w, self_slot)
            move = lambda X: push(X, w)  # noqa: E731
        if n_max == 1:
            V = move(V)
        else:
            n_t = xs["split"]
            V = jax.lax.fori_loop(
                0, n_max, lambda j, X: jax.lax.cond(j < n_t, move, lambda Y: Y, X), V)

        # founding admixtures at the deep boundary of step t, skipped on
        # intervals with no founding. Same gate as the pair recursion; see
        # binned_coalescence.
        if founding_pulse is not None:
            src_next_t, dying_t = xs["pulse"]

            def admix(V):
                if stencil is None:
                    A = backward_matrix_dense(src_next_t, log_D_t)
                    A = jnp.where(dying_t[:, None] > 0.0, A, jnp.eye(K, dtype=A.dtype))
                    return V @ A
                wA = backward_matrix_sparse(src_next_t, log_D_t, stencil)
                wA = jnp.where(dying_t[:, None] > 0.0, wA, self_slot)
                return push(V, wA)

            V = jax.lax.cond(jnp.any(dying_t > 0.0), admix, lambda V: V, V)
        return (V, rec), None

    T = log_D.shape[0]
    init = (jnp.zeros((C, K), dtype=log_N.dtype), jnp.zeros((C, S, K), dtype=log_N.dtype))
    src_weight = ancestral_weight(
        log_N[1:],
        None if log_pi is None else (log_pi[:-1] if founding_pulse is not None else log_pi[1:]),
    )
    xs = {"main": (src_weight, log_D, jnp.arange(T))}
    if dt is not None:
        xs["dt"] = jnp.asarray(dt)
    from .recursion_binned import _resolve_split
    split_arr, n_max = _resolve_split(split, T)
    if n_max > 1:
        xs["split"] = split_arr
    if founding_pulse is not None:
        xs["pulse"] = (
            ancestral_weight(log_N[1:],
                             log_pi[1:] if pulse_log_pi is None else pulse_log_pi),
            jnp.asarray(founding_pulse),
        )
    from .recursion_binned import _scan_forward_checkpointed

    (_, rec), _ = _scan_forward_checkpointed(body, init, xs, T, remat)
    return rec


# ---------------------------------------------------------------------------
# prediction
# ---------------------------------------------------------------------------


def canonicalise_pairs(cells: SampleCells, pair_a, pair_b) -> tuple[np.ndarray, np.ndarray]:
    """Order each pair so the first element is the *more recent* sample.

    The two-pass scheme is not symmetric -- it propagates the younger lineage
    forward to meet the older one -- so the pair list has to be oriented before
    use.
    """
    a = np.asarray(pair_a, dtype=np.int64)
    b = np.asarray(pair_b, dtype=np.int64)
    swap = cells.step[a] > cells.step[b]
    return np.where(swap, b, a), np.where(swap, a, b)


def predict_pairs(
    U: jnp.ndarray, V: jnp.ndarray, cells: SampleCells, pair_a, pair_b
) -> jnp.ndarray:
    """``(P, B)`` predicted bin distributions for the listed pairs.

    ``pair_a`` must already be the more recent sample of each pair; use
    :func:`canonicalise_pairs`.
    """
    a = jnp.asarray(np.asarray(pair_a, dtype=np.int64))
    b = jnp.asarray(np.asarray(pair_b, dtype=np.int64))
    slot_b = jnp.asarray(cells.step_slot)[b]

    va = V[a, slot_b]  # (P, K) -- lineage a's location at b's sampling step
    ub = U[b]  # (P, B, K)
    return jnp.einsum("pk,pqk->pq", va, ub)
