"""Binned pairwise coalescence probabilities (the forward model).

``W[b, t][i, j]`` is the probability that a pair in pixels ``(i, j)`` at the
start of step ``t``, not yet coalesced, coalesces during absolute-time bin ``b``.

All ``B`` bins are carried as channels through one backward (adjoint) scan,
which costs ``B x T x K^2`` instead of ``n_pairs x T x K^2`` for propagating
each observed pair forward.

Source injection: ``c[t] * 1{t in bin b}`` enters only on the diagonal (lineages
in different pixels cannot coalesce) and only in the channel whose bin contains
step ``t``. Channel ``b`` is therefore zero for every step deeper than its bin;
segmenting the scan by bin activation would save up to ~2x but fragments the
scan shapes.

Invariant: the ancestral initial condition sums to one over bins, so
``sum_b W[b, 0][i, j] == 1`` for every pair and any parameters (tested to 1e-12).
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .propagate import get_diagonal, propagate_dense, propagate_sparse, set_diagonal
from .transition import (
    Stencil,
    ancestral_weight,
    backward_matrix_dense,
    backward_matrix_sparse,
    coalescence_prob,
)

QUADRATURES = ("strang", "split", "auto")
"""How the step is split between coalescence and migration.

``"split"``
    Coalesce for the whole step, then migrate. First order in ``dt``.
    Over-counts pairs that separate during the step, and assigns exactly zero
    to a pair that migrates together and coalesces within the same step (no
    coalescence term acts after migration). An exact zero against observed data
    makes the KL criterion infinite; see ``tests/test_recursion_binned.py``.

``"strang"``
    Half the coalescence, migrate, then the other half, each half using
    ``1 - exp(-u/2)`` so total survival ``exp(-u)`` is unchanged. First order,
    with a smaller error constant than ``split`` in practice, because the second
    half acts after migration and catches pairs that met during the step.

``"auto"``
    Resolved by :func:`default_quadrature`: ``"strang"`` except on a
    sub-stepped grid without the founding pulse.

Comparisons across ``dt`` must use common bin edges.
"""

def default_quadrature(dt, substep: bool = False, pulse: bool = True) -> str:
    """``"strang"`` everywhere, except a sub-stepped grid *without* the founding
    pulse, which needs ``"split"``.

    On a sub-stepped grid without the pulse, strang makes the criterion
    discontinuous wherever an arrival crosses a step edge: with the founding
    folded into the migration matrix, the interval carrying the evacuation
    contributes nothing to any post-migration coalescence term, and that
    interval's length jumps at step edges. Split has no post-migration term and
    is therefore continuous (the same property that gives it exact zeros for
    migrate-then-coalesce outcomes, see :data:`QUADRATURES`). With the founding
    pulse applied as its own admixture (``founding_pulse=``), strang is smooth
    and more accurate than split.

    On standard (fixed-bin) grids strang had lower error than split at every
    ``dt`` tested, so there is no ``dt`` crossover.

    Override per fit with ``FitSpec(quadrature="split")``.
    """
    del dt  # kept in the signature for a possible per-problem rule
    return "split" if (substep and not pulse) else "strang"


def _resolve_split(split, T: int):
    """``(split as a (T,) int array or None, static maximum)``.

    ``None`` or all ones gives ``(None, 1)``, the unsplit path (bit-identical to
    the code before splitting existed). A traced array (sub-grid) must come with
    its static maximum as ``(array, n_max)``.
    """
    if split is None:
        return None, 1
    if isinstance(split, tuple):
        arr, n_max = split
        n_max = int(n_max)
        return (None, 1) if n_max == 1 else (jnp.asarray(arr, dtype=jnp.int32), n_max)
    arr = np.broadcast_to(np.asarray(split, dtype=np.int64), (T,))
    if np.any(arr < 1):
        raise ValueError("split must be >= 1 in every step")
    n_max = int(arr.max())
    return (None, 1) if n_max == 1 else (jnp.asarray(arr, dtype=jnp.int32), n_max)


MIN_CHUNKED_STEPS = 32
"""Below this many steps, checkpointing costs more than it saves."""


def _scan_checkpointed(body, init, xs, T: int, remat: bool):
    """Reverse scan over ``T`` steps, optionally with ``O(sqrt(T))`` memory.

    Plain reverse-mode through ``lax.scan`` stores the ``(B, K, K)`` carry at
    every step (``T`` copies), which is the memory bottleneck on GPU.
    Checkpointing the body alone removes the body's temporaries
    (``propagate_sparse`` builds ``2s`` per step) but not the per-step carry.
    So the scan is split into ``ceil(sqrt(T))`` chunks and each chunk is also
    checkpointed: ``~2 sqrt(T)`` live carries, for one extra forward pass.

    Padding to whole chunks is an exact no-op: a padded step has ``dt = 0``
    (identity via the ``timed`` gate), ``c = 0``, zero bin indicator, zero
    founding pulse, and ``t = -1`` so no tap fires.
    """
    if not remat:
        return jax.lax.scan(body, init, xs, reverse=True)
    if T < MIN_CHUNKED_STEPS:
        return jax.lax.scan(jax.checkpoint(body), init, xs, reverse=True)

    inner = int(np.ceil(np.sqrt(T)))
    n_chunks = int(np.ceil(T / inner))
    pad = n_chunks * inner - T

    def pad_leaf(x):
        if pad == 0:
            return x
        # -1 for the step index so no tap matches it; 0 for everything else,
        # which is what makes the padded steps do nothing at all.
        fill = -1 if (x.ndim == 1 and x.dtype in (jnp.int32, jnp.int64)) else 0
        tail = jnp.full((pad,) + x.shape[1:], fill, dtype=x.dtype)
        return jnp.concatenate([x, tail], axis=0)

    def reshape_leaf(x):
        return pad_leaf(x).reshape((n_chunks, inner) + x.shape[1:])

    chunked = jax.tree.map(reshape_leaf, xs)

    # Both levels must be checkpointed: chunk-only stores the body temporaries
    # (`2s` copies of the pair state per step) for every inner step; body-only
    # keeps the O(T) per-step carry.
    @jax.checkpoint
    def chunk(carry, chunk_xs):
        out, _ = jax.lax.scan(jax.checkpoint(body), carry, chunk_xs, reverse=True)
        return out, None

    return jax.lax.scan(chunk, init, chunked, reverse=True)


def _scan_forward_checkpointed(body, init, xs, T: int, remat: bool):
    """:func:`_scan_checkpointed` for a forward scan (the single-lineage pass).

    Same structure with ``reverse=False``, but without padding: the forward body
    has no ``dt`` gate to make padded steps no-ops, so it chunks only when
    ``T`` divides evenly and otherwise checkpoints the body alone.
    """
    if not remat:
        return jax.lax.scan(body, init, xs)
    inner = int(np.ceil(np.sqrt(T)))
    if T < MIN_CHUNKED_STEPS or T % inner:
        return jax.lax.scan(jax.checkpoint(body), init, xs)
    chunked = jax.tree.map(lambda x: x.reshape((T // inner, inner) + x.shape[1:]), xs)

    @jax.checkpoint
    def chunk(carry, chunk_xs):
        out, _ = jax.lax.scan(jax.checkpoint(body), carry, chunk_xs)
        return out, None

    return jax.lax.scan(chunk, init, chunked)


class Tap(NamedTuple):
    """Hook for reading the pair state at chosen steps without storing all of it.

    Storing ``W`` at every step costs ``T x B x K^2``; a tap instead accumulates
    only the columns/steps it needs into a small carry.

    ``init`` is the initial accumulator; ``update(acc, W, t) -> acc`` runs inside
    the scan with ``t`` traced.
    """

    init: Any
    update: Callable[[Any, jnp.ndarray, jnp.ndarray], Any]


def binned_coalescence(
    log_N: jnp.ndarray,
    log_D: jnp.ndarray,
    dt: jnp.ndarray,
    bin_mass_anc: jnp.ndarray,
    bin_indicator: jnp.ndarray,
    stencil: Stencil | None = None,
    tap: Tap | None = None,
    remat: bool = False,
    log_pi: jnp.ndarray | None = None,
    quadrature: str = "auto",
    founding_pulse: jnp.ndarray | None = None,
    pulse_log_pi: jnp.ndarray | None = None,
    split: Any = None,
) -> tuple[jnp.ndarray, Any]:
    """Run the backward scan.

    Parameters
    ----------
    log_N : (T+1, K)
    log_D : (T, K, K) dense ``[t, j, i]`` or (T, K, s) sparse ``[t, i, a]``
    dt : (T,)
    bin_mass_anc : (B,)
        Bin probabilities for a pair entering the ancestral phase, from
        :func:`model.ancestral.ancestral_bin_mass`. Broadcast across all ``(i, j)``
        because the ancestral phase is panmictic. Must sum to one.
    bin_indicator : (B, T)
        ``bin_indicator[b, t] = 1`` if step ``t`` sources into bin ``b``.
    stencil :
        Present selects the sparse path.
    tap :
        Optional accumulator, see :class:`Tap`.
    remat :
        Checkpoint the backward pass. Peak memory for one gradient falls from
        ``O(T)`` copies of the ``(B, K, K)`` pair state to ``O(sqrt(T))``, at
        the cost of recomputing the forward pass once (see
        :func:`_scan_checkpointed`).
    quadrature :
        ``"auto"`` (default), ``"strang"`` or ``"split"``. See
        :data:`QUADRATURES`.
    founding_pulse : (T, K), optional
        1 where deme ``k`` is founded at the deep end of step ``t``; requires
        ``log_pi``. Each founding is then applied as an instantaneous admixture
        at its boundary (rows of the backward matrix, direction softmax over
        ``pi N D`` at the deep edge), and the per-step migration matrix uses the
        occupancy during the step for its source weights. Without it the
        founding rides inside the migration matrix of the interval ending at the
        cut, which makes post-migration coalescence terms jump when an arrival
        crosses a step edge (see :func:`model.substep.founding_pulse`) and
        forbids a deme from parenting during the interval in which it is
        founded.
    pulse_log_pi : (T, K), optional
        Log occupancy behind the pulse rows (which demes a founding at the deep
        end of step ``t`` may draw from). Defaults to ``log_pi[1:]``, whose
        comparisons flip at floating-point granularity when foundings tie; pass
        :func:`model.substep.pulse_source_occupancy` to apply the
        strictly-older tie rule. See :data:`model.substep.PULSE_TOL`.
    split : (T,) int, optional
        Number of equal parts each step is split into (default: 1 everywhere).
        Within step ``t`` the coalescence/migration cycle is applied
        ``split[t]`` times with length ``dt[t] / split[t]``; sizes, rates,
        occupancy and bin are the step's. ``log_D`` must then be the field for
        the part, i.e. built with ``dt / split``. May be traced (on a sub-grid
        it is gathered from the parent steps), then pass ``(array, n_max)``
        with ``n_max`` a static Python int at least its maximum. The founding
        pulse is applied once, at the step's deep end.

    Returns
    -------
    W0 : (B, K, K)
        Bin probabilities for a pair observed at the present in pixels ``(i, j)``.
    tap_result :
        The tap's final accumulator, or ``None``.
    """
    if quadrature not in QUADRATURES:
        raise ValueError(f"quadrature must be one of {QUADRATURES}, got {quadrature!r}")
    if quadrature == "auto":
        quadrature = default_quadrature(dt)

    if founding_pulse is not None and log_pi is None:
        raise ValueError("founding_pulse requires log_pi")

    K = log_N.shape[1]
    B = bin_mass_anc.shape[0]
    T = dt.shape[0]

    lp_step = None if log_pi is None else log_pi[:-1]
    split_arr, n_max = _resolve_split(split, T)
    dt_part = dt if n_max == 1 else dt / jnp.maximum(split_arr, 1)
    c = coalescence_prob(log_N[:-1], dt_part, lp_step)  # (T, K), whole part
    c_half = coalescence_prob(log_N[:-1], 0.5 * dt_part, lp_step)  # (T, K), half part
    # Source weights use log_N at the deep edge (t+1). Occupancy: during the
    # step if a founding pulse handles the boundary, otherwise at the deep edge
    # (folds the founding into the migration).
    src_weight = ancestral_weight(
        log_N[1:],
        None if log_pi is None else (log_pi[:-1] if founding_pulse is not None else log_pi[1:]),
    )
    src_next = (
        ancestral_weight(log_N[1:], log_pi[1:] if pulse_log_pi is None else pulse_log_pi)
        if founding_pulse is not None else None
    )
    idx = jnp.asarray(stencil.idx) if stencil is not None else None
    if stencil is not None:
        self_slot = jnp.asarray(
            (stencil.idx == np.arange(stencil.n_cells)[:, None]) & stencil.mask
        ).astype(log_N.dtype)
    strang = quadrature == "strang"

    def coalesce(X, c_t, ind_t):
        """Apply one coalescence sub-step on the diagonal."""
        prop = (1.0 - c_t)[None, :] * get_diagonal(X)  # (B, K)
        src = ind_t[:, None] * c_t[None, :]  # (B, K)
        return set_diagonal(X, prop + src)

    def body(carry, xs):
        W, acc = carry
        src_w, log_D_t, c_t, ch_t, ind_t, dt_t, t = xs["main"]

        def timed(M_or_w, identity):
            """A transition over zero elapsed time is the identity, exactly.

            Needed because on a zero-length sub-interval where a deme's
            occupancy flips (floating-point ties between near-simultaneous
            arrivals), every logit in its row is a floor constant and the
            softmax returns an arbitrary O(1) mixture, making the criterion
            jump under tiny arrival-time perturbations.
            """
            return jnp.where(dt_t > 0.0, M_or_w, identity)

        # Founding pulses at the deep end of step t: instantaneous admixture on
        # the founded rows, identity elsewhere. Applied to the carry first
        # (deepest within the step), so a moved pair earns coalescence from the
        # exact founding time.
        # Not gated by dt: a founding is instantaneous. Its direction survives
        # dt = 0 because the leave probability enters every move slot of a row
        # equally and cancels in the softmax; the self slot is excluded by the
        # pulse source occupancy.
        # Gated by `lax.cond` on whether the interval has any founding (few do),
        # which skips the second propagation; `where` would evaluate it anyway.
        if founding_pulse is not None:
            src_next_t, dying_t = xs["pulse"]

            def admix(W):
                if stencil is None:
                    A = backward_matrix_dense(src_next_t, log_D_t)
                    A = jnp.where(dying_t[:, None] > 0.0, A, jnp.eye(K, dtype=A.dtype))
                    return propagate_dense(A, W)
                wA = backward_matrix_sparse(src_next_t, log_D_t, stencil)
                wA = jnp.where(dying_t[:, None] > 0.0, wA, self_slot)
                return propagate_sparse(wA, idx, W)

            W = jax.lax.cond(jnp.any(dying_t > 0.0), admix, lambda W: W, W)

        if stencil is None:
            M = timed(backward_matrix_dense(src_w, log_D_t),
                      jnp.eye(K, dtype=log_N.dtype))
            migrate = lambda X: propagate_dense(M, X)  # noqa: E731
        else:
            w = timed(backward_matrix_sparse(src_w, log_D_t, stencil), self_slot)
            migrate = lambda X: propagate_sparse(w, idx, X)  # noqa: E731

        def cycle(W):
            # Deep half of the part: acts on the pair's position at its deep
            # end but at a time inside step t, so it uses step t's occupancy
            # and size (using t + 1's is less accurate than split). Skipped
            # under "split", where the whole part is applied after migration.
            if strang:
                W = coalesce(W, ch_t, ind_t)
            # Off-diagonal entries after migration are already correct: no
            # source, no survival factor, because a pair in distinct pixels
            # cannot coalesce this part.
            return coalesce(migrate(W), ch_t if strang else c_t, ind_t)

        if n_max == 1:
            W_new = cycle(W)
        else:
            n_t = xs["split"]
            W_new = jax.lax.fori_loop(
                0, n_max,
                lambda j, X: jax.lax.cond(j < n_t, cycle, lambda Y: Y, X), W)

        if tap is not None:
            acc = tap.update(acc, W_new, t)
        return (W_new, acc), None

    W_init = jnp.broadcast_to(bin_mass_anc[:, None, None], (B, K, K)).astype(log_N.dtype)
    acc_init = tap.init if tap is not None else None

    xs = {"main": (src_weight, log_D, c, c_half, bin_indicator.T, dt, jnp.arange(T))}
    if founding_pulse is not None:
        xs["pulse"] = (src_next, jnp.asarray(founding_pulse))
    if n_max > 1:
        xs["split"] = split_arr

    (W0, acc), _ = _scan_checkpointed(body, (W_init, acc_init), xs, T, remat)
    return W0, acc
