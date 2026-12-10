"""Migration as one scaled rate per directed edge.

    M[t, i, j] = m[t, i, j] * dt,     m[t, i, j] = exp(s[i, j]) / (2 N_i(t))

The free parameter on each directed edge is ``s[i, j] = log(2 N_i m_ij)``, not
``log m_ij``: ``2 N m`` is the combination the data identify, so fitting
``(2 N m, N)`` avoids the ridge between ``m`` and ``N``. Migration is
conservative (``N_i m_ij = N_j m_ji``) exactly when ``s`` is symmetric. A
symmetric ``s`` still gives asymmetric *rates* when deme sizes differ.

Because ``m = exp(s) / (2N)``, lowering ``N`` at fixed ``s`` raises the
per-step migration probability; keep ``mu dt`` (total leave rate times step
length) well below 1 for accuracy (see :meth:`EdgeMigration.to_log_D`).

Unlike :mod:`params.dispersal`, whose per-pixel conductance enters as
``c_i + c_j`` and so cannot make a single *edge* hard to cross, this
parameterisation can represent barriers. Cost: one parameter per directed
edge (360 on a 10x10 lattice).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..grid.base import Grid
from ..model.time_grid import TimeGrid
from ..model.transition import Stencil

LOG_D_FLOOR = -690.0


@dataclass(frozen=True)
class EdgeMigration:
    """Free scaled migration rate on every directed edge.

    ``log_two_Nm`` is carried on the stencil as ``(K, s)``:
    ``log_two_Nm[i, a] = log(2 N_i m)`` for the edge from deme ``i`` to
    ``stencil.idx[i, a]``. The self slot is ignored -- it is determined by the
    others, since the rows of ``M`` must sum to one.
    """

    stencil: Stencil
    grid: Grid

    @staticmethod
    def build(grid: Grid) -> "EdgeMigration":
        return EdgeMigration(stencil=grid.stencil(), grid=grid)

    @property
    def n_cells(self) -> int:
        return self.stencil.n_cells

    def self_slot(self) -> np.ndarray:
        """``(K, s)``: which slot of each row is the deme itself. Masked, so padding
        -- which carries index 0 -- is never mistaken for cell 0's self slot."""
        idx_is_self = self.stencil.idx == np.arange(self.stencil.n_cells)[:, None]
        return idx_is_self & self.stencil.mask

    def moves(self) -> np.ndarray:
        """``(K, s)``: real slots that are an actual move, i.e. not self, not padding."""
        return self.stencil.mask & ~self.self_slot()

    def n_params(self) -> int:
        """One per directed edge."""
        return int(self.moves().sum())

    def zero_rates(self, two_Nm: float) -> jnp.ndarray:
        """``(K, s)`` log scaled rates, uniform ``2 N m`` on every directed edge."""
        return jnp.where(jnp.asarray(self.moves()), jnp.log(two_Nm), 0.0)

    def rates(self, log_two_Nm: jnp.ndarray, log_N: jnp.ndarray) -> jnp.ndarray:
        """``(T, K, s)`` migration rates per generation from the scaled parameters.

        ``m[t, i, a] = exp(log_two_Nm[i, a]) / (2 N_i(t))``, the source deme's size.
        Time-varying because ``N`` is: holding ``2 N m`` fixed while ``N`` changes
        means ``m`` changes, which is the intended reading -- the scaled rate is the
        thing being held, since it is the thing the data sees.
        """
        moves = jnp.asarray(self.moves())
        log_Ni = jnp.asarray(log_N)[: jnp.asarray(log_N).shape[0], :, None]
        return jnp.where(
            moves[None],
            jnp.exp(jnp.asarray(log_two_Nm)[None] - jnp.log(2.0) - log_Ni),
            0.0,
        )

    def to_log_D(
        self, log_two_Nm: jnp.ndarray, dt: jnp.ndarray, log_N: jnp.ndarray
    ) -> jnp.ndarray:
        """``(T, K, s)`` dispersal field for a step of length ``dt``.

        The backward matrix of step ``t`` is a softmax over
        ``log N_j(t+1) + log D[t, i, a]``, i.e. it uses the size at the step's
        **older** edge, ``log_N[t+1]``. Setting

            log D[i, a] = log P(i -> idx[i,a]) - log N[t+1, idx[i,a]]   a != self
            log D[i, self] = log P(stay at i) - log N[t+1, i]

        makes the softmax denominator exactly one. ``log_N`` thus enters twice:
        the rate uses the source deme's size at ``t``,
        ``m[t, i, a] = exp(log_two_Nm[i, a]) / (2 N_i(t))``, and the
        cancellation must use ``log_N[t+1]`` (using ``log_N[t]`` there is wrong
        whenever sizes change between ``t`` and ``t+1``). ``log_N`` must have
        ``T+1`` rows (step edges).

        Leaving is **exponential, not linear**::

            stay[i]      = exp(-mu_i dt),          mu_i = sum_a m[i, a]
            move[i -> a] = (1 - exp(-mu_i dt)) * m[i, a] / mu_i

        This is a valid probability for any ``dt`` and rate (the linear form
        ``1 - mu dt`` goes negative for ``mu dt >= 1`` and gives NaN). The
        remaining error is ``O((mu dt)^2)`` from ignoring second moves within a
        step; keep ``mu dt`` below about 1 for accuracy.
        """
        idx = jnp.asarray(self.stencil.idx)
        moves = jnp.asarray(self.moves())
        dt = jnp.asarray(dt)
        T = dt.shape[0]
        log_N = jnp.asarray(log_N)
        s_ij = jnp.where(moves, jnp.asarray(log_two_Nm), -jnp.inf)  # (K, s)

        # Factorised so no transcendental is evaluated on a (T, K, s) array: the
        # direction m[t,i,a] / mu[t,i] = softmax_a(s[i,a]) is time-independent;
        # only the amount mu*dt depends on t, shape (T, K).
        log_S = jax.scipy.special.logsumexp(s_ij, axis=1)          # (K,)
        log_dest = s_ij - log_S[:, None]                            # (K, s)
        log_mu = log_S[None, :] - jnp.log(2.0) - log_N[:T]          # (T, K)
        x = jnp.exp(log_mu) * dt[:, None]                           # (T, K) = mu*dt

        # log(1 - exp(-x)) via expm1 (accurate for small x).
        # Double ``where``, not ``maximum``: the derivative is 1/x, infinite at
        # x = 0 (zero-length sub-intervals), and ``maximum`` would multiply that
        # infinity by zero, giving NaN gradients with a finite value. Same idiom
        # as ``params.colonization.log_pi`` and
        # ``model.transition.conditional_mean_time``.
        moving = x > 0.0
        safe_x = jnp.where(moving, x, 1.0)
        log_leave = jnp.where(moving, jnp.log(-jnp.expm1(-safe_x)), LOG_D_FLOOR)
        log_stay = -x                                                  # exact, free

        # Subtract each source slot's log size, which the softmax adds back. It
        # must be the size the softmax uses: the older step edge, log_N[t+1]
        # (not log_N[t], the size used in the rate).
        if log_N.shape[0] < T + 1:
            raise ValueError(
                f"log_N needs T+1 = {T + 1} rows (step edges), got {log_N.shape[0]}")
        log_N_old = log_N[1 : T + 1]
        Nj = log_N_old[:, idx]  # (T, K, s) size of idx[i, a] at the older edge
        Ni = log_N_old[:, :, None]  # (T, K, 1) size of i at the older edge

        log_D = jnp.where(
            jnp.asarray(self.self_slot())[None],
            log_stay[:, :, None] - Ni,
            log_leave[:, :, None] + log_dest[None] - Nj,
        )
        return jnp.where(jnp.asarray(self.stencil.mask)[None], log_D, LOG_D_FLOOR)


def _directed_edges(em: "EdgeMigration") -> list[tuple[int, int]]:
    """Directed edges in the order ``moves()`` flattens to, which is the order
    every masked parameter vector in this package uses."""
    moves, idx = np.asarray(em.moves()), np.asarray(em.stencil.idx)
    return [(i, int(idx[i, a])) for i in range(moves.shape[0])
            for a in range(moves.shape[1]) if moves[i, a]]


def undirected_edges(em: "EdgeMigration") -> list[tuple[int, int]]:
    return sorted({tuple(sorted(e)) for e in _directed_edges(em)})


class HodgeBasis(NamedTuple):
    """A field of directed log-rates split into the parts the data can see.

    On a graph, any field on directed edges decomposes orthogonally into

    * ``symmetric`` -- the reversible conductance per undirected edge,
      ``(log a + log b)/2``. ``E`` directions.
    * ``gradient`` -- the part of the antisymmetric field that is a potential
      difference, ``phi_i - phi_j``. ``V - 1`` directions. Directional, but it
      changes where lineages accumulate, so pairwise data do see it.
    * ``curl`` -- divergence-free circulation round cycles. ``E - V + 1``
      directions, the graph's cycle rank. Pairwise coalescence times from
      present-day samples carry almost no information about this part.

    Dimensions sum to ``2E``: 7 + 5 + 2 = 14 on a 2x3, 24 + 15 + 9 = 48 on a
    4x4. Columns are **interpretable functionals**, not unit vectors: applying
    the symmetric block to a log-rate field returns ``(log a + log b)/2`` per
    edge, whose exponential is the reversible ``2Nm`` and can be printed as
    such. They are mutually orthogonal but have norm ``1/sqrt(2)``; anything
    needing an orthonormal span (an information calculation) should
    orthonormalise, which :func:`fit.uncertainty.report` does internally.
    """

    symmetric: np.ndarray     # (n_directed, E)
    gradient: np.ndarray      # (n_directed, V-1)
    curl: np.ndarray          # (n_directed, E-V+1)
    undirected: list


def hodge_basis(em: "EdgeMigration") -> HodgeBasis:
    """Build :class:`HodgeBasis` for this stencil. Pure geometry, no parameters."""
    edges = _directed_edges(em)
    und = undirected_edges(em)
    pos = {e: k for k, e in enumerate(edges)}
    n, E, V = len(edges), len(und), em.n_cells
    root = 0.5      # functional scaling: (x_uv + x_vu)/2, not a unit vector
    Sym = np.zeros((n, E))
    Anti = np.zeros((n, E))
    B = np.zeros((V, E))
    for c, (u, v) in enumerate(und):
        Sym[pos[(u, v)], c] = Sym[pos[(v, u)], c] = root
        Anti[pos[(u, v)], c], Anti[pos[(v, u)], c] = root, -root
        B[u, c], B[v, c] = 1.0, -1.0
    _, s, Vt = np.linalg.svd(B)
    r = int((s > 1e-9 * max(s[0], 1e-30)).sum())
    return HodgeBasis(symmetric=Sym, gradient=Anti @ Vt[:r].T,
                      curl=Anti @ Vt[r:].T, undirected=und)


@dataclass(frozen=True)
class ConservativeEdgeMigration:
    """Migration constrained to be **conservative**: ``2 N_i m_ij = 2 N_j m_ji``.

    One free rate per *undirected* edge, ``E`` parameters, i.e. log-rates
    symmetric on every edge. Equal numbers of migrants each way.

    This is not the estimable subspace: symmetric log-rates remove the
    (identified) potential as well as the circulation. For that use
    :class:`ReversibleEdgeMigration`; use this one only where conservative
    migration is a biological assumption in its own right.

    Duck-types :class:`EdgeMigration` closely enough for ``fit.pipeline``: it
    exposes ``stencil``, ``moves``, ``zero_rates``, ``n_params`` and
    ``to_log_D``, which is everything the predictor touches.
    """

    base: EdgeMigration

    @property
    def stencil(self) -> Stencil:
        return self.base.stencil

    @property
    def grid(self) -> Grid:
        return self.base.grid

    @property
    def n_cells(self) -> int:
        return self.base.n_cells

    def moves(self) -> np.ndarray:
        return self.base.moves()

    def undirected(self) -> list[tuple[int, int]]:
        return undirected_edges(self.base)

    def n_params(self) -> int:
        return len(self.undirected())

    def zero_rates(self, two_Nm: float) -> jnp.ndarray:
        """``(E,)`` log scaled rates, uniform over undirected edges."""
        return jnp.full((self.n_params(),), float(np.log(two_Nm)))

    def expand(self, reduced: jnp.ndarray) -> jnp.ndarray:
        """``(E,)`` per undirected edge -> ``(K, s)`` symmetric directed field."""
        edges = _directed_edges(self.base)
        und = self.undirected()
        col = {e: c for c, e in enumerate(und)}
        moves = np.asarray(self.base.moves())
        rows, cols = np.nonzero(moves)
        take = np.array([col[tuple(sorted(e))] for e in edges])
        full = jnp.zeros(moves.shape, dtype=jnp.asarray(reduced).dtype)
        return full.at[rows, cols].set(jnp.asarray(reduced)[take])

    def to_log_D(self, reduced: jnp.ndarray, dt: jnp.ndarray,
                 log_N: jnp.ndarray) -> jnp.ndarray:
        return self.base.to_log_D(self.expand(reduced), dt, log_N)


@dataclass(frozen=True)
class ReversibleEdgeMigration:
    """Migration with **zero circulation** -- the estimable subspace, exactly.

    ``log(2 N_i m_ij) = s_e + phi_i - phi_j`` for undirected edge ``e``: a
    symmetric conductance per edge plus a potential per deme. That is
    Kolmogorov's criterion written out -- the product of rates around any cycle
    equals the product the other way -- so the lineage chain is reversible with
    respect to ``exp(2 phi)`` while still being *directional* on every edge.

    ``E + V - 1`` parameters (potential fixed by ``phi_0 = 0``). Removes
    exactly the ``E - V + 1`` circulation directions.

    Opt-in, not the default: :class:`EdgeMigration` stays the default
    (guarded by ``tests/test_identifiability_basis.py``). Estimating the
    circulation itself requires ancient samples.
    """

    base: EdgeMigration

    @property
    def stencil(self) -> Stencil:
        return self.base.stencil

    @property
    def grid(self) -> Grid:
        return self.base.grid

    @property
    def n_cells(self) -> int:
        return self.base.n_cells

    def moves(self) -> np.ndarray:
        return self.base.moves()

    def undirected(self) -> list[tuple[int, int]]:
        return undirected_edges(self.base)

    def n_params(self) -> int:
        return len(self.undirected()) + self.n_cells - 1

    def split(self, theta: jnp.ndarray):
        """``(s, phi)`` -- conductances per edge, potential per deme (phi_0 = 0)."""
        E = len(self.undirected())
        theta = jnp.asarray(theta)
        return theta[:E], jnp.concatenate([jnp.zeros((1,), theta.dtype), theta[E:]])

    def zero_rates(self, two_Nm: float) -> jnp.ndarray:
        """Uniform conductance, flat potential -- a conservative starting field."""
        E = len(self.undirected())
        return jnp.concatenate([jnp.full((E,), float(np.log(two_Nm))),
                                jnp.zeros((self.n_cells - 1,))])

    def expand(self, theta: jnp.ndarray) -> jnp.ndarray:
        """``(K, s)`` directed log-rates ``s_e + phi_i - phi_j``."""
        s, phi = self.split(theta)
        edges = _directed_edges(self.base)
        col = {e: c for c, e in enumerate(self.undirected())}
        moves = np.asarray(self.base.moves())
        rows, cols = np.nonzero(moves)
        take = np.array([col[tuple(sorted(e))] for e in edges])
        src = np.array([i for i, _ in edges])
        dst = np.array([j for _, j in edges])
        vals = s[take] + phi[src] - phi[dst]
        return jnp.zeros(moves.shape, dtype=vals.dtype).at[rows, cols].set(vals)

    def to_log_D(self, theta: jnp.ndarray, dt: jnp.ndarray,
                 log_N: jnp.ndarray) -> jnp.ndarray:
        return self.base.to_log_D(self.expand(theta), dt, log_N)


@dataclass(frozen=True)
class EpochEdgeMigration:
    """Per-edge migration that is piecewise constant over user-specified epochs.

    One directed-edge field per epoch: ``log_two_Nm`` is ``(n_epochs, K, s)``
    with epoch 0 the most recent. Boundaries are **given, not estimated**, and
    must coincide with step edges (see ``params.time_basis.epoch_slices``,
    which also warns when a boundary is not a coalescence-bin edge -- the
    epoch contrast inside a bin is unidentifiable). The matching size
    parameterisation is the ``params.time_basis.epochs`` basis with
    ``FitSpec(fit_size=True)``.

    ``to_log_D`` calls :meth:`EdgeMigration.to_log_D` once per epoch on static
    step slices (each passed its ``log_N`` slice plus one older edge row) and
    concatenates; identical rates in every epoch reproduce a single
    time-constant call bit for bit.

    Duck-types :class:`EdgeMigration` for ``fit.pipeline``: ``stencil``,
    ``moves``, ``zero_rates``, ``n_params``, ``to_log_D``. ``moves()`` is the
    base mask tiled per epoch, so the release pass and Godambe free masks keep
    the dead-slot structure. Note the release pass pools its rate median over
    all epochs, which is the intended behaviour for a floor.

    Not wired for the sub-stepped grid (colonisation fronts): the sub-interval
    -> step map is a traced quantity there and static epoch slicing is
    impossible. ``to_log_D`` raises if handed a ``dt`` of the wrong length;
    fit epoch models with ``substep=False``.
    """

    base: EdgeMigration
    time: TimeGrid
    boundaries: tuple

    def __post_init__(self) -> None:
        from .time_basis import epoch_slices

        object.__setattr__(self, "_slices",
                           tuple(epoch_slices(self.time, self.boundaries)))

    @property
    def n_epochs(self) -> int:
        return len(self._slices)

    @property
    def stencil(self) -> Stencil:
        return self.base.stencil

    @property
    def grid(self) -> Grid:
        return self.base.grid

    @property
    def n_cells(self) -> int:
        return self.base.n_cells

    def moves(self) -> np.ndarray:
        """``(n_epochs, K, s)``: the base move mask, one copy per epoch."""
        return np.tile(self.base.moves(), (self.n_epochs, 1, 1))

    def n_params(self) -> int:
        return self.n_epochs * self.base.n_params()

    def zero_rates(self, two_Nm: float) -> jnp.ndarray:
        """``(n_epochs, K, s)`` log scaled rates, uniform everywhere."""
        return jnp.where(jnp.asarray(self.moves()), jnp.log(two_Nm), 0.0)

    def to_log_D(self, log_two_Nm: jnp.ndarray, dt: jnp.ndarray,
                 log_N: jnp.ndarray) -> jnp.ndarray:
        if dt.shape[0] != self.time.n_steps:
            raise NotImplementedError(
                "epoch migration is not wired for the sub-stepped grid "
                f"(got {dt.shape[0]} steps, epochs were built for "
                f"{self.time.n_steps}); fit epoch models with substep=False")
        return jnp.concatenate(
            [self.base.to_log_D(log_two_Nm[e], dt[s], log_N[s.start : s.stop + 1])
             for e, s in enumerate(self._slices)], axis=0)
