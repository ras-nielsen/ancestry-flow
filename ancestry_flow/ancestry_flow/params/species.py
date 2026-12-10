"""k species on one spatial grid: separate spread, migration, and introgression.

The construction is a **stacked graph**: ``k`` copies of the base grid
(``grid.toy.stack_species``), cell id ``species * K + deme``. A lineage's
state is (species, deme); within-layer edges carry each species' ordinary
migration, interlayer edges join co-located demes and carry introgression.
Coalescence requires co-location in the same (species, deme) cell, which the
unchanged solver provides for free. The deep species merge is the existing
panmictic ancestral phase: set ``t_spatial`` to the divergence time.

Two parameterisations live here, both duck-typing the classes that
``fit.pipeline`` expects:

:class:`SpeciesEdgeMigration` -- per-species within-layer directed rates plus
one introgression rate per user-specified **contact window**. Window
convention: ``(donor, recipient, t_lo, t_hi)`` means forward-in-time gene
flow donor -> recipient (e.g. Neanderthal -> sapiens); backwards, a lineage
in the recipient layer jumps to the donor layer, so the rate parameter sits
on the backward edges recipient-cell -> donor-cell. ``exp(s)/(2 N_recipient)``
is the per-generation probability that a recipient lineage's parent is in
the donor layer; the total introgressed fraction is roughly that times the
window length. Time gating reuses the epoch machinery: windows are exact
unions of whole steps, and each epoch uses the time-constant kernel
unchanged.

:class:`MultiColonization` -- one colonisation front per species (each an
ordinary :class:`params.colonization.ColonizationRate` built on the **base**
grid, with its own origin, speed, start and covariates), plus optional
per-species **extinction**: occupancy switched off for all times more recent
than ``t_ext`` (e.g. Neanderthals absent near the present).

Restrictions, all failing loudly: fit with ``substep=False`` (the sub-grid
rebuilds occupancy from arrivals and would ignore extinction);
``fit.pipeline.fit``/``initial_theta`` are not wired for ``k > 1`` fronts --
hand-roll starts as ``tests/test_epochs.py`` does; do not set the
``rate_time`` penalty (assumes a 1-D ``lam``); skip the release pass.
With ``k = 1``, no windows and no extinction, everything reduces exactly to
the single-species objects (pinned by ``tests/test_species.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from ..grid import toy
from ..grid.base import Grid
from ..model.time_grid import TimeGrid
from ..model.transition import Stencil
from .colonization import LOG_PI_FLOOR, ColonizationRate
from .edge_migration import EdgeMigration, _directed_edges
from .time_basis import epoch_slices

CLOSED = -690.0
"""Log rate of an interlayer edge outside every contact window.

Finite, not ``-inf``: ``to_log_D`` computes ``log_dest = s - logsumexp(s)``
per row, and a row whose every move slot is ``-inf`` (a single-deme base
layer during a closed window) would give ``-inf - (-inf) = NaN``.
``exp(-690)`` is ~1e-300 -- physically zero migration -- and, being a
scattered constant, carries no gradient."""


def _step_edge_index(time: TimeGrid, t: float, what: str) -> int:
    hits = np.flatnonzero(np.isclose(time.edges, t, rtol=1e-12, atol=1e-9))
    if hits.size != 1:
        raise ValueError(
            f"{what} {t:g} must coincide with a step edge; nearest edges: "
            f"{time.edges[np.argsort(np.abs(time.edges - t))[:2]]}")
    return int(hits[0])


@dataclass(frozen=True)
class SpeciesEdgeMigration:
    """Directed per-edge migration on a stacked species grid, with
    epoch-gated introgression rates on the interlayer edges.

    Flat parameter layout (``theta["log_two_Nm"]``, length ``n_params()``):
    ``k`` blocks of the base grid's directed-edge rates in canonical
    ``_directed_edges`` order (one block per species), followed by one log
    scaled rate per contact window. Duck-types :class:`EdgeMigration` for
    ``fit.pipeline`` (``stencil``, ``moves``, ``zero_rates``, ``n_params``,
    ``to_log_D``); like the other reduced parameterisations, ``moves()``
    returns the stacked stencil mask whose shape deliberately differs from
    the flat theta (the release pass detects this and treats every flat
    coordinate as free -- skip the release pass in species fits).
    """

    base_grid: Grid
    k: int
    time: TimeGrid
    windows: tuple

    @staticmethod
    def build(base_grid: Grid, k: int, time: TimeGrid,
              windows=()) -> "SpeciesEdgeMigration":
        return SpeciesEdgeMigration(base_grid=base_grid, k=int(k), time=time,
                                    windows=tuple(tuple(w) for w in windows))

    def __post_init__(self) -> None:
        K, k = self.base_grid.n_cells, self.k
        if k < 1:
            raise ValueError(f"need k >= 1 species, got {k}")
        for w in self.windows:
            dnr, rcp, t_lo, t_hi = w
            if not (0 <= dnr < k and 0 <= rcp < k and dnr != rcp):
                raise ValueError(f"bad species pair in window {w}")
            if not 0.0 <= t_lo < t_hi <= self.time.t_spatial:
                raise ValueError(f"window {w} not inside [0, t_spatial]")
        stacked = toy.stack_species(self.base_grid, k)
        base = EdgeMigration.build(stacked)
        object.__setattr__(self, "_stacked", stacked)
        object.__setattr__(self, "_base", base)

        # epochs: whole steps, boundaries = interior window endpoints
        bounds = sorted({float(t) for w in self.windows for t in w[2:]
                         if 0.0 < t < self.time.t_spatial})
        for t in bounds:
            _step_edge_index(self.time, t, "contact-window endpoint")
        slices = (epoch_slices(self.time, bounds) if bounds
                  else [slice(0, self.time.n_steps)])
        object.__setattr__(self, "_slices", tuple(slices))
        edges_t = self.time.edges
        active = np.zeros((len(slices), len(self.windows)), dtype=bool)
        for e, s in enumerate(slices):
            mid = 0.5 * (edges_t[s.start] + edges_t[s.stop])
            for w_i, (_, _, t_lo, t_hi) in enumerate(self.windows):
                active[e, w_i] = t_lo <= mid <= t_hi
        object.__setattr__(self, "_active", active)

        # scatter maps into the stacked (k*K, s) stencil
        idx, mask = np.asarray(base.stencil.idx), np.asarray(base.moves())
        slot_of = {}
        for i in range(idx.shape[0]):
            for a in range(idx.shape[1]):
                if mask[i, a]:
                    slot_of[(i, int(idx[i, a]))] = (i, a)
        dir_edges = _directed_edges(EdgeMigration.build(self.base_grid))
        object.__setattr__(self, "_n_dir", len(dir_edges))
        w_rows, w_cols = [], []
        for s_i in range(k):
            for (i, j) in dir_edges:
                r, a = slot_of[(s_i * K + i, s_i * K + j)]
                w_rows.append(r)
                w_cols.append(a)
        object.__setattr__(self, "_within_rows", np.array(w_rows))
        object.__setattr__(self, "_within_cols", np.array(w_cols))
        inter = [(r, a) for (i, j), (r, a) in slot_of.items()
                 if i // K != j // K]
        object.__setattr__(self, "_inter_rows",
                           np.array([r for r, _ in inter], dtype=int))
        object.__setattr__(self, "_inter_cols",
                           np.array([a for _, a in inter], dtype=int))
        win_rows, win_cols = [], []
        for (dnr, rcp, _, _) in self.windows:
            rows = [slot_of[(rcp * K + d, dnr * K + d)] for d in range(K)]
            win_rows.append(np.array([r for r, _ in rows]))
            win_cols.append(np.array([a for _, a in rows]))
        object.__setattr__(self, "_win_rows", tuple(win_rows))
        object.__setattr__(self, "_win_cols", tuple(win_cols))

    # -- duck-type surface ---------------------------------------------------
    @property
    def stencil(self) -> Stencil:
        return self._base.stencil

    @property
    def grid(self) -> Grid:
        return self._stacked

    @property
    def n_cells(self) -> int:
        return self._stacked.n_cells

    def moves(self) -> np.ndarray:
        return self._base.moves()

    def n_params(self) -> int:
        return self.k * self._n_dir + len(self.windows)

    def zero_rates(self, two_Nm: float) -> jnp.ndarray:
        """Flat ``(n_params,)`` log scaled rates, uniform everywhere
        (including the introgression rates -- cap or start them separately
        if that is not wanted)."""
        return jnp.full((self.n_params(),), float(np.log(two_Nm)))

    def split(self, theta: jnp.ndarray):
        """``(within (k, n_dir), windows (n_windows,))``."""
        w = jnp.asarray(theta)[: self.k * self._n_dir].reshape(self.k,
                                                              self._n_dir)
        return w, jnp.asarray(theta)[self.k * self._n_dir:]

    def expand(self, theta: jnp.ndarray, epoch: int) -> jnp.ndarray:
        """``(k*K, s)`` stencil field for one epoch: within-layer rates
        (identical in every epoch), active windows' rates on their interlayer
        slots, ``CLOSED`` on every other interlayer slot."""
        within, win = self.split(theta)
        x = jnp.zeros(np.asarray(self._base.moves()).shape,
                      dtype=jnp.asarray(theta).dtype)
        x = x.at[self._inter_rows, self._inter_cols].set(CLOSED)
        x = x.at[self._within_rows, self._within_cols].set(within.reshape(-1))
        for w_i in range(len(self.windows)):
            if self._active[epoch, w_i]:
                x = x.at[self._win_rows[w_i], self._win_cols[w_i]].set(
                    win[w_i])
        return x

    def to_log_D(self, log_two_Nm: jnp.ndarray, dt: jnp.ndarray,
                 log_N: jnp.ndarray) -> jnp.ndarray:
        if dt.shape[0] != self.time.n_steps:
            raise NotImplementedError(
                "species migration is not wired for the sub-stepped grid "
                f"(got {dt.shape[0]} steps, built for {self.time.n_steps}); "
                "fit multispecies models with substep=False")
        return jnp.concatenate(
            [self._base.to_log_D(self.expand(log_two_Nm, e), dt[s],
                                 log_N[s.start : s.stop + 1])
             for e, s in enumerate(self._slices)], axis=0)


@dataclass(frozen=True)
class MultiColonization:
    """One colonisation front per species, plus optional extinctions.

    ``species`` are ordinary :class:`ColonizationRate` objects built on the
    **base** grid (never the stacked one -- interlayer edges have zero
    geometric length and would let a front teleport), all with ``front=True``
    and one shared :class:`TimeGrid`. ``extinction[s]`` is a time in
    generations (a step edge) below which species ``s`` is absent, or
    ``None``.

    Duck-types the pipeline's colonisation surface: ``front``,
    ``log_pi(lam, beta) -> (T+1, k*K)`` and
    ``front_arrival(lam, beta) -> (k*K,)`` with ``lam`` of shape ``(k, 2)``
    (validated -- ``fit.pipeline.initial_theta`` builds a ``(2,)`` ``lam``
    and must not be used for ``k > 1``) and ``beta`` the concatenation of
    the per-species covariate coefficients. The ``sampled_deme_exists``
    guard penalty works unchanged through ``front_arrival``; it does NOT
    check that samples predate an extinction -- the scenario builder
    validates that instead.
    """

    species: tuple
    extinction: tuple

    front = True

    def __post_init__(self) -> None:
        if not self.species:
            raise ValueError("need at least one species")
        if len(self.extinction) != len(self.species):
            raise ValueError("one extinction entry (or None) per species")
        t0 = self.species[0].time
        for sp in self.species:
            if not sp.front:
                raise ValueError("every species front must use front=True")
            if not np.array_equal(sp.time.edges, t0.edges):
                raise ValueError("all species must share one TimeGrid")
        alive = []
        for t_ext in self.extinction:
            if t_ext is None:
                alive.append(None)
                continue
            if not 0.0 < t_ext < t0.t_spatial:
                raise ValueError(
                    f"extinction {t_ext:g} must lie inside (0, t_spatial)")
            idx = _step_edge_index(t0, float(t_ext), "extinction time")
            alive.append(np.arange(t0.n_steps + 1) >= idx)
        object.__setattr__(self, "_alive", tuple(alive))
        object.__setattr__(
            self, "_beta_offsets",
            np.concatenate([[0], np.cumsum([sp.n_cov
                                            for sp in self.species])]))

    @property
    def k(self) -> int:
        return len(self.species)

    @property
    def time(self) -> TimeGrid:
        return self.species[0].time

    @property
    def basis(self):
        return self.species[0].basis

    @property
    def n_cov(self) -> int:
        return int(self._beta_offsets[-1])

    def n_params(self) -> int:
        return sum(2 + sp.n_cov for sp in self.species)

    def _split_beta(self, beta):
        if beta is None:
            return [None] * self.k
        b = jnp.asarray(beta)
        return [b[self._beta_offsets[s]: self._beta_offsets[s + 1]]
                if self.species[s].n_cov else None
                for s in range(self.k)]

    def _check_lam(self, lam) -> jnp.ndarray:
        lam = jnp.asarray(lam)
        if lam.shape != (self.k, 2):
            raise ValueError(
                f"lam must be ({self.k}, 2) -- one (log speed, log t_start "
                "fraction) row per species front. fit.pipeline.initial_theta "
                "builds a (2,) lam and cannot be used for k > 1; hand-roll "
                "starts as in tests/test_species.py")
        return lam

    def log_pi(self, lam, beta=None, *, floor=None) -> jnp.ndarray:
        """``(T+1, k*K)`` occupancy: each species' front, with extinct rows
        floored.

        ``floor`` is the LOG occupancy given to extinct rows; ``None`` means
        the hard :data:`LOG_PI_FLOOR`. Pass a traced scalar (e.g.
        ``jnp.log(occupancy_floor)`` with ``FitSpec.anneal_extinction_floor``)
        to anneal the extinction during a fit -- with the hard floor from the
        start, an extinct layer's parameters lose their gradients before the
        optimiser has placed any mass there and cannot recover.
        """
        lam = self._check_lam(lam)
        betas = self._split_beta(beta)
        fl = LOG_PI_FLOOR if floor is None else floor
        cols = []
        for s in range(self.k):
            lp = self.species[s].log_pi(lam[s], betas[s])
            if self._alive[s] is not None:
                lp = jnp.where(jnp.asarray(self._alive[s])[:, None], lp, fl)
            cols.append(lp)
        return jnp.hstack(cols)

    def front_arrival(self, lam, beta=None) -> jnp.ndarray:
        lam = self._check_lam(lam)
        betas = self._split_beta(beta)
        return jnp.concatenate([self.species[s].front_arrival(lam[s], betas[s])
                                for s in range(self.k)])

    def distances(self, beta) -> jnp.ndarray:
        betas = self._split_beta(beta)
        return jnp.concatenate(
            [self.species[s].distances(betas[s]
                                       if betas[s] is not None
                                       else jnp.zeros(0))
             for s in range(self.k)])

    def arrival(self, lam, beta=None) -> np.ndarray:
        lam = self._check_lam(lam)
        betas = self._split_beta(beta)
        return np.concatenate([np.asarray(self.species[s].arrival(lam[s],
                                                                  betas[s]))
                               for s in range(self.k)])
