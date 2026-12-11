"""Simulated benchmark scenarios with known truth.

Scenario 0 is the null (no spatial structure): it checks that the fit does not
invent structure. The other scenarios test recovery of specific structure
(expansion fronts, migration surfaces, per-edge migration, epochs, species).
Parameters are fixed so that benchmark targets do not drift.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ..grid import toy
from ..grid.base import Grid
from ..model import ancestral as anc
from ..model import samples as sm
from ..model.recursion_binned import binned_coalescence
from ..model.time_grid import (
    TimeGrid,
    build_time_grid,
    geometric_bin_edges,
    uniform_bin_edges,
)
from ..params import simple
from ..params.occupancy import MonotoneOccupancy


DEFAULT_STEPS_PER_BIN = 32
"""Integration steps per coalescence bin, when no uniform ``dt`` is given.

With log-spaced bins this gives a non-uniform step grid: fine near the present,
coarse in the deep past.
"""


@dataclass
class Scenario:
    name: str
    grid: Grid
    time: TimeGrid
    log_N: jnp.ndarray
    log_D: jnp.ndarray | None
    """Dense ``(T, K, K)`` dispersal field, or ``None`` on the sparse path.

    ``None`` where the scenario carries ``edge_migration``: the fit rebuilds the
    field on the stencil and never reads this, and the dense field grows as
    ``T K^2``. Use :meth:`dense_log_D` where a dense field is needed (e.g. the
    msprime bridge); it reconstructs on demand.
    """
    log_N_anc: jnp.ndarray
    cells: sm.SampleCells
    description: str = ""
    # Log occupancy, (T+1, K). None means every pixel occupied at every time.
    # Separate from size: an unoccupied pixel emits no ancestry and hosts no
    # coalescence, which a small population size cannot express.
    log_pi: jnp.ndarray | None = None
    # ground truth for scoring, where the scenario defines it
    arrival: np.ndarray | None = None
    hops: np.ndarray | None = None
    # Generating colonisation object and parameters, when occupancy came from a
    # colonisation rate, so containment can be checked directly.
    colonization: object | None = None
    true_lambda: jnp.ndarray | None = None
    true_beta: jnp.ndarray | None = None

    def dense_log_D(self) -> jnp.ndarray:
        """The dense ``(T, K, K)`` field, rebuilt from the stencil if not stored."""
        if self.log_D is not None:
            return self.log_D
        from ..model.transition import sparse_to_dense_D

        em = self.edge_migration
        sp = em.to_log_D(jnp.asarray(self.true_log_two_Nm),
                         jnp.asarray(self.time.dt), self.log_N)
        return jnp.stack([sparse_to_dense_D(sp[t], em.stencil)
                          for t in range(self.time.n_steps)])

    def sparse_field(self):
        """``(stencil, log_D_sparse)`` when the scenario has per-edge migration."""
        em = self.edge_migration
        return em.stencil, em.to_log_D(jnp.asarray(self.true_log_two_Nm),
                                       jnp.asarray(self.time.dt), self.log_N)

    def truth_pairs(self, pair_a, pair_b, quadrature: str = "auto") -> np.ndarray:
        """Exact binned coalescence-time distributions for the listed pairs.

        No sampling noise, so failure to recover the truth is a bug or an
        identifiability limit. "Exact" means exact for this time discretisation:
        the forward model is first order in ``dt``, so fitting data generated
        here does not test the discretisation error (it cancels).

        ``quadrature`` must match the fit's (``FitSpec`` default ``"auto"``);
        generating and fitting under different splittings breaks containment.

        This always solves on the standard (not sub-stepped) grid. With
        ``FitSpec.substep="auto"`` a scenario with a colonisation front is fitted
        on the sub-stepped grid, so containment is not exact. For containment
        checks generate data with ``fit.pipeline.make_predictor(spec)(theta)``,
        or fit with ``substep=False``.
        """
        # Jitted: eager execution materialises the (n_pairs, n_bins, K) gather
        # inside `predict_pairs`, which is very large at big K.
        @jax.jit
        def go():
            return self._truth_pairs(pair_a, pair_b, quadrature)

        return np.asarray(go())

    def _truth_pairs(self, pair_a, pair_b, quadrature: str):
        tap = sm.column_tap(self.cells, self.time.n_bins)
        st, log_D = ((None, self.log_D) if self.log_D is not None
                     else self.sparse_field())
        _, U = binned_coalescence(
            self.log_N,
            log_D,
            jnp.asarray(self.time.dt),
            anc.ancestral_bin_mass(self.log_N_anc, self.time),
            jnp.asarray(self.time.bin_indicator()),
            stencil=st,
            tap=tap,
            log_pi=self.log_pi,
            quadrature=quadrature,
        )
        V = sm.lineage_locations(self.log_N, log_D, self.cells, stencil=st,
                                 log_pi=self.log_pi)
        a, b = sm.canonicalise_pairs(self.cells, pair_a, pair_b)
        return sm.predict_pairs(U, V, self.cells, a, b)


def panmictic_null(
    *,
    side: int = 4,
    n_steps: int = 60,
    dt: float = 500.0,
    n_spatial_bins: int = 12,
    Ne_present: float = 500.0,
    Ne_bottleneck: float = 150.0,
    bottleneck_at: float = 8_000.0,
    bottleneck_width: float = 3_000.0,
    migration: float = 4e-4,
) -> Scenario:
    """Scenario 0 -- a size history (bottleneck then expansion) and no spatial structure.

    Every pixel has the same size at every time and migration is fast enough
    that the demes are effectively one population, so every pair has the same
    coalescence-time distribution; any spatial structure the fit reports is
    spurious. The non-flat ``N(t)`` gives the model something to explain with
    time rather than space.

    Defaults: per-deme ``N = 500`` over 16 demes gives ``2 * N_total = 16000``
    generations, inside the 30000-generation spatial phase, and
    ``m * dt * degree = 0.8`` mixes the demes within a few steps. If coalescence
    fell outside the spatial phase, or mixing were slow, the null would be
    uninformative or not a null.
    """
    grid = toy.lattice(side)
    t_spatial = n_steps * dt
    time = build_time_grid(
        bin_edges=uniform_bin_edges(t_spatial, n_spatial_bins, t_spatial * 200, 5),
        t_spatial=t_spatial,
        generation_time=1.0,
        dt_max=dt,
        anc_steps_per_bin=4,
    )

    mid = 0.5 * (time.edges[:-1] + time.edges[1:])
    mid = np.concatenate([mid, mid[-1:]])
    log_Ne = np.log(Ne_present) + np.log(Ne_bottleneck / Ne_present) * np.exp(
        -0.5 * ((mid - bottleneck_at) / bottleneck_width) ** 2
    )
    log_N = np.repeat(log_Ne[:, None], grid.n_cells, axis=1)

    cells = sm.SampleCells(
        pixel=np.arange(grid.n_cells),
        step=np.zeros(grid.n_cells, dtype=int),
        n_pixels=grid.n_cells,
        n_steps=time.n_steps,
    )
    return Scenario(
        name="scenario0_null",
        grid=grid,
        time=time,
        log_N=jnp.asarray(log_N),
        log_D=jnp.asarray(simple.stepping_stone(grid, time, migration)),
        # the ancestral phase is panmictic over the whole population, so its size
        # is the total, not the per-pixel size
        log_N_anc=jnp.full(time.n_anc_steps, float(log_Ne[-1] + np.log(grid.n_cells))),
        cells=cells,
        description="panmictic with a bottleneck; no spatial structure to find",
    )


def expansion_front(
    *,
    side: int = 5,
    n_steps: int = 80,
    dt: float = 250.0,
    n_spatial_bins: int = 14,
    Ne_occupied: float = 2_000.0,
    start_fraction: float = 0.75,
    speed_cells_per_step: float = 0.1873,
    migration: float = 2e-4,
    ancient_samples: bool = False,
    kernel_dispersal: bool = False,
    kernel_log_scale: float = -1.0,
    colonization_model: bool = False,
    barrier_gap: int | None = None,
    spatial_bin_edges: np.ndarray | None = None,
    steps_per_bin: int | np.ndarray | None = None,
    dt_max: float | None = None,
) -> Scenario:
    """Scenario 1 -- a single expansion wave from one corner of the grid.

    Each pixel's arrival time is set by its graph distance from the origin
    (pixel 0, occupied throughout). Before arrival a pixel is empty and
    contributes no ancestry; after it the pixel carries a normal population.

    Occupancy is carried in ``log_pi`` (log of the fraction of each step the
    pixel existed): 0 before arrival, 1 after, intermediate only in the step
    containing the arrival. Emptiness must be exact, not a small ``N``: a small
    pixel still attracts lineage mass, which then coalesces fast (rate ``1/N``).

    ``speed_cells_per_step`` is deliberately not a round number: with a round
    speed every deme is reached almost exactly on a step boundary, occupancies
    are all ~0 or 1, and the criterion becomes nearly piecewise constant in
    ``lambda``.

    ``kernel_dispersal`` generates migration from the estimator's own distance
    kernel rather than a stepping stone. A stepping stone's self-to-neighbour
    ratio differs between corner, edge and interior demes, which a single-width
    kernel cannot match; the fit then biases arrival times to compensate.
    """
    grid = toy.lattice(side)
    # `dt` is a physical parameter here (with speed_cells_per_step it sets the
    # front speed), independent of step refinement, so steps_per_bin can vary
    # while the simulated world stays the same.
    if spatial_bin_edges is None:
        t_spatial = n_steps * dt
        bins = uniform_bin_edges(t_spatial, n_spatial_bins, t_spatial * 200, 5)
    else:
        bins, t_spatial = _append_ancestral_bins(spatial_bin_edges)
    time = build_time_grid(
        bin_edges=bins, t_spatial=t_spatial, generation_time=1.0,
        steps_per_bin=steps_per_bin,
        dt_max=dt if (steps_per_bin is None and dt_max is None) else dt_max,
        anc_steps_per_bin=4,
    )

    origin = 0
    hops = _graph_distance(grid, origin)
    t_start = start_fraction * time.t_spatial
    arrival = t_start - hops / speed_cells_per_step * dt
    arrival[origin] = time.t_spatial * 10.0  # homeland occupied throughout

    # Occupancy is built by the parameterisation objects (not inlined) so the
    # truth uses exactly the estimator's formula and units.
    colonization = None
    if colonization_model:
        # Generate occupancy from the estimator's own family, so the truth is
        # exactly representable.
        from ..grid import covariates as cov_mod
        from ..params.colonization import ColonizationRate
        from ..params.time_basis import bin_resolution

        covs = (
            cov_mod.stack(grid, cov_mod.barrier(grid, axis=1, at=1.5, gap=barrier_gap))
            if barrier_gap is not None
            else None
        )
        colonization = ColonizationRate.build(
            grid, time, bin_resolution(time), covariates=covs, origin=origin,
        )
        # A constant rate over the whole spatial phase is the front form with the
        # front leaving the origin at t_spatial; the two give identical Phi.
        true_lambda = jnp.asarray(
            colonization.front_params(speed_cells_per_step / dt, time.t_spatial)
        )
        true_beta = jnp.array([-2.0]) if barrier_gap is not None else None
        log_pi = np.asarray(colonization.log_pi(true_lambda, true_beta))
        arrival = colonization.arrival(true_lambda, true_beta)
    else:
        mono = MonotoneOccupancy(time)
        log_pi = np.asarray(mono.log_pi(jnp.asarray(mono.from_arrival(arrival))))
    # size *given occupancy* is flat; all the structure lives in occupancy
    log_N = np.full((time.n_steps + 1, grid.n_cells), np.log(Ne_occupied))

    pixels = np.arange(grid.n_cells)
    steps = np.zeros(grid.n_cells, dtype=int)
    if ancient_samples:
        # a few ancient genomes along the expansion axis
        diag = [k for k in range(grid.n_cells) if hops[k] in (1, 2, 3)]
        anc_step = int(0.4 * n_steps)
        pixels = np.concatenate([pixels, np.array(diag, dtype=int)])
        steps = np.concatenate([steps, np.full(len(diag), anc_step, dtype=int)])

    cells = sm.SampleCells(
        pixel=pixels, step=steps, n_pixels=grid.n_cells, n_steps=time.n_steps
    )
    scen = Scenario(
        name="scenario1_front",
        grid=grid,
        time=time,
        log_N=jnp.asarray(log_N),
        log_D=_front_dispersal(grid, time, migration, kernel_dispersal, kernel_log_scale),
        log_N_anc=jnp.full(time.n_anc_steps, float(np.log(Ne_occupied))),
        cells=cells,
        description="single expansion wave from one corner; arrival times to recover",
        log_pi=jnp.asarray(log_pi),
        arrival=arrival,
        hops=hops,
    )
    scen.colonization = colonization
    scen.true_lambda = true_lambda if colonization_model else None
    scen.true_beta = true_beta if colonization_model else None
    _check_founding_is_possible(scen)
    return scen


def three_deme_chain(
    *,
    n_steps: int = 80,
    dt: float = 500.0,
    n_spatial_bins: int = 16,
    Ne: float = 2_000.0,
    arrival_1: float = 30_000.0,
    arrival_2: float = 20_000.0,
    migration: float = 2e-4,
    bin_edges: np.ndarray | None = None,
    steps_per_bin: int | np.ndarray | None = None,
    dt_max: float | None = None,
) -> Scenario:
    """The smallest scenario that still contains a colonisation history.

    Three demes in a line, settled from one end: deme 0 occupied throughout, deme
    1 from ``arrival_1``, deme 2 from ``arrival_2``. Sizes flat, migration
    uniform, one sample per deme at the present.

    A sanity check: with two free parameters the whole parameter space can be
    enumerated, separating estimator quality from optimiser failure, and there
    is no ambiguity about the colonisation route.
    """
    grid = toy.chain(3)
    t_spatial = n_steps * dt
    if bin_edges is None:
        bin_edges = uniform_bin_edges(t_spatial, n_spatial_bins, t_spatial * 200, 5)
    time = build_time_grid(
        bin_edges=np.asarray(bin_edges, dtype=float),
        t_spatial=t_spatial,
        generation_time=1.0,
        steps_per_bin=steps_per_bin,
        dt_max=dt if (steps_per_bin is None and dt_max is None) else dt_max,
        anc_steps_per_bin=4,
    )
    arrival = np.array([time.t_spatial * 10.0, arrival_1, arrival_2])

    mono = MonotoneOccupancy(time)
    log_pi = np.asarray(mono.log_pi(jnp.asarray(mono.from_arrival(arrival))))
    log_N = np.full((time.n_steps + 1, 3), np.log(Ne))

    cells = sm.SampleCells(
        pixel=np.arange(3), step=np.zeros(3, dtype=int), n_pixels=3, n_steps=time.n_steps
    )
    scen = Scenario(
        name="three_deme_chain",
        grid=grid,
        time=time,
        log_N=jnp.asarray(log_N),
        log_D=jnp.asarray(simple.stepping_stone(grid, time, migration)),
        log_N_anc=jnp.full(time.n_anc_steps, float(np.log(3 * Ne))),
        cells=cells,
        description="three demes in a line, settled from one end",
        log_pi=jnp.asarray(log_pi),
        arrival=arrival,
        hops=np.array([0.0, 1.0, 2.0]),
    )
    _check_founding_is_possible(scen)
    return scen


def _append_ancestral_bins(spatial_edges, n_anc_bins: int = 5, depth: int = 200):
    """Full bin edges from spatial ones, whose last entry is ``t_spatial``.

    Ancestral bins are appended log-spaced beyond ``t_spatial``. Returns
    ``(bin_edges, t_spatial)`` for :func:`build_time_grid`, which requires
    ``t_spatial`` to appear exactly once in ``bin_edges``.
    """
    sb = np.asarray(spatial_edges, dtype=float)
    if sb.ndim != 1 or len(sb) < 2:
        raise ValueError("spatial_bin_edges needs at least two entries")
    t_spatial = float(sb[-1])
    t_anc = t_spatial * depth
    anc = np.geomspace(t_spatial, t_anc, n_anc_bins + 1)[:-1]
    return np.concatenate([sb[:-1], anc, [t_anc]]), t_spatial


def _front_dispersal(grid, time, migration, use_kernel, log_scale):
    """Migration field for the expansion scenario, dense ``(T, K, K)``.

    With ``use_kernel`` the field is the estimator's own distance kernel evaluated
    on the adjacency stencil, so the truth lies inside the family being fitted.
    Otherwise it is a stepping stone, which does not.

    Both arms use the same physical migration: ``log_rate`` is chosen so a
    nearest neighbour receives ``migration`` per generation, as in
    ``simple.stepping_stone``, independently of ``dt``.
    """
    if not use_kernel:
        return jnp.asarray(simple.stepping_stone(grid, time, migration))

    from ..model.transition import sparse_to_dense_D
    from ..params.dispersal import DispersalParameterisation
    from ..params.time_basis import bin_resolution

    basis = bin_resolution(time)
    par = DispersalParameterisation.build(grid, basis)

    log_rate = par.log_rate_for(migration, jnp.asarray(log_scale))

    sparse = par.to_log_D(
        jnp.zeros((basis.n_coef, grid.n_cells)),
        jnp.asarray(time.dt),
        log_kernel_scale=jnp.asarray(log_scale),
        log_rate=log_rate,
    )
    return jnp.stack([sparse_to_dense_D(sparse[t], par.stencil) for t in range(time.n_steps)])


def _check_founding_is_possible(scen: Scenario, floor: float = 1e-8) -> None:
    """Every occupied pixel must have an occupied source one step deeper in time.

    Backward in time, if a pixel is occupied at step ``t`` but it and all its
    neighbours are empty at ``t+1``, the backward matrix has an all-zero row
    (founded from nothing). Checked at construction rather than surfacing later
    as NaN.
    """
    if scen.log_pi is None:
        return
    pi = np.exp(np.asarray(scen.log_pi))
    for t in range(scen.time.n_steps):
        live = pi[t] > floor
        source = pi[t + 1] > floor
        for i in np.where(live)[0]:
            if not (source[i] or any(source[j] for j in scen.grid.neighbours[i])):
                raise ValueError(
                    f"pixel {i} is occupied at step {t} but has no occupied source at "
                    f"step {t + 1}: the population would be founded from nothing"
                )


def _graph_distance(grid: Grid, source: int) -> np.ndarray:
    """Hop count from ``source`` to every pixel, by breadth-first search."""
    dist = np.full(grid.n_cells, np.inf)
    dist[source] = 0.0
    frontier = [source]
    while frontier:
        nxt = []
        for i in frontier:
            for j in grid.neighbours[i]:
                if dist[j] == np.inf:
                    dist[j] = dist[i] + 1
                    nxt.append(j)
        frontier = nxt
    return dist


def all_pairs(cells: sm.SampleCells) -> tuple[np.ndarray, np.ndarray]:
    """Every unordered pair of cells including self-pairs (heterozygosity)."""
    c = cells.n_cells
    a, b = np.triu_indices(c)
    return a, b


def migration_surface(
    *,
    side: int = 5,
    n_steps: int = 80,
    dt: float = 250.0,
    n_spatial_bins: int = 7,
    Ne: float = 2_000.0,
    migration: float = 6.25e-5,
    kernel_log_scale: float = -1.0,
    cov_beta: float = 1.0,
    cov_width: float = 1.5,
    link: str = "log",
    spatial_bin_edges: np.ndarray | None = None,
    steps_per_bin: int | np.ndarray | None = None,
    dt_max: float | None = None,
) -> Scenario:
    """Scenario 2 -- no colonisation. Every deme occupied throughout.

    The counterpart to :func:`expansion_front`: there is no front, no arrival time
    and no occupancy, and all the spatial structure is in the *migration surface*.
    Conductance follows a smooth per-pixel covariate with a known coefficient, so
    the question is whether that coefficient is recoverable from pairwise
    coalescence times alone.

    Isolates conductance, which is confounded with population size (pairwise
    times mostly see their product), without additional confounding by a
    colonisation front.
    """
    from ..grid import covariates as cov_mod
    from ..params.dispersal import ConductanceCovariates, DispersalParameterisation
    from ..params.time_basis import bin_resolution

    grid = toy.lattice(side)
    if spatial_bin_edges is None:
        t_spatial = n_steps * dt
        bins = uniform_bin_edges(t_spatial, n_spatial_bins, t_spatial * 200, 5)
    else:
        bins, t_spatial = _append_ancestral_bins(spatial_bin_edges)
    time = build_time_grid(
        bin_edges=bins, t_spatial=t_spatial, generation_time=1.0,
        steps_per_bin=steps_per_bin,
        dt_max=dt if (steps_per_bin is None and dt_max is None) else dt_max,
        anc_steps_per_bin=4,
    )

    basis = bin_resolution(time)
    par = DispersalParameterisation.build(grid, basis)
    v = cov_mod.smooth_field(grid, width=cov_width)
    offset = np.ones(grid.n_cells) if link == "linear" else None
    cc = ConductanceCovariates(values=cov_mod.stack_pixels(grid, v), link=link, offset=offset)

    log_rate = par.log_rate_for(migration, jnp.asarray(kernel_log_scale))
    sparse = par.to_log_D(
        None, jnp.asarray(time.dt), log_kernel_scale=jnp.asarray(kernel_log_scale),
        log_rate=log_rate, conductance=cc.field(jnp.asarray([cov_beta])), link=link,
    )
    from ..model.transition import sparse_to_dense_D
    log_D = jnp.stack([sparse_to_dense_D(sparse[t], par.stencil) for t in range(time.n_steps)])

    cells = sm.SampleCells(
        pixel=np.arange(grid.n_cells), step=np.zeros(grid.n_cells, dtype=int),
        n_pixels=grid.n_cells, n_steps=time.n_steps,
    )
    scen = Scenario(
        name="scenario2_migration_surface",
        grid=grid,
        time=time,
        log_N=jnp.full((time.n_steps + 1, grid.n_cells), float(np.log(Ne))),
        log_D=log_D,
        log_N_anc=jnp.full(time.n_anc_steps, float(np.log(Ne * grid.n_cells))),
        cells=cells,
        description="no colonisation; structure lives in the migration surface",
        log_pi=None,          # occupied throughout -- this is the point
    )
    scen.dispersal = par
    scen.conductance_covariates = cc
    scen.true_cov_beta = float(cov_beta)
    scen.true_log_rate = float(log_rate)
    return scen


def migration_grid(
    *,
    side: int = 10,
    t_spatial: float = 1_500_000.0,
    dt: float = 250.0,
    n_spatial_bins: int = 15,
    n_anc_bins: int = 4,
    t_first: float | None = None,
    Ne_choices: tuple = (1_000.0, 10_000.0),
    two_Nm: float = 1.0,
    two_Nm_barrier: float = 0.1,
    barrier_at: float | None = None,
    seed: int = 0,
    asymmetric: float | None = None,
) -> Scenario:
    """Scenario 3 -- no colonisation, free per-edge migration, sizes varying by deme.

    Sizes are drawn per deme from ``Ne_choices``; the rate on each *directed* edge
    is then set so that ``2 N_i m_ij`` equals ``two_Nm``, or ``two_Nm_barrier`` on
    edges crossing ``barrier_at`` in either axis -- a cross of low migration through
    the middle of the grid.

    Fixing the scaled rate per direction makes migration conservative:
    ``N_i m_ij = N_j m_ji``, equal numbers of migrants each way, so deme sizes are
    not silently drifting. It also makes the rates asymmetric wherever two demes
    differ in size, which is why :class:`params.edge_migration.EdgeMigration` is
    directed.

    ``asymmetric``, if given, multiplies the rate in one direction across every
    barrier edge and divides it in the other, breaking the conservative balance --
    for testing whether directional migration is recoverable at all.
    """
    from ..params.edge_migration import EdgeMigration

    grid = toy.lattice(side)
    K = grid.n_cells
    # Geometric bins: coalescence times span orders of magnitude (up to
    # ~2*N_total), and uniform bins would put almost no mass in the spatial bins.
    # t_spatial covers the coalescence timescale; anything coalescing later is
    # panmictic and uninformative about migration.
    first = t_spatial / 400.0 if t_first is None else t_first
    # Ancestral depth 10x t_spatial: deeper bins would be nearly empty.
    bins = geometric_bin_edges(t_spatial, n_spatial_bins, t_spatial * 10,
                               n_anc_bins, t_first=first)
    time = build_time_grid(bin_edges=bins, t_spatial=t_spatial, generation_time=1.0,
                           dt_max=dt, anc_steps_per_bin=4)

    if barrier_at is None:
        barrier_at = side / 2.0 - 0.5      # middle of the grid whatever its size
    Ne = np.random.default_rng(seed).choice(np.asarray(Ne_choices, dtype=float), size=K)
    log_N = np.tile(np.log(Ne), (time.n_steps + 1, 1))

    em = EdgeMigration.build(grid)
    moves = em.moves()
    idx = em.stencil.idx
    xy = grid.coords

    # a directed edge crosses the barrier if its endpoints straddle barrier_at in
    # either coordinate
    src = np.repeat(np.arange(K)[:, None], em.stencil.width, axis=1)
    lo = np.minimum(xy[src, 0], xy[idx, 0]), np.minimum(xy[src, 1], xy[idx, 1])
    hi = np.maximum(xy[src, 0], xy[idx, 0]), np.maximum(xy[src, 1], xy[idx, 1])
    crosses = ((lo[0] < barrier_at) & (hi[0] > barrier_at)) | (
        (lo[1] < barrier_at) & (hi[1] > barrier_at)
    )
    crosses &= moves

    scaled = np.where(crosses, two_Nm_barrier, two_Nm)
    if asymmetric is not None:
        # one way easier, the other harder, on barrier edges only
        forward = crosses & (xy[idx, 0] + xy[idx, 1] > xy[src, 0] + xy[src, 1])
        scaled = np.where(forward, scaled * asymmetric, scaled)
        scaled = np.where(crosses & ~forward, scaled / asymmetric, scaled)

    # the free parameter is the scaled rate itself, so the scenario states it directly
    log_two_Nm = np.where(moves, np.log(np.where(moves, scaled, 1.0)), 0.0)
    log_D_sp = em.to_log_D(jnp.asarray(log_two_Nm), jnp.asarray(time.dt), jnp.asarray(log_N))

    # Not materialised: this scenario carries `edge_migration` (see Scenario.log_D).
    log_D = None

    cells = sm.SampleCells(pixel=np.arange(K), step=np.zeros(K, dtype=int),
                           n_pixels=K, n_steps=time.n_steps)
    scen = Scenario(
        name="scenario3_migration_grid",
        grid=grid,
        time=time,
        log_N=jnp.asarray(log_N),
        log_D=log_D,
        log_N_anc=jnp.full(time.n_anc_steps, float(np.log(Ne.sum()))),
        cells=cells,
        description="no colonisation; per-edge migration with a low-migration cross",
        log_pi=None,
    )
    scen.edge_migration = em
    scen.true_log_two_Nm = log_two_Nm
    scen.true_Ne = Ne
    scen.crosses = crosses
    scen.two_Nm = np.where(moves, scaled, np.nan)
    return scen


def epoch_migration_grid(
    *,
    rows: int = 2,
    cols: int = 3,
    epoch_boundaries,
    two_Nm,
    Ne,
    t_spatial: float = 600_000.0,
    dt: float = 4_000.0,
    n_spatial_bins: int = 15,
    n_anc_bins: int = 4,
    t_first: float | None = None,
    ancient: tuple | None = None,
    grid: Grid | None = None,
) -> Scenario:
    """Scenario 5 -- epoch-structured migration and sizes on a user grid.

    Piecewise-constant demography over ``len(epoch_boundaries) + 1`` epochs
    (epoch 0 the most recent; boundaries in generations, **specified, not
    estimated**). ``two_Nm`` is ``(n_epochs,)`` -- one scaled rate applied to
    every directed edge in that epoch -- or a full ``(n_epochs, K, s)`` stencil
    field. ``Ne`` is ``(K,)`` (constant sizes) or ``(n_epochs, K)``. Epoch
    boundaries are added to the coalescence-bin edges, both because we control
    the bins in a benchmark and because an epoch contrast inside a bin is
    unidentifiable.

    ``grid`` defaults to ``toy.rect_grid(rows, cols)``; any ``Grid`` (e.g.
    from ``toy.from_neighbours``) may be passed instead. ``ancient``, if
    given, is ``(pixels, times)``: extra sampled genomes at those demes and
    times; each time must coincide with a step edge.
    """
    from ..params.edge_migration import EdgeMigration, EpochEdgeMigration
    from ..params.time_basis import epochs as epoch_basis

    grid = toy.rect_grid(rows, cols) if grid is None else grid
    K = grid.n_cells
    boundaries = tuple(float(b) for b in np.atleast_1d(epoch_boundaries))
    n_epochs = len(boundaries) + 1

    first = t_spatial / 400.0 if t_first is None else t_first
    bins = geometric_bin_edges(t_spatial, n_spatial_bins, t_spatial * 10,
                               n_anc_bins, t_first=first)
    bins = np.union1d(bins, np.asarray(boundaries))
    time = build_time_grid(bin_edges=bins, t_spatial=t_spatial,
                           generation_time=1.0, dt_max=dt, anc_steps_per_bin=4)

    basis = epoch_basis(time, boundaries)
    Ne = np.asarray(Ne, dtype=float)
    Ne_epochs = np.tile(Ne, (n_epochs, 1)) if Ne.ndim == 1 else Ne
    if Ne_epochs.shape != (n_epochs, K):
        raise ValueError(f"Ne must be ({K},) or ({n_epochs}, {K}), "
                         f"got {np.asarray(Ne).shape}")
    log_N = basis.matrix @ np.log(Ne_epochs)          # (T+1, K)

    em = EpochEdgeMigration(EdgeMigration.build(grid), time, boundaries)
    moves3 = np.asarray(em.moves())
    two_Nm = np.asarray(two_Nm, dtype=float)
    if two_Nm.shape == (n_epochs,):
        scaled = np.broadcast_to(two_Nm[:, None, None], moves3.shape)
    elif two_Nm.shape == moves3.shape:
        scaled = two_Nm
    else:
        raise ValueError(f"two_Nm must be ({n_epochs},) or {moves3.shape}, "
                         f"got {two_Nm.shape}")
    log_two_Nm = np.where(moves3, np.log(np.where(moves3, scaled, 1.0)), 0.0)

    pixels = np.arange(K)
    steps = np.zeros(K, dtype=int)
    if ancient is not None:
        anc_pixels, anc_times = ancient
        anc_steps = []
        for t in np.asarray(anc_times, dtype=float):
            hits = np.flatnonzero(np.isclose(time.edges, t,
                                             rtol=1e-12, atol=1e-9))
            if hits.size != 1 or hits[0] >= time.n_steps:
                raise ValueError(
                    f"ancient sample time {t:g} must coincide with a step "
                    "edge inside the spatial phase; nearest edges: "
                    f"{time.edges[np.argsort(np.abs(time.edges - t))[:2]]}")
            anc_steps.append(int(hits[0]))
        pixels = np.concatenate([pixels, np.asarray(anc_pixels, dtype=int)])
        steps = np.concatenate([steps, np.asarray(anc_steps, dtype=int)])

    cells = sm.SampleCells(pixel=pixels, step=steps, n_pixels=K,
                           n_steps=time.n_steps)
    scen = Scenario(
        name="scenario5_epoch_migration_grid",
        grid=grid,
        time=time,
        log_N=jnp.asarray(log_N),
        log_D=None,
        log_N_anc=jnp.full(time.n_anc_steps,
                           float(np.log(Ne_epochs[-1].sum()))),
        cells=cells,
        description="epoch-structured per-edge migration and deme sizes",
        log_pi=None,
    )
    scen.edge_migration = em
    scen.true_log_two_Nm = log_two_Nm
    scen.true_Ne = Ne_epochs
    scen.epoch_boundaries = boundaries
    scen.epoch_basis = basis
    return scen


def species_grid(
    *,
    base_grid: Grid | None = None,
    rows: int = 2,
    cols: int = 3,
    species,
    contact_windows=(),
    t_spatial: float = 400_000.0,
    dt: float = 4_000.0,
    n_spatial_bins: int = 12,
    n_anc_bins: int = 3,
    t_first: float | None = None,
    Ne_anc: float | None = None,
    ancient=None,
) -> Scenario:
    """Scenario 6 -- k species on one grid: separate fronts, migration,
    introgression windows, optional extinction.

    ``species`` is a list of dicts, one per species (layer order):
    ``origin`` (base-grid deme), ``t_cross`` (front leaves the origin, gens),
    ``Ne`` (scalar or ``(K,)``), ``two_Nm`` (scalar within-layer rate), and
    optionally ``t_settled``, ``extinction`` (time below which the species is
    absent; a step edge), ``covariates`` (``(n_edges, n_cov)`` colonisation
    edge covariates on the BASE grid), ``true_beta``. ``contact_windows`` is
    a list of ``(donor, recipient, t_lo, t_hi, true_2Nm_rate)``: forward
    gene flow donor -> recipient during ``[t_lo, t_hi]`` (see
    ``params.species``). ``ancient`` is a list of
    ``(species_index, base_pixels, times)`` extra sampled genomes; modern
    samples cover every deme of every non-extinct species. The deep merge is
    the panmictic ancestral phase: ``t_spatial`` is the species divergence
    time. Fit with ``substep=False`` and hand-rolled starts (see
    ``params.species`` docstring).
    """
    from ..params.colonization import ColonizationRate
    from ..params.species import MultiColonization, SpeciesEdgeMigration
    from ..params.time_basis import bin_resolution

    base = toy.rect_grid(rows, cols) if base_grid is None else base_grid
    K, k = base.n_cells, len(species)
    windows = tuple((int(w[0]), int(w[1]), float(w[2]), float(w[3]))
                    for w in contact_windows)
    win_rates = [float(w[4]) for w in contact_windows]

    special = sorted({t for w in windows for t in (w[2], w[3])
                      if 0.0 < t < t_spatial}
                     | {float(sp["extinction"]) for sp in species
                        if sp.get("extinction") is not None})
    first = t_spatial / 400.0 if t_first is None else t_first
    bins = geometric_bin_edges(t_spatial, n_spatial_bins, t_spatial * 10,
                               n_anc_bins, t_first=first)
    bins = np.union1d(bins, np.asarray(special)) if special else bins
    time = build_time_grid(bin_edges=bins, t_spatial=t_spatial,
                           generation_time=1.0, dt_max=dt,
                           anc_steps_per_bin=4)

    fronts, lam_rows, betas, extinctions = [], [], [], []
    for sp in species:
        col = ColonizationRate.build(base, time, bin_resolution(time),
                                     origin=int(sp["origin"]),
                                     covariates=sp.get("covariates"))
        tb = sp.get("true_beta")
        tb = None if tb is None else jnp.asarray(tb, dtype=float)
        beta_ref = jnp.zeros(col.n_cov) if tb is None else tb
        d = col.distances(beta_ref)
        d_max = float(np.max(np.asarray(d)[np.isfinite(np.asarray(d))]))
        t_cross = float(sp["t_cross"])
        t_settled = float(sp.get("t_settled", 0.25 * t_cross))
        if not 0.0 <= t_settled < t_cross:
            raise ValueError(f"need 0 <= t_settled < t_cross, got "
                             f"{t_settled} vs {t_cross}")
        speed = d_max / (t_cross - t_settled)
        fronts.append(col)
        lam_rows.append(np.asarray(col.front_params(speed, t_cross)))
        betas.append(tb)
        extinctions.append(None if sp.get("extinction") is None
                           else float(sp["extinction"]))

    mc = MultiColonization(tuple(fronts), tuple(extinctions))
    sem = SpeciesEdgeMigration.build(base, k, time, windows)
    true_lambda = jnp.asarray(np.stack(lam_rows))
    beta_parts = [np.asarray(b) for b in betas if b is not None]
    true_beta = (jnp.asarray(np.concatenate(beta_parts))
                 if beta_parts else None)

    # windows require both participants extant throughout
    for (dnr, rcp, t_lo, t_hi), _ in zip(windows, win_rates):
        for s_i in (dnr, rcp):
            t_ext = extinctions[s_i]
            if t_ext is not None and t_lo < t_ext:
                raise ValueError(
                    f"window {(dnr, rcp, t_lo, t_hi)} starts before species "
                    f"{s_i}'s extinction time {t_ext:g}: gene flow needs "
                    "both species extant")

    # truth theta
    n_dir = sem._n_dir
    parts = [np.full(n_dir, np.log(float(sp["two_Nm"]))) for sp in species]
    if win_rates:
        parts.append(np.log(np.asarray(win_rates)))
    true_log_two_Nm = jnp.asarray(np.concatenate(parts))

    Ne_cols = []
    for sp in species:
        ne = np.asarray(sp["Ne"], dtype=float)
        Ne_cols.append(np.full(K, float(ne)) if ne.ndim == 0 else ne)
    Ne_flat = np.concatenate(Ne_cols)
    log_N = jnp.asarray(np.tile(np.log(Ne_flat), (time.n_steps + 1, 1)))
    if Ne_anc is None:
        Ne_anc = float(sum(Ne_cols[s][species[s]["origin"]]
                           for s in range(k)))

    log_pi = np.asarray(mc.log_pi(true_lambda, true_beta))

    pixels, steps = [], []
    for s_i in range(k):
        if extinctions[s_i] is None:
            pixels.extend(s_i * K + np.arange(K))
            steps.extend(np.zeros(K, dtype=int))
    for (s_i, base_pixels, times) in (ancient or ()):
        t_ext = extinctions[s_i]
        for p, t in zip(np.atleast_1d(base_pixels), np.atleast_1d(times)):
            idx = int(np.flatnonzero(
                np.isclose(time.edges, float(t), rtol=1e-12, atol=1e-9))[0]) \
                if np.any(np.isclose(time.edges, float(t),
                                     rtol=1e-12, atol=1e-9)) else -1
            if idx < 0 or idx >= time.n_steps:
                raise ValueError(
                    f"ancient sample time {t:g} must coincide with a step "
                    "edge inside the spatial phase")
            if t_ext is not None and float(t) < t_ext:
                raise ValueError(
                    f"sample of species {s_i} at {t:g} postdates its "
                    f"extinction at {t_ext:g}")
            pixels.append(s_i * K + int(p))
            steps.append(idx)
    cells = sm.SampleCells(pixel=np.asarray(pixels, dtype=int),
                           step=np.asarray(steps, dtype=int),
                           n_pixels=k * K, n_steps=time.n_steps)

    scen = Scenario(
        name="scenario6_species_grid",
        grid=sem.grid,
        time=time,
        log_N=log_N,
        log_D=None,
        log_N_anc=jnp.full(time.n_anc_steps, float(np.log(Ne_anc))),
        cells=cells,
        description=f"{k} species: separate fronts, introgression windows",
        log_pi=jnp.asarray(log_pi),
        arrival=mc.arrival(true_lambda, true_beta),
    )
    scen.edge_migration = sem
    scen.colonization = mc
    scen.true_lambda = true_lambda
    scen.true_beta = true_beta
    scen.true_log_two_Nm = true_log_two_Nm
    scen.contact_windows = tuple(contact_windows)
    scen.extinction = tuple(extinctions)
    scen.base_grid = base
    return scen


def expansion_migration_grid(
    *,
    side: int = 10,
    t_homeland: float | None = None,
    t_cross: float = 100_000.0,
    t_settled: float | None = None,
    dt: float | None = None,
    steps_per_bin: int | np.ndarray | None = None,
    n_spatial_bins: int = 15,
    n_anc_bins: int = 4,
    t_first: float | None = None,
    Ne_choices: tuple = (1_000.0, 10_000.0),
    two_Nm: float = 1.0,
    two_Nm_barrier: float = 0.1,
    barrier_at: float | None = None,
    origin: int = 0,
    seed: int = 0,
    asymmetric: float | None = None,
    covariates: np.ndarray | None = None,
    true_beta=None,
) -> Scenario:
    """Scenario 4 -- an expansion front *and* per-edge migration, sizes by deme.

    ``covariates`` is an ``(n_edges, n_cov)`` stack of colonisation edge
    covariates (``grid.covariates.stack``: e.g. ``axis_orientation`` for
    longitude/latitude anisotropy, ``pixel_average`` of an environmental
    field), with generating coefficients ``true_beta``; the front's effective
    edge cost is ``length * exp(-cov . beta)``. ``None`` keeps the isotropic,
    covariate-free front.

    Rationale: an equilibrium migration model on a large grid has a
    coalescence-time tail that is too expensive to discretise. At fixed
    ``2 N m`` the step is capped at ``dt_max ~ 1/m ~ N`` while the coalescence
    timescale is ``2 K N``, so the step count grows as ``K`` regardless of
    scaling. A colonisation front removes the tail by funnelling lineages back
    into one deme.

    The deepest part of the spatial phase is a **homeland period** in which
    only ``origin`` exists, so the tail decays as ``exp(-t / 2 N_origin)``.
    ``t_homeland`` defaults to ``6 * 2 * N_origin``, leaving ``exp(-6) = 0.2%``
    for the panmictic phase.

    The front is generated by :class:`params.colonization.ColonizationRate`
    (inside the estimator's family): it leaves the origin at ``t_cross`` before
    present and reaches the farthest deme at ``t_settled``.

    Colonisation is deliberately **uniform**: the low-migration cross is in the
    migration field only, so any barrier the fit recovers is migration and not a
    slow front. Sizes are drawn per deme and each directed rate is set from
    ``2 N_i m_ij``, making migration conservative (``N_i m_ij = N_j m_ji``) and
    directed wherever two demes differ in size.
    """
    from ..params.colonization import ColonizationRate
    from ..params.time_basis import bin_resolution

    grid = toy.lattice(side)
    K = grid.n_cells
    # Middle of the grid whatever its size (a fixed value would leave the
    # barrier empty on other grid sizes).
    if barrier_at is None:
        barrier_at = side / 2.0 - 0.5
    rng = np.random.default_rng(seed)
    Ne = rng.choice(np.asarray(Ne_choices, dtype=float), size=K)
    if t_homeland is None:
        t_homeland = 6.0 * 2.0 * float(Ne[origin])
    t_spatial = float(t_cross + t_homeland)

    first = t_spatial / 400.0 if t_first is None else t_first
    bins = geometric_bin_edges(t_spatial, n_spatial_bins, t_spatial * 20,
                               n_anc_bins, t_first=first)
    # Per-bin step counts by default (DEFAULT_STEPS_PER_BIN), not a uniform
    # step length: with log-spaced bins this puts fine steps near the present
    # and coarse ones in the homeland, where only one deme is occupied and the
    # splitting error is zero. Pass `dt` for a uniform grid instead.
    # steps_per_bin refines every bin by the same factor, which dt_max does not
    # (ceil leaves already-fine bins alone); refinement-order estimates need
    # the exact ratio.
    if dt is not None and steps_per_bin is not None:
        raise ValueError("pass at most one of dt and steps_per_bin")
    if dt is None and steps_per_bin is None:
        steps_per_bin = DEFAULT_STEPS_PER_BIN
    time = build_time_grid(
        bin_edges=bins, t_spatial=t_spatial, generation_time=1.0,
        steps_per_bin=steps_per_bin,
        dt_max=None if steps_per_bin is not None else dt,
        anc_steps_per_bin=4,
    )

    log_N = np.tile(np.log(Ne), (time.n_steps + 1, 1))

    # ---- migration: 2 N m fixed per directed edge, low on the cross ----------
    from ..params.edge_migration import EdgeMigration

    em = EdgeMigration.build(grid)
    moves = em.moves()
    idx = em.stencil.idx
    xy = grid.coords
    src = np.repeat(np.arange(K)[:, None], em.stencil.width, axis=1)
    lo = np.minimum(xy[src, 0], xy[idx, 0]), np.minimum(xy[src, 1], xy[idx, 1])
    hi = np.maximum(xy[src, 0], xy[idx, 0]), np.maximum(xy[src, 1], xy[idx, 1])
    crosses = ((lo[0] < barrier_at) & (hi[0] > barrier_at)) | (
        (lo[1] < barrier_at) & (hi[1] > barrier_at)
    )
    crosses &= moves
    scaled = np.where(crosses, two_Nm_barrier, two_Nm)
    if asymmetric is not None:
        forward = crosses & (xy[idx, 0] + xy[idx, 1] > xy[src, 0] + xy[src, 1])
        scaled = np.where(forward, scaled * asymmetric, scaled)
        scaled = np.where(crosses & ~forward, scaled / asymmetric, scaled)
    # the free parameter is the scaled rate itself, so the scenario states it directly
    log_two_Nm = np.where(moves, np.log(np.where(moves, scaled, 1.0)), 0.0)
    log_D_sp = em.to_log_D(jnp.asarray(log_two_Nm), jnp.asarray(time.dt), jnp.asarray(log_N))

    # Not materialised: this scenario carries `edge_migration` (see Scenario.log_D).
    log_D = None

    # ---- colonisation: still during the homeland, uniform speed after --------
    colonization = ColonizationRate.build(grid, time, bin_resolution(time),
                                          origin=origin, covariates=covariates)
    beta_ref = (jnp.zeros(colonization.n_cov) if true_beta is None
                else jnp.asarray(true_beta, dtype=float))
    d_ref = colonization.distances(beta_ref)
    d_max = float(np.max(d_ref[np.isfinite(d_ref)]))
    # The front leaves the origin at t_cross and reaches the farthest deme at
    # t_settled (both before present). t_settled > 0 so the last-founded deme
    # exists long enough for its lineages to coalesce in the spatial phase.
    if t_settled is None:
        t_settled = 0.25 * t_cross
    if not 0.0 <= t_settled < t_cross:
        raise ValueError(f"need 0 <= t_settled < t_cross, got {t_settled} vs {t_cross}")
    speed = d_max / (t_cross - t_settled)         # cells per generation
    # Front parameterisation: departure time t_cross and constant `speed`
    # (see ColonizationRate.front).
    true_lambda = jnp.asarray(colonization.front_params(speed, t_cross))
    beta_arg = None if true_beta is None else jnp.asarray(true_beta, dtype=float)
    log_pi = np.asarray(colonization.log_pi(true_lambda, beta_arg))
    arrival = colonization.arrival(true_lambda, beta_arg)

    cells = sm.SampleCells(pixel=np.arange(K), step=np.zeros(K, dtype=int),
                           n_pixels=K, n_steps=time.n_steps)
    scen = Scenario(
        name="scenario4_expansion_migration_grid",
        grid=grid,
        time=time,
        log_N=jnp.asarray(log_N),
        log_D=log_D,
        log_N_anc=jnp.full(time.n_anc_steps, float(np.log(Ne[origin]))),
        cells=cells,
        description="expansion front over a migration grid with a low-migration cross",
        log_pi=jnp.asarray(log_pi),
        arrival=arrival,
    )
    scen.edge_migration = em
    scen.colonization = colonization
    scen.true_lambda = true_lambda
    scen.true_beta = beta_arg
    scen.true_log_two_Nm = log_two_Nm
    scen.true_Ne = Ne
    scen.crosses = crosses
    scen.two_Nm = np.where(moves, scaled, np.nan)
    scen.t_homeland = t_homeland
    scen.t_cross = t_cross
    scen.t_settled = t_settled
    return scen
