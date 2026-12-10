"""Shared fixtures for the acceptance tests.

Generation time is fixed at 1 throughout the tests so that "years" and
"generations" coincide and no test result depends on remembering the conversion.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from ancestry_flow.grid import toy
from ancestry_flow.grid.base import Grid
from ancestry_flow.model import ancestral
from ancestry_flow.model import samples as sm
from ancestry_flow.model.recursion_binned import binned_coalescence
from ancestry_flow.model.time_grid import (
    TimeGrid,
    build_time_grid,
    geometric_bin_edges,
    uniform_bin_edges,
)
from ancestry_flow.model.transition import all_backward_matrices
from ancestry_flow.params import simple

GENERATION_TIME = 1.0


def size_predictor(scen, pair_a, pair_b):
    """``log_N -> (P, B)`` predicted bin distributions for a bench scenario,
    dispersal held at truth."""
    tap = sm.column_tap(scen.cells, scen.time.n_bins)
    dt = jnp.asarray(scen.time.dt)
    ind = jnp.asarray(scen.time.bin_indicator())
    anc_mass = ancestral.ancestral_bin_mass(scen.log_N_anc, scen.time)
    a, b = sm.canonicalise_pairs(scen.cells, pair_a, pair_b)

    def predict(log_N):
        _, U = binned_coalescence(log_N, scen.log_D, dt, anc_mass, ind, tap=tap)
        V = sm.lineage_locations(log_N, scen.log_D, scen.cells)
        return sm.predict_pairs(U, V, scen.cells, a, b)

    return predict


@dataclass
class Model:
    grid: Grid
    time: TimeGrid
    log_N: jnp.ndarray  # (T+1, K)
    log_D: jnp.ndarray  # (T, K, K) dense
    log_N_anc: jnp.ndarray  # (T_anc,)

    @property
    def dt(self) -> jnp.ndarray:
        return jnp.asarray(self.time.dt)

    def bin_mass_anc(self) -> jnp.ndarray:
        return ancestral.ancestral_bin_mass(self.log_N_anc, self.time)

    def bin_indicator(self) -> jnp.ndarray:
        return jnp.asarray(self.time.bin_indicator())

    def backward_matrices(self) -> jnp.ndarray:
        return all_backward_matrices(self.log_N, self.log_D)

    def sparse(self):
        """(stencil, log_D_sp) for the same model on its adjacency stencil."""
        st = self.grid.stencil()
        dense = np.asarray(self.log_D)
        simple.check_stencil_supported(dense, st)
        return st, jnp.asarray(simple.to_sparse_log_D(dense, st))


def _time(n_steps: int, t_spatial: float, n_spatial_bins: int, spacing: str, **kw) -> TimeGrid:
    """Time grid with geometric bins; steps are laid out inside the bins
    (bins first, then steps; see model.time_grid)."""
    n_anc_bins = kw.pop("n_anc_bins", 4)
    t_anc = kw.pop("t_ancestral", t_spatial * 50)
    n_anc_steps = kw.pop("n_anc_steps", 20)
    edges = geometric_bin_edges(t_spatial, n_spatial_bins, t_anc, n_anc_bins)
    # `spacing` selects the step layout inside fixed geometric bins: "uniform"
    # caps the step length (near-equal steps); "log" gives each bin the same
    # number of steps.
    step = ({"dt_max": t_spatial / n_steps} if spacing == "uniform"
            else {"steps_per_bin": max(1, round(n_steps / n_spatial_bins))})
    return build_time_grid(
        bin_edges=edges,
        t_spatial=t_spatial,
        generation_time=GENERATION_TIME,
        anc_steps_per_bin=max(1, round(n_anc_steps / n_anc_bins)),
        **step,
        **kw,
    )


def island_model(
    *,
    n_demes: int = 4,
    Ne: float = 1000.0,
    m: float = 1e-4,
    dt: float = 50.0,
    t_spatial: float | None = None,
    depth: float = 100.0,
    n_spatial_bins: int = 10,
) -> Model:
    """Symmetric island model with a panmictic ancestral phase of the total size.

    ``t_spatial`` defaults to ``depth`` times the expected within-deme coalescence
    time. It must be deep: at low migration the long apart-tail would otherwise be
    handed to the panmictic ancestral phase, which coalesces it too fast and
    breaks Strobeck's invariance (~1% at ``m = 1e-5`` with a shallow boundary).
    """
    N_total = Ne * n_demes
    t_spatial = t_spatial if t_spatial is not None else depth * 2.0 * N_total
    n_steps = int(round(t_spatial / dt))
    grid = toy.island(n_demes)
    time = _time(n_steps, t_spatial, n_spatial_bins, "uniform")
    return Model(
        grid=grid,
        time=time,
        log_N=jnp.asarray(simple.constant_size(grid, time, Ne)),
        log_D=jnp.asarray(simple.island_migration(grid, time, m)),
        log_N_anc=jnp.full(time.n_anc_steps, np.log(N_total)),
    )


def single_deme_model(*, Ne: float = 1000.0, n_steps: int = 400, spacing: str = "uniform") -> Model:
    grid = toy.single_cell()
    t_spatial = 40.0 * 2.0 * Ne
    time = _time(n_steps, t_spatial, 10, spacing)
    return Model(
        grid=grid,
        time=time,
        log_N=jnp.asarray(simple.constant_size(grid, time, Ne)),
        log_D=jnp.zeros((time.n_steps, 1, 1)),
        log_N_anc=jnp.full(time.n_anc_steps, np.log(Ne)),
    )


def lattice_model(
    *,
    side: int = 4,
    m: float = 1e-3,
    dt: float = 200.0,
    n_steps: int = 200,
    seed: int = 0,
    heterogeneous: bool = True,
) -> Model:
    """Stepping-stone lattice with spatially varying sizes.

    Heterogeneous by default: a uniform-``N`` fixture would let a dense/sparse
    mismatch in the ``N`` indexing pass unnoticed.
    """
    grid = toy.lattice(side)
    t_spatial = n_steps * dt
    time = _time(n_steps, t_spatial, 10, "uniform")
    rng = np.random.default_rng(seed)
    if heterogeneous:
        log_N = np.log(rng.uniform(500.0, 2000.0, (time.n_steps + 1, grid.n_cells)))
    else:
        log_N = simple.constant_size(grid, time, 1000.0)
    return Model(
        grid=grid,
        time=time,
        log_N=jnp.asarray(log_N),
        log_D=jnp.asarray(simple.stepping_stone(grid, time, m)),
        log_N_anc=jnp.full(time.n_anc_steps, np.log(10_000.0)),
    )
