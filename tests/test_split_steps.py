"""Splitting each time step into equal parts (``FitSpec.split_steps``).

Splitting step ``t`` into ``n`` parts applies the coalescence/migration cycle
``n`` times with length ``dt / n`` and the step's own sizes and rates. With
sizes and rates constant over time this is exactly a grid with each step cut
into ``n``, which is what the first test checks.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from ancestry_flow.bench import scenarios
from ancestry_flow.fit.pipeline import (FitSpec, leave_per_step, make_objective,
                                        make_predictor, suggest_split_steps)
from ancestry_flow.grid import toy
from ancestry_flow.model import ancestral
from ancestry_flow.model.recursion_binned import binned_coalescence
from ancestry_flow.model.time_grid import build_time_grid, geometric_bin_edges
from ancestry_flow.params.edge_migration import EdgeMigration
from ancestry_flow.params.time_basis import bin_resolution


def _grid_run(steps_per_bin, split, quadrature):
    grid = toy.lattice(3)
    K = grid.n_cells
    t_sp = 20_000.0
    time = build_time_grid(bin_edges=geometric_bin_edges(t_sp, 6, t_sp * 50, 3),
                           t_spatial=t_sp, generation_time=1.0,
                           steps_per_bin=steps_per_bin)
    rng = np.random.default_rng(3)
    sizes = np.log(rng.uniform(300.0, 3000.0, K))          # constant in time
    log_N = jnp.asarray(np.broadcast_to(sizes, (time.n_steps + 1, K)))
    em = EdgeMigration.build(grid)
    s = jnp.asarray(np.log(rng.uniform(0.5, 3.0, np.asarray(em.moves()).shape)))
    dt = jnp.asarray(time.dt)
    n = 1 if split is None else split
    log_D = em.to_log_D(s, dt / n, log_N)
    am = ancestral.ancestral_bin_mass(jnp.full(time.n_anc_steps, np.log(5000.0)), time)
    W0, _ = binned_coalescence(log_N, log_D, dt, am, jnp.asarray(time.bin_indicator()),
                               stencil=em.stencil, quadrature=quadrature, split=split)
    return np.asarray(W0)


@pytest.mark.parametrize("quadrature", ["strang", "split"])
def test_split_equals_a_grid_with_cut_steps(quadrature):
    coarse_split = _grid_run(4, 2, quadrature)
    fine = _grid_run(8, None, quadrature)
    coarse = _grid_run(4, None, quadrature)
    assert np.abs(coarse_split - fine).max() < 1e-13
    # and the comparison is not vacuous: the unsplit coarse grid differs
    assert np.abs(coarse - fine).max() > 1e-6


def test_split_of_one_is_the_unsplit_path():
    a = _grid_run(4, None, "strang")
    b = _grid_run(4, 1, "strang")
    c = _grid_run(4, np.ones(4 * 6, dtype=int), "strang")
    assert np.array_equal(a, b) and np.array_equal(a, c)


@pytest.fixture(scope="module")
def mig():
    scen = scenarios.migration_grid(side=3, t_spatial=40_000.0, dt=400.0,
                                    Ne_choices=(300.0, 1000.0), n_spatial_bins=8)
    pa, pb = scenarios.all_pairs(scen.cells)
    return scen, pa, pb


def _spec(scen, pa, pb, split):
    return FitSpec(scenario=scen, basis=bin_resolution(scen.time), pairs=(pa, pb),
                   edge_migration=scen.edge_migration, split_steps=split)


def test_rows_are_distributions_and_converge(mig):
    scen, pa, pb = mig
    th = {"log_two_Nm": jnp.asarray(scen.true_log_two_Nm)}
    rows = {n: np.asarray(make_predictor(_spec(scen, pa, pb, n))(th)) for n in (1, 2, 4, 8)}
    for r in rows.values():
        assert np.all(r >= -1e-15) and np.allclose(r.sum(1), 1.0, atol=1e-12)
    d = [np.abs(rows[n] - rows[8]).max() for n in (1, 2, 4)]
    assert d[0] > d[1] > d[2] > 0


def test_per_step_split_and_gradient(mig):
    scen, pa, pb = mig
    T = scen.time.n_steps
    split = np.where(np.arange(T) % 3 == 0, 3, 1)
    spec = _spec(scen, pa, pb, split)
    th = {"log_two_Nm": jnp.asarray(scen.true_log_two_Nm)}
    obs = jnp.asarray(scen.truth_pairs(pa, pb))
    obj = make_objective(spec, obs)
    g = jax.grad(lambda t: obj(t).total)(th)
    assert np.all(np.isfinite(np.asarray(g["log_two_Nm"])))


def test_suggest_split_steps(mig):
    scen, pa, pb = mig
    spec = _spec(scen, pa, pb, 1)
    th = {"log_two_Nm": jnp.asarray(scen.true_log_two_Nm)}
    n = suggest_split_steps(spec, th, target=0.1)
    assert n.shape == (scen.time.n_steps,) and n.min() >= 1 and n.max() > 1
    # with the suggestion no part has a leave chance above the target, and
    # one part fewer would exceed it somewhere
    q = leave_per_step(dataclasses.replace(spec, split_steps=n), th)
    assert q.max() <= 0.1 + 1e-12
    q_less = leave_per_step(dataclasses.replace(spec, split_steps=np.maximum(n - 1, 1)), th)
    assert q_less[n > 1].min() > 0.1


def test_fixed_migration_refuses_to_split(mig):
    scen, pa, pb = mig
    spec = FitSpec(scenario=scen, basis=bin_resolution(scen.time), pairs=(pa, pb),
                   split_steps=2)
    with pytest.raises(NotImplementedError):
        make_predictor(spec)
