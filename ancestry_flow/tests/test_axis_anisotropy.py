"""Anisotropic colonisation: different front speeds along rows and columns.

The mechanism is one edge covariate (`grid.covariates.axis_orientation`,
+-1/2 by edge orientation) with its coefficient fitted through the existing
colonisation covariate machinery -- no new model code. These tests pin the
covariate's coding, its effect on front geometry, and its integration with
per-pixel environmental covariates in the full expansion scenario.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ancestry_flow.bench import scenarios
from ancestry_flow.fit.pipeline import FitSpec, make_objective, make_predictor
from ancestry_flow.grid import covariates as cov
from ancestry_flow.grid import toy
from ancestry_flow.model.time_grid import build_time_grid, geometric_bin_edges
from ancestry_flow.params.colonization import ColonizationRate
from ancestry_flow.params.time_basis import bin_resolution
from ancestry_flow.regularize.penalties import edge_list


def test_axis_orientation_coding():
    grid = toy.rect_grid(2, 3)
    c = cov.axis_orientation(grid)
    edges = edge_list(grid)
    d = grid.coords[edges[:, 1]] - grid.coords[edges[:, 0]]
    row_edges = np.abs(d[:, 0]) > np.abs(d[:, 1])
    assert np.allclose(c[row_edges], 0.5)
    assert np.allclose(c[~row_edges], -0.5)
    # an exactly diagonal edge is orientation-neutral
    diag = toy.from_neighbours(np.array([[0.0, 0.0], [1.0, 1.0]]), [[1], [0]])
    assert np.allclose(cov.axis_orientation(diag), 0.0)


def test_front_is_faster_along_the_favoured_axis():
    grid = toy.lattice(3)          # cell id = row*3 + col, origin (0,0)
    bins = geometric_bin_edges(100_000.0, 6, 1_000_000.0, 2,
                               t_first=1_000.0)
    time = build_time_grid(bin_edges=bins, t_spatial=100_000.0,
                           generation_time=1.0, dt_max=4_000.0,
                           anc_steps_per_bin=4)
    c = ColonizationRate.build(grid, time, bin_resolution(time), origin=0,
                               covariates=cov.stack(grid,
                                                    cov.axis_orientation(grid)))
    d0 = np.asarray(c.distances(jnp.zeros(1)))
    two_rows, two_cols = 6, 2      # (2,0) and (0,2): equal geometric distance
    assert np.isclose(d0[two_rows], d0[two_cols], rtol=1e-6)
    d1 = np.asarray(c.distances(jnp.array([1.0])))
    # beta > 0 shortens row-direction edges: exp(-1/2) per edge
    assert d1[two_rows] < d1[two_cols]
    assert np.isclose(d1[two_rows] / d1[two_cols], np.exp(-1.0), rtol=1e-2)
    g = jax.grad(lambda b: c.distances(b)[two_rows])(jnp.array([0.3]))
    assert np.all(np.isfinite(np.asarray(g)))


def anisotropic_scenario():
    """Expansion + migration with axis anisotropy AND a per-pixel
    environmental covariate on the colonisation speed, jointly."""
    grid = toy.lattice(4)
    covs = cov.stack(grid, cov.axis_orientation(grid),
                     cov.pixel_average(grid, cov.smooth_field(grid)))
    return scenarios.expansion_migration_grid(
        side=4, Ne_choices=(500.0, 1_000.0), t_cross=10_000.0,
        steps_per_bin=32, covariates=covs, true_beta=(0.8, -0.6))


def spec_for(scen):
    pa, pb = scenarios.all_pairs(scen.cells)
    return FitSpec(scenario=scen, basis=bin_resolution(scen.time),
                   pairs=(pa, pb), colonization=scen.colonization,
                   monotone=None,
                   edge_migration=scen.edge_migration)


def test_containment_with_axis_and_environmental_covariates():
    scen = anisotropic_scenario()
    assert scen.colonization.n_cov == 2
    spec = spec_for(scen)
    assert spec.substep_on          # front + edge migration -> sub-stepped
    theta = {"lam": scen.true_lambda, "beta": scen.true_beta,
             "log_two_Nm": jnp.asarray(scen.true_log_two_Nm)}
    obs = make_predictor(spec)(theta)
    assert np.all(np.isfinite(np.asarray(obs)))
    assert np.allclose(np.asarray(obs).sum(axis=1), 1.0)
    obj = make_objective(spec, obs)
    assert abs(float(obj(theta).total)) < 1e-10
    g = jax.grad(lambda th: obj(th).total)(theta)
    for k in ("lam", "beta", "log_two_Nm"):
        assert np.all(np.isfinite(np.asarray(g[k]))), k


def test_anisotropy_moves_the_arrival_times():
    """The generating anisotropy must actually shape the front, or the
    recovery test below proves nothing."""
    iso = scenarios.expansion_migration_grid(
        side=4, Ne_choices=(500.0, 1_000.0), t_cross=10_000.0,
        steps_per_bin=32)
    aniso = anisotropic_scenario()
    a_iso = np.asarray(iso.arrival)
    a_ani = np.asarray(aniso.arrival)
    # same corner-to-corner span by construction (speed calibrated on d_max),
    # but the two off-diagonal corners split under anisotropy
    row_corner, col_corner = 12, 3        # (3,0) and (0,3) on the 4x4
    assert np.isclose(a_iso[row_corner], a_iso[col_corner], rtol=1e-6)
    assert a_ani[row_corner] != pytest.approx(a_ani[col_corner], rel=1e-3)


@pytest.mark.slow
def test_beta_axis_is_recovered():
    """Fit lam + beta + migration jointly from multinomial observations and
    ask for the anisotropy coefficient's basin, not its decimals."""
    from ancestry_flow.fit.optimize import fit_lbfgs

    scen = anisotropic_scenario()
    spec = spec_for(scen)
    theta_true = {"lam": scen.true_lambda, "beta": scen.true_beta,
                  "log_two_Nm": jnp.asarray(scen.true_log_two_Nm)}
    exact = np.asarray(make_predictor(spec)(theta_true))
    rng = np.random.default_rng(0)
    obs = jnp.asarray(np.stack([rng.multinomial(2_000, p) / 2_000
                                for p in exact]))
    obj = make_objective(spec, obs)
    floor = float(obj(theta_true).total)
    moves = np.asarray(scen.edge_migration.moves())
    lo = {"lam": np.full(2, -np.inf), "beta": np.full(2, -np.inf),
          "log_two_Nm": np.full(moves.shape, -np.inf)}
    hi = {"lam": np.full(2, np.inf), "beta": np.full(2, np.inf),
          "log_two_Nm": np.full(moves.shape, np.log(100.0))}
    best, best_c = None, np.inf
    for s in range(2):
        start = {"lam": scen.true_lambda + 0.2 * (s - 0.5),
                 "beta": jnp.zeros(2),
                 "log_two_Nm": scen.edge_migration.zero_rates(1.0)}
        r = fit_lbfgs(obj, start, max_iter=1_500, bounds=(lo, hi)).params
        c = float(obj(r).total)
        if c < best_c:
            best, best_c = r, c
    assert best_c <= floor * 1.1
    beta = np.asarray(best["beta"])
    assert 0.3 < beta[0] < 1.4, f"axis coefficient {beta[0]} (truth 0.8)"
    assert -1.2 < beta[1] < -0.1, f"environment coefficient {beta[1]} (truth -0.6)"
