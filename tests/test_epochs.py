"""Epoch-structured (piecewise-constant in time) migration and deme sizes.

Tests the parameterisation: the epochs time basis, EpochEdgeMigration, the
scenario builder, exactness against the time-constant kernel, containment at the
generating parameters (with and without ancient samples), and recovery of an
epoch contrast.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ancestry_flow.bench import scenarios
from ancestry_flow.fit.pipeline import (
    FitSpec, initial_theta, make_objective, make_predictor,
)
from ancestry_flow.model.time_grid import build_time_grid, geometric_bin_edges
from ancestry_flow.params.edge_migration import EdgeMigration, EpochEdgeMigration
from ancestry_flow.params.time_basis import epoch_slices, epochs

T_SPATIAL = 400_000.0
BOUNDARY = 100_000.0


def small_time():
    bins = geometric_bin_edges(T_SPATIAL, 8, T_SPATIAL * 10, 3,
                               t_first=T_SPATIAL / 200)
    bins = np.union1d(bins, [BOUNDARY])
    return build_time_grid(bin_edges=bins, t_spatial=T_SPATIAL,
                           generation_time=1.0, dt_max=8_000.0,
                           anc_steps_per_bin=4)


def small_scenario(ancient=None, two_Nm=(4.0, 0.5),
                   Ne=(800.0, 1_500.0)):
    """2x3 grid, two epochs: recent (two_Nm[0], Ne[0]) then deep."""
    K = 6
    return scenarios.epoch_migration_grid(
        rows=2, cols=3, epoch_boundaries=(BOUNDARY,),
        two_Nm=np.asarray(two_Nm),
        Ne=np.tile(np.asarray(Ne)[:, None], (1, K)),
        t_spatial=T_SPATIAL, dt=8_000.0, n_spatial_bins=8, n_anc_bins=3,
        ancient=ancient)


def spec_for(scen):
    pa, pb = scenarios.all_pairs(scen.cells)
    return FitSpec(scenario=scen, basis=scen.epoch_basis, pairs=(pa, pb),
                   colonization=None, monotone=None,
                   fit_size=True, edge_migration=scen.edge_migration,
                   substep=False)


def truth_theta(scen):
    return {"log_two_Nm": jnp.asarray(scen.true_log_two_Nm),
            "N": jnp.asarray(np.log(scen.true_Ne))}


# ---------------------------------------------------------------- basis ----
def test_epoch_basis_structure_and_expansion():
    time = small_time()
    basis = epochs(time, (BOUNDARY,))
    T = time.n_steps
    assert basis.matrix.shape == (T + 1, 2)
    # rows one-hot; steps assigned by their left edge; boundary row deepest
    assert np.all(basis.matrix.sum(axis=1) == 1.0)
    step_epoch = (time.edges[:-1] >= BOUNDARY).astype(int)
    assert np.array_equal(np.argmax(basis.matrix[:T], axis=1), step_epoch)
    assert basis.matrix[T, -1] == 1.0
    # expand is piecewise constant with the jump exactly at the boundary
    coef = jnp.asarray(np.log([[800.0] * 6, [1500.0] * 6]))
    field = np.asarray(basis.expand(coef))
    assert np.allclose(field[:T][step_epoch == 0], np.log(800.0))
    assert np.allclose(field[:T][step_epoch == 1], np.log(1500.0))
    assert np.allclose(field[T], np.log(1500.0))   # boundary row: deepest epoch
    # project round-trips a representable field
    assert np.allclose(basis.project(field), np.asarray(coef))


def test_boundary_must_be_a_step_edge():
    time = small_time()
    off = float(time.edges[3] + 0.37 * (time.edges[4] - time.edges[3]))
    with pytest.raises(ValueError, match="step edge"):
        epoch_slices(time, (off,))


def test_boundary_off_a_bin_edge_warns():
    time = small_time()
    interior = [e for e in time.edges[1:-1]
                if not np.any(np.isclose(time.bin_edges, e))]
    assert interior, "fixture needs a step edge that is not a bin edge"
    with pytest.warns(UserWarning, match="bin edge"):
        epoch_slices(time, (float(interior[0]),))


def test_epoch_validation_rejects_bad_boundaries():
    time = small_time()
    with pytest.raises(ValueError, match="strictly increasing"):
        epoch_slices(time, (2e5, 1e5))
    with pytest.raises(ValueError, match="inside"):
        epoch_slices(time, (T_SPATIAL,))


# ---------------------------------------------------- exactness / guard ----
def test_equal_rates_match_the_time_constant_kernel_exactly():
    scen = small_scenario(two_Nm=(2.0, 2.0), Ne=(1_000.0, 1_000.0))
    time = scen.time
    base = EdgeMigration.build(scen.grid)
    em = scen.edge_migration
    flat = base.zero_rates(2.0)
    tiled = em.zero_rates(2.0)
    log_N = scen.log_N
    got = em.to_log_D(tiled, jnp.asarray(time.dt), log_N)
    want = base.to_log_D(flat, jnp.asarray(time.dt), log_N)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_substep_length_mismatch_raises():
    scen = small_scenario()
    em = scen.edge_migration
    bad_dt = jnp.asarray(np.full(scen.time.n_steps + 3, 100.0))
    with pytest.raises(NotImplementedError, match="substep=False"):
        em.to_log_D(em.zero_rates(1.0), bad_dt, scen.log_N)


# ------------------------------------------------------------- plumbing ----
def test_shapes_flow_through_the_pipeline():
    scen = small_scenario()
    spec = spec_for(scen)
    K, s = np.asarray(scen.edge_migration.moves()).shape[1:]
    theta = initial_theta(spec, jax.random.PRNGKey(0))
    assert theta["log_two_Nm"].shape == (2, K, s)
    assert theta["N"].shape == (2, K)
    assert scen.edge_migration.n_params() == 2 * EdgeMigration.build(scen.grid).n_params()
    # release pass copes with the epoch layout and keeps dead slots dead
    from ancestry_flow.fit.pipeline import _release

    obs = make_predictor(spec)(truth_theta(scen))
    obj = make_objective(spec, obs)
    x = np.asarray(truth_theta(scen)["log_two_Nm"]).copy()
    moves = np.asarray(scen.edge_migration.moves())
    i, j, k = np.argwhere(moves)[0]
    x[i, j, k] = -30.0                    # hand-collapsed rate in one epoch
    theta = dict(truth_theta(scen))
    theta["log_two_Nm"] = jnp.asarray(x)
    lo = {k_: np.full(np.shape(v), -np.inf) for k_, v in theta.items()}
    hi = {k_: np.full(np.shape(v), np.inf) for k_, v in theta.items()}
    out = _release(theta, obj, spec, (lo, hi))
    dead = ~moves
    assert np.array_equal(np.asarray(out["log_two_Nm"])[dead], x[dead])


# ---------------------------------------------------------- containment ----
def test_containment_and_gradients():
    scen = small_scenario()
    spec = spec_for(scen)
    theta = truth_theta(scen)
    obs = make_predictor(spec)(theta)
    assert np.all(np.isfinite(np.asarray(obs)))
    assert np.allclose(np.asarray(obs).sum(axis=1), 1.0)
    obj = make_objective(spec, obs)
    assert abs(float(obj(theta).total)) < 1e-10
    g = jax.grad(lambda th: obj(th).total)(theta)
    assert np.all(np.isfinite(np.asarray(g["log_two_Nm"])))
    assert np.all(np.isfinite(np.asarray(g["N"])))


def test_ancient_samples_containment():
    base = small_scenario()
    deep_steps = [t for t in base.time.edges[:-1]
                  if BOUNDARY <= t < T_SPATIAL]
    t_anc = float(deep_steps[1])
    scen = small_scenario(ancient=((0, 3, 5), (t_anc, t_anc, t_anc)))
    assert scen.cells.n_cells == 9
    assert np.any(scen.cells.step > 0)
    spec = spec_for(scen)
    theta = truth_theta(scen)
    obs = make_predictor(spec)(theta)
    assert np.allclose(np.asarray(obs).sum(axis=1), 1.0)
    obj = make_objective(spec, obs)
    assert abs(float(obj(theta).total)) < 1e-10
    g = jax.grad(lambda th: obj(th).total)(theta)
    assert np.all(np.isfinite(np.asarray(g["log_two_Nm"])))
    assert np.all(np.isfinite(np.asarray(g["N"])))


# -------------------------------------------------------------- recovery ----
@pytest.mark.slow
def test_two_epoch_recovery_with_ancient_samples():
    """A 4x migration drop and 2x size change at the boundary, recovered from
    multinomial observations, with ancient samples in the deep epoch. Loose
    bounds on per-epoch medians: checks the basin, not individual edges."""
    from ancestry_flow.fit.optimize import fit_lbfgs

    base = small_scenario()
    deep = [t for t in base.time.edges[:-1] if BOUNDARY <= t < T_SPATIAL]
    t_anc = float(deep[1])
    scen = small_scenario(ancient=((0, 2, 3, 5), (t_anc,) * 4))
    spec = spec_for(scen)
    theta_true = truth_theta(scen)
    exact = np.asarray(make_predictor(spec)(theta_true))
    rng = np.random.default_rng(1)
    obs = jnp.asarray(np.stack([rng.multinomial(2_000, p) / 2_000
                                for p in exact]))
    obj = make_objective(spec, obs)
    floor = float(obj(theta_true).total)
    moves = np.asarray(scen.edge_migration.moves())
    lo = {"log_two_Nm": np.full(moves.shape, -np.inf),
          "N": np.full((2, 6), np.log(50.0))}
    hi = {"log_two_Nm": np.full(moves.shape, np.log(100.0)),
          "N": np.full((2, 6), np.log(1e6))}
    best, best_c = None, np.inf
    for s in range(2):
        start = {"log_two_Nm": scen.edge_migration.zero_rates(2.0 * 4.0 ** (s - 0.5)),
                 "N": jnp.full((2, 6), np.log(1_000.0))}
        r = fit_lbfgs(obj, start, max_iter=2_000, bounds=(lo, hi)).params
        c = float(obj(r).total)
        if c < best_c:
            best, best_c = r, c
    assert best_c <= floor * 1.05
    est = np.exp(np.asarray(best["log_two_Nm"]))
    med = [float(np.median(est[e][moves[e]])) for e in range(2)]
    assert 2.0 < med[0] < 8.0, f"recent epoch 2Nm median {med[0]} (truth 4)"
    assert 0.2 < med[1] < 1.25, f"deep epoch 2Nm median {med[1]} (truth 0.5)"
    ne = np.exp(np.asarray(best["N"]))
    assert 0.6 < np.median(ne[0]) / 800.0 < 1.6
    assert 0.6 < np.median(ne[1]) / 1_500.0 < 1.6


@pytest.mark.slow
def test_modern_only_identifies_less():
    """Ancient samples resolve at least as many directions (whitened Jacobian)
    as modern-only data."""
    from ancestry_flow.diagnostics.identifiability import (
        resolvable_directions, whitened_jacobian,
    )

    base = small_scenario()
    deep = [t for t in base.time.edges[:-1] if BOUNDARY <= t < T_SPATIAL]
    t_anc = float(deep[1])
    modern = small_scenario()
    ancient = small_scenario(ancient=((0, 2, 3, 5), (t_anc,) * 4))
    n_res = {}
    for name, scen in (("modern", modern), ("ancient", ancient)):
        spec = spec_for(scen)
        A, _ = whitened_jacobian(make_predictor(spec), truth_theta(scen))
        n_res[name] = resolvable_directions(A, n_loci=2_000)
    assert n_res["ancient"] >= n_res["modern"], n_res
