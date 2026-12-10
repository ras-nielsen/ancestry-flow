"""Many L-BFGS runs as one batched computation, checked against scipy.

The batched optimiser is a different algorithm from scipy's (its own
convergence test, clipping instead of an active set), so these are agreement
tests against :func:`fit_lbfgs`, which stays the default.
"""

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from ancestry_flow.bench import scenarios
from ancestry_flow.config.device import Precision, configure
from ancestry_flow.fit.loss import LossTerms
from ancestry_flow.fit.optimize import fit_lbfgs, fit_lbfgs_batched
from ancestry_flow.fit.pipeline import (FitSpec, fit, initial_theta, make_objective,
                                        make_predictor)
from ancestry_flow.params.time_basis import bin_resolution

configure(Precision.development())


def _rosen(p):
    x = p["x"]
    return jnp.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)


def test_it_finds_the_same_minimum_as_scipy():
    """Different optimisers, same answer, on a problem with a hard curved valley."""
    starts = np.array([[-1.2, 1.0, -0.5, 1.3], [0.5, 0.5, 0.5, 0.5],
                       [2.0, -1.0, 0.3, 0.7]])
    batched, finals, _ = fit_lbfgs_batched(
        _rosen, {"x": jnp.asarray(starts)}, max_iter=400)
    for i, s in enumerate(starts):
        ref = fit_lbfgs(lambda p, **kw: LossTerms(_rosen(p), 0.0, {}),
                        {"x": jnp.asarray(s)}, max_iter=400)
        np.testing.assert_allclose(np.asarray(batched["x"][i]),
                                   np.asarray(ref.params["x"]), atol=1e-4)
        assert finals[i] == pytest.approx(0.0, abs=1e-8)


def test_batching_does_not_couple_the_problems():
    """A run's answer must not depend on who it was batched with.

    Runs the same start alone and in a batch and requires the same result
    (``vmap`` over the loop would break silently if any state were shared).
    """
    solo, _, _ = fit_lbfgs_batched(_rosen, {"x": jnp.asarray([[-1.2, 1.0]])},
                                   max_iter=200)
    crowd, _, _ = fit_lbfgs_batched(
        _rosen, {"x": jnp.asarray([[-1.2, 1.0], [3.0, -2.0], [0.0, 0.0]])},
        max_iter=200)
    np.testing.assert_allclose(np.asarray(solo["x"][0]),
                               np.asarray(crowd["x"][0]), rtol=1e-10)


def test_the_box_is_respected():
    lo, hi = {"x": np.full(2, -np.inf)}, {"x": np.array([0.5, 0.5])}
    out, _, _ = fit_lbfgs_batched(_rosen, {"x": jnp.asarray([[-1.2, 1.0]])},
                                  max_iter=200, bounds=(lo, hi))
    assert np.all(np.asarray(out["x"]) <= 0.5 + 1e-12)


def test_replicate_datasets_map_alongside_the_starts():
    """The block-bootstrap / coverage shape: one fit per dataset, one call."""
    data = jnp.asarray([[1.0, 2.0], [3.0, -1.0], [0.5, 0.5]])
    init = {"x": jnp.zeros((3, 2))}
    out, finals, _ = fit_lbfgs_batched(
        lambda p, d: jnp.sum((p["x"] - d) ** 2), init, data_batch=data,
        max_iter=100)
    np.testing.assert_allclose(np.asarray(out["x"]), np.asarray(data), atol=1e-6)
    np.testing.assert_allclose(finals, 0.0, atol=1e-10)


def _small_migration_case():
    scen = scenarios.migration_grid(side=2, t_spatial=400_000.0, dt=8000.0,
                                    n_spatial_bins=8, n_anc_bins=3,
                                    Ne_choices=(10_000.0,), two_Nm=2.0,
                                    barrier_at=-1.0)
    spec = FitSpec(scenario=scen, basis=bin_resolution(scen.time),
                   pairs=scenarios.all_pairs(scen.cells), colonization=None,
                   monotone=None,
                   edge_migration=scen.edge_migration)
    obs = jnp.asarray(make_predictor(spec)(
        {"log_two_Nm": jnp.asarray(scen.true_log_two_Nm)}))
    return scen, spec, obs


def test_batched_multistart_matches_the_looped_one_on_the_real_objective():
    """`fit` versus the batched optimiser from the same starts: same criterion
    reached.

    Compares the criterion, not parameters: the optimisers differ and the 2x2
    has an exact flat direction (circulation).
    """
    scen, spec, obs = _small_migration_case()
    shape = np.shape(scen.true_log_two_Nm)
    bounds = ({"log_two_Nm": np.full(shape, -np.inf)},
              {"log_two_Nm": np.full(shape, np.log(100.0))})

    looped, _ = fit([spec], obs, n_starts=3, seed=0, n_steps=300, bounds=bounds,
                    protocol="joint")

    obj = make_objective(spec, obs)
    starts = [initial_theta(spec, jax.random.PRNGKey(s)) for s in range(3)]
    init = jax.tree.map(lambda *xs: jnp.stack(xs), *starts)
    _, finals, _ = fit_lbfgs_batched(lambda t: obj(t).total, init, max_iter=300,
                                     bounds=bounds)

    a, b = float(obj(looped).total), float(np.min(finals))
    assert b < 1e-6 and a < 1e-6, f"neither converged: looped {a}, batched {b}"
    assert finals.shape == (3,)


def test_it_stops_when_converged_rather_than_running_to_the_cap():
    """Early stopping: a converged member reports far fewer iterations than the
    cap, and a hard problem sharing the batch is not cut short by an easy one.

    Callers pass large caps (e.g. 3000) and rely on the convergence test.
    """
    easy = lambda p: jnp.sum(p["x"] ** 2)
    _, _, n_easy = fit_lbfgs_batched(easy, {"x": jnp.ones((2, 3))}, max_iter=2000)
    assert np.all(n_easy < 50), f"a quadratic took {n_easy} iterations"

    _, finals, n = fit_lbfgs_batched(
        _rosen, {"x": jnp.asarray([[0.0, 0.0], [-1.2, 1.0]])}, max_iter=2000)
    assert np.all(n < 2000), "hit the cap on a problem L-BFGS should solve"
    np.testing.assert_allclose(finals, 0.0, atol=1e-12)
