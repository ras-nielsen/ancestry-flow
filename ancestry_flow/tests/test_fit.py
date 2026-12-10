"""Objective function and optimiser."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ancestry_flow.fit import optimize
from ancestry_flow.fit.loss import (
    apply_observation_operator,
    pair_divergence,
    total_loss,
)


def _dists(rng, P=5, B=7):
    x = rng.dirichlet(np.ones(B), size=P)
    return jnp.asarray(x)


# ---------------------------------------------------------------------------
# loss
# ---------------------------------------------------------------------------


def test_divergence_is_zero_at_a_perfect_fit():
    rng = np.random.default_rng(0)
    p = _dists(rng)
    assert float(pair_divergence(p, p)) == pytest.approx(0.0, abs=1e-12)


def test_divergence_is_positive_otherwise():
    rng = np.random.default_rng(1)
    p, q = _dists(rng), _dists(rng)
    assert float(pair_divergence(p, q)) > 0


def test_weights_scale_the_divergence_linearly():
    rng = np.random.default_rng(2)
    p, q = _dists(rng), _dists(rng)
    base = float(pair_divergence(p, q))
    doubled = float(pair_divergence(p, q, weights=jnp.full(5, 2.0)))
    assert doubled == pytest.approx(2 * base, rel=1e-10)


def test_masking_a_bin_conditions_rather_than_truncates():
    """Masking renormalises both sides over retained bins. Truncating only the
    prediction would reward pushing mass into the masked bins."""
    rng = np.random.default_rng(3)
    p, q = _dists(rng, P=1, B=5), _dists(rng, P=1, B=5)
    w = jnp.array([1.0, 1.0, 1.0, 0.0, 0.0])

    masked = float(pair_divergence(p, q, bin_weights=w))

    pk = np.asarray(p)[0, :3]
    qk = np.asarray(q)[0, :3]
    pk, qk = pk / pk.sum(), qk / qk.sum()
    want = float(np.sum(qk * (np.log(qk) - np.log(pk))))
    assert masked == pytest.approx(want, rel=1e-9)


def test_masking_all_but_one_bin_gives_zero_divergence():
    # conditioned on a single bin, every distribution is identical
    rng = np.random.default_rng(4)
    p, q = _dists(rng, P=3, B=6), _dists(rng, P=3, B=6)
    w = jnp.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    assert float(pair_divergence(p, q, bin_weights=w)) == pytest.approx(0.0, abs=1e-10)


def test_identity_observation_operator_is_a_no_op():
    rng = np.random.default_rng(5)
    p = _dists(rng, B=6)
    np.testing.assert_allclose(
        np.asarray(apply_observation_operator(p, jnp.eye(6))), np.asarray(p), atol=1e-14
    )


def test_observation_operator_smooths_and_preserves_mass():
    """A calibrated smoothing operator must be column-stochastic so that total
    coalescence probability is conserved; check the objective sees the smoothed
    prediction, not the sharp one."""
    B = 6
    S = np.eye(B) * 0.6 + np.eye(B, k=1) * 0.2 + np.eye(B, k=-1) * 0.2
    S[0, 0] += 0.2
    S[-1, -1] += 0.2
    S = jnp.asarray(S)

    rng = np.random.default_rng(6)
    p = _dists(rng, P=2, B=B)
    smoothed = apply_observation_operator(p, S)
    np.testing.assert_allclose(np.asarray(smoothed).sum(axis=1), 1.0, atol=1e-12)
    assert float(pair_divergence(p, smoothed)) > 0, "smoothing must actually change the fit"


def test_total_loss_keeps_terms_separate():
    rng = np.random.default_rng(7)
    p, q = _dists(rng), _dists(rng)
    pen = {"rw2": jnp.asarray(0.25), "tv": jnp.asarray(0.5)}

    terms = total_loss(p, q, penalties=pen)
    assert float(terms.total) == pytest.approx(float(terms.pairs) + 0.75, rel=1e-10)
    assert float(terms.pairs) == pytest.approx(float(pair_divergence(p, q)), rel=1e-10)
    assert set(terms.penalties) == {"rw2", "tv"}


# ---------------------------------------------------------------------------
# optimiser
# ---------------------------------------------------------------------------


def test_schedule_anneals_geometrically_and_then_holds():
    s = optimize.Schedule(start=1.0, end=1e-4, anneal_frac=0.5)
    assert s(0.0) == pytest.approx(1.0)
    assert s(0.25) == pytest.approx(1e-2, rel=1e-9)
    assert s(0.5) == pytest.approx(1e-4, rel=1e-9)
    assert s(1.0) == pytest.approx(1e-4, rel=1e-9), "must hold the final value"


def test_history_records_every_term():
    def loss_fn(x):
        from ancestry_flow.fit.loss import LossTerms

        v = jnp.sum(x**2)
        return LossTerms(total=v + 1.0, pairs=v, penalties={"p": jnp.asarray(1.0)})

    res = optimize.fit_lbfgs(loss_fn, jnp.ones(2), max_iter=20)
    keys = set(res.history[0])
    assert {"step", "total", "pairs", "grad_norm", "penalty/p"} <= keys
    assert len(res.trace("total")) == len(res.history)


# ---------------------------------------------------------------------------
# L-BFGS
# ---------------------------------------------------------------------------


def _terms(v):
    from ancestry_flow.fit.loss import LossTerms

    return LossTerms(total=v, pairs=v, penalties={})


def test_lbfgs_recovers_a_known_optimum():
    target = jnp.asarray([1.0, -2.0, 0.5])

    def loss_fn(p, **_):
        return _terms(jnp.sum((p - target) ** 2))

    res = optimize.fit_lbfgs(loss_fn, jnp.zeros(3), max_iter=200)
    np.testing.assert_allclose(np.asarray(res.params), np.asarray(target), atol=1e-8)


@pytest.mark.slow
def test_lbfgs_stays_at_an_exact_optimum():
    """Started at the truth, L-BFGS stays: a line search will not accept an
    uphill step. Needs the real criterion: exact occupancy gives a very sharp
    (needle-shaped) minimum, which a quadratic test function does not reproduce.
    """
    from ancestry_flow.bench import scenarios
    from ancestry_flow.fit.pipeline import FitSpec, make_objective
    from ancestry_flow.params.time_basis import bin_resolution

    scen = scenarios.expansion_front(kernel_dispersal=True, colonization_model=True)
    pa, pb = scenarios.all_pairs(scen.cells)
    obs = jnp.asarray(scen.truth_pairs(pa, pb))
    spec = FitSpec(
        scenario=scen, basis=bin_resolution(scen.time), pairs=(pa, pb),
        colonization=scen.colonization,
    )
    obj = make_objective(spec, obs)
    truth = np.asarray(scen.arrival)
    at_truth = {"lam": scen.true_lambda}
    rmse = lambda th: float(
        np.sqrt(np.mean((np.asarray(scen.colonization.arrival(th["lam"])) - truth) ** 2))
    )
    assert abs(float(obj(at_truth).total)) < 1e-12, "start must be an optimum"

    lbfgs = optimize.fit_lbfgs(lambda th, **kw: obj(th), at_truth, max_iter=600)
    assert abs(float(obj(lbfgs.params).total)) < 1e-12
    assert rmse(lbfgs.params) < 1.0, "L-BFGS must not walk off an exact answer"


def test_lbfgs_runs_schedules_as_a_continuation():
    """L-BFGS has no per-step notion, so schedules become successive solves
    warm-started from one another."""
    seen = []

    def loss_fn(p, sharpness=1.0):
        seen.append(float(sharpness))
        return _terms(sharpness * jnp.sum(p**2))

    res = optimize.fit_lbfgs(
        loss_fn, jnp.ones(2), max_iter=50, n_stages=3,
        schedules={"sharpness": optimize.Schedule(start=0.1, end=10.0, anneal_frac=1.0)},
    )
    assert len(res.history) == 3
    anneal = res.trace("anneal/sharpness")
    assert anneal[0] == pytest.approx(0.1) and anneal[-1] == pytest.approx(10.0)
    assert np.all(np.diff(anneal) > 0), "continuation must move toward the target"
    assert float(jnp.abs(res.params).max()) < 1e-6


# ---------------------------------------------------------------------------
# coarse-to-fine
# ---------------------------------------------------------------------------


def _ladder_specs(dts):
    from ancestry_flow.bench import scenarios
    from ancestry_flow.fit.pipeline import FitSpec
    from ancestry_flow.params.time_basis import bin_resolution

    edges = np.array([0.0, 250.0, 750.0, 1750.0, 3750.0, 7750.0, 12000.0, 20000.0])
    out = []
    for dt in dts:
        s = scenarios.expansion_front(
            kernel_dispersal=True, colonization_model=True,
            spatial_bin_edges=edges, dt_max=dt,
        )
        pa, pb = scenarios.all_pairs(s.cells)
        out.append(FitSpec(scenario=s, basis=bin_resolution(s.time), pairs=(pa, pb),
                           colonization=s.colonization))
    return out


def test_size_can_be_fitted_alongside_the_colonisation_rate():
    """``fit_size`` works with the colonisation parameterisation.

    Checks ``initial_theta`` creates ``theta["N"]``, and containment: the
    criterion is zero at the true sizes, with finite gradients.
    """
    from ancestry_flow.bench import scenarios
    from ancestry_flow.fit.pipeline import FitSpec, initial_theta, make_objective
    from ancestry_flow.params.time_basis import bin_resolution

    edges = np.array([0.0, 250.0, 750.0, 1750.0, 3750.0, 7750.0, 12000.0, 20000.0])
    scen = scenarios.expansion_front(
        kernel_dispersal=True, colonization_model=True,
        spatial_bin_edges=edges, dt_max=125.0,
    )
    pa, pb = scenarios.all_pairs(scen.cells)
    basis = bin_resolution(scen.time)
    spec = FitSpec(scenario=scen, basis=basis, pairs=(pa, pb),
                   colonization=scen.colonization, fit_size=True)

    theta = initial_theta(spec, jax.random.PRNGKey(0))
    assert "N" in theta, "fit_size must produce a size field"
    assert theta["N"].shape == (basis.n_coef, scen.grid.n_cells)

    obs = jnp.asarray(scen.truth_pairs(pa, pb))
    obj = make_objective(spec, obs)
    assert np.isfinite(float(obj(theta).total))

    Ne = float(np.exp(np.asarray(scen.log_N)[0, 0]))
    at_truth = {"lam": scen.true_lambda,
                "N": jnp.full((basis.n_coef, scen.grid.n_cells), np.log(Ne))}
    # 1e-12, not exact zero: observations and objective are separately jitted
    # programs whose last bits differ, so KL(q||q) is O(1e-14). A real
    # containment failure is orders of magnitude larger.
    assert abs(float(obj(at_truth).total)) < 1e-12, "containment with a free size field"

    g = jax.grad(lambda t: obj(t).total)(at_truth)
    assert jnp.all(jnp.isfinite(g["N"])) and jnp.all(jnp.isfinite(g["lam"]))


def test_nelder_mead_fits_the_front_where_a_line_search_stalls():
    """Occupancy is piecewise-linear in the front parameters, kinked once per deme
    per step boundary, so a line search reports "no improvement in any direction"
    from points far above the optimum. A derivative-free method is unaffected.
    """
    import numpy as np
    from scipy.optimize import minimize

    from ancestry_flow.bench import scenarios
    from ancestry_flow.fit.optimize import fit_lbfgs, fit_nelder_mead
    from ancestry_flow.fit.pipeline import FitSpec, make_objective
    from ancestry_flow.params.time_basis import bin_resolution

    scen = scenarios.expansion_migration_grid(side=6, dt=400.0)
    pa, pb = scenarios.all_pairs(scen.cells)
    obs = jnp.asarray(scen.truth_pairs(pa, pb))
    spec = FitSpec(scenario=scen, basis=bin_resolution(scen.time), pairs=(pa, pb),
                   colonization=scen.colonization, edge_migration=scen.edge_migration)
    obj = make_objective(spec, obs)
    m_t = jnp.asarray(scen.true_log_two_Nm)
    lam_t = np.asarray(scen.true_lambda)
    block = lambda t, **kw: obj({"lam": t["lam"], "log_two_Nm": m_t})

    # displaced start: the speed 35% high and the front starting 30% too deep
    x0 = {"lam": jnp.asarray(lam_t + np.array([0.3, 0.26]))}
    nm = fit_nelder_mead(block, x0)
    lb = fit_lbfgs(block, x0, max_iter=1500)
    c_nm = float(block(nm.params).total)
    c_lb = float(block(lb.params).total)
    assert c_nm < c_lb, f"nelder-mead {c_nm:.3e} should beat l-bfgs {c_lb:.3e}"
    # and it must actually get near the truth, not merely beat a stalled run
    got = np.asarray(nm.params["lam"])
    assert abs(np.exp(got[0]) / np.exp(lam_t[0]) - 1) < 0.15, "speed not recovered"
    assert abs(np.exp(got[1]) / np.exp(lam_t[1]) - 1) < 0.15, "start time not recovered"
