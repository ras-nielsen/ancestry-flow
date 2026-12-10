"""Observation-side nuisance parameters (fit/calibration.py).

Pins: the gauge (uniform shifts of the per-bin factors cancel exactly), the
bit-for-bit containment of the all-off path, the rebin operator's exactness
at zero and mass conservation elsewhere, recovery of a known dilation and a
known class offset from synthetic rows, the documented dilation/per-bin
collinearity (flat unregularised, pinned at the default weights)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ancestry_flow.bench import scenarios
from ancestry_flow.fit import calibration as cal
from ancestry_flow.fit.optimize import fit_lbfgs
from ancestry_flow.fit.pipeline import (
    FitSpec, initial_theta, make_objective, make_predictor,
)
from ancestry_flow.params.time_basis import bin_resolution


def tiny():
    scen = scenarios.migration_grid(side=2, t_spatial=400_000.0, dt=8_000.0,
                                    n_spatial_bins=8, n_anc_bins=3,
                                    Ne_choices=(1_000.0,), two_Nm=2.0,
                                    barrier_at=-1.0)
    pa, pb = scenarios.all_pairs(scen.cells)
    return scen, pa, pb


def spec_for(scen, pa, pb, **kw):
    return FitSpec(scenario=scen, basis=bin_resolution(scen.time),
                   pairs=(pa, pb), colonization=None, monotone=None,
                   edge_migration=scen.edge_migration,
                   substep=False, **kw)


def truth_theta(scen, extra=None):
    theta = {"log_two_Nm": jnp.asarray(scen.true_log_two_Nm)}
    theta.update(extra or {})
    return theta


# ------------------------------------------------------------------ gauge ----
def test_bin_cal_gauge_invariance():
    scen, pa, pb = tiny()
    spec = spec_for(scen, pa, pb, bin_calibration=True)
    B = scen.time.n_bins
    obs = make_predictor(spec_for(scen, pa, pb))(truth_theta(scen))
    obj = make_objective(spec, obs)
    rng = np.random.default_rng(0)
    c = jnp.asarray(rng.normal(0, 0.2, B))
    t1 = truth_theta(scen, {"log_bin_cal": c})
    t2 = truth_theta(scen, {"log_bin_cal": c + 3.7})
    # the DATA term is exactly gauge-invariant; the ridge is not (it is what
    # pins the projected-out mean, by design)
    assert float(obj(t1).pairs) == pytest.approx(float(obj(t2).pairs),
                                                 abs=1e-10)
    spec_nr = spec_for(scen, pa, pb, bin_calibration=True,
                       penalty_weights={"bin_cal_ridge": 0.0})
    obj_nr = make_objective(spec_nr, obs)
    g = jax.grad(lambda th: obj_nr(th).total)(t1)["log_bin_cal"]
    assert float(jnp.sum(g)) == pytest.approx(0.0, abs=1e-10)


def test_all_off_is_bit_for_bit():
    scen, pa, pb = tiny()
    plain = spec_for(scen, pa, pb)
    theta = truth_theta(scen)
    obs = make_predictor(plain)(theta)
    a = make_objective(plain, obs)(theta)
    b = make_objective(spec_for(scen, pa, pb), obs)(theta)
    assert float(a.total) == float(b.total)
    # zero-valued nuisances reproduce the uncalibrated criterion
    spec_on = spec_for(scen, pa, pb, bin_calibration=True,
                       fit_time_dilation=True)
    t0 = truth_theta(scen, {"log_bin_cal": jnp.zeros(scen.time.n_bins),
                            "log_time_dilation": jnp.asarray(0.0)})
    c = make_objective(spec_on, obs)(t0)
    assert float(c.pairs) == pytest.approx(float(a.pairs), abs=1e-12)


# --------------------------------------------------------- rebin operator ----
def test_rebin_identity_and_mass_conservation():
    scen, _, _ = tiny()
    edges = np.asarray(scen.time.bin_edges)
    R0 = np.asarray(cal.rebin_operator(edges, 0.0))
    np.testing.assert_allclose(R0, np.eye(len(edges)), atol=1e-15)
    for d in (-0.3, 0.1, 0.5):
        R = np.asarray(cal.rebin_operator(edges, d))
        assert np.all(R >= 0)
        np.testing.assert_allclose(R.sum(axis=0), 1.0, atol=1e-12)
    # off the tie point the operator has a live gradient (at exactly zero the
    # tie-breaking subgradient vanishes -- hence calibration.DILATION_SEED)
    g = jax.grad(lambda d: jnp.sum(cal.rebin_operator(edges, d)
                                   * jnp.arange(len(edges))[:, None]))(
        cal.DILATION_SEED)
    assert abs(float(g)) > 1e-3


def test_dilation_recovery_and_sign():
    """Synthetic: obs = R(d*) applied to a fixed prediction table; fitting d
    alone recovers d*. Also pins the sign convention
    d = log(mu_assumed/mu_true): d > 0 moves mass to DEEPER bins."""
    scen, pa, pb = tiny()
    # the mu prior is meant to dominate weak data; for a basin test it must
    # be off (a second assertion below checks the prior shrinks sanely)
    spec = spec_for(scen, pa, pb, fit_time_dilation=True,
                    penalty_weights={"mu_prior": 0.0})
    theta0 = truth_theta(scen)
    pred = np.asarray(make_predictor(spec_for(scen, pa, pb))(theta0))
    d_true = 0.23
    edges = np.asarray(scen.time.bin_edges)
    obs = jnp.asarray(pred @ np.asarray(cal.rebin_operator(edges, d_true)).T)
    # sign: mean bin index increases under positive dilation
    mids = np.arange(pred.shape[1])
    assert float((np.asarray(obs) @ mids).mean()) > float((pred @ mids).mean())
    obj = make_objective(spec, obs)
    r = fit_lbfgs(lambda th: obj({**theta0, "log_time_dilation": th["d"]}),
                  {"d": jnp.asarray(cal.DILATION_SEED)}, max_iter=200)
    assert abs(float(r.params["d"]) - d_true) < 0.05
    # with the default prior on, the estimate shrinks toward zero but stays
    # inside (0, d_true) -- the prior behaves like a prior, not a clamp
    spec_p = spec_for(scen, pa, pb, fit_time_dilation=True)
    obj_p = make_objective(spec_p, obs)
    rp = fit_lbfgs(lambda th: obj_p({**theta0, "log_time_dilation": th["d"]}),
                   {"d": jnp.asarray(cal.DILATION_SEED)}, max_iter=200)
    assert 0.0 < float(rp.params["d"]) < d_true


def test_class_dilation_recovery():
    scen, pa, pb = tiny()
    P = len(scenarios.all_pairs(scen.cells)[0])
    classes = np.zeros(P, dtype=int)
    classes[P // 2:] = 1
    spec = spec_for(scen, pa, pb, fit_time_dilation=True,
                    fit_class_dilation=True, pair_classes=classes)
    theta0 = truth_theta(scen)
    pred = np.asarray(make_predictor(spec_for(scen, pa, pb))(theta0))
    edges = np.asarray(scen.time.bin_edges)
    off = 0.3
    obs = pred.copy()
    obs[classes == 1] = obs[classes == 1] @ np.asarray(
        cal.rebin_operator(edges, off)).T
    obj = make_objective(spec, jnp.asarray(obs))
    r = fit_lbfgs(
        lambda th: obj({**theta0, "log_time_dilation": th["d0"],
                        "log_class_dilation": th["dc"]}),
        {"d0": jnp.asarray(cal.DILATION_SEED), "dc": jnp.full(1, cal.DILATION_SEED)}, max_iter=300)
    assert abs(float(r.params["dc"][0]) - off) < 0.08
    assert abs(float(r.params["d0"])) < 0.05        # class 0 stays reference


# ----------------------------------------------------------- collinearity ----
def test_dilation_bin_cal_collinearity_is_pinned_by_defaults():
    """Unregularised, a small dilation is nearly absorbable by a smooth
    per-bin factor; the default weights must pin it."""
    scen, pa, pb = tiny()
    theta0 = truth_theta(scen)
    obs = make_predictor(spec_for(scen, pa, pb))(theta0)
    B = scen.time.n_bins
    edges = np.asarray(scen.time.bin_edges)
    d = 0.1
    # a per-bin factor mimicking the dilation on the mean row
    p = np.asarray(obs).mean(axis=0)
    p_d = p @ np.asarray(cal.rebin_operator(edges, d)).T
    mimic = jnp.asarray(np.log(np.maximum(p_d, 1e-12) / np.maximum(p, 1e-12)))
    spec_free = spec_for(scen, pa, pb, bin_calibration=True,
                         fit_time_dilation=True,
                         penalty_weights={"bin_cal_rw": 0.0,
                                          "bin_cal_ridge": 0.0,
                                          "mu_prior": 0.0})
    obj_free = make_objective(spec_free, obs)
    both = truth_theta(scen, {"log_time_dilation": jnp.asarray(d),
                              "log_bin_cal": -mimic})
    dil_only = truth_theta(scen, {"log_time_dilation": jnp.asarray(d),
                                  "log_bin_cal": jnp.zeros(B)})
    neither = truth_theta(scen, {"log_time_dilation": jnp.asarray(0.0),
                                 "log_bin_cal": jnp.zeros(B)})
    # near-collinear: the smooth per-bin factor absorbs most of the dilation
    assert float(obj_free(both).pairs) < 0.25 * float(obj_free(dil_only).pairs)
    spec_def = spec_for(scen, pa, pb, bin_calibration=True,
                        fit_time_dilation=True)
    obj_def = make_objective(spec_def, obs)
    # at default weights the compensation is paid for
    assert float(obj_def(both).total) > float(obj_def(neither).total) + 1e-3


# ---------------------------------------------------------------- plumbing ----
def test_initial_theta_appends_nuisance_keys():
    scen, pa, pb = tiny()
    P = len(pa)
    classes = np.zeros(P, dtype=int)
    classes[:3] = 1
    spec = spec_for(scen, pa, pb, bin_calibration=True,
                    fit_time_dilation=True, fit_class_dilation=True,
                    pair_classes=classes)
    theta = initial_theta(spec, jax.random.PRNGKey(0))
    assert theta["log_bin_cal"].shape == (scen.time.n_bins,)
    assert theta["log_time_dilation"].shape == ()
    assert float(theta["log_time_dilation"]) == cal.DILATION_SEED
    assert theta["log_class_dilation"].shape == (1,)
    assert np.all(np.asarray(theta["log_bin_cal"]) == 0.0)


def test_class_dilation_requires_pair_classes():
    scen, pa, pb = tiny()
    with pytest.raises(ValueError, match="pair_classes"):
        spec_for(scen, pa, pb, fit_class_dilation=True)
