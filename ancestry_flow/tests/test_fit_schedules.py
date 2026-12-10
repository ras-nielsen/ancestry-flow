"""Schedule annealing through the top-level fit entry point.

The bare optimisers are tested in tests/test_fit.py; this pins the threading
through fit.pipeline.fit: continuation on the first rung, end values on later
rungs and for scoring/release, and the blocks path forwarding the annealed
values into both sub-solvers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ancestry_flow.bench import scenarios
from ancestry_flow.fit import pipeline
from ancestry_flow.fit.optimize import Schedule
from ancestry_flow.fit.pipeline import FitSpec, fit, make_objective
from ancestry_flow.params.time_basis import bin_resolution
from test_species import spec_for as species_spec_for
from test_species import truth_theta, two_species_scenario


def front_spec():
    """A tiny single-front colonisation spec."""
    scen = scenarios.expansion_front(colonization_model=True)
    pa, pb = scenarios.all_pairs(scen.cells)
    return scen, FitSpec(scenario=scen, basis=bin_resolution(scen.time),
                         pairs=(pa, pb), colonization=scen.colonization,
                         monotone=None)


def extinction_spec(monkeypatch):
    """Two-species spec whose extinction floor consumes `occupancy_floor`.

    ``initial_theta`` cannot build a k > 1 ``lam``, so starts are the truth
    with the fronts displaced.
    """
    import dataclasses

    scen = two_species_scenario()
    spec = dataclasses.replace(species_spec_for(scen),
                               anneal_extinction_floor=True)
    truth = truth_theta(scen)

    def start(spec_, key, scale=1.0, centre=None):
        return {**truth, "lam": jnp.asarray(truth["lam"]) + 0.1}

    monkeypatch.setattr(pipeline, "initial_theta", start)
    obs = jnp.asarray(scen.truth_pairs(*spec.pairs))
    return scen, spec, obs


def test_schedules_reach_the_objective_through_fit(monkeypatch):
    scen, spec, obs = extinction_spec(monkeypatch)
    seen = []
    real_make_objective = pipeline.make_objective

    def spying_make_objective(spec_, obs_, weights=None):
        obj = real_make_objective(spec_, obs_, weights)

        def wrapped(theta, occupancy_floor=1e-8, **kw):
            seen.append(float(occupancy_floor))
            return obj(theta, occupancy_floor=occupancy_floor, **kw)

        return wrapped

    monkeypatch.setattr(pipeline, "make_objective", spying_make_objective)
    fit(spec, obs, n_starts=1, n_steps=3, release=False, protocol="joint",
        schedules={"occupancy_floor": Schedule(1e-2, 1e-6)}, n_stages=3)
    floors = sorted(set(seen), reverse=True)
    assert floors[0] == pytest.approx(1e-2)
    assert min(seen) == pytest.approx(1e-6)
    assert len(set(seen)) >= 3          # continuation actually staged
    # the final scoring happened at the end value
    assert seen[-1] == pytest.approx(1e-6)


def test_no_schedules_is_the_default_path(monkeypatch):
    scen, spec, obs = extinction_spec(monkeypatch)
    a, _ = fit(spec, obs, n_starts=1, n_steps=3, release=False, protocol="joint")
    b, _ = fit(spec, obs, n_starts=1, n_steps=3, release=False, protocol="joint",
               schedules=None, n_stages=1)
    for k in a:
        np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]))


def test_blocks_rounds_loop_forwards_the_anneal(monkeypatch):
    """The per-round anneal must reach the objective inside the Nelder-Mead
    sub-solves of the block alternation (the small `lam` block exercises the
    rounds loop)."""
    scen = scenarios.expansion_front(colonization_model=True)
    pa, pb = scenarios.all_pairs(scen.cells)
    spec = FitSpec(scenario=scen, basis=bin_resolution(scen.time),
                   pairs=(pa, pb), colonization=scen.colonization,
                   monotone=None)
    obs = jnp.asarray(scen.truth_pairs(pa, pb))
    seen = []
    real_make_objective = pipeline.make_objective

    def spying_make_objective(spec_, obs_, weights=None):
        obj = real_make_objective(spec_, obs_, weights)

        def wrapped(theta, occupancy_floor=1e-8, **kw):
            seen.append(float(occupancy_floor))
            return obj(theta, occupancy_floor=occupancy_floor, **kw)

        return wrapped

    monkeypatch.setattr(pipeline, "make_objective", spying_make_objective)
    fit(spec, obs, n_starts=1, n_steps=2, rounds=2, protocol="blocks",
        release=False, schedules={"occupancy_floor": Schedule(1e-2, 1e-6)})
    assert pytest.approx(1e-2) == max(seen)
    assert pytest.approx(1e-6) == min(seen)
    assert 1e-8 not in seen              # the default never leaked through


def test_nelder_mead_respects_bounds():
    """Nelder-Mead honours the caller's bounds and rejects mismatched shapes."""
    from ancestry_flow.fit.optimize import fit_nelder_mead

    class T:
        total = None

    def loss(p):
        out = T()
        out.total = (p["x"] - 10.0) ** 2   # unconstrained optimum at 10
        out.pairs = out.total
        out.penalties = {}
        return out

    r = fit_nelder_mead(loss, {"x": jnp.asarray(0.5)},
                        bounds=({"x": np.asarray(-1.0)},
                                {"x": np.asarray(2.0)}))
    assert float(r.params["x"]) <= 2.0 + 1e-9
    assert float(r.params["x"]) == pytest.approx(2.0, abs=1e-3)
    with pytest.raises(ValueError, match="match"):
        fit_nelder_mead(loss, {"x": jnp.asarray(0.5)},
                        bounds=({"x": np.zeros(2)}, {"x": np.ones(2)}))


def test_fit_anc_size_containment():
    """fit_anc_size=True at N_anc equal to the fixed constant profile must
    reproduce the fixed path bit-for-bit, and the criterion must actually
    depend on N_anc."""
    import dataclasses

    scen, spec = front_spec()
    obs = jnp.asarray(scen.truth_pairs(*scenarios.all_pairs(scen.cells)))
    spec_free = dataclasses.replace(spec, fit_anc_size=True)
    theta = pipeline.initial_theta(spec_free, jax.random.PRNGKey(0))
    assert "N_anc" in theta
    np.testing.assert_allclose(float(theta["N_anc"]),
                               float(np.mean(np.asarray(scen.log_N_anc))))
    obj_fixed = make_objective(spec, obs)
    obj_free = make_objective(spec_free, obs)
    theta_fixed = {k: v for k, v in theta.items() if k != "N_anc"}
    np.testing.assert_array_equal(
        np.asarray(obj_free(theta).total), np.asarray(obj_fixed(theta_fixed).total))
    moved = dict(theta)
    moved["N_anc"] = theta["N_anc"] + 1.0
    assert float(obj_free(moved).total) != float(obj_free(theta).total)
    g = jax.grad(lambda t: obj_free(t).total)(theta)
    assert np.isfinite(float(g["N_anc"]))


def test_anneal_extinction_floor_validation():
    scen, spec_plain = front_spec()
    import dataclasses

    with pytest.raises(ValueError, match="floor"):
        dataclasses.replace(spec_plain, anneal_extinction_floor=True)
