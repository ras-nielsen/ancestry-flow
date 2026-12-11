"""Cutting the grid at the colonisation times removes the one-mode-per-step artefact.

On the standard grid, sliding the colonisation history moves each deme's arrival
across step boundaries; each crossing creases the criterion, so the number of
local minima grows with the number of steps. With the arrivals as grid
boundaries the criterion along the front-speed direction has a single minimum.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ancestry_flow.bench import scenarios
from ancestry_flow.fit.pipeline import FitSpec, make_objective
from ancestry_flow.model import substep
from ancestry_flow.params.time_basis import bin_resolution

SMALL = dict(side=4, Ne_choices=(500.0, 1000.0), t_cross=10_000.0)


@pytest.fixture(scope="module")
def problem():
    scen = scenarios.expansion_migration_grid(**SMALL, dt=200.0)
    pa, pb = scenarios.all_pairs(scen.cells)
    obs = jnp.asarray(scen.truth_pairs(pa, pb))
    return scen, pa, pb, obs


def _spec(scen, pa, pb, substep_on):
    return FitSpec(scenario=scen, basis=bin_resolution(scen.time), pairs=(pa, pb),
                   colonization=scen.colonization, edge_migration=scen.edge_migration,
                   substep=substep_on)


# ---------------------------------------------------------------------------
# the grid itself
# ---------------------------------------------------------------------------


def test_subgrid_invariants(problem):
    scen, *_ = problem
    sub = substep.build(scen.time, scen.colonization.front_arrival(
        jnp.asarray(scen.true_lambda)))
    c = substep.check(scen.time, sub)
    assert c["n_sub"] == c["expected"] == scen.time.n_steps + scen.grid.n_cells
    assert c["spans_phase"] and c["no_negative"]
    assert c["occupancy_is_binary"], "the whole point: no partial occupancy anywhere"
    assert c["monotone_occupancy"], "a deme that exists cannot stop existing"


def test_subgrid_lengths_move_smoothly_with_the_front(problem):
    """On the sub-grid occupancy is a hard 0/1 indicator, so the gradient with
    respect to the front must flow through the interval lengths."""
    scen, *_ = problem
    lam = jnp.asarray(scen.true_lambda)

    def occupied_deme_generations(shift):
        g = substep.build(scen.time, scen.colonization.front_arrival(lam) + shift)
        return (g.dt[:, None] * g.occupied[:-1]).sum()

    grad = float(jax.grad(occupied_deme_generations)(0.0))
    # every deme except the origin, which is occupied throughout and cannot respond
    assert grad == pytest.approx(scen.grid.n_cells - 1, abs=1.5)


# ---------------------------------------------------------------------------
# gradients
# ---------------------------------------------------------------------------


def test_gradients_are_finite_despite_zero_length_intervals(problem):
    """Zero-length sub-intervals are normal and must not poison the gradient.

    ``d/dx log(1 - exp(-x))`` is ``1/x`` as ``x -> 0``, so the local derivative is
    infinite at a zero-length interval. A ``maximum`` guard gives inf * 0 = NaN
    gradients while the criterion stays finite; the code needs a double ``where``.
    """
    scen, pa, pb, obs = problem
    sub = substep.build(scen.time, scen.colonization.front_arrival(
        jnp.asarray(scen.true_lambda)))
    assert int((np.asarray(sub.dt) <= 0).sum()) > 0, "no zero-length interval to test"

    obj = make_objective(_spec(scen, pa, pb, True), obs)
    theta = {"lam": jnp.asarray(scen.true_lambda),
             "log_two_Nm": jnp.asarray(scen.true_log_two_Nm)}
    g = jax.grad(lambda t: obj(t).total)(theta)
    for k, v in g.items():
        assert np.isfinite(np.asarray(v)).all(), f"non-finite gradient in {k}"
    assert np.abs(np.asarray(g["lam"])).max() > 0, "front gradient is identically zero"


# ---------------------------------------------------------------------------
# single minimum
# ---------------------------------------------------------------------------


def _count_minima(scen, pa, pb, obs, substep_on, n_pt=201, span=0.25):
    spec = _spec(scen, pa, pb, substep_on)
    obj = jax.jit(lambda v: make_objective(spec, obs)(
        {"lam": v, "log_two_Nm": jnp.asarray(scen.true_log_two_Nm)}).total)
    lam = np.asarray(scen.true_lambda)
    y = np.array([float(obj(jnp.asarray([lam[0] + t, lam[1]])))
                  for t in np.linspace(-span, span, n_pt)])
    return int(((y[1:-1] < y[:-2]) & (y[1:-1] < y[2:])).sum())


@pytest.mark.parametrize("dt", [400.0, 200.0])
def test_substep_leaves_a_single_minimum_at_every_resolution(dt, problem):
    """Standard grid: minima proliferate with the step count. Sub-stepped: one."""
    base, pa, pb, obs = problem
    scen = scenarios.expansion_migration_grid(**SMALL, dt=dt)
    np.testing.assert_array_equal(np.asarray(scen.time.bin_edges),
                                  np.asarray(base.time.bin_edges))
    standard = _count_minima(scen, pa, pb, obs, False)
    stepped = _count_minima(scen, pa, pb, obs, True)
    assert stepped == 1, f"sub-stepped grid has {stepped} minima, expected 1"
    assert standard > stepped, (
        f"standard grid has {standard} minima against {stepped}; if these have "
        "converged the artefact has changed character and substep may be moot"
    )


def test_quadrature_default_tracks_the_pulse(problem):
    """``"auto"`` quadrature is strang except on a sub-grid without the pulse.

    Without the pulse the founding sits in the migration matrix, and strang's
    post-migration half makes the criterion discontinuous when an arrival
    crosses a step edge; split is smooth there. With the pulse strang is smooth
    and more accurate.
    """
    from ancestry_flow.model.recursion_binned import default_quadrature

    assert default_quadrature(np.array([100.0])) == "strang"
    assert default_quadrature(np.array([100.0]), substep=True) == "strang"
    assert default_quadrature(np.array([100.0]), substep=True, pulse=False) == "split"


def test_ancient_samples_work_on_the_subgrid(problem):
    """Ancient samples on the sub-grid.

    A sampling time is a step edge and hence a sub-grid boundary, but its index
    among the sub-intervals depends on the arrivals, so it is located by boundary
    identity (``substep.edge_indicator``). Checks: predictions normalise,
    containment is exact, gradients are finite, and the sub-grid agrees with the
    standard grid within the usual discretisation difference (max L1 < 0.05).
    """
    import copy

    scen, *_ = problem
    K, T = scen.grid.n_cells, scen.time.n_steps
    anc_pix = np.array([0, 0, 1, 5])
    anc_step = np.array([20, 40, 10, 8])
    assert (np.asarray(scen.arrival)[anc_pix]
            > np.asarray(scen.time.edges)[anc_step]).all(), \
        "fixture bug: a sampled deme would not exist at its sampling time"

    from ancestry_flow.model import samples as sm

    cells = sm.SampleCells(pixel=np.concatenate([np.arange(K), anc_pix]),
                           step=np.concatenate([np.zeros(K, dtype=int), anc_step]),
                           n_pixels=K, n_steps=T)
    scen2 = copy.copy(scen)
    scen2.cells = cells
    pa, pb = scenarios.all_pairs(cells)
    theta = {"lam": jnp.asarray(scen.true_lambda),
             "log_two_Nm": jnp.asarray(scen.true_log_two_Nm)}

    from ancestry_flow.fit.pipeline import make_objective, make_predictor

    def predict(substep):
        spec = FitSpec(scenario=scen2, basis=bin_resolution(scen.time),
                       pairs=(pa, pb), colonization=scen.colonization,
                       edge_migration=scen.edge_migration, substep=substep)
        return spec, np.asarray(make_predictor(spec)(theta))

    spec_sub, P_sub = predict(True)
    _, P_std = predict(False)
    np.testing.assert_allclose(P_sub.sum(axis=1), 1.0, atol=1e-12)
    assert np.abs(P_std - P_sub).sum(axis=1).max() < 0.05

    obj = make_objective(spec_sub, jnp.asarray(P_sub))
    assert float(obj(theta).total) == 0.0, "containment is not exact"
    g = jax.grad(lambda t: obj(t).total)(theta)
    for k, v in g.items():
        assert np.isfinite(np.asarray(v)).all(), f"non-finite gradient in {k}"


def test_pulse_is_the_default_on_the_subgrid(problem):
    """``substep=True`` must mean pulse+strang unless explicitly overridden.

    The single-minimum property of this configuration is pinned by
    ``test_substep_leaves_a_single_minimum_at_every_resolution``, which runs
    the pipeline through these defaults.
    """
    scen, pa, pb, _ = problem
    spec = _spec(scen, pa, pb, True)
    assert spec.pulse, "pulse should be the default on the sub-grid"


def test_tied_boundaries_are_snapped_and_the_grid_is_execution_invariant(problem):
    """Coincident boundaries must give exactly zero-length intervals, always.

    An isotropic front founds whole distance classes at the same instant, so the
    merged boundary list has exact ties. Without snapping, a tied interval's
    length is 0 or ~1e-12 depending on rounding, and ``edge_migration.to_log_D``
    tests ``mu*dt > 0`` to choose between the leave probability and the log
    floor, so eager and compiled execution can disagree badly.

    Two things are asserted: the sub-grid still spans the phase exactly (snapping
    boundaries rather than clamping lengths is what preserves the telescoping
    sum), and predictions do not depend on whether the code was compiled.
    """
    scen, pa, pb, obs = problem
    sub = substep.build(scen.time, scen.colonization.front_arrival(
        jnp.asarray(scen.true_lambda)))
    dt = np.asarray(sub.dt)
    assert (dt >= 0).all()
    assert float(dt.sum()) == pytest.approx(float(scen.time.edges[-1]), abs=1e-9)
    tiny = dt[(dt > 0) & (dt < 1e-6 * float(scen.time.edges[-1]))]
    assert tiny.size == 0, f"{tiny.size} intervals are nonzero but negligible: {tiny}"

    from ancestry_flow.fit.pipeline import make_predictor

    theta = {"lam": jnp.asarray(scen.true_lambda),
             "log_two_Nm": jnp.asarray(scen.true_log_two_Nm)}
    for kw in (dict(pulse=True), dict(pulse=False), dict(quadrature="split")):
        spec = FitSpec(scenario=scen, basis=bin_resolution(scen.time), pairs=(pa, pb),
                       colonization=scen.colonization,
                       edge_migration=scen.edge_migration, substep=True, **kw)
        eager = np.asarray(make_predictor(spec)(theta))
        compiled = np.asarray(jax.jit(make_predictor(spec))(theta))
        np.testing.assert_allclose(eager, compiled, atol=1e-13, err_msg=str(kw))
