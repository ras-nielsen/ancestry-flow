"""Recovery: does a fit from random starts find the generating parameters?

Other tests check containment (criterion ~0 *at* the truth); these check that
the optimiser *finds* it. Runs the default fitting recipe -- 32 steps per bin,
2Nm <= 100, sub-stepping, joint L-BFGS-B from four random starts, release pass
-- so the fit is required to score below the criterion at the truth.

Slow (minutes); skip with `pytest -m "not slow"`. Do not coarsen the grid to
make it cheaper: results on a non-default grid are not representative.

If a test fails, do not loosen tolerances; see `fit.pipeline.fit` for why the
criterion is multimodal and what each part of the fitting strategy is for.

These fit data simulated by the model itself. A test fitting external
(msprime) data and asserting on reported quantities would be a stronger check.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from ancestry_flow.bench import scenarios
from ancestry_flow.fit.pipeline import FitSpec, fit
from ancestry_flow.params.time_basis import bin_resolution

# Small Ne and t_cross keep t_spatial short; steps_per_bin=32 is the default
# recipe grid. Keep this the recipe configuration.
SMALL = dict(side=4, Ne_choices=(500.0, 1000.0), t_cross=10_000.0,
             steps_per_bin=32)
N_LOCI = 2_000
CAP = 100.0
"""Upper bound on fitted 2Nm.

Observations are multinomially noisy with ``N_LOCI`` loci: with exact
observations the criterion at the truth is ~0, so the fit/truth criterion ratio
would have no scale.
"""


@pytest.fixture(scope="module")
def problem():
    scen = scenarios.expansion_migration_grid(**SMALL)
    pa, pb = scenarios.all_pairs(scen.cells)
    exact = np.asarray(scen.truth_pairs(pa, pb))
    rng = np.random.default_rng(0)
    obs = jnp.asarray(np.stack([rng.multinomial(N_LOCI, p) / N_LOCI for p in exact]))
    spec = FitSpec(scenario=scen, basis=bin_resolution(scen.time), pairs=(pa, pb),
                   colonization=scen.colonization, edge_migration=scen.edge_migration)
    return scen, spec, obs


FIT = dict(n_starts=4, rounds=2, n_steps=600, seed=0)
"""Four starts, two rounds: the number of starts matters most; more rounds do not help.

`n_steps` is the per-rung L-BFGS iteration cap; 600 suffices here.
"""


@pytest.fixture(scope="module")
def fitted(problem):
    """One fit, shared by the tests below.

    The ``2Nm <= CAP`` bound is required: uncapped, weakly-constrained rates
    diverge and barrier rates collapse toward zero while the criterion improves.
    """
    scen, spec, obs = problem
    shape = np.shape(scen.true_log_two_Nm)
    bounds = ({"lam": np.full(np.shape(scen.true_lambda), -np.inf),
               "log_two_Nm": np.full(shape, -np.inf)},
              {"lam": np.full(np.shape(scen.true_lambda), np.inf),
               "log_two_Nm": np.full(shape, np.log(CAP))})
    theta, _ = fit([spec], obs, bounds=bounds, **FIT)
    return theta


def _quantities(scen, theta):
    """What a reader would be told, in standard terms.

    ``ratio``: the mean fitted scaled migration rate 2Nm (N the source deme's
    effective size, m the per-generation migration probability) over edges not
    crossing the barrier, divided by the mean over edges crossing it. The truth
    is 1.0 / 0.1 = 10. A summary for the assertions only; per-edge estimates
    are what should be reported.
    """
    moves = scen.edge_migration.moves()
    two_Nm = np.where(moves, np.exp(np.asarray(theta["log_two_Nm"])), np.nan)
    cross = np.nanmean(np.where(scen.crosses, two_Nm, np.nan))
    background = np.nanmean(np.where(moves & ~scen.crosses, two_Nm, np.nan))
    lam = np.asarray(theta["lam"])
    return {
        "ratio": background / cross,
        "speed": float(np.exp(lam[0])),
        "start": float(np.exp(lam[1])) * scen.time.t_spatial,
    }


@pytest.mark.slow
def test_the_scenario_has_a_barrier_to_recover(problem):
    """The barrier is non-empty on this grid, so the ratio is not a mean over nothing."""
    scen, _, _ = problem
    assert scen.crosses.sum() > 0
    assert (scen.edge_migration.moves() & ~scen.crosses).sum() > 0
    truth = _quantities(scen, {"log_two_Nm": scen.true_log_two_Nm,
                               "lam": scen.true_lambda})
    assert np.isfinite(truth["ratio"]) and truth["ratio"] == pytest.approx(10.0, rel=1e-9)


@pytest.mark.slow
def test_fit_recovers_the_truth_from_a_random_start(problem, fitted):
    """Barrier ratio and front speed/start are recovered from random starts."""
    scen, _, _ = problem
    got = _quantities(scen, fitted)
    truth = _quantities(scen, {"log_two_Nm": scen.true_log_two_Nm,
                               "lam": scen.true_lambda})

    # Loose on purpose: checks the optimiser found the right basin, not the
    # estimator's accuracy (discretisation and sampling error belong to benchmarks).
    assert got["ratio"] > 6.0, (
        f"barrier not recovered: mean-2Nm ratio (off-barrier / on-barrier) "
        f"{got['ratio']:.2f} against a truth of {truth['ratio']:.1f}. A fit "
        "that misses the barrier entirely reads ~1."
    )
    assert 0.4 < got["speed"] / truth["speed"] < 2.5, (
        f"front speed {got['speed']:.3e} against truth {truth['speed']:.3e}"
    )
    assert 0.5 < got["start"] / truth["start"] < 2.0, (
        f"front start {got['start']:,.0f} against truth {truth['start']:,.0f}"
    )


@pytest.mark.slow
def test_the_criterion_at_the_fit_is_no_worse_than_at_the_truth(problem, fitted):
    """A fit that scores far above the truth has not converged, whatever it recovered.

    Catches a stalled optimiser directly. The fit may score *below* the truth
    (the truth does not minimise a noisy criterion); a converged fit on this
    grid scores slightly below it, so the 1.2x bound flags convergence
    regressions. The criterion alone is not sufficient (an uncapped fit can
    score well with wrong rates), hence the rate assertions above.
    """
    from ancestry_flow.fit.pipeline import make_objective

    scen, spec, obs = problem
    obj = make_objective(spec, obs)
    at_truth = float(obj({"lam": jnp.asarray(scen.true_lambda),
                          "log_two_Nm": jnp.asarray(scen.true_log_two_Nm)}).total)
    at_fit = float(obj(fitted).total)
    assert at_truth > 0, "noise floor vanished; the ratio below would be meaningless"
    assert at_fit < 1.2 * at_truth, (
        f"fit scored {at_fit:.3e} against {at_truth:.3e} at the truth "
        f"({at_fit / at_truth:.2f}x). On the recipe grid a converged fit scores "
        "0.964x -- below the truth -- so anything above 1.2x is a real "
        "convergence regression, not a known shortfall."
    )


@pytest.mark.slow
def test_a_bare_line_search_does_worse_than_the_recommended_path(problem, fitted):
    """A single L-BFGS run does worse than `fit`, justifying `fit`'s structure.

    The front is piecewise-linear in its parameters, with a kink whenever a
    deme's arrival crosses a step boundary, and a line search stalls on these.
    If the bare path catches up, the block alternation in `fit` may no longer
    be needed.
    """
    from ancestry_flow.fit.optimize import fit_lbfgs
    from ancestry_flow.fit.pipeline import initial_theta, make_objective
    import jax

    scen, spec, obs = problem
    obj = make_objective(spec, obs)
    theta0 = initial_theta(spec, jax.random.PRNGKey(0))
    theta0 = {k: v for k, v in theta0.items() if k in ("lam", "log_two_Nm")}
    bare = fit_lbfgs(obj, theta0, max_iter=600).params
    assert float(obj(fitted).total) < float(obj(bare).total)
