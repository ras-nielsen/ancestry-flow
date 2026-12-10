"""The Godambe sandwich: does it reduce correctly, and is it scale-free?

Unit properties, not a coverage check (coverage needs replicate datasets):
block scores that add up, a sandwich that collapses to the inverse information
when blocks are truly independent, and invariance to the arbitrary density of
the position grid the counts are read on.
"""

import numpy as np
import pytest

from ancestry_flow.bench import scenarios
from ancestry_flow.fit.pipeline import FitSpec, make_predictor
from ancestry_flow.fit.uncertainty import (
    block_scores, combine_posterior, godambe, intervals, linear_combination,
)
from ancestry_flow.params.time_basis import bin_resolution

import jax.numpy as jnp


@pytest.fixture(scope="module")
def problem():
    """2x2 equilibrium grid: four demes, eight free directed rates, no front."""
    scen = scenarios.migration_grid(
        side=2, t_spatial=600_000.0, dt=4_000.0, n_spatial_bins=8, n_anc_bins=3,
        Ne_choices=(10_000.0,), two_Nm=2.0, barrier_at=-1.0)
    pa, pb = scenarios.all_pairs(scen.cells)
    spec = FitSpec(scenario=scen, basis=bin_resolution(scen.time), pairs=(pa, pb),
                   colonization=None, monotone=None,
                   edge_migration=scen.edge_migration, substep=False)
    predict = make_predictor(spec)
    theta = {"log_two_Nm": jnp.asarray(scen.true_log_two_Nm)}
    free = np.asarray(scen.edge_migration.moves()).reshape(-1)
    return scen, predict, theta, free


def _blocks(predict, theta, free, n_blocks=25, n_per_block=400, seed=0):
    """Independent multinomial blocks drawn from the model itself."""
    P = np.asarray(predict(theta))
    rng = np.random.default_rng(seed)
    return np.stack([np.stack([rng.multinomial(n_per_block, p) for p in P])
                     for _ in range(n_blocks)]).astype(float)


def test_the_circulation_direction_is_unidentified(problem):
    """The 2x2 rook lattice with eight free directed rates is over-parameterised
    by exactly one dimension, and the dimension is interpretable.

    The flat direction raises every rate going one way round the 4-cycle
    (0->1->3->2->0) and lowers every rate going the other way -- a pure
    circulation. Pairwise coalescence times are a functional of the reversible
    part of the migration field; they cannot see its curl, so ``dP/dtheta``
    vanishes along that direction and the information matrix is singular there;
    predictions move only at *second* order along it. Consequently individual
    fitted edge rates can spread widely around a common true value at almost no
    cost in fit.
    """
    scen, predict, theta, free = problem
    counts = _blocks(predict, theta, free)
    s = godambe(predict, theta, counts, free)
    assert s.rank == 7, f"expected one flat direction, got rank {s.rank} of 8"

    idx = np.asarray(scen.edge_migration.stencil.idx)
    moves = np.asarray(scen.edge_migration.moves())
    edges = [(i, int(idx[i, a])) for i in range(moves.shape[0])
             for a in range(moves.shape[1]) if moves[i, a]]
    cycle = [(0, 1), (1, 3), (3, 2), (2, 0)]      # one way round the square
    want = np.array([1.0 if e in cycle else -1.0 for e in edges])
    want /= np.linalg.norm(want)
    assert abs(float(np.dot(s.null_basis[0], want))) > 0.99, (
        f"the flat direction is not the circulation: {s.null_basis[0]}")


def test_free_mask_is_what_edge_migration_says(problem):
    """Eight directed edges on a 2x2 rook lattice, twelve stored entries."""
    scen, _, theta, free = problem
    assert free.size == np.asarray(theta["log_two_Nm"]).size == 12
    assert int(free.sum()) == 8 == scen.edge_migration.n_params()


def test_block_scores_sum_to_the_total_score(problem):
    """The composite log-likelihood is additive over blocks, so its scores are.

    If this fails the blocks are not a partition of the data and J is measuring
    something other than the variance of the score.
    """
    _, predict, theta, free = problem
    counts = _blocks(predict, theta, free)
    per_block = block_scores(predict, theta, counts, free)
    pooled = block_scores(predict, theta, counts.sum(axis=0)[None], free)
    np.testing.assert_allclose(per_block.sum(axis=0), pooled[0], rtol=1e-8)


def test_dead_coordinates_have_exactly_zero_score(problem):
    """Self and padded stencil slots are replaced by a constant in `to_log_D`.

    Their gradient is identically zero, so a Hessian over all twelve stored
    entries is singular and only the eight free ones can be inverted.
    """
    _, predict, theta, free = problem
    counts = _blocks(predict, theta, free)
    all_scores = block_scores(predict, theta, counts, None)
    assert np.abs(all_scores[:, ~free]).max() == 0.0
    assert np.abs(all_scores[:, free]).max() > 0.0


def test_sandwich_reduces_to_inverse_information_on_independent_blocks(problem):
    """With genuinely independent multinomial blocks, H and J estimate the same
    matrix and the sandwich collapses to H^-1 -- the classical case.

    If the inflation factor were not ~1 here it would be measuring an artefact
    rather than dependence. The tolerance is loose because J is a 25-block
    estimate of an 8x8 covariance.
    """
    _, predict, theta, free = problem
    counts = _blocks(predict, theta, free, n_blocks=60, n_per_block=800)
    s = godambe(predict, theta, counts, free)
    # measured in the identified subspace, since every raw coordinate has an
    # infinite variance while the circulation is unidentified
    n = int(free.sum())
    mean_dir = np.full(n, 1.0 / np.sqrt(n))
    got = linear_combination(theta, s, mean_dir)["inflation"]
    assert 0.5 < got < 2.0, (
        f"inflation {got:.2f} on independent data; the sandwich should reduce "
        "to the inverse information here")


def test_sandwich_is_invariant_to_the_count_scale(problem):
    """H scales with the counts and J with their square, so the sandwich does not.

    The counts come from reading TMRCAs on a position grid of arbitrary spacing,
    so the variance must not depend on it. The naive curvature variance *is*
    scale-dependent and must not be quoted.
    """
    _, predict, theta, free = problem
    counts = _blocks(predict, theta, free)
    a = godambe(predict, theta, counts, free)
    b = godambe(predict, theta, counts * 7.0, free)
    np.testing.assert_allclose(a.cov, b.cov, rtol=1e-6)
    # and the naive one is not invariant -- it shrinks by exactly the factor
    np.testing.assert_allclose(b.naive_cov * 7.0, a.naive_cov, rtol=1e-6)


def test_intervals_are_asymmetric_in_the_rate_and_contain_the_point(problem):
    _, predict, theta, free = problem
    counts = _blocks(predict, theta, free)
    s = godambe(predict, theta, counts, free)
    ci = intervals(theta, s)
    # every coordinate here touches the unidentified circulation, so every
    # per-edge interval is correctly infinite: (0, inf)
    assert np.all(~np.isfinite(ci["se_log"])), (
        "per-edge intervals must be infinite while the circulation is unidentified")
    assert np.all(ci["hi"] == np.inf) and np.all(ci["lo"] == 0.0)


def test_linear_combination_is_tighter_than_a_single_edge(problem):
    """Averaging eight edge rates buys precision -- the ensemble is the estimand
    worth reporting when single edges are weakly identified."""
    _, predict, theta, free = problem
    counts = _blocks(predict, theta, free)
    s = godambe(predict, theta, counts, free)
    n = int(free.sum())
    mean_log = linear_combination(theta, s, np.full(n, 1.0 / n))
    assert np.isfinite(mean_log["se_log"]) and mean_log["se_log"] > 0
    # the mean is orthogonal to the circulation (which sums to zero), so it is
    # estimable even though no single edge is
    assert s.null_overlap(np.full(n, 1.0 / n)) < 1e-6


def test_a_direction_inside_the_null_space_is_refused(problem):
    """An unidentified direction gets an infinite interval, not the pseudo-inverse's
    finite answer."""
    _, predict, theta, free = problem
    counts = _blocks(predict, theta, free)
    s = godambe(predict, theta, counts, free)
    with pytest.raises(ValueError, match="unidentified subspace"):
        linear_combination(theta, s, s.null_basis[0])


def test_off_optimum_theta_warns(problem):
    """The sandwich assumes theta is the maximiser; evaluating it elsewhere warns."""
    _, predict, theta, free = problem
    counts = _blocks(predict, theta, free)
    wrong = {"log_two_Nm": theta["log_two_Nm"] + 0.7}
    with pytest.warns(RuntimeWarning, match="not the maximiser"):
        godambe(predict, wrong, counts, free)


def test_the_truth_does_not_trip_the_stationarity_warning(problem):
    """At the generating parameters with data drawn from them, the total score
    is O(sqrt(J)) rather than zero -- legitimately, since theta-hat and theta
    differ by sampling noise. A magnitude test would fire here; the chi-square
    test must not."""
    import warnings

    _, predict, theta, free = problem
    counts = _blocks(predict, theta, free, seed=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        godambe(predict, theta, counts, free)


def test_rubin_combination_adds_between_draw_spread():
    out = combine_posterior(points=np.array([0.1, 0.2, 0.3]),
                            variances=np.array([0.01, 0.01, 0.01]))
    assert out["within"] == pytest.approx(0.01)
    assert out["between"] == pytest.approx(np.var([0.1, 0.2, 0.3], ddof=1))
    assert out["total"] > out["within"]


def test_equal_pair_totals():
    from ancestry_flow.fit.uncertainty import equal_pair_totals
    rng = np.random.default_rng(0)
    c = rng.poisson(5.0, size=(4, 3, 6)).astype(float)
    c[:, 1] *= 3.0
    c[:, 2] = 0.0
    e = equal_pair_totals(c)
    tot = e.sum(axis=(0, 2))
    assert np.allclose(tot[:2], c[:, :2].sum() / 2) and tot[2] == 0
    assert np.allclose(e[:, 0] / e[:, 0].sum(), c[:, 0] / c[:, 0].sum())
