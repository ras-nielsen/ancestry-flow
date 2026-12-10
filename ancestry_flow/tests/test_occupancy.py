"""Occupancy: genuinely empty pixels.

``pi`` says whether a pixel is occupied, ``N`` how many given that it is. An
unoccupied pixel must emit no ancestry *and* host no coalescence; a small ``N``
would instead make coalescence fast (rate ``1/N``).
"""

import jax.numpy as jnp
import numpy as np
import pytest

from ancestry_flow.bench import scenarios
from ancestry_flow.grid import toy
from ancestry_flow.model import ancestral as anc
from ancestry_flow.model import samples as sm
from ancestry_flow.model.recursion_binned import binned_coalescence
from ancestry_flow.model.time_grid import build_time_grid, geometric_bin_edges
from ancestry_flow.model.transition import (
    ancestral_weight,
    backward_matrix_dense,
    coalescence_prob,
)
from ancestry_flow.params import simple


def test_empty_pixel_hosts_no_coalescence():
    """Empty pixel has coalescence probability ~0 (a tiny ``N`` would give ~1)."""
    log_N = jnp.log(jnp.array([[1000.0, 1000.0]]))
    dt = jnp.array([500.0])

    without = coalescence_prob(log_N, dt)
    assert float(without[0, 0]) == pytest.approx(1 - np.exp(-0.25), rel=1e-12)

    log_pi = jnp.log(jnp.array([[1.0, 1e-30]]))
    with_occ = coalescence_prob(log_N, dt, log_pi)
    assert float(with_occ[0, 0]) == pytest.approx(float(without[0, 0]), rel=1e-12)
    assert float(with_occ[0, 1]) < 1e-29

    # and the failure mode being avoided: tiny N alone gives c -> 1
    tiny = coalescence_prob(jnp.log(jnp.array([[1e-6]])), dt)
    assert float(tiny[0, 0]) > 0.999


def test_empty_pixel_emits_no_ancestry():
    K = 4
    log_N = jnp.full(K, np.log(1000.0))
    log_D = jnp.zeros((K, K))  # uniform propensity out of every pixel
    log_pi = jnp.log(jnp.array([1.0, 1e-40, 1.0, 1.0]))

    M = np.asarray(backward_matrix_dense(ancestral_weight(log_N, log_pi), log_D))
    assert M[:, 1].max() < 1e-30, "an empty pixel must not be an ancestral source"
    np.testing.assert_allclose(M.sum(axis=1), 1.0, atol=1e-14)


def test_full_occupancy_is_identical_to_passing_nothing():
    """``log_pi = 0`` everywhere must reproduce the occupancy-free path exactly, so
    that adding occupancy cannot perturb any existing result."""
    grid = toy.lattice(3)
    time = build_time_grid(
        bin_edges=geometric_bin_edges(6000.0, 8, 1e6, 3),
        t_spatial=6000.0, generation_time=1.0,
        dt_max=6000.0 / 30,
        anc_steps_per_bin=max(1, round(10 / 3)),
    )
    log_N = jnp.asarray(simple.constant_size(grid, time, 800.0))
    log_D = jnp.asarray(simple.stepping_stone(grid, time, 1e-3))
    mass = anc.ancestral_bin_mass(jnp.full(time.n_anc_steps, np.log(8000.0)), time)
    ind = jnp.asarray(time.bin_indicator())
    dt = jnp.asarray(time.dt)

    plain, _ = binned_coalescence(log_N, log_D, dt, mass, ind)
    full, _ = binned_coalescence(
        log_N, log_D, dt, mass, ind, log_pi=jnp.zeros_like(log_N)
    )
    np.testing.assert_allclose(np.asarray(full), np.asarray(plain), atol=1e-15)


def test_lineages_do_not_enter_uncolonised_pixels():
    """Peak lineage mass in not-yet-settled pixels is zero to floating point.

    Should be exactly zero; occupancy is floored rather than -inf, so the bound
    is 1e-20 rather than 0.
    """
    scen = scenarios.expansion_front()
    pi = np.exp(np.asarray(scen.log_pi))

    x = np.zeros(scen.grid.n_cells)
    x[scen.grid.n_cells - 1] = 1.0  # far corner, colonised last
    leak = 0.0
    for t in range(scen.time.n_steps):
        w = ancestral_weight(scen.log_N[t + 1], scen.log_pi[t + 1])
        M = np.asarray(backward_matrix_dense(jnp.asarray(w), scen.log_D[t]))
        x = x @ M
        leak = max(leak, float(x[pi[t + 1] < 1e-3].sum()))
        assert np.isfinite(x).all()
    assert leak < 1e-20, f"lineage mass {leak:.2e} leaked into un-colonised pixels"


def test_occupancy_spans_many_orders_and_stays_finite():
    scen = scenarios.expansion_front()
    pi = np.exp(np.asarray(scen.log_pi))
    assert pi.max() == pytest.approx(1.0, abs=1e-6)
    assert pi.min() < 1e-20, "un-colonised pixels must be empty, not merely sparse"
    assert np.isfinite(np.asarray(scen.log_pi)).all()

    # all the structure is in occupancy; size given occupancy is flat
    N = np.exp(np.asarray(scen.log_N))
    assert N.max() / N.min() == pytest.approx(1.0, abs=1e-9)


def test_founding_from_nothing_is_rejected():
    """A pixel occupied at one step whose every source is empty at the next is
    rejected at construction (rather than surfacing later as NaN)."""
    scen = scenarios.expansion_front()
    broken = np.asarray(scen.log_pi).copy()
    # empty everything one step deeper while leaving the present occupied
    broken[1:, :] = -100.0
    bad = scenarios.Scenario(
        name="broken", grid=scen.grid, time=scen.time, log_N=scen.log_N,
        log_D=scen.log_D, log_N_anc=scen.log_N_anc, cells=scen.cells,
        log_pi=jnp.asarray(broken),
    )
    with pytest.raises(ValueError, match="founded from nothing"):
        scenarios._check_founding_is_possible(bad)


def test_predictions_remain_valid_distributions_with_empty_pixels():
    scen = scenarios.expansion_front()
    pa, pb = scenarios.all_pairs(scen.cells)
    obs = np.asarray(scen.truth_pairs(pa, pb))
    np.testing.assert_allclose(obs.sum(axis=1), 1.0, atol=1e-12)
    assert obs.min() >= -1e-15
    assert np.isfinite(obs).all()


def test_expansion_still_carries_a_geographic_signal():
    """Distant pairs coalesce later than near pairs in the expansion scenario."""
    scen = scenarios.expansion_front()
    pa, pb = scenarios.all_pairs(scen.cells)
    obs = np.asarray(scen.truth_pairs(pa, pb))
    mids, fin = scen.time.bin_midpoints(), scen.time.finite_bins()

    def mean_time(rows):
        m = rows[:, fin]
        return (m * mids[fin]).sum(1) / m.sum(1)

    near = [i for i, (a, b) in enumerate(zip(pa, pb)) if abs(scen.hops[a] - scen.hops[b]) <= 1]
    far = [i for i, (a, b) in enumerate(zip(pa, pb)) if abs(scen.hops[a] - scen.hops[b]) >= 4]
    assert mean_time(obs[far]).mean() - mean_time(obs[near]).mean() > 1000.0


@pytest.mark.slow
@pytest.mark.parametrize("pair", [(0, 0), (1, 1), (0, 2), (1, 2)])
def test_binned_distribution_matches_msprime_with_occupancy(pair):
    """Binned pair distributions with occupancy match msprime.

    In msprime an unfounded deme is an *inactive* population; at its founding
    an admixture event moves its lineages into existing demes with proportions
    from the model's backward matrix. Run at ``dt = 125``; the remaining
    residual is discretisation error (first order in ``dt``), which sets the
    L1 and chi2 bounds.
    """
    from ancestry_flow.bench import to_msprime

    a, b = pair
    n_rep = 40_000
    scen = scenarios.three_deme_chain(n_steps=320, dt=125.0)
    dem = to_msprime.demography_with_occupancy(scen)

    pred = np.asarray(scen.truth_pairs(np.array([a]), np.array([b])))[0]
    times = to_msprime.pairwise_coalescence_times(dem, f"p{a}", f"p{b}", n_rep, seed=23)
    obs = to_msprime.binned_from_times(times, scen.time)

    l1 = float(np.abs(obs - pred).sum())
    floor = float(np.sqrt(2 / np.pi) * np.sqrt(pred * (1 - pred) / n_rep).sum())
    keep = pred > 1e-6
    chi2 = float(n_rep * ((obs[keep] - pred[keep]) ** 2 / pred[keep]).sum())

    assert l1 < 3 * floor, f"L1 {l1:.5f} vs noise floor {floor:.5f}"
    assert chi2 < 45.0, f"chi2 {chi2:.1f} on {int(keep.sum()) - 1} df"


@pytest.mark.slow
def test_no_lineage_enters_a_deme_before_it_was_founded_in_msprime():
    """The msprime translation places founding times at the model's arrival times."""
    from ancestry_flow.bench import to_msprime

    scen = scenarios.three_deme_chain(n_steps=320, dt=125.0)
    dem = to_msprime.demography_with_occupancy(scen)
    founding = {e.derived: e.time for e in dem.events if hasattr(e, "proportions")}

    # deme 2 is settled from deme 1, which is settled from deme 0
    assert founding["p2"] < founding["p1"], "the chain must be founded in order"
    for k, name in ((1, "p1"), (2, "p2")):
        assert founding[name] == pytest.approx(float(scen.arrival[k]), rel=0.02), (
            f"{name} founded at {founding[name]:.0f} but the model says "
            f"{float(scen.arrival[k]):.0f}"
        )


@pytest.mark.slow
def test_simulated_pair_distributions_match_the_model():
    """msprime-simulated pair distributions match the model's predictions.

    One sample per deme, so each genealogy gives every pair at once (as in real
    data, where pairs are correlated across loci).
    """
    from ancestry_flow.bench import to_msprime

    edges = np.array([0.0, 250.0, 750.0, 1750.0, 3750.0, 7750.0, 12000.0, 20000.0])
    scen = scenarios.expansion_front(
        kernel_dispersal=True, colonization_model=True,
        spatial_bin_edges=edges, dt_max=125.0,
    )
    pa, pb = scenarios.all_pairs(scen.cells)
    n_loci = 400

    obs = to_msprime.simulate_pair_distributions(scen, pa, pb, n_loci=n_loci, seed=3)
    pred = np.asarray(scen.truth_pairs(pa, pb))

    assert obs.shape == pred.shape
    np.testing.assert_allclose(obs.sum(axis=1), 1.0, atol=1e-12)

    l1 = np.abs(obs - pred).sum(axis=1)
    floor = np.sqrt(2 / np.pi) * np.sqrt(pred * (1 - pred) / n_loci).sum(axis=1)
    ratio = l1 / floor
    # bounds allow for discretisation error on top of sampling noise
    assert np.median(ratio) < 2.0, f"median L1/noise = {np.median(ratio):.2f}"
    assert np.percentile(ratio, 90) < 3.0
