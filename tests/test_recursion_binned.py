"""Acceptance tests for the binned coalescence recursion (the forward model)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import helpers
from ancestry_flow.bench import to_msprime
from ancestry_flow.model import ancestral as anc
from ancestry_flow.model.recursion_binned import binned_coalescence


def _run(model, sparse=False, remat=False, quadrature="strang"):
    kw = {}
    if sparse:
        st, log_D = model.sparse()
        kw["stencil"] = st
    else:
        log_D = model.log_D
    W0, tapped = binned_coalescence(
        model.log_N,
        log_D,
        model.dt,
        model.bin_mass_anc(),
        model.bin_indicator(),
        remat=remat,
        quadrature=quadrature,
        **kw,
    )
    return W0, tapped


# ---------------------------------------------------------------------------
# 1. normalisation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["single", "island", "lattice"],
)
def test_bin_probabilities_sum_to_one(name):
    """``sum_b W[b, 0][i, j] == 1`` for every pair, exactly.

    Holds for *any* parameter values: the ancestral initial condition sums to one
    and every step of the recursion conserves total mass.
    """
    model = {
        "single": helpers.single_deme_model,
        "island": lambda: helpers.island_model(dt=50.0, depth=30.0),
        "lattice": helpers.lattice_model,
    }[name]()
    W0, _ = _run(model)
    assert float(jnp.max(jnp.abs(W0.sum(axis=0) - 1.0))) < 1e-12


def test_probabilities_are_non_negative():
    W0, _ = _run(helpers.lattice_model())
    assert float(jnp.min(W0)) >= 0.0


def test_pair_state_is_symmetric_in_the_two_pixels():
    W0 = np.asarray(_run(helpers.lattice_model())[0])
    np.testing.assert_allclose(W0, np.swapaxes(W0, 1, 2), rtol=1e-12, atol=1e-15)


# ---------------------------------------------------------------------------
# 2. single deme against the exponential
# ---------------------------------------------------------------------------


def test_single_deme_matches_the_exponential_exactly():
    """Bin probabilities equal ``exp(-l/2N) - exp(-r/2N)`` to machine precision.

    Exact because the per-step decomposition of an exponential telescopes, so
    there is no discretisation error without migration.
    """
    Ne = 1000.0
    model = helpers.single_deme_model(Ne=Ne, n_steps=400)
    W0 = np.asarray(_run(model)[0])[:, 0, 0]

    edges = np.concatenate([model.time.bin_edges, [np.inf]])
    want = np.exp(-edges[:-1] / (2 * Ne)) - np.exp(-edges[1:] / (2 * Ne))
    np.testing.assert_allclose(W0, want, atol=1e-14)


# ---------------------------------------------------------------------------
# 4. dense vs sparse, and rematerialisation
# ---------------------------------------------------------------------------


def test_dense_and_sparse_agree():
    """Dense (reference) and sparse (production) paths agree to machine precision."""
    model = helpers.lattice_model()
    Wd = np.asarray(_run(model)[0])
    Ws = np.asarray(_run(model, sparse=True)[0])
    np.testing.assert_allclose(Ws, Wd, atol=1e-13)


def test_remat_does_not_change_the_answer():
    model = helpers.lattice_model()
    plain = np.asarray(_run(model)[0])
    remat = np.asarray(_run(model, remat=True)[0])
    np.testing.assert_allclose(remat, plain, atol=1e-15)


def test_remat_gradients_match():
    model = helpers.lattice_model(side=3, n_steps=25, dt=100.0)

    def obj(log_N, remat):
        W0, _ = binned_coalescence(
            log_N,
            model.log_D,
            model.dt,
            model.bin_mass_anc(),
            model.bin_indicator(),
            remat=remat,
        )
        return jnp.sum(W0**2)

    g0 = np.asarray(jax.grad(obj)(model.log_N, False))
    g1 = np.asarray(jax.grad(obj)(model.log_N, True))
    # An absolute floor is required: gradient components span ~14 orders of
    # magnitude, so a purely relative comparison would test numerically-zero
    # components, which differ with reduction order (e.g. on GPU).
    np.testing.assert_allclose(g1, g0, rtol=1e-10, atol=1e-12 * np.abs(g0).max())


# ---------------------------------------------------------------------------
# 5. source injection structure
# ---------------------------------------------------------------------------


def test_spatial_scan_never_sources_ancestral_bins():
    """Ancestral-bin mass at the present must be exactly the propagated initial
    condition -- the spatial phase cannot assign a coalescence to a bin deeper
    than itself. Checked by zeroing the ancestral input and confirming the
    ancestral channels come out identically zero."""
    model = helpers.lattice_model()
    zero_anc = jnp.zeros(model.time.n_bins)
    W0, _ = binned_coalescence(
        model.log_N, model.log_D, model.dt, zero_anc, model.bin_indicator()
    )
    ns = model.time.n_spatial_bins
    assert float(jnp.max(jnp.abs(W0[ns:]))) == 0.0


def test_off_diagonal_pairs_receive_no_source():
    """Two lineages in different pixels cannot coalesce during the step they are
    apart. With a single step and no migration, off-diagonal entries must carry
    only the ancestral initial condition."""
    from ancestry_flow.grid import toy
    from ancestry_flow.model.time_grid import build_time_grid, geometric_bin_edges
    from ancestry_flow.params import simple

    grid = toy.lattice(3)
    time = build_time_grid(
        bin_edges=geometric_bin_edges(2000.0, 5, 1e6, 3),
        t_spatial=2000.0,
        generation_time=1.0,
        dt_max=2000.0 / 20,
        anc_steps_per_bin=4,
    )
    log_N = jnp.asarray(simple.constant_size(grid, time, 500.0))
    # no migration at all: identity backward matrix
    log_D = jnp.log(jnp.broadcast_to(jnp.eye(grid.n_cells) + 1e-300, (time.n_steps, 9, 9)))
    anc_mass = anc.ancestral_bin_mass(jnp.full(time.n_anc_steps, np.log(5000.0)), time)

    W0, _ = binned_coalescence(
        log_N, log_D, jnp.asarray(time.dt), anc_mass, jnp.asarray(time.bin_indicator())
    )
    W0 = np.asarray(W0)
    off = W0[:, 0, 1]
    np.testing.assert_allclose(off, np.asarray(anc_mass), atol=1e-14)
    # while the diagonal did accumulate spatial-phase mass
    assert W0[: time.n_spatial_bins, 0, 0].sum() > 0.01


# ---------------------------------------------------------------------------
# 6. ancestral sizes are identified
# ---------------------------------------------------------------------------


def test_ancestral_sizes_have_nonzero_gradient():
    """The gradient with respect to ``N_anc`` is non-zero.

    With a single catch-all ancestral bin it would be structurally zero (every
    surviving pair lands there with probability one); the ancestral phase's own
    bins make ``N_anc`` identifiable when a useful fraction of pairs survives
    into the tail.
    """
    model = helpers.island_model(dt=40.0, depth=0.2)

    def loss(log_N_anc):
        W0, _ = binned_coalescence(
            model.log_N,
            model.log_D,
            model.dt,
            anc.ancestral_bin_mass(log_N_anc, model.time),
            model.bin_indicator(),
        )
        return jnp.sum(W0[:, 0, 0] ** 2)

    g = np.asarray(jax.grad(loss)(model.log_N_anc))
    assert np.abs(g).max() > 1e-4, "ancestral sizes are not identified by the likelihood"


def test_ancestral_gradient_vanishes_when_nothing_survives():
    """The complementary case, so the test above cannot be satisfied vacuously.

    If the spatial phase is many coalescent times deep, essentially no pair
    reaches the ancestral tail and its sizes correctly have no influence (so a
    too-deep fixture would make the test above fail).
    """
    model = helpers.island_model(dt=200.0, depth=20.0)

    def loss(log_N_anc):
        W0, _ = binned_coalescence(
            model.log_N,
            model.log_D,
            model.dt,
            anc.ancestral_bin_mass(log_N_anc, model.time),
            model.bin_indicator(),
        )
        return jnp.sum(W0[:, 0, 0] ** 2)

    g = np.asarray(jax.grad(loss)(model.log_N_anc))
    assert np.abs(g).max() < 1e-12


def test_ancestral_bin_mass_is_a_distribution():
    model = helpers.island_model(dt=100.0, depth=1.0)
    mass = np.asarray(model.bin_mass_anc())
    assert mass.sum() == pytest.approx(1.0, abs=1e-14)
    assert np.all(mass >= 0)
    assert mass[: model.time.n_spatial_bins].sum() == 0.0, (
        "the ancestral phase cannot place mass in a spatial-phase bin"
    )


# ---------------------------------------------------------------------------
# 7. against msprime
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("pair", [(0, 0), (0, 1)])
def test_binned_distribution_matches_msprime(pair):
    """Full distributional check, not just the mean.

    Thresholds are 3x the multinomial noise floor on L1 and the 0.9999 quantile
    of the chi-square null, so the test is not itself flaky.
    """
    a, b = pair
    n_rep = 60_000
    model = helpers.island_model(n_demes=2, Ne=200.0, m=1e-3, dt=2.0, t_spatial=8000.0)
    W0 = np.asarray(_run(model)[0])
    pred = W0[:, a, b]

    dem = to_msprime.demography_from_fields(
        model.log_N, np.asarray(model.backward_matrices()), model.time, model.log_N_anc
    )
    times = to_msprime.pairwise_coalescence_times(dem, f"p{a}", f"p{b}", n_rep, seed=11)
    obs = to_msprime.binned_from_times(times, model.time)

    l1 = np.abs(obs - pred).sum()
    noise_floor = np.sqrt(2 / np.pi) * np.sqrt(pred * (1 - pred) / n_rep).sum()
    chi2 = n_rep * np.sum((obs - pred) ** 2 / np.maximum(pred, 1e-12))

    assert l1 < 3 * noise_floor, f"L1 {l1:.5f} vs noise floor {noise_floor:.5f}"
    assert chi2 < 45.0, f"chi2 {chi2:.1f} on {len(pred) - 1} df"


# ---------------------------------------------------------------------------
# 8. quadrature
# ---------------------------------------------------------------------------


def test_quadrature_name_is_validated():
    model = helpers.island_model(n_demes=2, dt=200.0)
    with pytest.raises(ValueError, match="quadrature must be one of"):
        _run(model, quadrature="trapezoid")


@pytest.mark.parametrize("quadrature", ["split", "strang"])
def test_both_quadratures_normalise(quadrature):
    """Splitting the coalescence must not leak probability.

    Strang applies ``1 - exp(-u/2)`` twice, so total survival is ``exp(-u)``
    exactly (halves taken as ``c/2`` would drift). Join's diagonal equals split's
    and its off-diagonal adds and removes ``ch`` of continuation equally.
    """
    model = helpers.island_model(n_demes=3, dt=200.0)
    W0 = _run(model, quadrature=quadrature)[0]
    assert float(jnp.max(jnp.abs(W0.sum(axis=0) - 1.0))) < 1e-12
    assert float(jnp.min(W0)) >= 0.0


def test_quadratures_converge_to_each_other_as_dt_refines():
    """Both are consistent discretisations of the same continuous model.

    Their difference must shrink as dt decreases; converging to different answers
    would mean one is not the intended model.

    Bins are grouped from whole steps, so each dt has its own bin edges; the
    comparison is between the two schemes on the *same* grid, never across grids
    (different bins are different observables).
    """
    prev = np.inf
    for dt in (400.0, 100.0, 25.0):
        model = helpers.island_model(n_demes=3, Ne=500.0, m=2e-4, dt=dt)
        a = np.asarray(_run(model, quadrature="split")[0])[:, 0, 1]
        b = np.asarray(_run(model, quadrature="strang")[0])[:, 0, 1]
        gap = float(np.abs(a - b).sum())
        assert gap < prev, f"dt={dt}: gap {gap:.2e} did not shrink from {prev:.2e}"
        prev = gap
    assert prev < 1e-2, f"schemes still {prev:.2e} apart at dt=25"


# ---------------------------------------------------------------------------
# 9. exact zeros: which outcomes a quadrature can represent at all
# ---------------------------------------------------------------------------
#
# A pair one hop apart can migrate together and coalesce within a single step,
# so its probability for a bin spanning that one step is small but not zero.
# Whether a quadrature can represent that outcome is structural, not a matter of
# accuracy, and an exact zero against observed data makes the KL criterion
# unbounded -- every zero that appears or vanishes as parameters move is a step
# in the criterion. The fixture pins bin 0 to exactly one step, which is where
# the distinction shows.


def _one_step_first_bin_model(side=3, Ne=1000.0, m=1e-3, dt=200.0, n_bins=8):
    """Lattice whose every bin spans exactly one step, so bin 0 is one step."""
    from ancestry_flow.grid import toy
    from ancestry_flow.model.time_grid import build_time_grid, uniform_bin_edges
    from ancestry_flow.params import simple

    grid = toy.lattice(side)
    t_spatial = n_bins * dt
    edges = uniform_bin_edges(t_spatial, n_bins, t_spatial * 50, 4)
    time = build_time_grid(
        bin_edges=edges, t_spatial=t_spatial, generation_time=1.0,
        steps_per_bin=1, anc_steps_per_bin=5,
    )
    return helpers.Model(
        grid=grid,
        time=time,
        log_N=jnp.asarray(simple.constant_size(grid, time, Ne)),
        log_D=jnp.asarray(simple.stepping_stone(grid, time, m)),
        log_N_anc=jnp.full(time.n_anc_steps, np.log(Ne * grid.n_cells)),
    )


# On the 3x3 lattice: cells 0-1 adjacent, 0-2 two hops, 0-8 four hops.


def test_strang_gives_migrate_then_coalesce_mass_in_the_first_bin():
    """Strang's post-migration half is what lets a separated pair coalesce early.

    Its deep half acts after the within-step migration, so a pair that has just
    come together can still coalesce inside the same step.
    """
    W0 = np.asarray(_run(_one_step_first_bin_model(), quadrature="strang")[0])
    assert W0[0, 0, 1] > 0.0, "one-hop pair got no first-bin mass under strang"
    assert W0[0, 0, 2] > 0.0, "two-hop pair got no first-bin mass under strang"


def test_split_zeroes_the_first_bin_for_separated_pairs_KNOWN_DEFECT():
    """``split`` assigns exactly zero to an outcome that can happen. Pinned defect.

    Under split a step is coalesce-at-the-current-position, then migrate, so the
    first bin can never receive mass from a pair that had to move to become
    co-located. This is a modelling error (one reason split is worse than strang
    against msprime), independent of sub-stepping.

    Split is kept because its per-pair opportunity telescopes over interval
    lengths, making it smooth where post-migration terms are not (see
    ``default_quadrature``). If split stops producing these zeros, its
    definition has changed and this test should fail.
    """
    W0 = np.asarray(_run(_one_step_first_bin_model(), quadrature="split")[0])
    assert W0[0, 0, 1] == 0.0, "split now gives first-bin mass to a one-hop pair"
    assert W0[0, 0, 2] == 0.0, "split now gives first-bin mass to a two-hop pair"
    # the mass is displaced into later bins, not lost
    assert W0[1:, 0, 1].sum() > 0.0
    np.testing.assert_allclose(W0.sum(axis=0), 1.0, atol=1e-12)


@pytest.mark.parametrize("quadrature", ["split", "strang"])
def test_deep_first_bin_zeros_are_structural(quadrature):
    """Three or more hops cannot be closed in one step -- zero is correct there.

    Each lineage migrates at most once per step, so the gap shrinks by at most
    two hops. These zeros are shared by every one-migration-per-step scheme and
    must not be 'fixed'.

    On the dense path they are not *exact* zeros: off-stencil moves carry
    ``PROPENSITY_FLOOR`` (``exp(-690)``), so ~1e-301 leaks through the softmax.
    That is the floor, not a probability -- the sparse path masks with ``-inf``
    and gets exactly zero. Either is fine; anything above the floor is not.
    """
    W0 = np.asarray(_run(_one_step_first_bin_model(), quadrature=quadrature)[0])
    assert W0[0, 0, 8] < 1e-250, "four-hop pair coalesced within one step"


@pytest.mark.slow
def test_strang_is_more_accurate_than_split_at_production_dt():
    """Strang has lower error than split against msprime at coarse dt.

    Regime: large dt with a large fraction of the pair state migrating per step.
    The threshold (0.8) leaves room for the replicate sampling noise in the ratio
    (typical value ~0.6); do not tighten it without raising n_rep.
    """
    n_rep = 100_000
    model = helpers.island_model(
        n_demes=4, Ne=2000.0, m=3.0e-4, dt=250.0, t_spatial=200_000.0
    )
    dem = to_msprime.demography_from_fields(
        model.log_N, np.asarray(model.backward_matrices()), model.time, model.log_N_anc
    )
    obs = to_msprime.binned_from_times(
        to_msprime.pairwise_coalescence_times(dem, "p0", "p0", n_rep, seed=11), model.time
    )
    err = {}
    for q in ("split", "strang"):
        pred = np.asarray(_run(model, quadrature=q)[0])[:, 0, 0]
        err[q] = float(np.abs(obs - pred).sum())
    assert err["strang"] < 0.8 * err["split"], (
        f"strang {err['strang']:.4f} vs split {err['split']:.4f} "
        f"(ratio {err['strang'] / err['split']:.2f})"
    )
