"""Benchmark scenarios, and the panmictic-null identifiability results as regression tests."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import helpers
from ancestry_flow.bench import scenarios
from ancestry_flow.diagnostics import identifiability as ident


def test_null_scenario_truth_is_spatially_uniform():
    scen = scenarios.panmictic_null()
    log_N = np.asarray(scen.log_N)
    assert np.allclose(log_N, log_N[:, :1]), "the null must have no spatial structure in N"
    depth = log_N[:, 0].max() - log_N[:, 0].min()
    assert depth > 1.0, (
        f"but it must have a non-trivial size history; bottleneck depth is only {depth:.2f} "
        "in log units. A flat N(t) would make the null too easy -- the model must have "
        "something real to explain, and the question is whether it uses time or space."
    )


def test_null_scenario_timescales_are_sane():
    """Null timescales: coalescence must fall mostly inside the spatial phase,
    which must span at least one coalescent time."""
    scen = scenarios.panmictic_null()
    N_total = float(np.exp(scen.log_N[0, 0])) * scen.grid.n_cells
    t_spatial = scen.time.t_spatial
    assert t_spatial > 2 * N_total, "spatial phase must span at least one coalescent time"

    mass = np.asarray(scen.truth_pairs(*scenarios.all_pairs(scen.cells)))
    n_spatial = scen.time.n_spatial_bins
    in_spatial = mass[:, :n_spatial].sum(axis=1)
    assert in_spatial.min() > 0.5, "most coalescence must happen inside the spatial phase"


def test_all_pairs_includes_self_pairs():
    scen = scenarios.panmictic_null(side=3)
    a, b = scenarios.all_pairs(scen.cells)
    assert len(a) == 9 * 10 // 2
    assert np.any(a == b), "self-pairs carry the heterozygosity constraint"


def test_null_scenario_has_a_large_flat_subspace():
    """Regression guard on the flat fraction of the null's 976 parameters (~71%).

    Requires float64: float32 Jacobian noise lifts zero singular values above the
    rank tolerance.
    """
    import jax.numpy as _jnp

    assert _jnp.zeros(1).dtype == _jnp.float64, "this measurement is meaningless in float32"

    scen = scenarios.panmictic_null()
    pa, pb = scenarios.all_pairs(scen.cells)
    predict = helpers.size_predictor(scen, pa, pb)

    A, _ = ident.whitened_jacobian(predict, scen.log_N)
    n_params = A.shape[1]
    rank = ident.effective_rank(A, rtol=1e-8)
    flat_fraction = (n_params - rank) / n_params
    assert n_params == 976
    assert 0.55 < flat_fraction < 0.85, f"flat fraction moved to {flat_fraction:.3f}"


def test_realistic_sized_problem_has_no_spectral_gap():
    """The numerical rank slides with the cutoff (no spectral gap).

    Unlike the small symmetric fixture in ``test_identifiability.py`` (exact null
    space), this justifies :func:`resolvable_directions` over a rank count.
    """
    scen = scenarios.panmictic_null()
    pa, pb = scenarios.all_pairs(scen.cells)
    A, _ = ident.whitened_jacobian(helpers.size_predictor(scen, pa, pb), scen.log_N)

    ranks = [ident.effective_rank(A, rtol=r) for r in (1e-4, 1e-8, 1e-14)]
    assert ranks == sorted(ranks)
    assert ranks[-1] - ranks[0] > 0.15 * A.shape[1], (
        f"ranks {ranks} look gapped; if a real spectral gap has appeared, the "
        "resolvable_directions framing may no longer be the right summary"
    )


def test_data_volume_determines_how_much_of_the_field_is_real():
    """At 1e4 loci per pair under a quarter of the field is resolved, and
    resolvable directions grow only logarithmically with loci."""
    scen = scenarios.panmictic_null()
    pa, pb = scenarios.all_pairs(scen.cells)
    A, _ = ident.whitened_jacobian(helpers.size_predictor(scen, pa, pb), scen.log_N)

    at_1e4 = ident.resolvable_directions(A, 1e4)
    at_1e8 = ident.resolvable_directions(A, 1e8)
    assert at_1e4 / A.shape[1] < 0.25, "more of the field is determined than expected"
    assert at_1e8 < 2 * at_1e4, "returns to sequencing depth should be logarithmic"


def test_expansion_front_is_not_commensurate_with_its_time_grid():
    """The front must not cross demes exactly on step boundaries.

    When it does, partial occupancies sit at the extremes of their range, the
    criterion is nearly piecewise constant in ``lambda`` and its minimum is a
    needle. A property of the benchmark, not of the method.
    """
    import numpy as np

    from ancestry_flow.params.colonization import LOG_PI_FLOOR

    scen = scenarios.expansion_front(kernel_dispersal=True, colonization_model=True)
    lp = np.asarray(scen.log_pi)
    partial = (lp > LOG_PI_FLOOR) & (lp < 0.0)
    frac = np.exp(lp[partial])

    assert partial.sum() == scen.grid.n_cells - 1, "one crossing step per non-origin deme"
    assert 0.2 < np.median(frac) < 0.8, (
        f"partial occupancies cluster at {np.median(frac):.3f}; the front is "
        "commensurate with the step grid and the criterion will be near-degenerate"
    )
    assert frac.max() - frac.min() > 0.4, "crossings should spread across the step"


# ---------------------------------------------------------------------------
# scenario 2: no colonisation, structure in the migration surface
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("link", ["log", "linear"])
def test_migration_surface_has_no_occupancy(link):
    scen = scenarios.migration_surface(link=link, dt_max=125.0)
    assert scen.log_pi is None, "no colonisation means occupied throughout"
    assert scen.colonization is None
    # all the structure is in dispersal, none in size
    N = np.exp(np.asarray(scen.log_N))
    assert N.max() / N.min() == pytest.approx(1.0, abs=1e-9)
    assert np.asarray(scen.log_D).std() > 0, "the migration surface must vary"


@pytest.mark.parametrize("link", ["log", "linear"])
def test_migration_surface_is_exactly_representable(link):
    """The truth scores zero criterion (to 1e-11) for the migration-surface model."""
    from ancestry_flow.fit.pipeline import FitSpec, initial_theta, make_objective
    from ancestry_flow.params.time_basis import bin_resolution

    scen = scenarios.migration_surface(link=link, dt_max=125.0)
    pa, pb = scenarios.all_pairs(scen.cells)
    spec = FitSpec(scenario=scen, basis=bin_resolution(scen.time), pairs=(pa, pb),
                   colonization=None, fit_dispersal=True,
                   dispersal=scen.dispersal, use_sparse=False, kernel_scale=-1.0,
                   conductance_covariates=scen.conductance_covariates)
    theta = initial_theta(spec, jax.random.PRNGKey(0))
    assert sorted(theta) == ["cov_beta", "migration_rate"], "two parameters, no lambda"

    obs = jnp.asarray(scen.truth_pairs(pa, pb))
    at_truth = {"cov_beta": jnp.asarray([scen.true_cov_beta]),
                "migration_rate": jnp.asarray(scen.true_log_rate)}
    assert abs(float(make_objective(spec, obs)(at_truth).total)) < 1e-11


# ---------------------------------------------------------------------------
# scenario 4: expansion front over a migration grid
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def s4():
    # side 6 rather than 10 so the test costs seconds; the properties asserted
    # below are structural and do not depend on the grid size.
    return scenarios.expansion_migration_grid(side=6, dt=200.0)


def test_expansion_migration_grid_leaves_almost_nothing_for_the_panmictic_phase(s4):
    """Under 2% of any pair's mass survives into the panmictic phase.

    An equilibrium migration grid has a slowly decaying tail (coalescence
    timescale ~2KN); a colonisation front removes it by funnelling lineages into
    the origin deme, whose decay rate does not scale with K.
    """
    pa, pb = scenarios.all_pairs(s4.cells)
    obs = np.asarray(s4.truth_pairs(pa, pb))
    np.testing.assert_allclose(obs.sum(axis=1), 1.0, atol=1e-10)
    anc = obs[:, s4.time.n_spatial_bins :].sum(axis=1)
    assert anc.max() < 0.02, f"worst pair leaves {anc.max():.3f} to the panmictic phase"


def test_expansion_migration_grid_occupancy_is_exact(s4):
    """A deme that does not exist holds no lineages.

    At most one partial cell per deme (the step containing its arrival). The
    floor is exp(-700), so "zero" is tested against 1e-100, not 0.
    """
    pi = np.exp(np.asarray(s4.log_pi))
    interior = (pi > 1e-100) & (pi < 1 - 1e-12)
    assert interior.sum() <= s4.grid.n_cells, (
        f"{int(interior.sum())} partial occupancies for {s4.grid.n_cells} demes"
    )
    assert pi.min() < 1e-100, "no deme is ever exactly empty"


def test_expansion_migration_grid_is_exactly_representable(s4):
    """Colonisation plus free per-edge migration contains the truth (zero
    criterion, finite gradient there)."""
    from ancestry_flow.fit.pipeline import FitSpec, make_objective, make_predictor
    from ancestry_flow.params.time_basis import bin_resolution

    pa, pb = scenarios.all_pairs(s4.cells)
    spec = FitSpec(scenario=s4, basis=bin_resolution(s4.time), pairs=(pa, pb),
                   colonization=s4.colonization, edge_migration=s4.edge_migration)
    # Observations must come from the discretisation the fit uses: this spec is
    # sub-stepped, while `truth_pairs` solves on the standard grid.
    assert spec.substep_on, "this scenario should qualify for sub-stepping"
    obs = jnp.asarray(make_predictor(spec)(
        {"lam": jnp.asarray(s4.true_lambda),
         "log_two_Nm": jnp.asarray(s4.true_log_two_Nm)}))
    obj = make_objective(spec, obs)
    truth = {"lam": jnp.asarray(s4.true_lambda),
             "log_two_Nm": jnp.asarray(s4.true_log_two_Nm)}
    assert float(obj(truth).total) < 1e-9

    g = jax.grad(lambda th: obj(th).total)(truth)
    for k, v in g.items():
        assert np.isfinite(np.asarray(v)).all(), f"non-finite gradient in {k}"


def test_expansion_migration_grid_migration_is_conservative(s4):
    """``N_i m_ij = N_j m_ji`` (equal migrants each way).

    With ``N_i m_ij = exp(s_ij) / 2`` this is ``s_ij == s_ji``; checked on both
    the parameter and the realised rates.
    """
    em = s4.edge_migration
    idx, moves = em.stencil.idx, em.moves()
    s_ij = np.asarray(s4.true_log_two_Nm)
    log_N = np.log(np.tile(s4.true_Ne, (s4.time.n_steps + 1, 1)))
    m = np.asarray(em.rates(s_ij, log_N))[0]        # rates at step 0
    N = s4.true_Ne
    for i in range(s4.grid.n_cells):
        for a in range(idx.shape[1]):
            if not moves[i, a]:
                continue
            j = int(idx[i, a])
            # masked: padded stencil slots carry index 0, so without `moves` they
            # would all match cell 0.
            back = (idx[j] == i) & moves[j]
            assert back.sum() == 1
            np.testing.assert_allclose(s_ij[i, a], s_ij[j][back][0], rtol=1e-12)
            np.testing.assert_allclose(N[i] * m[i, a], N[j] * m[j][back][0], rtol=1e-12)


def test_expansion_migration_grid_front_finishes_before_the_present(s4):
    """Every deme is founded well before the present (otherwise the last-founded
    deme exists for no time and its pairs push mass into the panmictic phase)."""
    a = np.asarray(s4.arrival)
    assert a.min() > 0.0
    assert a.min() >= 0.5 * s4.t_settled
