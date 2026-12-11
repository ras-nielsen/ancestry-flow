"""The Hodge split of a migration field, and the two restricted models.

A field of directed log-rates decomposes orthogonally into a symmetric
conductance per edge, a potential (gradient) part, and circulations round
cycles. Present-day pairwise coalescence times carry almost no information
about the circulation (none on a 2x2), so the split lets a fit be reported by
what the data can resolve, and optionally restricted to it.

The restricted models are opt-in; the unrestricted parameterisation is the
default (guarded below).
"""

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from ancestry_flow.bench import scenarios
from ancestry_flow.fit.pipeline import FitSpec
from ancestry_flow.grid import toy
from ancestry_flow.params.edge_migration import (
    ConservativeEdgeMigration, EdgeMigration, ReversibleEdgeMigration,
    hodge_basis, undirected_edges,
)
from ancestry_flow.params.time_basis import bin_resolution

SIDES = [2, 3, 4]


def _pieces(side):
    em = EdgeMigration.build(toy.lattice(side))
    return em, hodge_basis(em), np.asarray(em.moves())


@pytest.mark.parametrize("side", SIDES)
def test_hodge_blocks_partition_the_field(side):
    """Dimensions sum to 2E and the curl block is the graph's cycle rank."""
    em, h, _ = _pieces(side)
    V, E = em.n_cells, len(h.undirected)
    assert h.symmetric.shape[1] == E
    assert h.gradient.shape[1] == V - 1
    assert h.curl.shape[1] == E - V + 1, "curl dimension must be the cycle rank"
    M = np.concatenate([h.symmetric, h.gradient, h.curl], axis=1)
    assert M.shape[1] == 2 * E == int(em.moves().sum())
    # mutually orthogonal; norms are 1/sqrt(2) because the columns are
    # interpretable functionals, (x_uv +/- x_vu)/2, not unit vectors
    G = M.T @ M
    np.testing.assert_allclose(G, np.diag(np.diag(G)), atol=1e-12)


@pytest.mark.parametrize("side", SIDES)
def test_reversible_spans_exactly_the_identified_subspace(side):
    """The reversible model drops the circulation and nothing else.

    Symmetric log-rates would also remove the potential, which the data do
    constrain; reversibility (Kolmogorov: equal rate products round every cycle)
    is the weaker, correct restriction.
    """
    em, h, moves = _pieces(side)
    rev = ReversibleEdgeMigration(em)
    V, E = em.n_cells, len(h.undirected)
    assert rev.n_params() == E + V - 1

    J = np.asarray(jax.jacobian(
        lambda t: rev.expand(t)[jnp.asarray(moves)])(jnp.zeros(rev.n_params())))
    assert np.linalg.matrix_rank(J, tol=1e-9) == rev.n_params()
    span = np.linalg.qr(J)[0]
    curl = np.linalg.qr(h.curl)[0]
    assert np.linalg.norm(curl.T @ span) < 1e-9, "reversible field has circulation"
    identified = np.linalg.qr(np.concatenate([h.symmetric, h.gradient], axis=1))[0]
    covered = np.linalg.norm(identified.T @ span, "fro") ** 2 / rev.n_params()
    assert covered == pytest.approx(1.0, abs=1e-9), "does not cover sym + gradient"


@pytest.mark.parametrize("side", SIDES)
def test_conservative_is_strictly_smaller_than_reversible(side):
    """Symmetric rates are a special case of zero circulation, not the same thing."""
    em, h, moves = _pieces(side)
    con, rev = ConservativeEdgeMigration(em), ReversibleEdgeMigration(em)
    assert con.n_params() == len(h.undirected) < rev.n_params()
    J = np.asarray(jax.jacobian(
        lambda t: con.expand(t)[jnp.asarray(moves)])(jnp.zeros(con.n_params())))
    span = np.linalg.qr(J)[0]
    # no circulation, and also no potential
    assert np.linalg.norm(np.linalg.qr(h.curl)[0].T @ span) < 1e-9
    assert np.linalg.norm(np.linalg.qr(h.gradient)[0].T @ span) < 1e-9


def test_a_reversible_field_is_directional():
    """Zero circulation does not mean equal rates both ways (unlike the
    conservative model, the potential is kept)."""
    em = EdgeMigration.build(toy.lattice(3))
    rev = ReversibleEdgeMigration(em)
    rng = np.random.default_rng(0)
    x = np.asarray(rev.expand(jnp.asarray(rng.normal(size=rev.n_params()))))
    moves, idx = np.asarray(em.moves()), np.asarray(em.stencil.idx)
    pairs = [((i, int(idx[i, a])), x[i, a]) for i in range(moves.shape[0])
             for a in range(moves.shape[1]) if moves[i, a]]
    lookup = dict(pairs)
    asym = max(abs(lookup[(i, j)] - lookup[(j, i)]) for (i, j), _ in pairs)
    assert asym > 0.1, "a reversible field should still be directional"


def test_the_unrestricted_parameterisation_is_the_default():
    """Guard: the restricted models must stay opt-in.

    They impose assumptions (conservative migration, or no circulation), and with
    ancient samples the circulation can become well identified.
    """
    scen = scenarios.migration_grid(side=3, t_spatial=400_000.0, dt=4000.0,
                                    n_spatial_bins=8, n_anc_bins=3,
                                    Ne_choices=(10_000.0,), two_Nm=2.0,
                                    barrier_at=-1.0)
    assert type(scen.edge_migration) is EdgeMigration
    pa, pb = scenarios.all_pairs(scen.cells)
    spec = FitSpec(scenario=scen, basis=bin_resolution(scen.time), pairs=(pa, pb),
                   colonization=None, monotone=None,
                   edge_migration=scen.edge_migration)
    assert type(spec.edge_migration) is EdgeMigration
    E = len(undirected_edges(scen.edge_migration))
    assert scen.edge_migration.n_params() == 2 * E, (
        "the default fit must estimate every directed rate, circulation included")


def test_report_flags_the_circulation_on_a_2x2():
    """End to end: the reporting layer must refuse to quote the unidentified part."""
    from ancestry_flow.fit.pipeline import make_predictor
    from ancestry_flow.fit.uncertainty import godambe, report

    scen = scenarios.migration_grid(side=2, t_spatial=600_000.0, dt=4000.0,
                                    n_spatial_bins=8, n_anc_bins=3,
                                    Ne_choices=(10_000.0,), two_Nm=2.0,
                                    barrier_at=-1.0)
    pa, pb = scenarios.all_pairs(scen.cells)
    spec = FitSpec(scenario=scen, basis=bin_resolution(scen.time), pairs=(pa, pb),
                   colonization=None, monotone=None,
                   edge_migration=scen.edge_migration)
    predict = make_predictor(spec)
    theta = {"log_two_Nm": jnp.asarray(scen.true_log_two_Nm)}
    P = np.asarray(predict(theta))
    rng = np.random.default_rng(0)
    counts = np.stack([np.stack([rng.multinomial(300, p) for p in P])
                       for _ in range(25)]).astype(float)
    free = np.asarray(scen.edge_migration.moves()).reshape(-1)
    sand = godambe(predict, theta, counts, free)
    h = hodge_basis(scen.edge_migration)
    rows = {r["block"]: r for r in report(theta, sand,
                                          {"conservative": h.symmetric,
                                           "potential": h.gradient,
                                           "circulation": h.curl})}
    assert not rows["circulation"]["identified"]
    assert rows["circulation"]["hi"] == np.inf
    assert rows["conservative"]["identified"]
    assert rows["conservative"]["lo"] < np.log(2.0) < rows["conservative"]["hi"]


@pytest.mark.parametrize("model", ["reversible", "conservative"])
def test_the_restricted_models_fit_end_to_end(model):
    """The restricted models duck-type EdgeMigration through the whole pipeline.

    Checks that `to_log_D` accepts the reduced vector, and that `_release` copes
    with a parameter array whose shape differs from the (K, s) `moves()` mask.
    """
    from ancestry_flow.fit.optimize import fit_lbfgs
    from ancestry_flow.fit.pipeline import make_objective, make_predictor

    scen = scenarios.migration_grid(side=3, t_spatial=400_000.0, dt=8000.0,
                                    n_spatial_bins=8, n_anc_bins=3,
                                    Ne_choices=(10_000.0,), two_Nm=2.0,
                                    barrier_at=-1.0)
    em = scen.edge_migration
    full_spec = FitSpec(scenario=scen, basis=bin_resolution(scen.time),
                        pairs=scenarios.all_pairs(scen.cells),
                        colonization=None, monotone=None,
                        edge_migration=em)
    obs = jnp.asarray(make_predictor(full_spec)(
        {"log_two_Nm": jnp.asarray(scen.true_log_two_Nm)}))

    mig = (ReversibleEdgeMigration(em) if model == "reversible"
           else ConservativeEdgeMigration(em))
    spec = FitSpec(scenario=scen, basis=bin_resolution(scen.time),
                   pairs=scenarios.all_pairs(scen.cells), colonization=None,
                   monotone=None, edge_migration=mig)
    n = mig.n_params()
    obj = make_objective(spec, obs)
    start = {"log_two_Nm": mig.zero_rates(1.0)}
    assert np.shape(start["log_two_Nm"]) == (n,)
    assert np.isfinite(float(obj(start).total))

    res = fit_lbfgs(obj, start, max_iter=200,
                    bounds=({"log_two_Nm": np.full((n,), -np.inf)},
                            {"log_two_Nm": np.full((n,), np.log(100.0))}))
    end = float(obj(res.params).total)
    assert end < float(obj(start).total), "the restricted fit did not descend"
    # the truth is uniform, hence inside both restricted families, so a
    # converged fit should get close to it
    rates = np.exp(np.asarray(mig.expand(res.params["log_two_Nm"]))[
        np.asarray(em.moves())])
    assert 1.0 < float(np.median(rates)) < 4.0, f"median 2Nm {np.median(rates)}"
