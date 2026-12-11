"""k-species stacked-grid model: structure, k=1 reduction, containment,
introgression window gating, extinction, loud failures.

Covers the stacked-graph construction and the duck-typed parameterisations in
params/species.py."""

from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ancestry_flow.bench import scenarios
from ancestry_flow.fit.pipeline import FitSpec, make_objective, make_predictor
from ancestry_flow.grid import toy
from ancestry_flow.model import samples as sm
from ancestry_flow.model.time_grid import build_time_grid, geometric_bin_edges
from ancestry_flow.params.colonization import LOG_PI_FLOOR, ColonizationRate
from ancestry_flow.params.edge_migration import EdgeMigration, _directed_edges
from ancestry_flow.params.species import (
    CLOSED, MultiColonization, SpeciesEdgeMigration,
)
from ancestry_flow.params.time_basis import bin_resolution

T_SPATIAL = 400_000.0
W_LO, W_HI = 100_000.0, 200_000.0     # contact window (backward gens)
T_EXT = 50_000.0                       # archaic extinct more recently


def probe_time():
    bins = geometric_bin_edges(T_SPATIAL, 10, T_SPATIAL * 10, 3,
                               t_first=T_SPATIAL / 400)
    bins = np.union1d(bins, [W_LO, W_HI, T_EXT])
    return build_time_grid(bin_edges=bins, t_spatial=T_SPATIAL,
                           generation_time=1.0, dt_max=4_000.0,
                           anc_steps_per_bin=4)


def two_species_scenario(ancient_archaic=True):
    """Modern species (0) + archaic species (1) on a 1x3 base grid; archaic
    extinct at T_EXT; one forward archaic->modern window [W_LO, W_HI]."""
    time = probe_time()
    deep_edges = [t for t in time.edges[:-1] if t >= W_LO]
    t_anc = float(deep_edges[1])
    # demes 1 and 2 of the archaic layer are founded before t_anc (deme 0 is
    # not -- the sampled-deme-exists guard fires there, which is correct)
    anc = [(1, [1, 2], [t_anc, t_anc])] if ancient_archaic else None
    return scenarios.species_grid(
        rows=1, cols=3,
        species=[dict(origin=0, t_cross=300_000.0, Ne=1_000.0, two_Nm=2.0),
                 dict(origin=2, t_cross=350_000.0, Ne=800.0, two_Nm=1.0,
                      extinction=T_EXT)],
        contact_windows=[(1, 0, W_LO, W_HI, 0.5)],
        t_spatial=T_SPATIAL, dt=4_000.0, n_spatial_bins=10, n_anc_bins=3,
        ancient=anc)


def spec_for(scen):
    pa, pb = scenarios.all_pairs(scen.cells)
    return FitSpec(scenario=scen, basis=bin_resolution(scen.time),
                   pairs=(pa, pb), colonization=scen.colonization,
                   monotone=None,
                   edge_migration=scen.edge_migration, substep=False)


def truth_theta(scen):
    theta = {"lam": scen.true_lambda,
             "log_two_Nm": jnp.asarray(scen.true_log_two_Nm)}
    if scen.true_beta is not None:
        theta["beta"] = scen.true_beta
    return theta


# ------------------------------------------------------------- structure ----
def test_stack_species_structure():
    base = toy.rect_grid(2, 3)
    K = base.n_cells
    for k in (2, 3):
        g = toy.stack_species(base, k)
        assert g.n_cells == k * K
        assert np.array_equal(g.coords, np.tile(base.coords, (k, 1)))
        for s in range(k):
            for d in range(K):
                nb = g.neighbours[s * K + d]
                within = [s * K + j for j in base.neighbours[d]]
                inter = [s2 * K + d for s2 in range(k) if s2 != s]
                assert nb == sorted(within + inter)
        st = g.stencil()          # would raise if adjacency asymmetric
        max_deg = max(len(n) for n in base.neighbours)
        assert st.width == 1 + max_deg + (k - 1)
        assert np.array_equal(
            g.distance[:K, K:2 * K] if k >= 2 else base.distance,
            base.distance)
    assert toy.species_of(np.array([0, K, 2 * K + 1]), K).tolist() == [0, 1, 2]
    assert toy.deme_of(np.array([0, K + 2]), K).tolist() == [0, 2]


# ---------------------------------------------------------- k=1 reduction ----
def test_k1_reduces_exactly():
    base = toy.rect_grid(1, 3)
    time = probe_time()
    sem = SpeciesEdgeMigration.build(base, 1, time, windows=())
    em = EdgeMigration.build(base)
    rng = np.random.default_rng(0)
    flat = jnp.asarray(rng.normal(np.log(2.0), 0.5, sem.n_params()))
    field = np.zeros(np.asarray(em.moves()).shape)
    idx = np.asarray(em.stencil.idx)
    moves = np.asarray(em.moves())
    slot = {(i, int(idx[i, a])): (i, a)
            for i in range(moves.shape[0]) for a in range(moves.shape[1])
            if moves[i, a]}
    for p, (i, j) in enumerate(_directed_edges(em)):
        field[slot[(i, j)]] = float(flat[p])
    log_N = jnp.full((time.n_steps + 1, 3), np.log(1_000.0))
    np.testing.assert_array_equal(
        np.asarray(sem.to_log_D(flat, jnp.asarray(time.dt), log_N)),
        np.asarray(em.to_log_D(jnp.asarray(field), jnp.asarray(time.dt),
                               log_N)))

    col = ColonizationRate.build(base, time, bin_resolution(time), origin=0)
    mc = MultiColonization((col,), (None,))
    lam = jnp.asarray(col.front_params(0.001, 200_000.0))
    np.testing.assert_array_equal(
        np.asarray(mc.log_pi(lam[None, :])),
        np.asarray(col.log_pi(lam)))
    np.testing.assert_array_equal(
        np.asarray(mc.front_arrival(lam[None, :])),
        np.asarray(col.front_arrival(lam)))


# ----------------------------------------------------------- window gating ----
def test_window_gating():
    scen = two_species_scenario()
    sem = scen.edge_migration
    theta = jnp.asarray(scen.true_log_two_Nm)
    _, win = sem.split(theta)
    K = 3
    active_epochs = [e for e in range(len(sem._slices))
                     if sem._active[e, 0]]
    closed_epochs = [e for e in range(len(sem._slices))
                     if not sem._active[e, 0]]
    assert active_epochs and closed_epochs
    for e in active_epochs:
        x = np.asarray(sem.expand(theta, e))
        assert np.allclose(x[sem._win_rows[0], sem._win_cols[0]],
                           float(win[0]))
    for e in closed_epochs:
        x = np.asarray(sem.expand(theta, e))
        assert np.allclose(x[sem._inter_rows, sem._inter_cols], CLOSED)
    # only the window's epochs move the migration field
    theta_closed = theta.at[-1].set(CLOSED)
    d_open = np.asarray(sem.to_log_D(theta, jnp.asarray(scen.time.dt),
                                     scen.log_N))
    d_closed = np.asarray(sem.to_log_D(theta_closed,
                                       jnp.asarray(scen.time.dt),
                                       scen.log_N))
    steps_active = np.zeros(scen.time.n_steps, dtype=bool)
    for e in active_epochs:
        steps_active[sem._slices[e]] = True
    np.testing.assert_array_equal(d_open[~steps_active],
                                  d_closed[~steps_active])
    assert not np.allclose(d_open[steps_active], d_closed[steps_active])


# ------------------------------------------------------------- containment ----
def test_containment_and_gradients():
    scen = two_species_scenario()
    spec = spec_for(scen)
    theta = truth_theta(scen)
    obs = make_predictor(spec)(theta)
    assert np.all(np.isfinite(np.asarray(obs)))
    assert np.allclose(np.asarray(obs).sum(axis=1), 1.0)
    obj = make_objective(spec, obs)
    assert abs(float(obj(theta).total)) < 1e-9
    g = jax.grad(lambda th: obj(th).total)(theta)
    assert np.all(np.isfinite(np.asarray(g["lam"])))
    assert np.all(np.isfinite(np.asarray(g["log_two_Nm"])))
    # the introgression rate has a live gradient somewhere on the surface
    probe = dict(theta)
    probe["log_two_Nm"] = theta["log_two_Nm"].at[-1].add(0.5)
    assert float(obj(probe).total) > 0.0


# --------------------------------------------------------------- extinction ----
def test_extinction_empties_the_archaic_layer():
    scen = two_species_scenario()
    K = 3
    lp = np.asarray(scen.log_pi)
    idx = int(np.flatnonzero(np.isclose(scen.time.edges, T_EXT))[0])
    assert np.all(lp[:idx, K:] <= LOG_PI_FLOOR + 1.0)
    assert np.any(lp[idx:, K:] > -1.0)
    # no lineage mass sits in the archaic layer at the present
    stencil, log_D = scen.sparse_field()
    V = sm.lineage_locations(scen.log_N, log_D, scen.cells, stencil=stencil,
                             log_pi=scen.log_pi)
    slot0 = int(np.searchsorted(scen.cells.sampled_steps, 0))
    present = np.asarray(V)[:, slot0, K:]
    assert float(np.abs(present).sum()) < 1e-12


# ------------------------------------------------------- extinction floor ----
def test_extinction_floor_kwarg_values():
    scen = two_species_scenario()
    mc = scen.colonization
    lam, beta = scen.true_lambda, scen.true_beta
    K = 3
    idx = int(np.flatnonzero(np.isclose(scen.time.edges, T_EXT))[0])
    lp_hard = np.asarray(mc.log_pi(lam, beta))
    assert np.all(lp_hard[:idx, K:] == LOG_PI_FLOOR)
    lp_soft = np.asarray(mc.log_pi(lam, beta, floor=jnp.log(1e-3)))
    assert np.allclose(lp_soft[:idx, K:], np.log(1e-3))
    np.testing.assert_array_equal(lp_hard[idx:], lp_soft[idx:])
    np.testing.assert_array_equal(
        np.asarray(mc.log_pi(lam, beta, floor=None)), lp_hard)


def test_anneal_extinction_floor_through_pipeline():
    """The annealed `occupancy_floor` reaches the occupancy call only when
    `anneal_extinction_floor` is set. (Predictions at truth are floor-invariant,
    so the call is spied on directly.)"""
    import dataclasses

    scen = two_species_scenario()
    mc = scen.colonization
    seen = []

    class Spy:
        front = True

        def log_pi(self, lam, beta=None, *, floor=None):
            seen.append(floor)
            return mc.log_pi(lam, beta, floor=floor)

        def front_arrival(self, lam, beta=None):
            return mc.front_arrival(lam, beta)

    spec_off = dataclasses.replace(spec_for(scen), colonization=Spy())
    theta = truth_theta(scen)
    make_predictor(spec_off)(theta, 1e-3)
    assert seen and all(f is None for f in seen)
    seen.clear()
    spec_on = dataclasses.replace(spec_off, anneal_extinction_floor=True)
    make_predictor(spec_on)(theta, 1e-3)
    # inside jit the floor arrives as a tracer; the exact numeric behaviour
    # is pinned by test_extinction_floor_kwarg_values above
    assert seen and all(f is not None for f in seen)


# ------------------------------------------------------------ loud failures ----
def test_substep_raises_loudly():
    scen = two_species_scenario()
    sem = scen.edge_migration
    bad_dt = jnp.asarray(np.full(scen.time.n_steps + 4, 100.0))
    with pytest.raises(NotImplementedError, match="substep=False"):
        sem.to_log_D(jnp.asarray(scen.true_log_two_Nm), bad_dt, scen.log_N)


def test_lam_shape_is_validated():
    scen = two_species_scenario()
    with pytest.raises(ValueError, match="hand-roll"):
        scen.colonization.log_pi(jnp.zeros(2))


def test_builder_validations():
    common = dict(rows=1, cols=3, t_spatial=T_SPATIAL, dt=4_000.0,
                  n_spatial_bins=10, n_anc_bins=3)
    sp = [dict(origin=0, t_cross=300_000.0, Ne=1_000.0, two_Nm=2.0),
          dict(origin=2, t_cross=350_000.0, Ne=800.0, two_Nm=1.0,
               extinction=T_EXT)]
    with pytest.raises(ValueError, match="extant"):
        scenarios.species_grid(species=sp,
                               contact_windows=[(1, 0, 10_000.0, 30_000.0,
                                                 0.5)], **common)
    shallow_edge = float(next(t for t in probe_time().edges[1:]
                              if t < T_EXT))
    with pytest.raises(ValueError, match="postdates"):
        scenarios.species_grid(species=sp,
                               contact_windows=[(1, 0, W_LO, W_HI, 0.5)],
                               ancient=[(1, [0], [shallow_edge])], **common)


# ------------------------------------------------------------------ msprime ----
@pytest.mark.slow
@pytest.mark.parametrize("pair", [(0, 0), (0, 1)])
def test_msprime_cross_check_no_fronts(pair):
    """Two always-occupied species layers (no fronts), one introgression
    window, archaic extinction near the present -- against msprime via
    demography_from_fields, whose migration events come straight from our
    occupancy-gated backward matrices. Thresholds follow
    test_recursion_binned.py::test_binned_distribution_matches_msprime."""
    from ancestry_flow.bench import to_msprime
    from ancestry_flow.model import ancestral
    from ancestry_flow.model.recursion_binned import binned_coalescence
    from ancestry_flow.model.transition import (
        ancestral_weight, backward_matrix_dense, sparse_to_dense_D,
    )

    n_rep = 60_000
    base = toy.rect_grid(1, 2)
    t_sp, w_lo, w_hi, t_ext = 8_000.0, 2_000.0, 4_000.0, 1_000.0
    bins = np.union1d(
        geometric_bin_edges(t_sp, 8, t_sp * 50, 3, t_first=100.0),
        [t_ext, w_lo, w_hi])
    time = build_time_grid(bin_edges=bins, t_spatial=t_sp,
                           generation_time=1.0, dt_max=50.0,
                           anc_steps_per_bin=5)
    sem = SpeciesEdgeMigration.build(base, 2, time, [(1, 0, w_lo, w_hi)])
    theta = jnp.asarray(np.concatenate(
        [np.full(2 * sem._n_dir, np.log(1.0)), [np.log(0.8)]]))
    T = time.n_steps
    log_N = jnp.full((T + 1, 4), np.log(200.0))
    lp = np.zeros((T + 1, 4))
    idx = int(np.flatnonzero(np.isclose(time.edges, t_ext))[0])
    lp[:idx, 2:] = LOG_PI_FLOOR
    log_pi = jnp.asarray(lp)
    log_N_anc = jnp.full(time.n_anc_steps, np.log(800.0))

    log_D_sp = sem.to_log_D(theta, jnp.asarray(time.dt), log_N)
    stencil = sem.stencil
    W0, _ = binned_coalescence(
        log_N, log_D_sp, jnp.asarray(time.dt),
        ancestral.ancestral_bin_mass(log_N_anc, time),
        jnp.asarray(time.bin_indicator()), stencil=stencil, log_pi=log_pi)
    a, b = pair
    pred = np.asarray(W0)[:, a, b]

    dense = jnp.stack([sparse_to_dense_D(log_D_sp[t], stencil)
                       for t in range(T)])
    aw = ancestral_weight(log_N[1:], log_pi[1:])
    M = np.asarray(jnp.stack([backward_matrix_dense(aw[t], dense[t])
                              for t in range(T)]))
    dem = to_msprime.demography_from_fields(log_N, M, time, log_N_anc)
    times = to_msprime.pairwise_coalescence_times(dem, f"p{a}", f"p{b}",
                                                  n_rep, seed=17)
    obs = to_msprime.binned_from_times(times, time)

    l1 = np.abs(obs - pred).sum()
    floor = np.sqrt(2 / np.pi) * np.sqrt(pred * (1 - pred) / n_rep).sum()
    assert l1 < 3 * floor, f"L1 {l1:.5f} vs noise floor {floor:.5f}"


# ----------------------------------------------------------------- recovery ----
@pytest.mark.slow
def test_introgression_rate_is_recovered():
    """Fit fronts + all rates jointly from multinomial observations; ask for
    the introgression rate's basin. The archaic ancient samples carry the
    signal."""
    from ancestry_flow.fit.optimize import fit_lbfgs

    scen = two_species_scenario()
    spec = spec_for(scen)
    theta_true = truth_theta(scen)
    exact = np.asarray(make_predictor(spec)(theta_true))
    rng = np.random.default_rng(3)
    obs = jnp.asarray(np.stack([rng.multinomial(3_000, p) / 3_000
                                for p in exact]))
    obj = make_objective(spec, obs)
    floor = float(obj(theta_true).total)
    n = scen.edge_migration.n_params()
    lo = {"lam": np.full((2, 2), -np.inf),
          "log_two_Nm": np.full(n, -np.inf)}
    hi = {"lam": np.full((2, 2), np.inf),
          "log_two_Nm": np.full(n, np.log(100.0))}
    # The criterion has local optima in the front start times, so start from a
    # grid of start times (as fraction of t_spatial, not at the truth; true
    # fractions 0.75 and 0.875) and keep the best fit.
    best, best_c = None, np.inf
    for f0, f1 in itertools.product((0.5, 0.7, 0.9), repeat=2):
        lam = np.array(scen.true_lambda, dtype=float)
        lam[:, 0] -= 0.075
        lam[0, 1], lam[1, 1] = np.log(f0), np.log(f1)
        start = {"lam": jnp.asarray(lam),
                 "log_two_Nm": scen.edge_migration.zero_rates(2.0)}
        r = fit_lbfgs(obj, start, max_iter=2_000, bounds=(lo, hi)).params
        c = float(obj(r).total)
        if c < best_c:
            best, best_c = r, c
    assert best_c <= floor * 1.1
    est_rate = float(np.exp(np.asarray(best["log_two_Nm"])[-1]))
    assert 0.1 < est_rate < 2.5, \
        f"introgression 2Nm estimate {est_rate} (truth 0.5)"
