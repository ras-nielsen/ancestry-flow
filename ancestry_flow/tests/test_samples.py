"""Tests for sample cells, ancient samples and serial sampling."""

import jax.numpy as jnp
import numpy as np
import pytest

import helpers
from ancestry_flow.bench import to_msprime
from ancestry_flow.model import samples as sm
from ancestry_flow.model.recursion_binned import binned_coalescence


def _predict(model, cells, pair_a, pair_b, sparse=False):
    kw = {}
    if sparse:
        st, log_D = model.sparse()
        kw["stencil"] = st
    else:
        log_D = model.log_D

    tap = sm.column_tap(cells, model.time.n_bins)
    W0, U = binned_coalescence(
        model.log_N, log_D, model.dt, model.bin_mass_anc(), model.bin_indicator(), tap=tap, **kw
    )
    V = sm.lineage_locations(model.log_N, log_D, cells, **kw)
    a, b = sm.canonicalise_pairs(cells, pair_a, pair_b)
    return np.asarray(W0), np.asarray(U), np.asarray(V), np.asarray(sm.predict_pairs(U, V, cells, a, b))


# ---------------------------------------------------------------------------
# structure
# ---------------------------------------------------------------------------


def test_sample_cells_reject_duplicates_and_out_of_range():
    with pytest.raises(ValueError, match="distinct"):
        sm.SampleCells(np.array([1, 1]), np.array([0, 0]), n_pixels=4, n_steps=10)
    with pytest.raises(ValueError, match="inside the spatial phase"):
        sm.SampleCells(np.array([1]), np.array([10]), n_pixels=4, n_steps=10)
    with pytest.raises(ValueError, match="pixels out of range"):
        sm.SampleCells(np.array([9]), np.array([0]), n_pixels=4, n_steps=10)


def test_from_samples_groups_duplicates():
    cells, inverse = sm.SampleCells.from_samples(
        pixel=[3, 1, 3, 1], step=[0, 0, 0, 5], n_pixels=8, n_steps=20
    )
    assert cells.n_cells == 3
    assert inverse[0] == inverse[2], "same pixel and step must share a cell"
    assert inverse[1] != inverse[3]


def test_lineage_distributions_are_normalised_after_birth():
    """``V`` must be a probability distribution from a cell's own step onward, and
    identically zero before it -- the lineage does not exist yet."""
    model = helpers.lattice_model(side=3, n_steps=40, dt=100.0)
    cells = sm.SampleCells(
        pixel=np.array([0, 4, 8]), step=np.array([0, 10, 25]), n_pixels=9, n_steps=40
    )
    V = np.asarray(sm.lineage_locations(model.log_N, model.log_D, cells))
    steps = cells.sampled_steps
    for c in range(cells.n_cells):
        for s, t in enumerate(steps):
            total = V[c, s].sum()
            if t < cells.step[c]:
                assert total == 0.0, f"cell {c} exists at step {t} before it was sampled"
            else:
                assert total == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# consistency with the contemporaneous pair state
# ---------------------------------------------------------------------------


def test_contemporaneous_pairs_reproduce_the_stage_two_answer_exactly():
    """With ``step_a == step_b`` the forward scan is a no-op and the prediction
    must equal the pair state exactly."""
    model = helpers.lattice_model(side=3, n_steps=40, dt=100.0)
    pix = np.array([0, 2, 4, 8])
    cells = sm.SampleCells(pixel=pix, step=np.zeros(4, int), n_pixels=9, n_steps=40)
    pa = np.array([0, 0, 1, 2, 3])
    pb = np.array([1, 3, 2, 3, 3])

    W0, U, V, pred = _predict(model, cells, pa, pb)
    for p, (ia, ib) in enumerate(zip(pa, pb)):
        want = W0[:, pix[ia], pix[ib]]
        np.testing.assert_allclose(pred[p], want, atol=1e-14)


def test_predictions_are_distributions():
    model = helpers.lattice_model(side=3, n_steps=40, dt=100.0)
    cells = sm.SampleCells(
        pixel=np.array([0, 4, 8, 2]), step=np.array([0, 0, 12, 25]), n_pixels=9, n_steps=40
    )
    _, _, _, pred = _predict(model, cells, [0, 0, 1, 2], [1, 2, 3, 3])
    np.testing.assert_allclose(pred.sum(axis=1), 1.0, atol=1e-12)
    assert pred.min() >= -1e-15


def test_pair_canonicalisation_orders_by_recency():
    cells = sm.SampleCells(
        pixel=np.array([0, 1, 2]), step=np.array([5, 0, 12]), n_pixels=4, n_steps=20
    )
    a, b = sm.canonicalise_pairs(cells, [0, 2, 1], [1, 0, 2])
    assert np.all(cells.step[a] <= cells.step[b])


def test_dense_and_sparse_agree_for_serial_samples():
    model = helpers.lattice_model(side=4, n_steps=60, dt=100.0)
    cells = sm.SampleCells(
        pixel=np.array([0, 5, 10, 15]), step=np.array([0, 0, 20, 45]), n_pixels=16, n_steps=60
    )
    pa, pb = [0, 0, 1, 2], [2, 3, 3, 3]
    _, _, _, dense = _predict(model, cells, pa, pb)
    _, _, _, sparse = _predict(model, cells, pa, pb, sparse=True)
    np.testing.assert_allclose(sparse, dense, atol=1e-13)


def test_ancient_sample_in_an_isolated_pixel_stays_put():
    """Sanity check on the forward pass direction: with no migration a lineage
    cannot move, so an ancient sample's prediction equals the pair state read at
    its own sampling step."""
    from ancestry_flow.grid import toy
    from ancestry_flow.model.time_grid import build_time_grid, geometric_bin_edges
    from ancestry_flow.params import simple

    grid = toy.lattice(3)
    time = build_time_grid(
        bin_edges=geometric_bin_edges(4000.0, 8, 1e6, 3),
        t_spatial=4000.0, generation_time=1.0,
        dt_max=4000.0 / 40,
        anc_steps_per_bin=max(1, round(10 / 3)),
    )
    log_N = jnp.asarray(simple.constant_size(grid, time, 800.0))
    log_D = jnp.log(jnp.broadcast_to(jnp.eye(9) + 1e-300, (time.n_steps, 9, 9)))
    log_N_anc = jnp.full(time.n_anc_steps, np.log(8000.0))

    model = helpers.Model(grid, time, log_N, log_D, log_N_anc)
    cells = sm.SampleCells(np.array([0, 0]), np.array([0, 15]), n_pixels=9, n_steps=40)
    _, U, V, pred = _predict(model, cells, [0], [1])

    # lineage 0 never left pixel 0
    assert V[0, 1, 0] == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(pred[0], U[1][:, 0], atol=1e-14)


# ---------------------------------------------------------------------------
# against msprime
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_serial_sampling_matches_msprime():
    """An ancient sample at a known time and deme, checked against msprime.

    Catches a direction error in the forward scan (propagating the older lineage
    instead of the younger), which contemporaneous tests cannot detect.
    """
    n_demes, Ne, m, dt = 2, 200.0, 1e-3, 4.0
    model = helpers.island_model(
        n_demes=n_demes, Ne=Ne, m=m, dt=dt, t_spatial=8000.0
    )
    ancient_step = 50  # 200 generations ago
    cells = sm.SampleCells(
        pixel=np.array([0, 1]),
        step=np.array([0, ancient_step]),
        n_pixels=n_demes,
        n_steps=model.time.n_steps,
    )
    _, _, _, pred = _predict(model, cells, [0], [1])
    pred = pred[0]

    dem = to_msprime.demography_from_fields(
        model.log_N, np.asarray(model.backward_matrices()), model.time, model.log_N_anc
    )
    n_rep = 60_000
    times = to_msprime.pairwise_coalescence_times(
        dem, "p0", "p1", n_rep, seed=23, time_a=0.0, time_b=float(model.time.edges[ancient_step])
    )
    obs = to_msprime.binned_from_times(times, model.time)

    l1 = np.abs(obs - pred).sum()
    noise_floor = np.sqrt(2 / np.pi) * np.sqrt(pred * (1 - pred) / n_rep).sum()
    chi2 = n_rep * np.sum((obs - pred) ** 2 / np.maximum(pred, 1e-12))
    assert l1 < 3 * noise_floor, f"L1 {l1:.5f} vs noise floor {noise_floor:.5f}"
    assert chi2 < 45.0, f"chi2 {chi2:.1f} on {len(pred) - 1} df"
