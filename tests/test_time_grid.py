"""Time grid construction.

Bins are an *input*, never inferred from the steps; there is no default
binning.
"""

import numpy as np
import pytest

from ancestry_flow.model.time_grid import (
    build_time_grid,
    geometric_bin_edges,
    uniform_bin_edges,
)

T_SPATIAL, T_ANC = 200_000.0 / 29.0, 2_000_000.0 / 29.0
EDGES = geometric_bin_edges(T_SPATIAL, 30, T_ANC, 6)


def _grid(**kw):
    kw.setdefault("dt_max", T_SPATIAL / 100)
    kw.setdefault("anc_steps_per_bin", 4)
    return build_time_grid(bin_edges=EDGES, t_spatial=T_SPATIAL, generation_time=29.0, **kw)


def test_deterministic():
    a, b = _grid(), _grid()
    np.testing.assert_array_equal(a.dt, b.dt)
    np.testing.assert_array_equal(a.bin_of_step, b.bin_of_step)
    np.testing.assert_array_equal(a.bin_edges, b.bin_edges)


def test_steps_span_spatial_phase():
    g = _grid()
    assert np.isclose(g.dt.sum(), T_SPATIAL)
    assert np.isclose(g.edges[0], 0.0)


# ---------------------------------------------------------------------------
# bins do not move when the steps do
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("edges", [EDGES, uniform_bin_edges(T_SPATIAL, 12, T_ANC, 4)])
def test_refining_the_steps_leaves_the_bins_untouched(edges):
    """Changing the step count never changes the bins (the observable), so
    results at different step lengths are comparable."""
    grids = [
        build_time_grid(bin_edges=edges, t_spatial=T_SPATIAL, generation_time=29.0,
                        steps_per_bin=k, anc_steps_per_bin=2)
        for k in (1, 2, 4, 8)
    ]
    for g in grids[1:]:
        np.testing.assert_array_equal(g.bin_edges, grids[0].bin_edges)
        assert g.n_bins == grids[0].n_bins
        assert g.n_spatial_bins == grids[0].n_spatial_bins
    assert [g.n_steps for g in grids] == [grids[0].n_steps * k for k in (1, 2, 4, 8)]


def test_bin_edges_are_returned_exactly_as_given():
    g = _grid()
    np.testing.assert_array_equal(g.bin_edges, EDGES)


def test_bin_edges_are_required():
    """There is no default binning, and no mode that invents one."""
    with pytest.raises(TypeError):
        build_time_grid(t_spatial=T_SPATIAL)


# ---------------------------------------------------------------------------
# structure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_bins", [30, 12, 8])
@pytest.mark.parametrize("steps", [{"steps_per_bin": 3}, {"dt_max": 500.0}])
def test_every_bin_edge_is_a_step_edge(n_bins, steps):
    # Also asserted in _validate. A bin boundary inside a step would smear
    # coalescence mass across bins.
    edges = geometric_bin_edges(T_SPATIAL, n_bins, T_ANC, 5)
    g = build_time_grid(bin_edges=edges, t_spatial=T_SPATIAL, generation_time=29.0,
                        anc_steps_per_bin=2, **steps)
    all_edges = np.concatenate(
        [g.edges, g.edges[-1] + np.cumsum(np.concatenate([[0], g.dt_anc]))]
    )
    for e in g.bin_edges[:-1]:
        assert np.any(np.isclose(all_edges, e, rtol=1e-12, atol=1e-9)), e


def test_bins_are_contiguous_and_cover_all_steps():
    g = _grid()
    assert set(np.unique(g.bin_of_step)) == set(range(g.n_spatial_bins))
    assert np.all(np.diff(g.bin_of_step) >= 0)
    assert set(np.unique(g.bin_of_anc_step)) == set(
        range(g.n_spatial_bins, g.n_spatial_bins + g.n_anc_bins)
    )


def test_bin_indicator_is_one_hot_over_bins():
    g = _grid()
    ind = g.bin_indicator()
    assert ind.shape == (g.n_bins, g.n_steps)
    np.testing.assert_allclose(ind.sum(axis=0), 1.0)
    # ancestral and catch-all channels are never sourced by the spatial scan
    assert ind[g.n_spatial_bins :].sum() == 0.0


def test_catchall_has_no_finite_midpoint():
    g = _grid()
    mids = g.bin_midpoints()
    assert np.isnan(mids[g.catchall])
    assert np.all(np.isfinite(mids[g.finite_bins()]))
    assert g.finite_bins().sum() == g.n_bins - 1


def test_ancestral_bins_exist():
    # With a single catch-all bin the ancestral sizes would have zero gradient.
    g = _grid()
    assert g.n_anc_bins >= 2, "ancestral phase must have its own bins, not just a catch-all"
    assert g.n_bins == g.n_spatial_bins + g.n_anc_bins + 1


# ---------------------------------------------------------------------------
# rejections
# ---------------------------------------------------------------------------


def test_rejects_ancestral_shallower_than_spatial():
    with pytest.raises(ValueError, match="t_spatial < t_ancestral"):
        geometric_bin_edges(200_000.0, 10, 100_000.0, 4)


def test_rejects_a_phase_boundary_inside_a_bin():
    """``t_spatial`` must be one of the bin edges, or coalescence mass from one
    bin would be split across the structured and panmictic phases."""
    with pytest.raises(ValueError, match="must be exactly one of bin_edges"):
        build_time_grid(bin_edges=EDGES, t_spatial=T_SPATIAL * 0.997,
                        generation_time=29.0, steps_per_bin=2)


@pytest.mark.parametrize(
    "edges, match",
    [
        (np.array([10.0, 100.0, 1000.0, 5000.0]), "must start at 0"),
        (np.array([0.0, 100.0, 90.0, 5000.0]), "strictly increasing"),
        (np.array([0.0, 100.0]), "at least three entries"),
    ],
)
def test_rejects_malformed_bin_edges(edges, match):
    with pytest.raises(ValueError, match=match):
        build_time_grid(bin_edges=edges, t_spatial=100.0, generation_time=1.0)


# ---------------------------------------------------------------------------
# the step length is set by hand; the bins never change
# ---------------------------------------------------------------------------


def test_manual_dt_bounds_the_step():
    g = build_time_grid(bin_edges=EDGES, t_spatial=T_SPATIAL, generation_time=29.0,
                        dt_max=T_SPATIAL / 50)
    assert g.dt.max() <= T_SPATIAL / 50 + 1e-9


@pytest.mark.parametrize(
    "kw, match",
    [
        ({}, "no resolution for the spatial phase"),
        ({"dt_max": 100.0, "steps_per_bin": 3}, "at most one of"),
    ],
)
def test_resolution_must_have_exactly_one_source(kw, match):
    """No silent default resolution (one step per bin would usually be far too coarse)."""
    with pytest.raises(ValueError, match=match):
        build_time_grid(bin_edges=EDGES, t_spatial=T_SPATIAL, generation_time=29.0, **kw)
