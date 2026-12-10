"""Temporal bases for the size field."""

import jax.numpy as jnp
import numpy as np
import pytest

from ancestry_flow.model.time_grid import build_time_grid, geometric_bin_edges
from ancestry_flow.params import time_basis as tb


@pytest.fixture
def time():
    return build_time_grid(
        bin_edges=geometric_bin_edges(30_000.0, 12, 6e6, 5),
        t_spatial=30_000.0, generation_time=1.0,
        dt_max=30_000.0 / 60,
        anc_steps_per_bin=max(1, round(20 / 5)),
    )


def test_bin_resolution_shape_and_structure(time):
    b = tb.bin_resolution(time)
    assert b.n_time == time.n_steps + 1
    assert b.n_coef == time.n_spatial_bins + 1
    # every step draws from exactly one coefficient
    np.testing.assert_allclose(b.matrix.sum(axis=1), 1.0)
    assert b.matrix[time.n_steps, -1] == 1.0, "boundary size must be its own parameter"


def test_bin_resolution_expands_to_piecewise_constant(time):
    b = tb.bin_resolution(time)
    rng = np.random.default_rng(1)
    coef = jnp.asarray(rng.normal(size=(b.n_coef, 3)))
    field = np.asarray(b.expand(coef))
    for bin_idx in range(time.n_spatial_bins):
        rows = field[: time.n_steps][time.bin_of_step == bin_idx]
        assert np.allclose(rows, rows[0]), "log N must be constant within a bin"


def test_bin_resolution_round_trips_a_piecewise_constant_truth(time):
    b = tb.bin_resolution(time)
    rng = np.random.default_rng(2)
    coef = rng.normal(size=(b.n_coef, 5))
    field = b.matrix @ coef
    np.testing.assert_allclose(b.project(field), coef, atol=1e-10)


def test_bin_resolution_cuts_the_parameter_count_substantially(time):
    """60 steps of free log N against 13 coefficients."""
    assert tb.bin_resolution(time).n_coef < 0.25 * (time.n_steps + 1)


def test_spline_basis_is_a_partition_of_unity(time):
    b = tb.spline(time, n_coef=10)
    assert b.n_time == time.n_steps + 1
    assert b.n_coef == 10
    np.testing.assert_allclose(b.matrix.sum(axis=1), 1.0, atol=1e-10)


def test_spline_reproduces_a_constant_exactly(time):
    b = tb.spline(time, n_coef=8)
    coef = jnp.full((b.n_coef, 2), 3.5)
    np.testing.assert_allclose(np.asarray(b.expand(coef)), 3.5, atol=1e-10)


def test_spline_output_is_smooth(time):
    """Spline fields are much less rough than white noise.

    Roughness is measured in step index, not log time, so a smooth-in-log-time
    field still shows curvature near the present; hence the loose bound. The
    structural check is the round-trip test below.
    """
    b = tb.spline(time, n_coef=8)
    rng = np.random.default_rng(3)
    field = np.asarray(b.expand(jnp.asarray(rng.normal(size=(b.n_coef, 1)))))[:, 0]
    rough_field = np.asarray(rng.normal(size=time.n_steps + 1))

    def roughness(x):
        return np.sum(np.diff(x, 2) ** 2) / np.var(x)

    assert roughness(field) < 0.2 * roughness(rough_field)


def test_spline_field_lies_in_its_own_span(time):
    """A spline field is exactly reproduced by project-then-expand; a generic
    field is not."""
    b = tb.spline(time, n_coef=8)
    rng = np.random.default_rng(4)

    coef = rng.normal(size=(b.n_coef, 2))
    field = b.matrix @ coef
    np.testing.assert_allclose(b.matrix @ b.project(field), field, atol=1e-10)

    generic = rng.normal(size=(b.n_time, 2))
    residual = np.abs(generic - b.matrix @ b.project(generic)).max()
    assert residual > 0.1, "a generic field must not be representable"


def test_spline_rejects_too_few_coefficients(time):
    with pytest.raises(ValueError, match="n_coef > degree"):
        tb.spline(time, n_coef=3, degree=3)


@pytest.mark.parametrize("build", ["bin_resolution", "spline"])
def test_expand_is_differentiable_and_shape_correct(time, build):
    import jax

    b = tb.spline(time, n_coef=9) if build == "spline" else getattr(tb, build)(time)
    coef = jnp.zeros((b.n_coef, 4))
    g = jax.grad(lambda c: jnp.sum(b.expand(c) ** 2 + b.expand(c)))(coef)
    assert g.shape == coef.shape
    assert jnp.all(jnp.isfinite(g))
    assert b.expand(coef).shape == (time.n_steps + 1, 4)
