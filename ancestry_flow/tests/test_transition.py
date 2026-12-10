"""Within-step quantities and the backward migration matrix."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate

from ancestry_flow.grid import toy
from ancestry_flow.model.transition import (
    Stencil,
    _series_threshold,
    backward_matrix_dense,
    backward_matrix_sparse,
    coalescence_prob,
    conditional_mean_time,
    sparse_to_dense_D,
)


# ---------------------------------------------------------------------------
# c and tau
# ---------------------------------------------------------------------------


def _tau_quadrature(Ne: float, dt: float) -> float:
    """E[X | X < dt] for X ~ Exp(1/2Ne), by high-precision quadrature.

    Integrated in the rescaled variable ``y = x/dt`` over the unit interval; on the
    raw interval quad has roundoff trouble once ``dt`` is large relative to ``2Ne``.
    """
    u = dt / (2.0 * Ne)
    num, _ = integrate.quad(lambda y: y * u * np.exp(-u * y), 0, 1, epsabs=0.0, epsrel=1e-13)
    den, _ = integrate.quad(lambda y: u * np.exp(-u * y), 0, 1, epsabs=0.0, epsrel=1e-13)
    return dt * num / den


# u = dt/(2N) spanning both branches of conditional_mean_time by many orders
@pytest.mark.parametrize("u", [1e-12, 1e-8, 1e-4, 1e-2, 0.03, 0.05, 0.5, 1.0, 5.0, 50.0])
def test_conditional_mean_time_matches_quadrature(u):
    Ne = 1000.0
    dt = u * 2.0 * Ne
    got = float(conditional_mean_time(jnp.array(np.log(Ne)), jnp.array(dt)))
    want = _tau_quadrature(Ne, dt)
    assert abs(got - want) / want < 1e-11, f"u={u}: {got} vs {want}"


def test_both_branches_are_actually_exercised():
    u0 = _series_threshold(np.float64)
    assert 0.01 < u0 < 0.2, f"float64 crossover moved to {u0}"
    # continuity across the crossover: the two branches must agree there
    Ne = 1000.0
    for u in (u0 * 0.999, u0 * 1.001):
        dt = u * 2 * Ne
        got = float(conditional_mean_time(jnp.array(np.log(Ne)), jnp.array(dt)))
        assert abs(got - _tau_quadrature(Ne, dt)) / got < 1e-12


def test_tau_gradient_is_finite_in_both_branches():
    # The double-where in conditional_mean_time exists for this. A single where
    # leaves a nan in the unselected branch that reverse mode propagates.
    def f(log_Ne, dt):
        return conditional_mean_time(log_Ne, dt).sum()

    for dt in (1e-9, 1e-3, 1.0, 1e5):
        g = jax.grad(f)(jnp.array(np.log(1000.0)), jnp.array(dt))
        assert jnp.isfinite(g), f"nan/inf gradient at dt={dt}"


def test_tau_limits():
    Ne = 500.0
    # long step: conditional mean approaches the unconditional mean 2N
    assert float(conditional_mean_time(jnp.array(np.log(Ne)), jnp.array(1e9))) == pytest.approx(
        2 * Ne, rel=1e-9
    )
    # short step: uniform over the step, so dt/2
    dt = 1e-6
    assert float(conditional_mean_time(jnp.array(np.log(Ne)), jnp.array(dt))) == pytest.approx(
        dt / 2, rel=1e-9
    )


def test_coalescence_prob_matches_definition():
    Ne, dt = 1234.0, 77.0
    got = float(coalescence_prob(jnp.array(np.log(Ne)), jnp.array(dt)))
    assert got == pytest.approx(1 - np.exp(-dt / (2 * Ne)), rel=1e-14)


def test_coalescence_prob_accurate_for_tiny_steps():
    # expm1 vs 1-exp: for dt/(2N) ~ 1e-12 the naive form loses ~4 digits
    Ne, dt = 1e6, 1e-6
    u = dt / (2 * Ne)
    got = float(coalescence_prob(jnp.array(np.log(Ne)), jnp.array(dt)))
    assert got == pytest.approx(u, rel=1e-12)


def test_c_and_tau_vectorise_over_time_and_space():
    log_N = jnp.log(jnp.array([[100.0, 200.0], [300.0, 400.0], [500.0, 600.0]]))
    dt = jnp.array([1.0, 10.0, 100.0])
    assert coalescence_prob(log_N, dt).shape == (3, 2)
    assert conditional_mean_time(log_N, dt).shape == (3, 2)
    # row t must use dt[t] and log_N[t]
    c = coalescence_prob(log_N, dt)
    assert float(c[1, 0]) == pytest.approx(1 - np.exp(-10.0 / 600.0))


# ---------------------------------------------------------------------------
# backward migration matrix
# ---------------------------------------------------------------------------


def test_backward_matrix_rows_sum_to_one():
    rng = np.random.default_rng(0)
    K = 7
    log_N = jnp.array(rng.normal(size=K))
    log_D = jnp.array(rng.normal(size=(K, K)))
    M = backward_matrix_dense(log_N, log_D)
    np.testing.assert_allclose(np.asarray(M.sum(axis=1)), 1.0, atol=1e-14)


def test_backward_matrix_formula():
    # M[i,j] = N[j] D[j,i] / sum_l N[l] D[l,i], checked elementwise against a loop
    rng = np.random.default_rng(1)
    K = 5
    N = rng.uniform(10, 1000, K)
    D = rng.uniform(0.01, 1.0, (K, K))
    M = np.asarray(backward_matrix_dense(jnp.log(N), jnp.log(D)))
    for i in range(K):
        denom = sum(N[l] * D[l, i] for l in range(K))
        for j in range(K):
            assert M[i, j] == pytest.approx(N[j] * D[j, i] / denom, rel=1e-12)


def test_empty_pixels_contribute_no_ancestry():
    # Forward-consistent parameterisation: a pixel with N -> 0 cannot be an
    # ancestral source, no matter how large its propensity.
    K = 4
    log_N = jnp.array([0.0, -80.0, 0.0, 0.0])  # pixel 1 essentially empty
    log_D = jnp.zeros((K, K))  # uniform propensity, including out of pixel 1
    M = backward_matrix_dense(log_N, log_D)
    assert float(M[:, 1].max()) < 1e-30


def test_sparse_and_dense_backward_matrices_agree():
    grid = toy.lattice(4)
    st = grid.stencil()
    rng = np.random.default_rng(2)
    K, s = st.idx.shape

    log_D_sp = jnp.array(rng.normal(size=(K, s)))
    log_N = jnp.array(rng.normal(size=K))

    w = np.asarray(backward_matrix_sparse(log_N, log_D_sp, st))
    log_D_dense = sparse_to_dense_D(log_D_sp, st)
    M = np.asarray(backward_matrix_dense(log_N, log_D_dense))

    # scatter the sparse weights into a dense matrix and compare
    M_from_sparse = np.zeros((K, K))
    for i in range(K):
        for a in range(s):
            if st.mask[i, a]:
                M_from_sparse[i, st.idx[i, a]] = w[i, a]
    np.testing.assert_allclose(M_from_sparse, M, atol=1e-12)
    np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-14)
    assert np.all(w[~st.mask] == 0.0), "masked stencil slots must be exactly zero"


def test_stencil_rejects_asymmetric_adjacency():
    idx = np.array([[0, 1], [1, 1]])
    mask = np.array([[True, True], [True, False]])
    with pytest.raises(ValueError, match="not symmetric"):
        Stencil(idx=idx, mask=mask, n_cells=2)


def test_stencil_from_lattice_has_expected_degrees():
    grid = toy.lattice(4)
    st = grid.stencil()
    deg = st.mask.sum(axis=1)
    # interior cells: self + 4 neighbours; corners: self + 2
    assert deg.max() == 5
    assert deg.min() == 3
