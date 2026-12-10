"""Identifiability diagnostics: what the data can and cannot determine."""

import jax.numpy as jnp
import numpy as np
import pytest

import helpers
from ancestry_flow.diagnostics import identifiability as ident
from ancestry_flow.model.recursion_binned import binned_coalescence


def _small_predict_setup():
    model = helpers.lattice_model(side=3, n_steps=12, dt=200.0, heterogeneous=False)
    pairs = [(0, 1), (0, 4), (0, 8), (2, 6), (4, 4)]

    def predict(log_N):
        W0, _ = binned_coalescence(
            log_N, model.log_D, model.dt, model.bin_mass_anc(), model.bin_indicator()
        )
        return jnp.stack([W0[:, i, j] for i, j in pairs])

    return model, predict


def test_whitened_jacobian_reproduces_the_fisher_information():
    model, predict = _small_predict_setup()
    A, pred = ident.whitened_jacobian(predict, model.log_N)

    J = np.asarray(
        __import__("jax").jacobian(
            lambda x: predict(x.reshape(model.log_N.shape)).reshape(-1)
        )(np.asarray(model.log_N).reshape(-1))
    )
    P, B = pred.shape
    fim_direct = np.zeros((J.shape[1], J.shape[1]))
    for p in range(P):
        Jp = J[p * B : (p + 1) * B]
        fim_direct += Jp.T @ np.diag(1.0 / np.maximum(pred[p], 1e-12)) @ Jp
    np.testing.assert_allclose(A.T @ A, fim_direct, rtol=1e-8, atol=1e-8)


def test_the_model_is_rank_deficient_as_expected():
    """The likelihood has a non-trivial null space."""
    model, predict = _small_predict_setup()
    A, _ = ident.whitened_jacobian(predict, model.log_N)
    n_params = A.shape[1]
    rank = ident.effective_rank(A, rtol=1e-8)
    assert rank < n_params, "expected a non-trivial null space"
    assert rank > 0


def test_small_symmetric_fixture_has_a_genuine_spectral_gap():
    """A small symmetric fixture has exact degeneracies: ``effective_rank`` is the
    same at every threshold. Realistic problems have no such gap (see
    ``test_scenarios.py``).
    """
    model, predict = _small_predict_setup()
    A, _ = ident.whitened_jacobian(predict, model.log_N)
    ranks = {ident.effective_rank(A, rtol=r) for r in (1e-4, 1e-8, 1e-12, 1e-14)}
    assert len(ranks) == 1, f"expected an exact gap, got ranks {sorted(ranks)}"
    assert ranks.pop() < A.shape[1]


def test_resolvable_directions_grows_with_data_but_slowly():
    """Resolvable directions grow monotonically but slowly (roughly log) with data volume."""
    model, predict = _small_predict_setup()
    A, _ = ident.whitened_jacobian(predict, model.log_N)

    counts = [ident.resolvable_directions(A, n) for n in (1e2, 1e4, 1e6, 1e8)]
    assert counts == sorted(counts), "more data cannot resolve fewer directions"
    assert counts[0] > 0
    assert counts[-1] < A.shape[1], "not everything is resolvable at any data volume"
    # 1e4-fold more data must not give anything like 1e4-fold more directions
    assert counts[3] < 3 * counts[1], f"growth looks too fast: {counts}"


def test_stricter_precision_demands_resolve_fewer_directions():
    model, predict = _small_predict_setup()
    A, _ = ident.whitened_jacobian(predict, model.log_N)
    lenient = ident.resolvable_directions(A, 1e4, sd_threshold=1.0)
    strict = ident.resolvable_directions(A, 1e4, sd_threshold=0.1)
    assert strict <= lenient


def test_spectrum_is_descending_and_spans_many_orders():
    model, predict = _small_predict_setup()
    A, _ = ident.whitened_jacobian(predict, model.log_N)
    s = ident.spectrum(A)
    assert np.all(np.diff(s) <= 1e-12)
    assert s[0] / s[s > 0][-1] > 1e3, "expected a badly conditioned problem"


def test_single_precision_parameters_are_refused():
    """float32 input is refused: a rank diagnostic at that precision reflects
    rounding, not the model."""
    model, predict = _small_predict_setup()
    with pytest.raises(RuntimeError, match="requires float64"):
        ident.whitened_jacobian(predict, model.log_N.astype(jnp.float32))


def test_weights_scale_the_information():
    """Doubling every pair's weight doubles the information."""
    model, predict = _small_predict_setup()
    A1, _ = ident.whitened_jacobian(predict, model.log_N, weights=np.ones(5))
    A2, _ = ident.whitened_jacobian(predict, model.log_N, weights=2 * np.ones(5))
    F1, F2 = A1.T @ A1, A2.T @ A2
    # Entries span ~20 orders of magnitude; use an absolute tolerance at matrix scale.
    np.testing.assert_allclose(F2, 2 * F1, rtol=1e-10, atol=1e-12 * np.abs(F1).max())
