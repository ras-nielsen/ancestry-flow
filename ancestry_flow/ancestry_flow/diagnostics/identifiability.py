"""What the data can and cannot determine. Run this before choosing priors.

:func:`whitened_jacobian` and :func:`spectrum` give the local linear picture:
singular values of the Fisher-whitened Jacobian, and how many parameter
combinations a dataset of a given size can resolve
(:func:`resolvable_directions`).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree


def whitened_jacobian(
    predict: callable, theta, weights: np.ndarray | None = None,
    eps: float = 1e-12, chunk: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Fisher-whitened Jacobian of predicted bin distributions.

    For a multinomial observation with predicted probabilities ``p`` and ``n``
    effective independent observations, the Fisher information is
    ``n * J^T diag(1/p) J``. To avoid squaring the condition number we build
    ``A = sqrt(n/p) * J`` and take its SVD; ``FIM == A^T A`` exactly.

    Parameters
    ----------
    predict : callable
        ``theta -> (P, B)`` array of predicted bin distributions.
    theta : pytree
        Parameters. Flattened internally.
    weights : (P,) or None
        Effective number of independent genomic blocks per pair (e.g. from a
        block bootstrap). ``None`` means all ones: the spectrum then describes
        model geometry rather than a particular dataset.

    Returns
    -------
    A : (P*B, n_params)
    pred : (P, B)

    Raises
    ------
    RuntimeError
        If x64 is disabled: float32 Jacobian noise (~1e-7) lifts genuinely-zero
        singular values above any usable rank tolerance.
    """
    flat, unravel = ravel_pytree(theta)
    if flat.dtype != np.float64:
        raise RuntimeError(
            f"identifiability analysis requires float64, got {flat.dtype}. "
            "Call config.device.configure(Precision.development()) before creating arrays."
        )

    def f(x):
        return predict(unravel(x))

    pred = np.asarray(f(flat))
    if chunk is None:
        J = np.asarray(jax.jacobian(f)(flat))  # (P, B, n_params)
    else:
        # Forward mode in chunks of parameter tangents: outputs P*B >> n_params,
        # and reverse mode's vmapped pullback over all outputs can exhaust memory.
        n = int(flat.shape[0])
        jvp1 = jax.jit(lambda x, v: jax.jvp(f, (x,), (v,))[1])
        cols = []
        eye = np.eye(n, dtype=np.asarray(flat).dtype)
        for s in range(0, n, chunk):
            V = jnp.asarray(eye[s:s + chunk])                    # (c, n)
            cols.append(np.asarray(jax.vmap(lambda v: jvp1(flat, v))(V)))
        J = np.moveaxis(np.concatenate(cols, axis=0), 0, -1)     # (P, B, n)

    P, B = pred.shape
    w = np.ones(P) if weights is None else np.asarray(weights, dtype=float)
    scale = np.sqrt(w[:, None] / np.maximum(pred, eps))  # (P, B)
    A = (J * scale[:, :, None]).reshape(P * B, -1)
    return A, pred


def spectrum(A: np.ndarray) -> np.ndarray:
    """Singular values of the whitened Jacobian, descending."""
    return np.linalg.svd(A, compute_uv=False)


def effective_rank(A: np.ndarray, rtol: float = 1e-8) -> int:
    """Numerical rank at a relative threshold.

    **Prefer :func:`resolvable_directions`.** The spectrum decays smoothly with no
    gap, so this "rank" depends mainly on ``rtol``. Use it to check a *specific*
    expected exact degeneracy (e.g. redistributing ``N`` within a bin).
    """
    s = spectrum(A)
    return int(np.sum(s > rtol * s[0])) if len(s) else 0


def resolvable_directions(
    A: np.ndarray, n_loci: float, sd_threshold: float = 1.0
) -> int:
    """How many parameter combinations a dataset of a given size can pin down.

    Replaces a rank count, since the spectrum has no gap.

    A direction with singular value ``s`` (computed at unit weight, i.e. one locus
    per pair) has posterior standard deviation ``1 / (s * sqrt(n_loci))`` under the
    Gaussian approximation. The default threshold of 1.0 counts a direction as
    resolved when ``log N`` along it is determined to within one log unit.

    Parameters
    ----------
    A : whitened Jacobian computed with unit weights.
    n_loci : effective number of independent genomic blocks per pair.
    sd_threshold : posterior sd, in the units of the parameters (log N here).

    Notes
    -----
    With a smooth spectrum the count grows only logarithmically in ``n_loci``.
    """
    s = spectrum(A)
    if not len(s):
        return 0
    with np.errstate(divide="ignore"):
        sd = 1.0 / (s * np.sqrt(n_loci))
    return int(np.sum(sd < sd_threshold))
