"""The two-lineage propagation kernel, dense and sparse.

Both recursions in this package (mean time, binned probabilities) are the same
linear operator applied to a ``K x K`` pair state, differing only in what is
injected on the diagonal.  That operator is

    (M X M^T)[i, j] = sum_{p, q} M[i, p] M[j, q] X[p, q]

i.e. both lineages take one backward migration step independently.

Dense cost is ``2 K^3`` per application; sparse is ``2 K^2 s`` with ``s`` the
stencil width. Use the sparse path for realistic ``K``.

Leading batch axes are supported so the binned recursion can carry all ``B`` bins
as channels through a single scan.
"""

from __future__ import annotations

import jax.numpy as jnp


def propagate_dense(M: jnp.ndarray, X: jnp.ndarray) -> jnp.ndarray:
    """``M X M^T`` with ``M`` of shape (K, K) and ``X`` of shape (..., K, K)."""
    Y = jnp.einsum("ip,...pq->...iq", M, X)
    return jnp.einsum("...iq,jq->...ij", Y, M)


def propagate_sparse(w: jnp.ndarray, idx: jnp.ndarray, X: jnp.ndarray) -> jnp.ndarray:
    """Sparse ``M X M^T``.

    ``w[i, a]`` is the backward probability that a lineage in ``i`` came from
    ``idx[i, a]``; rows of ``w`` sum to one with masked slots already zeroed.

    The sum over stencil slots is an unrolled Python loop rather than a
    materialised ``(..., K, s, K)`` gather, whose peak memory would be ``s`` times
    the pair state; XLA fuses the unrolled form.
    """
    s = idx.shape[1]

    Y = None
    for a in range(s):
        term = w[:, a][:, None] * X[..., idx[:, a], :]
        Y = term if Y is None else Y + term

    Z = None
    for a in range(s):
        term = w[:, a][None, :] * Y[..., :, idx[:, a]]
        Z = term if Z is None else Z + term
    return Z


def get_diagonal(X: jnp.ndarray) -> jnp.ndarray:
    """(..., K) diagonal of a batch of square matrices."""
    return jnp.diagonal(X, axis1=-2, axis2=-1)


def set_diagonal(X: jnp.ndarray, values: jnp.ndarray) -> jnp.ndarray:
    """Replace the diagonal of ``X`` (..., K, K) with ``values`` (..., K)."""
    k = jnp.arange(X.shape[-1])
    return X.at[..., k, k].set(values)
