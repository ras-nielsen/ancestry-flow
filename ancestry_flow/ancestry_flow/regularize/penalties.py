"""Penalty terms.

Each penalty is a pure function of a field returning a scalar, registered by
name in :data:`REGISTRY` so runs can configure them and report each term
separately. Smoothness penalties impose structure everywhere, not only where
the data are weak, so report how much results depend on them.

Fields are ``(n_coef, K)``: temporal-basis coefficients per pixel. Time
penalties therefore act on basis coefficients, which coincide with per-bin
values for the bin-resolution basis.
"""

from __future__ import annotations

from typing import Callable

import jax.numpy as jnp
import numpy as np

from ..grid.base import Grid


def edge_list(grid: Grid) -> np.ndarray:
    """``(n_edges, 2)`` unique undirected adjacency pairs, ``i < j``."""
    edges = {(min(i, j), max(i, j)) for i, nb in enumerate(grid.neighbours) for j in nb}
    return np.array(sorted(edges), dtype=np.int64)


def laplacian_space(field: jnp.ndarray, edges: jnp.ndarray) -> jnp.ndarray:
    """Sum of squared differences across adjacent pixels, summed over time.

    Equal to ``sum_t x_t^T L x_t`` for the combinatorial graph Laplacian.
    """
    diff = field[:, edges[:, 0]] - field[:, edges[:, 1]]
    return jnp.sum(diff * diff)


def total_variation_space(field: jnp.ndarray, edges: jnp.ndarray, eps: float = 1e-6) -> jnp.ndarray:
    """Edge-preserving spatial penalty, Huber-smoothed.

    ``|d|`` is replaced by ``sqrt(d^2 + eps)`` (``abs`` is not differentiable at
    zero). ``eps`` is an argument so a schedule can anneal it.
    """
    diff = field[:, edges[:, 0]] - field[:, edges[:, 1]]
    return jnp.sum(jnp.sqrt(diff * diff + eps))


def rw_time(field: jnp.ndarray, order: int = 2) -> jnp.ndarray:
    """Gaussian random walk on temporal increments of the given order.

    Order 1 penalises change; order 2 penalises curvature, so steady exponential
    growth (linear in log N) is free.
    """
    if order < 1:
        raise ValueError("order must be >= 1")
    d = field
    for _ in range(order):
        d = jnp.diff(d, axis=0)
    return jnp.sum(d * d)


def ridge(field: jnp.ndarray, centre: float = 0.0) -> jnp.ndarray:
    """Pull a field toward a constant. Used for conductance, whose natural null is
    'uniform', not 'zero'."""
    d = field - centre
    return jnp.sum(d * d)


REGISTRY: dict[str, Callable] = {
    "laplacian_space": laplacian_space,
    "total_variation_space": total_variation_space,
    "rw_time": rw_time,
    "ridge": ridge,
}


def combine(terms: dict[str, jnp.ndarray], weights: dict[str, float]) -> dict[str, jnp.ndarray]:
    """Multiply each named penalty by its weight, keeping the terms separate.

    Returns a dict so each contribution can be logged separately.
    """
    unknown = set(weights) - set(terms)
    if unknown:
        raise KeyError(f"weights given for penalties that were not computed: {sorted(unknown)}")
    return {k: weights.get(k, 0.0) * v for k, v in terms.items()}
