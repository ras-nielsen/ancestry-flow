"""Edge and pixel covariates for colonisation and migration.

Colonisation distance is a shortest path with edge costs

    cost_ij = dist_ij * exp(-beta . x_ij)

so a positive coefficient makes edges carrying the covariate cheaper to cross.
Covariates are the only source of anisotropy in the front; without them arrival
time is a function of graph distance from the origin.

Each edge covariate is ``(grid) -> (n_edges,)`` over the undirected edges of
:func:`ancestry_flow.regularize.penalties.edge_list`, so covariates are
symmetric; directional effects would need a directed edge list (not supported).
The synthetic fields here (barrier, ridge, bump) are for testing.
"""

from __future__ import annotations

import numpy as np

from ..regularize.penalties import edge_list
from .base import Grid


def barrier(grid: Grid, axis: int = 1, at: float = 1.5, gap: int | None = None) -> np.ndarray:
    """Indicator for edges crossing a straight line, optionally with one gap.

    Parameters
    ----------
    axis : which coordinate the barrier is perpendicular to (0 = rows, 1 = columns)
    at : the barrier sits between coordinates ``floor(at)`` and ``ceil(at)``
    gap : if given, the coordinate along the barrier that is left passable
    """
    edges = edge_list(grid)
    coord = grid.coords[:, axis]
    other = grid.coords[:, 1 - axis]

    a, b = edges[:, 0], edges[:, 1]
    crosses = (np.minimum(coord[a], coord[b]) < at) & (np.maximum(coord[a], coord[b]) > at)
    if gap is not None:
        through_gap = (other[a] == gap) & (other[b] == gap)
        crosses = crosses & ~through_gap
    return crosses.astype(float)


def elevation_difference(grid: Grid, peak: tuple[float, float] | None = None,
                         width: float = 1.5) -> np.ndarray:
    """Absolute change in a smooth elevation field across each edge.

    Gaussian bump of height 1 at ``peak`` (default: grid centre) with sd
    ``width``.
    """
    if peak is None:
        peak = tuple(grid.coords.mean(axis=0))
    r2 = ((grid.coords - np.asarray(peak)) ** 2).sum(axis=1)
    height = np.exp(-r2 / (2 * width**2))

    edges = edge_list(grid)
    return np.abs(height[edges[:, 0]] - height[edges[:, 1]])


def axis_orientation(grid: Grid) -> np.ndarray:
    """``(n_edges,)`` signed orientation of each edge: +1/2 along rows
    (latitude direction, coordinate axis 0), -1/2 along columns (longitude,
    axis 1), continuously in between for oblique edges.

    ``(dr^2 - dc^2) / (2 (dr^2 + dc^2))`` for edge displacement ``(dr, dc)``.
    With edge cost ``length * exp(-cov . beta)``, coefficient ``beta`` makes
    the front's speed along rows ``exp(beta)`` times that along columns
    (``beta = 0`` isotropic). The symmetric +-1/2 coding keeps ``speed`` the
    geometric mean of the two axis speeds.
    """
    edges = edge_list(grid)
    d = grid.coords[edges[:, 1]] - grid.coords[edges[:, 0]]
    dr2, dc2 = d[:, 0] ** 2, d[:, 1] ** 2
    d2 = dr2 + dc2
    # zero-displacement edges (co-located cells, e.g. interlayer edges of a
    # stacked species grid) have no orientation
    return np.where(d2 > 0, (dr2 - dc2) / (2.0 * np.where(d2 > 0, d2, 1.0)), 0.0)


def stack(grid: Grid, *covariates) -> np.ndarray:
    """Assemble named covariates into ``(n_edges, n_cov)``.

    An empty call returns ``(n_edges, 0)`` (the isotropic case).
    """
    if not covariates:
        return np.zeros((len(edge_list(grid)), 0))
    return np.stack([np.asarray(c, dtype=float) for c in covariates], axis=1)


def edge_distances(grid: Grid) -> np.ndarray:
    """``(n_edges,)`` geometric distance between the endpoints of each edge."""
    edges = edge_list(grid)
    return grid.distance[edges[:, 0], edges[:, 1]]


# ---------------------------------------------------------------------------
# per-pixel covariates
# ---------------------------------------------------------------------------


def pixel_average(grid: Grid, values: np.ndarray) -> np.ndarray:
    """``(n_edges,)`` from a per-pixel field, averaged over each edge's endpoints.

    ``v_ij = (v_i + v_j) / 2``. Lets a per-pixel field (used by migration) also
    act as an edge covariate for colonisation. Contrast
    :func:`elevation_difference`, which measures how unlike the two ends are.
    """
    v = np.asarray(values, dtype=float)
    if v.shape[-1] != grid.n_cells:
        raise ValueError(f"expected {grid.n_cells} pixels, got {v.shape[-1]}")
    e = edge_list(grid)
    return 0.5 * (v[..., e[:, 0]] + v[..., e[:, 1]])


def smooth_field(grid: Grid, centre: tuple[float, float] | None = None,
                 width: float = 1.5) -> np.ndarray:
    """``(K,)`` smooth per-pixel field, for testing the covariate path.

    Gaussian bump of height 1 at ``centre`` (default: grid centre) with sd
    ``width``.
    """
    if centre is None:
        centre = tuple(grid.coords.mean(axis=0))
    r2 = ((grid.coords - np.asarray(centre)) ** 2).sum(axis=1)
    return np.exp(-r2 / (2 * width**2))


def stack_pixels(grid: Grid, *covariates) -> np.ndarray:
    """Assemble per-pixel covariates into ``(n_cov, K)``, or ``(n_cov, T+1, K)``.

    Each covariate is either ``(K,)`` (static) or ``(T+1, K)``; all must have
    the same shape. An empty call gives ``(0, K)`` (no covariates).
    """
    if not covariates:
        return np.zeros((0, grid.n_cells))
    out = [np.asarray(c, dtype=float) for c in covariates]
    for c in out:
        if c.shape[-1] != grid.n_cells:
            raise ValueError(f"covariate has {c.shape[-1]} pixels, grid has {grid.n_cells}")
    if len({c.ndim for c in out}) != 1:
        raise ValueError(
            "mixed static (K,) and time-varying (T+1, K) covariates; broadcast the "
            "static ones to (T+1, K) first so the stack has one shape"
        )
    return np.stack(out, axis=0)
