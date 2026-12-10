"""Graph Laplacian of the grid adjacency, used to classify parameter-space
directions as rough (high Laplacian energy) or smooth (low energy).
"""

from __future__ import annotations

import numpy as np

from ..grid.base import Grid


def graph_laplacian(grid: Grid, normalise: bool = True) -> np.ndarray:
    """Combinatorial Laplacian ``D - A`` of the adjacency graph.

    ``normalise`` divides by the largest eigenvalue so the Rayleigh quotient lands
    in ``[0, 1]``: 0 is spatially constant, 1 is the highest frequency the grid can
    represent.
    """
    K = grid.n_cells
    A = np.zeros((K, K))
    for i, nb in enumerate(grid.neighbours):
        A[i, nb] = 1.0
    L = np.diag(A.sum(1)) - A
    if normalise:
        top = np.linalg.eigvalsh(L)[-1]
        if top > 0:
            L = L / top
    return L
