"""Small toy grids for tests and benchmarks.

``K`` is small enough for dense linear algebra, finite differences and full
Jacobians.
"""

from __future__ import annotations

import numpy as np

from .base import Grid


def single_cell() -> Grid:
    """``K = 1``. The panmictic reference case."""
    return Grid(
        coords=np.zeros((1, 2)),
        neighbours=[[]],
        distance=np.zeros((1, 1)),
        area=np.ones(1),
        name="single",
    )


def island(n: int = 4) -> Grid:
    """Fully connected, unit distance between every distinct pair.

    Used for Strobeck's invariance test, which needs every deme adjacent to every
    other.
    """
    d = 1.0 - np.eye(n)
    return Grid(
        coords=np.stack([np.cos(2 * np.pi * np.arange(n) / n), np.sin(2 * np.pi * np.arange(n) / n)], 1),
        neighbours=[[j for j in range(n) if j != i] for i in range(n)],
        distance=d,
        area=np.ones(n),
        name=f"island{n}",
    )


def chain(n: int = 10) -> Grid:
    """1D stepping stone."""
    x = np.arange(n, dtype=float)
    coords = np.stack([x, np.zeros(n)], axis=1)
    nb = [[j for j in (i - 1, i + 1) if 0 <= j < n] for i in range(n)]
    return Grid(
        coords=coords,
        neighbours=nb,
        distance=np.abs(x[:, None] - x[None, :]),
        area=np.ones(n),
        name=f"chain{n}",
    )


def lattice(m: int = 6) -> Grid:
    """2D square lattice, 4-neighbour, non-periodic."""
    ii, jj = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    coords = np.stack([ii.ravel(), jj.ravel()], axis=1).astype(float)
    K = m * m

    def cell(a: int, b: int) -> int:
        return a * m + b

    nb = []
    for a in range(m):
        for b in range(m):
            row = []
            for da, db in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                if 0 <= a + da < m and 0 <= b + db < m:
                    row.append(cell(a + da, b + db))
            nb.append(sorted(row))

    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt((diff**2).sum(-1))

    # link each cell to its 2x2 parent block, for multiresolution tests
    parent = None
    if m % 2 == 0:
        parent = np.array([(a // 2) * (m // 2) + (b // 2) for a in range(m) for b in range(m)])

    return Grid(
        coords=coords,
        neighbours=nb,
        distance=dist,
        area=np.ones(K),
        name=f"lattice{m}x{m}",
        parent_of=parent,
    )


def rect_grid(rows: int, cols: int) -> Grid:
    """Rectangular 4-neighbour lattice; deme id = ``row * cols + col``.

    The ``rows x cols`` generalisation of the square ``lattice``.
    """
    coords = np.array([[r, c] for r in range(rows) for c in range(cols)], float)
    idx = lambda r, c: r * cols + c
    nb = [sorted(idx(r + dr, c + dc)
                 for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                 if 0 <= r + dr < rows and 0 <= c + dc < cols)
          for r in range(rows) for c in range(cols)]
    d = coords[:, None, :] - coords[None, :, :]
    return Grid(coords=coords, neighbours=nb,
                distance=np.sqrt((d ** 2).sum(-1)),
                area=np.ones(rows * cols), name=f"lattice{rows}x{cols}")


def stack_species(base: Grid, k: int) -> Grid:
    """``k`` stacked copies of ``base`` -- one layer per species, plus
    interlayer edges between co-located demes.

    Cell id = ``species * K + deme`` (layer 0 first). Within-layer adjacency
    is the base grid's; every pair of layers is additionally joined at each
    deme (the introgression edges -- always present in the stencil, activity
    is a property of the *rates*, see ``params.species``). ``distance`` is
    the base metric tiled, NOT recomputed from coordinates, so a
    non-Euclidean base metric survives; interlayer edges have distance 0.

    Do **not** build a ``ColonizationRate`` on a stacked grid: its edge costs
    are geometric distances, and zero-length interlayer edges would let a
    front teleport between layers for free. Colonisation fronts live on the
    base grid (``params.species.MultiColonization``).
    """
    if k < 1:
        raise ValueError(f"need k >= 1 species, got {k}")
    K = base.n_cells
    nb = [sorted([s * K + j for j in base.neighbours[d]]
                 + [s2 * K + d for s2 in range(k) if s2 != s])
          for s in range(k) for d in range(K)]
    return Grid(coords=np.tile(base.coords, (k, 1)),
                neighbours=nb,
                distance=np.tile(base.distance, (k, k)),
                area=np.tile(base.area, k),
                name=f"{base.name}_x{k}")


def species_of(cell, K: int):
    """Layer index of a stacked-grid cell (or array of cells)."""
    return np.asarray(cell) // K


def deme_of(cell, K: int):
    """Base-grid deme of a stacked-grid cell (or array of cells)."""
    return np.asarray(cell) % K


def from_neighbours(coords, neighbours, area=None, name: str = "custom") -> Grid:
    """Arbitrary deme graph from coordinates and an adjacency list.

    ``coords`` is ``(K, 2)``; ``neighbours[i]`` lists the demes adjacent to
    ``i`` (self excluded). Adjacency must be symmetric: directionality belongs
    to the migration rates, not the graph. Distances are Euclidean from
    ``coords``; pass ``area`` for non-uniform deme areas.
    """
    coords = np.asarray(coords, dtype=float)
    K = coords.shape[0]
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"coords must be (K, 2), got {coords.shape}")
    if len(neighbours) != K:
        raise ValueError(f"need one neighbour list per deme ({K}), "
                         f"got {len(neighbours)}")
    nb = [sorted(int(j) for j in row) for row in neighbours]
    for i, row in enumerate(nb):
        for j in row:
            if j == i:
                raise ValueError(f"deme {i} lists itself as a neighbour")
            if not 0 <= j < K:
                raise ValueError(f"deme {i} lists out-of-range neighbour {j}")
            if i not in nb[j]:
                raise ValueError(
                    f"adjacency is not symmetric: {i} lists {j} but not "
                    f"vice versa")
    d = coords[:, None, :] - coords[None, :, :]
    return Grid(coords=coords, neighbours=nb,
                distance=np.sqrt((d ** 2).sum(-1)),
                area=np.ones(K) if area is None else np.asarray(area, float),
                name=name)
