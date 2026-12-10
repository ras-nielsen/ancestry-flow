"""Spatial grid container, shared by the toy grids and the H3 grid."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..model.transition import Stencil


@dataclass(frozen=True)
class Grid:
    """A discretised space.

    Attributes
    ----------
    coords : (K, 2)
        Cell centres. Lat/lon in degrees for the H3 grid, arbitrary planar units
        for the toy grids.
    neighbours : list[list[int]]
        Adjacency, excluding self.
    distance : (K, K)
        Pairwise distance between centres, in the grid's own units (km for H3).
        Dense; only materialised for the small grids and used to build kernels.
    area : (K,)
        Cell area, used when splitting population sizes across a resolution step.
    name : str
    parent_of : (K,) int or None
        Index into the next coarser grid, for the multiresolution scheme.
    """

    coords: np.ndarray
    neighbours: list[list[int]]
    distance: np.ndarray
    area: np.ndarray
    name: str = "grid"
    parent_of: np.ndarray | None = None
    _stencil: list = field(default_factory=list, repr=False, compare=False)

    @property
    def n_cells(self) -> int:
        return int(self.coords.shape[0])

    def stencil(self, include_self: bool = True) -> Stencil:
        """Cached sparse pattern from the adjacency list."""
        if not self._stencil:
            self._stencil.append(Stencil.from_neighbours(self.neighbours, include_self))
        return self._stencil[0]

    def children_of(self, n_parent: int) -> list[list[int]]:
        """Invert ``parent_of`` for upsampling."""
        if self.parent_of is None:
            raise ValueError(f"grid {self.name!r} has no parent linkage")
        out: list[list[int]] = [[] for _ in range(n_parent)]
        for child, parent in enumerate(self.parent_of):
            out[int(parent)].append(child)
        return out
