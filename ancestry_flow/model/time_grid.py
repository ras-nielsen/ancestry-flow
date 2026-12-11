"""Time discretisation and coalescence-time bins.

Conventions used everywhere in this package:

* ``t = 0`` is the present. ``t`` increases into the past.
* The *spatial phase* covers steps ``t = 0 .. T-1``, spanning absolute time
  ``[0, T_spatial]`` in generations. Step ``t`` has duration ``dt[t]``.
* The *ancestral phase* is deeper than ``T_spatial``, panmictic, and handled by
  ``model.ancestral``. It has its own steps and its own bins.

Bins.  The ancestral phase has its own bins (a single catch-all after
``T_spatial`` would make ``N_anc`` unidentifiable: every surviving pair lands
there regardless of ``N_anc``).  Only the tail beyond ``T_ancestral`` is a
catch-all.  Bin layout::

    [ 0 .. n_spatial_bins )                          spatial phase
    [ n_spatial_bins .. n_spatial_bins + n_anc_bins ) ancestral phase
    [ last ]                                          catch-all beyond T_ancestral

Every bin edge is exactly a step edge, in both phases; this is asserted at
construction, because a bin boundary inside a step would smear coalescence mass
across bins.

Bins are data, steps are a numerical choice
------------------------------------------
Bin edges are the resolution of the coalescence-time data and are never chosen
by the model. ``build_time_grid`` *requires* ``bin_edges`` and subdivides each
bin into an integer number of steps, so changing ``dt`` cannot change the
observable. Do not add a mode that derives bins from steps: comparisons across
step lengths would then compare different quantities.
:func:`geometric_bin_edges` builds a log-spaced layout as an explicit array.

The step length is set by the caller with ``dt_max`` or ``steps_per_bin``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TimeGrid:
    """Steps and bins for both phases.

    Attributes
    ----------
    dt : (T,)
        Spatial-phase step durations, generations.
    edges : (T+1,)
        Spatial-phase step edges, generations from the present. ``edges[0] == 0``.
    bin_of_step : (T,) int
        Index of the bin containing each spatial step.
    dt_anc : (T_anc,)
        Ancestral-phase step durations, generations.
    bin_of_anc_step : (T_anc,) int
        Bin index for each ancestral step (already offset by ``n_spatial_bins``).
    bin_edges : (n_bins,)
        Left edge of every bin including the catch-all. The catch-all is
        unbounded above, so there is no right edge for it and no finite midpoint;
        anything averaging over bins must exclude it.
    generation_time : float
        Years per generation, used for reporting dates.
    """

    dt: np.ndarray
    edges: np.ndarray
    bin_of_step: np.ndarray
    dt_anc: np.ndarray
    bin_of_anc_step: np.ndarray
    bin_edges: np.ndarray
    n_spatial_bins: int
    n_anc_bins: int
    generation_time: float

    # -- shape helpers ---------------------------------------------------

    @property
    def n_steps(self) -> int:
        return int(self.dt.shape[0])

    @property
    def n_anc_steps(self) -> int:
        return int(self.dt_anc.shape[0])

    @property
    def n_bins(self) -> int:
        """Total channels carried by the binned recursion, including catch-all."""
        return self.n_spatial_bins + self.n_anc_bins + 1

    @property
    def catchall(self) -> int:
        return self.n_bins - 1

    @property
    def t_spatial(self) -> float:
        return float(self.edges[-1])

    # -- derived arrays --------------------------------------------------

    def bin_indicator(self) -> np.ndarray:
        """(n_bins, T) one-hot: does spatial step ``t`` source into bin ``b``.

        Only spatial bins are ever sourced by the spatial scan; ancestral and
        catch-all rows are identically zero and are filled by the initial
        condition from ``model.ancestral``.
        """
        ind = np.zeros((self.n_bins, self.n_steps))
        ind[self.bin_of_step, np.arange(self.n_steps)] = 1.0
        return ind

    def bin_midpoints(self) -> np.ndarray:
        """(n_bins,) geometric midpoints; ``nan`` for the unbounded catch-all."""
        lo = self.bin_edges
        hi = np.concatenate([self.bin_edges[1:], [np.nan]])
        mid = np.sqrt(np.where(lo > 0, lo, np.nan) * hi)
        mid[0] = 0.5 * hi[0]  # first bin starts at 0, geometric mean undefined
        return mid

    def finite_bins(self) -> np.ndarray:
        """Boolean mask of bins with a finite midpoint (i.e. all but catch-all)."""
        m = np.ones(self.n_bins, dtype=bool)
        m[self.catchall] = False
        return m

    def years(self, generations: np.ndarray) -> np.ndarray:
        return generations * self.generation_time


def geometric_bin_edges(
    t_spatial: float,
    n_spatial_bins: int,
    t_ancestral: float,
    n_anc_bins: int,
    t_first: float | None = None,
) -> np.ndarray:
    """Log-spaced bin left-edges spanning both phases, plus the catch-all edge.

    For benchmarks and tests; real analyses pass their own bins. Kept separate
    from :func:`build_time_grid` so the bins are a fixed input that can be reused
    across step lengths.

    Returns ``n_spatial_bins + n_anc_bins + 1`` edges: the last is the left edge of
    the unbounded catch-all beyond ``t_ancestral``.
    """
    if not 0 < t_spatial < t_ancestral:
        raise ValueError(f"need 0 < t_spatial < t_ancestral, got {t_spatial}, {t_ancestral}")
    if n_spatial_bins < 1 or n_anc_bins < 1:
        raise ValueError("need at least one bin in each phase")
    first = t_spatial / n_spatial_bins if t_first is None else t_first
    spatial = np.concatenate([[0.0], np.geomspace(first, t_spatial, n_spatial_bins)[:-1]])
    anc = np.geomspace(t_spatial, t_ancestral, n_anc_bins + 1)[:-1]
    return np.concatenate([spatial, anc, [t_ancestral]])


def uniform_bin_edges(
    t_spatial: float,
    n_spatial_bins: int,
    t_ancestral: float,
    n_anc_bins: int,
) -> np.ndarray:
    """Equally-spaced spatial bins, log-spaced ancestral ones.

    For convergence and invariance tests, where a constant per-step migration
    probability must be expressible at every depth (geometric bins make deep
    steps longer than ``1/m``).
    """
    if not 0 < t_spatial < t_ancestral:
        raise ValueError(f"need 0 < t_spatial < t_ancestral, got {t_spatial}, {t_ancestral}")
    spatial = np.linspace(0.0, t_spatial, n_spatial_bins + 1)[:-1]
    anc = np.geomspace(t_spatial, t_ancestral, n_anc_bins + 1)[:-1]
    return np.concatenate([spatial, anc, [t_ancestral]])


def build_time_grid(
    *,
    bin_edges: np.ndarray,
    t_spatial: float,
    generation_time: float = 29.0,
    steps_per_bin: int | np.ndarray | None = None,
    dt_max: float | None = None,
    anc_steps_per_bin: int | np.ndarray | None = None,
    anc_dt_max: float | None = None,
) -> TimeGrid:
    """Construct the two-phase grid from **given** bins.

    Parameters
    ----------
    bin_edges :
        Left edge of every bin, ascending, starting at 0. The last entry is the
        left edge of the unbounded catch-all. Comes from whatever estimated the
        coalescence times; :func:`geometric_bin_edges` builds a default layout.
    t_spatial :
        Boundary between the structured and panmictic phases. **Must be one of
        ``bin_edges``** (a phase boundary inside a bin would smear coalescence
        mass across the two).
    steps_per_bin, dt_max :
        Resolution of the spatial phase. ``steps_per_bin`` takes an integer or
        one per bin; ``dt_max`` bounds the step length in generations and gives
        each bin ``ceil(width / dt_max)`` steps. Exactly one of them.
    anc_steps_per_bin, anc_dt_max :
        The same for the ancestral phase, optional: the phase is panmictic, so ``ancestral_bin_mass`` is exact for any step length with
        constant ``N``; more steps only add free ``N_anc`` parameters. Default
        one step per bin.

    Refining any of these leaves ``bin_edges`` unchanged.

    Giving neither ``steps_per_bin`` nor ``dt_max`` is an error: one step per
    bin would usually be far too coarse.
    """
    be = np.asarray(bin_edges, dtype=float)
    if be.ndim != 1 or len(be) < 3:
        raise ValueError("bin_edges must be 1-D with at least three entries")
    if not np.all(np.diff(be) > 0):
        raise ValueError("bin_edges must be strictly increasing")
    if be[0] != 0.0:
        raise ValueError(f"bin_edges must start at 0, got {be[0]}")

    hit = np.flatnonzero(np.isclose(be, t_spatial, rtol=1e-12, atol=1e-12))
    if hit.size != 1:
        raise ValueError(
            f"t_spatial={t_spatial} must be exactly one of bin_edges; a phase "
            f"boundary inside a bin would smear coalescence mass across it. "
            f"Nearest edges: {be[max(0, np.searchsorted(be, t_spatial) - 1):][:2]}"
        )
    i_sp = int(hit[0])
    if i_sp < 1 or i_sp > len(be) - 2:
        raise ValueError("t_spatial must leave at least one bin in each phase")

    if steps_per_bin is None and dt_max is None:
        raise ValueError(
            "no resolution for the spatial phase: pass dt_max or steps_per_bin. "
            "There is no default -- one step per bin would be a 15-step spatial "
            "phase where the data may need 2,000."
        )
    if steps_per_bin is not None and dt_max is not None:
        raise ValueError("pass at most one of steps_per_bin and dt_max")

    edges, bin_of_step, _ = _steps_from_bins(be[: i_sp + 1], steps_per_bin, dt_max)
    anc_rel, bin_of_anc_step, _ = _steps_from_bins(
        be[i_sp:] - t_spatial, anc_steps_per_bin, anc_dt_max
    )
    anc_edges = anc_rel + t_spatial

    n_spatial_bins = i_sp
    grid = TimeGrid(
        dt=np.diff(edges),
        edges=edges,
        bin_of_step=bin_of_step,
        dt_anc=np.diff(anc_edges),
        bin_of_anc_step=bin_of_anc_step + n_spatial_bins,
        bin_edges=be,
        n_spatial_bins=n_spatial_bins,
        n_anc_bins=len(be) - 1 - n_spatial_bins,
        generation_time=generation_time,
    )
    _validate(grid, edges, anc_edges)
    return grid


def _steps_from_bins(
    bin_edges: np.ndarray,
    steps_per_bin: int | np.ndarray | None,
    dt_max: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subdivide fixed bins into steps. Returns ``(edges, bin_of_step, bin_left)``.

    Steps are built from the bin edges (not snapped to them), so every bin edge
    is exactly a step edge and ``dt`` can be refined without changing the bins.
    """
    if bin_edges.ndim != 1 or len(bin_edges) < 2:
        raise ValueError("spatial_bin_edges needs at least two entries")
    if not np.all(np.diff(bin_edges) > 0):
        raise ValueError("spatial_bin_edges must be strictly increasing")
    if bin_edges[0] != 0.0:
        raise ValueError(f"spatial_bin_edges must start at 0, got {bin_edges[0]}")

    n_bins = len(bin_edges) - 1
    width = np.diff(bin_edges)

    if dt_max is not None:
        if dt_max <= 0:
            raise ValueError(f"dt_max must be positive, got {dt_max}")
        k = np.maximum(1, np.ceil(width / dt_max)).astype(int)
    elif steps_per_bin is None:
        k = np.ones(n_bins, dtype=int)
    else:
        k = np.broadcast_to(np.asarray(steps_per_bin, dtype=int), (n_bins,)).copy()
        if np.any(k < 1):
            raise ValueError("steps_per_bin must be at least 1 in every bin")

    edges = np.concatenate(
        [np.linspace(bin_edges[b], bin_edges[b + 1], k[b] + 1)[:-1] for b in range(n_bins)]
        + [bin_edges[-1:]]
    )
    return edges, np.repeat(np.arange(n_bins), k), bin_edges[:-1]


def _validate(grid: TimeGrid, edges: np.ndarray, anc_edges: np.ndarray) -> None:
    """Consistency checks on a newly built grid."""
    assert np.isclose(grid.dt.sum(), grid.t_spatial), "spatial dt must sum to T_spatial"
    assert np.all(grid.dt > 0), "step durations must be positive"
    assert np.all(grid.dt_anc > 0)

    # every bin is a contiguous run of steps
    assert np.all(np.diff(grid.bin_of_step) >= 0), "bins must be contiguous in time"
    assert np.all(np.diff(grid.bin_of_anc_step) >= 0)
    assert grid.bin_of_step[0] == 0, "first step must be in the first bin"

    # every bin edge coincides with a step edge, to floating-point equality
    all_edges = np.concatenate([edges, anc_edges])
    for e in grid.bin_edges[:-1]:
        assert np.any(np.isclose(all_edges, e, rtol=1e-12, atol=1e-12)), (
            f"bin edge {e} is not a step edge"
        )

    assert np.all(np.diff(grid.bin_edges) > 0), "bin edges must be increasing"
    assert grid.n_bins == grid.n_spatial_bins + grid.n_anc_bins + 1
