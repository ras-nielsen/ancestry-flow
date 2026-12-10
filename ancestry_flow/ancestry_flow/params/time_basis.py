"""Temporal bases for the size field.

Integration steps and parameters are kept separate. Steps control
discretisation accuracy (the recursion is first order in ``dt``, so steps must
be fine, especially near the present); parameters should follow what the data
can resolve, which is set by the coalescence bins. Per-step size parameters are
mostly unidentified.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from ..model.time_grid import TimeGrid


@dataclass(frozen=True)
class TimeBasis:
    """Maps coefficients to a per-step field: ``log_N[:, k] = matrix @ coef[:, k]``.

    ``matrix`` has shape ``(n_time, n_coef)`` with ``n_time = T + 1`` -- the ``T``
    spatial steps plus the boundary size handed to the ancestral phase.
    """

    matrix: np.ndarray
    name: str

    @property
    def n_time(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def n_coef(self) -> int:
        return int(self.matrix.shape[1])

    def expand(self, coef: jnp.ndarray) -> jnp.ndarray:
        """``(n_coef, K) -> (n_time, K)``."""
        return jnp.asarray(self.matrix) @ coef

    def project(self, log_N: np.ndarray) -> np.ndarray:
        """Least-squares inverse of :meth:`expand`; used to initialise from a truth."""
        return np.linalg.lstsq(self.matrix, np.asarray(log_N), rcond=None)[0]


def bin_resolution(time: TimeGrid) -> TimeBasis:
    """Piecewise constant on the coalescence bins, plus a free boundary size.

    The default: within a bin only the total hazard is visible, so finer
    temporal parameters are not identified.
    """
    T = time.n_steps
    n_coef = time.n_spatial_bins + 1
    M = np.zeros((T + 1, n_coef))
    M[np.arange(T), time.bin_of_step] = 1.0
    M[T, -1] = 1.0  # boundary size is its own parameter
    return TimeBasis(matrix=M, name="bin_resolution")


def epoch_slices(time: TimeGrid, boundaries) -> list[slice]:
    """Step-index slices of the epochs delimited by ``boundaries``.

    ``boundaries`` are the interior epoch limits in generations, strictly
    increasing and strictly inside ``(0, t_spatial)``; epoch 0 is the most
    recent. Each boundary must coincide exactly with a step edge -- epochs are
    unions of whole steps, anything else would change the numerics. A boundary
    that is a step edge but not a *bin* edge is allowed with a warning: within
    a coalescence bin only the total hazard is visible, so an epoch contrast
    that lives inside one bin is unidentifiable by construction.
    """
    b = np.asarray(boundaries, dtype=float)
    if b.ndim != 1 or b.size < 1:
        raise ValueError("boundaries must be a non-empty 1-D sequence")
    if not np.all(np.diff(b) > 0):
        raise ValueError("boundaries must be strictly increasing")
    if b[0] <= 0 or b[-1] >= time.t_spatial:
        raise ValueError(
            f"boundaries must lie strictly inside (0, {time.t_spatial:g})")
    idx = []
    for t in b:
        hits = np.flatnonzero(np.isclose(time.edges, t, rtol=1e-12, atol=1e-9))
        if hits.size != 1:
            raise ValueError(
                f"epoch boundary {t:g} does not coincide with a step edge; "
                "epochs are unions of whole steps. Nearest edges: "
                f"{time.edges[np.argsort(np.abs(time.edges - t))[:2]]}")
        idx.append(int(hits[0]))
        if not np.any(np.isclose(time.bin_edges, t, rtol=1e-12, atol=1e-9)):
            import warnings

            warnings.warn(
                f"epoch boundary {t:g} is not a coalescence-bin edge: the "
                "epoch contrast inside that bin is unidentifiable "
                "(within-bin directions are invisible to the observable)",
                stacklevel=2)
    cuts = [0, *idx, time.n_steps]
    if any(hi <= lo for lo, hi in zip(cuts[:-1], cuts[1:])):
        raise ValueError("every epoch must contain at least one step")
    return [slice(lo, hi) for lo, hi in zip(cuts[:-1], cuts[1:])]


def epochs(time: TimeGrid, boundaries) -> TimeBasis:
    """Piecewise constant on user-specified epochs, one column per epoch.

    ``n_coef = len(boundaries) + 1``; epoch 0 is the most recent, the boundary
    row (index ``T``) belongs to the deepest epoch. With
    ``FitSpec(fit_size=True)`` this makes ``theta["N"]`` an
    ``(n_epochs, K)`` array of per-epoch log deme sizes; the matching
    migration parameterisation is
    :class:`params.edge_migration.EpochEdgeMigration`.
    """
    sl = epoch_slices(time, boundaries)
    T = time.n_steps
    M = np.zeros((T + 1, len(sl)))
    for e, s in enumerate(sl):
        M[s, e] = 1.0
    M[T, -1] = 1.0
    return TimeBasis(matrix=M, name=f"epochs{len(sl)}")


def spline(time: TimeGrid, n_coef: int = 10, degree: int = 3) -> TimeBasis:
    """Cubic B-spline in ``log(1 + t)``, for a size history smooth by construction.

    Smoothness is imposed by the basis, so no roughness penalty is needed. Log
    time because coalescence resolution is log-spaced.
    """
    from scipy.interpolate import BSpline

    if n_coef <= degree:
        raise ValueError(f"need n_coef > degree, got {n_coef} <= {degree}")

    mid = 0.5 * (time.edges[:-1] + time.edges[1:])
    x = np.log1p(np.concatenate([mid, time.edges[-1:]]))

    n_interior = n_coef - degree - 1
    interior = np.quantile(x, np.linspace(0, 1, n_interior + 2)[1:-1]) if n_interior > 0 else []
    knots = np.concatenate([[x[0]] * (degree + 1), interior, [x[-1]] * (degree + 1)])
    M = np.asarray(BSpline.design_matrix(np.clip(x, x[0], x[-1]), knots, degree).todense())
    return TimeBasis(matrix=M, name=f"spline{n_coef}")
