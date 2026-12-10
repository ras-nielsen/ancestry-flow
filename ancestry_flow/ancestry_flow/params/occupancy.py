"""Monotone occupancy: once a deme is settled it stays settled.

Each deme has one parameter, its arrival time ``a_k`` (generations before
present), and occupancy is the fraction of each step during which the deme
existed::

    pi(t, k) = clip( (a_k - e_t) / (e_{t+1} - e_t), 0, 1 )

i.e. 0 before arrival, 1 after, intermediate only in the step containing
``a_k``. Occupancy is monotone in ``t``, so every parameter vector is a
colonisation history; this removes the many incoherent directions (demes
switching on and off repeatedly) that make a free per-(time, deme) occupancy
field a rugged optimisation surface.

Must match the occupancy definition in :mod:`params.colonization` exactly, so
that the two parameterisations are directly comparable.

Gradient: ``pi`` is piecewise-linear in ``a_k`` with derivative ``1/dt`` inside
the step being crossed, so an empty deme is never stuck at zero gradient (unlike
a free field); the gradient is localised to one step per deme.

Modelling assumption: forbids abandonment and recolonisation. Correct for a
single expansion wave, wrong for histories with retreats (e.g. refugia).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from ..model.time_grid import TimeGrid
from .colonization import LOG_PI_FLOOR


@dataclass(frozen=True)
class MonotoneOccupancy:
    """One arrival time per deme.

    Arrival times are carried in units of the spatial phase duration, so the free
    parameters are O(1) and a single optimiser learning rate is appropriate for
    all of them. ``v_k = 1`` means the deme was settled at the start of the
    spatial phase; ``v_k > 1`` means it was occupied throughout; ``v_k < 0`` means
    it was never occupied.
    """

    time: TimeGrid

    def n_params(self, n_cells: int) -> int:
        return n_cells

    def arrival(self, v: jnp.ndarray) -> jnp.ndarray:
        """Arrival times in generations before present."""
        return self.time.t_spatial * v

    def log_pi(self, v: jnp.ndarray) -> jnp.ndarray:
        """``(T+1, K)`` log occupancy: the fraction of each step the deme existed.

        Entries ``0..T-1`` are step fractions; entry ``T`` is occupancy at the deep
        boundary, occupied only where arrival predates the spatial phase entirely.
        """
        a = self.arrival(v)[None, :]
        edges = jnp.asarray(self.time.edges, dtype=a.dtype)
        lo, hi = edges[:-1, None], edges[1:, None]

        frac = jnp.clip((a - lo) / (hi - lo), 0.0, 1.0)  # (T, K)
        boundary = (a > edges[-1]).astype(frac.dtype)  # (1, K)
        pi = jnp.concatenate([frac, boundary], axis=0)  # (T+1, K)

        # Floor rather than -inf (as in colonization.log_pi); the inner where keeps
        # log away from zero, since exp(LOG_PI_FLOOR) underflows in float32.
        positive = pi > 0.0
        return jnp.where(positive, jnp.log(jnp.where(positive, pi, 1.0)), LOG_PI_FLOOR)

    def from_arrival(self, arrival: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`arrival`, for initialising at a known truth."""
        return np.asarray(arrival) / self.time.t_spatial

    def switches(self, v: jnp.ndarray) -> int:
        """Number of occupancy transitions; at most one per deme by construction."""
        pi = np.exp(np.asarray(self.log_pi(v)))[: self.time.n_steps]
        occupied = pi > 0.5
        return int(np.abs(np.diff(occupied.astype(int), axis=0)).sum())
