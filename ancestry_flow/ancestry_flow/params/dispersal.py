"""Dispersal field parameterisation.

    log D[t, j, i] = log kappa(dist[i,j]; lambda[t]) + c[t, i] + c[t, j]

* ``kappa`` -- a distance kernel: a **mixture** of a local component and a
  small-weight heavy tail, so that distant regions remain reachable.
* ``c[t, k]`` -- per-pixel log conductance, entering symmetrically so that a
  poorly-connected pixel is hard to leave *and* hard to enter. Asymmetric
  conductance is expressible only through the covariate term.

Conductance is confounded with population size: pairwise coalescence times
mostly see their product.

Everything is destination-indexed on the stencil, ``(T, K, s)``, as consumed by
``transition.backward_matrix_sparse`` (no transpose in the hot loop).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from ..grid.base import Grid
from ..model.transition import Stencil
from .time_basis import TimeBasis


@dataclass(frozen=True)
class MixtureKernel:
    """Local component plus a heavy tail, weights fixed and interpretable.

    ``log kappa(d) = log( (1 - w) * exp(-d / scale) + w * (1 + d / scale)^-alpha )``

    The tail weight ``w`` is fixed rather than fitted: it is weakly identified
    but strongly influential.
    """

    scale: float = 1.0
    tail_weight: float = 1e-3
    tail_exponent: float = 2.0

    def log_kappa(self, dist: jnp.ndarray, log_scale: jnp.ndarray | None = None) -> jnp.ndarray:
        scale = self.scale * jnp.exp(log_scale) if log_scale is not None else self.scale
        d = dist / scale
        local = (1.0 - self.tail_weight) * jnp.exp(-d)
        tail = self.tail_weight * (1.0 + d) ** (-self.tail_exponent)
        return jnp.log(local + tail)


@dataclass(frozen=True)
class DispersalParameterisation:
    """Builds ``log_D_sp`` of shape ``(T, K, s)`` from conductance coefficients.

    Attributes
    ----------
    stencil, grid, basis : fixed structure
    kernel : distance kernel
    stencil_distance : (K, s)
        Precomputed distances from each destination to its stencil sources.
    """

    stencil: Stencil
    grid: Grid
    basis: TimeBasis
    kernel: MixtureKernel
    stencil_distance: np.ndarray

    @staticmethod
    def build(grid: Grid, basis: TimeBasis, kernel: MixtureKernel | None = None):
        st = grid.stencil()
        K, s = st.idx.shape
        dist = np.zeros((K, s))
        for i in range(K):
            for a in range(s):
                dist[i, a] = grid.distance[i, st.idx[i, a]] if st.mask[i, a] else 0.0
        return DispersalParameterisation(
            stencil=st,
            grid=grid,
            basis=basis,
            kernel=kernel or MixtureKernel(scale=float(np.median(dist[dist > 0]) or 1.0)),
            stencil_distance=dist,
        )

    @property
    def n_cells(self) -> int:
        return self.stencil.n_cells

    def n_params(self) -> int:
        return self.basis.n_coef * self.n_cells

    def zero_coefficients(self) -> jnp.ndarray:
        """Uniform conductance -- the natural uninformative starting point."""
        return jnp.zeros((self.basis.n_coef, self.n_cells))

    def self_slot(self) -> np.ndarray:
        """``(K, s)`` boolean: which stencil slot of each destination is itself.

        Read off the indices rather than assuming slot 0 (true for
        ``Stencil.from_neighbours`` but not guaranteed). The mask is required:
        padded slots carry index 0, so without it cell 0's padding would count
        as self-transitions.
        """
        idx_is_self = self.stencil.idx == np.arange(self.stencil.n_cells)[:, None]
        return idx_is_self & self.stencil.mask

    def log_rate_for(
        self, m_per_generation: float, log_kernel_scale: jnp.ndarray | None = None
    ) -> jnp.ndarray:
        """``log_rate`` putting a nearest neighbour at ``m_per_generation``.

        Matches ``simple.stepping_stone`` built from the same number. Depends on
        ``log_kernel_scale`` (the kernel value at the nearest neighbour moves
        with it), so recompute rather than cache if the scale is fitted.
        """
        d = self.stencil_distance[self.stencil.mask & ~self.self_slot()]
        k_nn = self.kernel.log_kappa(jnp.asarray(float(d.min())), log_kernel_scale)
        return jnp.log(m_per_generation) - k_nn

    def to_log_D(
        self,
        conductance_coef: jnp.ndarray,
        dt: jnp.ndarray,
        log_kernel_scale: jnp.ndarray | None = None,
        log_rate: jnp.ndarray | None = None,
        conductance: jnp.ndarray | None = None,
        link: str = "log",
    ) -> jnp.ndarray:
        """``(n_coef, K) -> (T, K, s)`` destination-indexed log dispersal.

        ``conductance_coef`` are coefficients in the temporal basis, per pixel.
        The expansion drops the boundary row: dispersal is defined on steps, and
        there are ``T`` of them against ``T + 1`` size entries.

        The kernel gives a dispersal **rate per generation**, so off-diagonal
        entries scale with ``dt`` while the self-entry does not::

            M[i, j] ~ N_j kappa(d_ij) exp(c_i + c_j) * rate * dt      j != i
            M[i, i] ~ N_i exp(2 c_i)                                  (kappa(0) = 1)

        so ``M`` tends to the identity as ``dt -> 0``. Without the ``dt`` factor
        the field would be a per-step probability and refining ``dt`` would
        change the migration rate.

        ``log_rate`` sets the overall migration level (log, per generation),
        separately from the kernel ``scale``, which controls only the shape of
        the decay with distance.
        """
        # Conductance either from free coefficients in the temporal basis, or as a
        # ready-made field from covariates (see ConductanceCovariates).
        if conductance is not None:
            c = jnp.asarray(conductance)
            if c.ndim == 1:
                c = jnp.broadcast_to(c, (dt.shape[0] + 1, c.shape[0]))
            c = c[:-1]
        else:
            c = self.basis.expand(conductance_coef)[:-1]  # (T, K)
        if link not in LINKS:
            raise ValueError(f"link must be one of {LINKS}, got {link!r}")
        idx = jnp.asarray(self.stencil.idx)
        dist = jnp.asarray(self.stencil_distance)

        log_k = self.kernel.log_kappa(dist, log_kernel_scale)  # (K, s)
        # conductance of the destination i and of the source idx[i, a]
        c_dest = c[:, :, None]  # (T, K, 1)
        c_src = c[:, idx]  # (T, K, s)

        step = jnp.log(jnp.asarray(dt))[:, None, None]  # (T, 1, 1)
        if log_rate is not None:
            step = step + log_rate
        moved = jnp.where(jnp.asarray(self.self_slot())[None], 0.0, step)  # (T, K, s)

        if link == "log":
            # multiplicative: exp(c_i + c_j), positive for any coefficient
            pair = c_dest + c_src
        else:
            # additive on the rate: (c_i + c_j)/2, floored because an
            # unconstrained coefficient can make it negative. Hitting the floor
            # indicates the wrong link for this covariate.
            pair = jnp.log(jnp.maximum(0.5 * (c_dest + c_src), LINEAR_FLOOR))

        log_D = log_k[None] + pair + moved
        return jnp.where(jnp.asarray(self.stencil.mask)[None], log_D, -690.0)


LINKS = ("log", "linear")
"""How a per-pixel covariate enters the migration rate.

``"log"`` (default)
    ``m_ij ~ kappa(d_ij) * exp(beta . (v_i + v_j))``. Multiplicative; positive
    for any coefficient. Same form as the free conductance field.

``"linear"``
    ``m_ij ~ kappa(d_ij) * (beta . v_i + beta . v_j) / 2``. Additive on the rate
    itself. The rate can go negative, so it is floored at :data:`LINEAR_FLOOR`;
    a fit sitting on the floor indicates the wrong link.
"""

LINEAR_FLOOR = 1e-12
"""Smallest pair-average allowed under the linear link, so log is never given zero."""


@dataclass(frozen=True)
class ConductanceCovariates:
    """Per-pixel conductance built from known covariates, not fitted freely.

    Replaces the free ``c[t, k]`` field (``n_coef x K`` numbers) with one
    coefficient per covariate.

    Attributes
    ----------
    values : (n_cov, K) or (n_cov, T+1, K)
        Fitted covariates. Static ones are broadcast over time.
    offset : (K,) or (T+1, K), optional
        Fixed contribution added to the conductance, with no free coefficient.
        Required for the linear link (otherwise ``beta`` is an overall scale
        that cancels in the backward matrix's normalisation).
    link : see :data:`LINKS`
    """

    values: np.ndarray
    offset: np.ndarray | None = None
    link: str = "log"

    def __post_init__(self) -> None:
        if self.link not in LINKS:
            raise ValueError(f"link must be one of {LINKS}, got {self.link!r}")
        if np.asarray(self.values).ndim not in (2, 3):
            raise ValueError("values must be (n_cov, K) or (n_cov, T+1, K)")
        if self.link == "linear" and self.offset is None:
            raise ValueError(
                "the linear link needs an offset, or beta is exactly unidentifiable. "
                "With c = beta.v the pair term is log(0.5*beta*(v_i+v_j)) = log(beta) "
                "+ log(0.5*(v_i+v_j)), and the log(beta) is the same constant on every "
                "entry, so the backward matrix's softmax cancels it. Measured: the "
                "criterion is flat to the last bit across beta = 0.5 to 4. Pass an "
                "intercept -- offset=np.ones(K) is the usual choice -- so the "
                "covariate changes the rate's shape rather than only its scale."
            )

    @property
    def n_cov(self) -> int:
        return int(np.asarray(self.values).shape[0])

    def field(self, beta: jnp.ndarray) -> jnp.ndarray:
        """``(T+1, K)`` or ``(K,)`` conductance from coefficients.

        Returned in whatever time-shape the covariates have; ``to_log_D`` broadcasts
        a static result over steps.
        """
        v = jnp.asarray(self.values)
        c = jnp.tensordot(jnp.asarray(beta), v, axes=(0, 0))
        if self.offset is not None:
            c = c + jnp.asarray(self.offset)
        return c
