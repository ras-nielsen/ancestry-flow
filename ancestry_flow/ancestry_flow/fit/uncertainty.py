"""Godambe confidence intervals, with the score bootstrapped over genomic blocks.

The objective is a composite likelihood: many pairs share genomes, and
coalescence times are correlated along the sequence. Hence ``H != J`` and
curvature-only intervals are too narrow. The asymptotic variance is the sandwich

    Var(theta-hat) = H^-1 J H^-1,    H = sensitivity,   J = Var(score)

``H`` is the multinomial information from
:func:`diagnostics.identifiability.whitened_jacobian` (``A = sqrt(n/p)
dP/dtheta``, ``FIM = A^T A``). ``J`` is estimated as the empirical covariance
of per-genomic-block score contributions: one gradient per block at a fixed
``theta``, no refitting.

Limitations: the sandwich assumes ``theta-hat`` is the maximiser (local optima
are not covered), and it describes sampling variability around the estimator's
limit, not bias (e.g. from ARG-inference error).

Scale invariance: multiplying all counts by ``c`` gives ``H -> cH``,
``J -> c^2 J``, so the sandwich is unchanged, whereas the naive ``H^-1``
depends on how densely positions are sampled.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from ..diagnostics.identifiability import whitened_jacobian

_TINY = 1e-30


@dataclass
class Sandwich:
    """Sandwich components.

    ``H`` is the curvature (precision if all pairs/positions were independent);
    ``J`` the between-block score covariance. :attr:`inflation` compares them.
    """

    H: np.ndarray             # (n_free, n_free) sensitivity
    J: np.ndarray             # (n_free, n_free) score covariance
    cov: np.ndarray           # (n_free, n_free) sandwich covariance (pseudo-inverse)
    naive_cov: np.ndarray     # (n_free, n_free) H^+, curvature-only (too narrow)
    n_blocks: int
    free: np.ndarray          # boolean mask into the flattened parameter vector
    null_basis: np.ndarray    # (n_null, n_free) directions the data cannot see
    eigenvalues: np.ndarray   # of H, ascending -- the identifiability spectrum

    @property
    def naive_se(self) -> np.ndarray:
        return np.sqrt(np.clip(np.diag(self.naive_cov), 0.0, None))

    @property
    def inflation(self) -> np.ndarray:
        """Ratio of sandwich SE to naive (curvature-only) SE."""
        return self.se / self.naive_se

    @property
    def rank(self) -> int:
        """Directions the data actually constrain, of ``len(free)``."""
        return int(len(self.eigenvalues) - len(self.null_basis))

    def null_overlap(self, a: np.ndarray) -> float:
        """Fraction of the direction ``a`` lying in the unidentified subspace.

        A Wald interval is only meaningful for overlap ~0; otherwise the
        variance is infinite and the pseudo-inverse's finite value is an
        artefact.
        """
        if len(self.null_basis) == 0:
            return 0.0
        a = np.asarray(a, dtype=float)
        a = a / (np.linalg.norm(a) + _TINY)
        return float(np.linalg.norm(self.null_basis @ a))

    @property
    def se(self) -> np.ndarray:
        """Per-coordinate standard errors, ``inf`` where the coordinate is not
        identified."""
        raw = np.sqrt(np.clip(np.diag(self.cov), 0.0, None))
        eye = np.eye(len(raw))
        bad = np.array([self.null_overlap(eye[i]) > 1e-6 for i in range(len(raw))])
        return np.where(bad, np.inf, raw)


def equal_pair_totals(block_counts, pair_weights=None) -> np.ndarray:
    """Rescale ``(n_blocks, P, B)`` counts so each pair's total is the same.

    The fit sums per-pair KL divergences, so every pair counts equally
    (or by ``pair_weights``) whatever its number of genome pairs. Raw counts
    would weight pairs by their totals instead, and the sandwich would then
    describe a different estimator. Block-to-block variation within a pair is
    kept. Pairs with no counts stay zero.
    """
    c = np.asarray(block_counts, dtype=float)
    tot = c.sum(axis=(0, 2))
    w = np.ones_like(tot) if pair_weights is None else np.asarray(pair_weights, float)
    target = w * tot[tot > 0].mean() / w[tot > 0].mean()
    scale = np.where(tot > 0, target / np.where(tot > 0, tot, 1.0), 0.0)
    return c * scale[None, :, None]


def block_scores(predict, theta, block_counts, free: np.ndarray | None = None,
                 sequential: bool = False) -> np.ndarray:
    """``(n_blocks, n_free)`` score contributions of a composite log-likelihood.

    ``block_counts`` is ``(n_blocks, P, B)`` of counts, not proportions. The
    per-block log-likelihood ``sum_p sum_b c_pb log P_pb(theta)`` is additive
    over blocks, so block scores sum to the total score (zero at the maximiser;
    :func:`godambe` checks this).

    ``free`` is a boolean mask over the flattened parameter vector. Use it to
    drop structurally dead coordinates (e.g. ``EdgeMigration.moves()``: self and
    padded stencil slots have zero gradient), which would make ``H`` singular.
    """
    flat, unravel = ravel_pytree(theta)
    counts = jnp.asarray(block_counts, dtype=flat.dtype)

    def loglik(x, c):
        return jnp.sum(c * jnp.log(predict(unravel(x)) + _TINY))

    if sequential:
        # One jitted gradient per block: trades wall time for peak memory
        # (vmap materialises every block's backward pass at once).
        g = jax.jit(jax.grad(loglik))
        scores = np.stack([np.asarray(g(flat, counts[i]))
                           for i in range(counts.shape[0])])
    else:
        scores = np.asarray(
            jax.vmap(jax.grad(loglik), in_axes=(None, 0))(flat, counts))
    return scores if free is None else scores[:, free]


def godambe(predict, theta, block_counts, free: np.ndarray | None = None,
            check_stationary: float | None = 1e-8,
            rank_rtol: float = 1e-10, sequential: bool = False,
            jac_chunk: int | None = None,
            penalty=None, penalty_scale: float = 1.0) -> Sandwich:
    """Assemble ``H^-1 J H^-1`` from per-block score contributions.

    Parameters
    ----------
    predict : callable
        ``theta -> (P, B)`` predicted bin distributions, as from
        :func:`fit.pipeline.make_predictor`.
    theta : pytree
        The fitted parameters. Flattened with ``ravel_pytree``, so the
        coordinate order matches the optimiser's and ``whitened_jacobian``'s.
    block_counts : (n_blocks, P, B)
        Counts per genomic block.
    free :
        Boolean mask over the flattened vector; see :func:`block_scores`.
    check_stationary :
        Warn when a chi-square test of "the total score is zero" has p-value
        below this, i.e. ``theta`` is not the maximiser. ``None`` disables.
    rank_rtol :
        Eigenvalues of ``H`` below this fraction of the largest are treated as
        zero (unidentified directions, projected out).

    Notes
    -----
    ``J`` uses the ``K/(K-1)`` correction for ``K`` blocks and is formed about
    zero, not the mean block score, since the mean is zero at the maximiser.

    ``penalty`` (callable ``theta -> scalar`` on the fitted objective's scale)
    gives the sandwich of the penalised M-estimator; ``penalty_scale`` puts it
    on the count scale of ``block_counts`` (for an equal-pair-weight KL fit,
    the mean per-pair total). Its Hessian is added to ``H``, its gradient enters
    the stationarity test, and ``J`` is unchanged (no sampling variance).
    Omit it only if ``theta`` came from an unpenalised fit.
    """
    flat, unravel = ravel_pytree(theta)
    if np.asarray(flat).dtype != np.float64:
        raise RuntimeError(
            "the sandwich requires float64; call "
            "config.device.configure(Precision.development()) before making arrays"
        )
    counts = np.asarray(block_counts, dtype=float)
    if counts.ndim != 3:
        raise ValueError(f"block_counts must be (n_blocks, P, B), got {counts.shape}")
    n_blocks = counts.shape[0]
    mask = np.ones(np.shape(flat), dtype=bool) if free is None else np.asarray(free)

    U = block_scores(predict, theta, counts, mask,
                     sequential=sequential)                 # (n_blocks, n_free)
    J = U.T @ U * (n_blocks / (n_blocks - 1.0))

    # H: multinomial information with per-pair weights = that pair's total
    # counts, so H and J are on the same scale.
    n_per_pair = counts.sum(axis=(0, 2))
    A, _ = whitened_jacobian(predict, theta, weights=n_per_pair,
                             chunk=jac_chunk)
    H_full = A.T @ A
    H = H_full[np.ix_(mask, mask)]

    g_pen = None
    if penalty is not None:
        pen_of_flat = lambda x: penalty(unravel(x))  # noqa: E731
        g_pen = np.asarray(jax.grad(pen_of_flat)(flat)) * penalty_scale
        H_pen = np.asarray(jax.hessian(pen_of_flat)(flat)) * penalty_scale
        H = H + H_pen[np.ix_(mask, mask)]

    # H is often rank deficient: pairwise coalescence times see the reversible
    # part of the migration field but not circulations (curl) around cycles,
    # so dP/dtheta vanishes along them. Such directions are projected out and
    # reported in null_basis rather than inverted through.
    w, V = np.linalg.eigh(H)
    keep = w > rank_rtol * max(w.max(), _TINY)
    null_basis = V[:, ~keep].T
    H_pinv = V[:, keep] @ np.diag(1.0 / w[keep]) @ V[:, keep].T

    # Stationarity: chi-square test of the mean block score on the identified
    # subspace. Uses the CENTRED block covariance: the uncentred J would absorb
    # a systematic score common to all blocks and hide it.
    m = U.mean(axis=0)
    if g_pen is not None:
        # At a penalised optimum the data score equals the scaled penalty
        # gradient, so test their difference.
        m = m - g_pen[mask] / n_blocks
    Jc = np.cov(U, rowvar=False, ddof=1)
    Jc = np.atleast_2d(Jc)
    mk = V[:, keep].T @ m
    Jk = V[:, keep].T @ Jc @ V[:, keep]
    stat = float(n_blocks * mk @ np.linalg.pinv(Jk) @ mk)
    dof = int(keep.sum())
    if check_stationary is not None:
        from scipy.stats import chi2
        p_value = float(chi2.sf(stat, dof))
        if p_value < check_stationary:
            import warnings
            warnings.warn(
                f"the total score is {stat:.1f} on {dof} d.f. (p = {p_value:.1e}), "
                "so theta is not the maximiser of this objective and the "
                "sandwich is being evaluated off the optimum",
                RuntimeWarning, stacklevel=2)

    return Sandwich(H=H, J=J, cov=H_pinv @ J @ H_pinv, naive_cov=H_pinv,
                    n_blocks=n_blocks, free=mask, null_basis=null_basis,
                    eigenvalues=w)


def intervals(theta, sand: Sandwich, level: float = 0.95, transform=np.exp
              ) -> dict:
    """Wald intervals on the fitted scale, mapped through ``transform``.

    Parameters are log rates, so intervals are symmetric in ``log 2Nm``.
    """
    from scipy.stats import norm

    flat, _ = ravel_pytree(theta)
    point = np.asarray(flat)[sand.free]
    z = norm.ppf(0.5 + level / 2.0)
    se, naive = sand.se, sand.naive_se
    return {
        "point": transform(point),
        "lo": transform(point - z * se),
        "hi": transform(point + z * se),
        "naive_lo": transform(point - z * naive),
        "naive_hi": transform(point + z * naive),
        "se_log": se,
        "inflation": sand.inflation,
        "level": level,
    }


def linear_combination(theta, sand: Sandwich, a: np.ndarray, level: float = 0.95,
                       transform=np.exp) -> dict:
    """Interval for the linear combination ``a . theta_free``.

    E.g. the mean of ``log 2Nm`` across edges (``a = 1/n_free``) when single
    edge rates are weakly identified. Raises if ``a`` overlaps the null space.
    """
    from scipy.stats import norm

    flat, _ = ravel_pytree(theta)
    overlap = sand.null_overlap(a)
    if overlap > 1e-6:
        raise ValueError(
            f"the direction has {overlap:.3f} of its length in the unidentified "
            "subspace, so its variance is infinite. Report a combination "
            "orthogonal to sand.null_basis, or say the quantity is not "
            "estimable -- do not quote the pseudo-inverse's finite answer.")
    point = float(np.dot(a, np.asarray(flat)[sand.free]))
    var = float(a @ sand.cov @ a)
    naive_var = float(a @ sand.naive_cov @ a)
    z = norm.ppf(0.5 + level / 2.0)
    return {
        "point": transform(point),
        "lo": transform(point - z * np.sqrt(var)),
        "hi": transform(point + z * np.sqrt(var)),
        "naive_lo": transform(point - z * np.sqrt(naive_var)),
        "naive_hi": transform(point + z * np.sqrt(naive_var)),
        "se_log": float(np.sqrt(var)),
        "inflation": float(np.sqrt(var / naive_var)),
        "level": level,
    }


def combine_posterior(points: np.ndarray, variances: np.ndarray) -> dict:
    """Rubin's rules: add posterior spread across ARG samples to sampling variance.

    ``points`` and ``variances`` are ``(M,)`` over ARG posterior draws, on the
    log scale. Total variance = mean within-draw variance + ``(1 + 1/M)`` x
    between-draw variance. Both parts are returned.
    """
    points, variances = np.asarray(points), np.asarray(variances)
    M = len(points)
    within = float(np.mean(variances))
    between = float(np.var(points, ddof=1)) if M > 1 else 0.0
    return {"point": float(np.mean(points)), "within": within, "between": between,
            "total": within + (1.0 + 1.0 / M) * between, "n_draws": M}


def report(theta, sand: Sandwich, blocks: dict | None = None,
           level: float = 0.95, weak_ratio: float = 0.05) -> list[dict]:
    """Estimates and intervals, organised by what the data can actually resolve.

    Per-raw-parameter reporting is misleading when the parameterisation has
    directions the data do not constrain, so results are grouped into blocks.

    ``blocks`` maps a name to a matrix whose columns are linear functionals of
    the free parameters (e.g. :func:`params.edge_migration.hodge_basis`). Each
    block reports its mean functional in the caller's units (the symmetric block
    gives ``(log a + log b)/2`` per edge); columns are orthonormalised only for
    the information. Default: eigenvectors of ``H``.

    A block is ``identified=False`` when its mean information falls below
    ``weak_ratio`` of the strongest eigenvalue (a threshold; the ratio is
    returned too) or it overlaps the null space.
    """
    from scipy.stats import norm

    flat, _ = ravel_pytree(theta)
    point = np.asarray(flat)[sand.free]
    z = norm.ppf(0.5 + level / 2.0)
    strongest = float(np.max(sand.eigenvalues))
    if blocks is None:
        w, V = np.linalg.eigh(sand.H)
        blocks = {f"direction {i}": V[:, [i]] for i in range(len(w) - 1, -1, -1)}

    out = []
    for name, M in blocks.items():
        M = np.asarray(M)
        if M.size == 0:
            continue
        Q = np.linalg.qr(M)[0]           # orthonormal span, for the information
        info = float(np.mean(np.diag(Q.T @ sand.H @ Q)))
        # Reported quantity: the block's average functional, in caller units.
        a = M.mean(axis=1)
        overlap = sand.null_overlap(a)
        var = float(a @ sand.cov @ a)
        comp = float(np.dot(a, point))
        identified = (info > weak_ratio * strongest) and overlap < 1e-6
        out.append({
            "block": name,
            "n_directions": M.shape[1],
            "components": M.T @ point,
            "mean_component": comp,
            "lo": comp - z * np.sqrt(var) if identified else -np.inf,
            "hi": comp + z * np.sqrt(var) if identified else np.inf,
            "information": info,
            "information_ratio": info / strongest,
            "null_overlap": overlap,
            "identified": bool(identified),
        })
    return out
