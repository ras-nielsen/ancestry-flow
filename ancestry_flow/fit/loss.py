"""Objective function.

**This is a composite likelihood, not a likelihood.** Pairs drawn from the same
genomes are not independent: the point estimate is usable but the raw curvature
is not. Do not read standard errors, intervals or likelihood-ratio tests off its
Hessian directly; use the Godambe (sandwich) correction in ``fit.uncertainty``.

Three pieces:

``S``  observation operator ``(B, B)``. Coalescence-time estimators (pairwise
       HMM, ARG reconstruction) return a smoothed, biased version of the true
       distribution; ``S`` puts that smoothing inside the forward model, where it
       can be calibrated by simulation. ``S = None`` (identity) is the noise-free
       path.

``w``  per-pair effective number of independent genomic blocks (pair weights),
       so a pair with long shared haplotypes does not count as many observations.

``bin_weights``  per-bin inclusion, e.g. to mask deep bins affected by archaic
       introgression. Both prediction and observation are renormalised over the
       retained bins.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

_TINY = 1e-30


class LossTerms(NamedTuple):
    """Every scalar contribution, kept separate.

    Kept separate so it is possible to see which term dominates a fit.
    """

    total: jnp.ndarray
    pairs: jnp.ndarray
    penalties: dict


def apply_observation_operator(pred: jnp.ndarray, S: jnp.ndarray | None) -> jnp.ndarray:
    """Map model bin probabilities onto the observation scale. ``(P, B) -> (P, B)``."""
    if S is None:
        return pred
    return pred @ S.T


def _condition_on_retained_bins(
    p: jnp.ndarray, bin_weights: jnp.ndarray | None
) -> jnp.ndarray:
    """Renormalise a distribution over the retained bins.

    Masking bins without renormalising would make the objective reward pushing
    mass into the masked bins.
    """
    if bin_weights is None:
        return p
    kept = p * bin_weights
    return kept / jnp.maximum(kept.sum(axis=-1, keepdims=True), _TINY)


def pair_divergence(
    pred: jnp.ndarray,
    obs: jnp.ndarray,
    weights: jnp.ndarray | None = None,
    bin_weights: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Weighted ``sum_pairs w * KL(obs || pred)``.

    Cross-entropy rather than squared error: squared error on probabilities
    over-weights the high-mass deep bins relative to the recent bins that carry
    the spatial signal. KL rather than raw cross-entropy only so a perfect fit
    scores zero; the gradients are identical.
    """
    p = _condition_on_retained_bins(pred, bin_weights)
    q = _condition_on_retained_bins(obs, bin_weights)
    kl = jnp.sum(q * (jnp.log(q + _TINY) - jnp.log(p + _TINY)), axis=-1)
    if weights is not None:
        kl = kl * weights
    return jnp.sum(kl)


def total_loss(
    pred_pairs: jnp.ndarray,
    obs_pairs: jnp.ndarray,
    *,
    pair_weights: jnp.ndarray | None = None,
    bin_weights: jnp.ndarray | None = None,
    penalties: dict | None = None,
    S: jnp.ndarray | None = None,
) -> LossTerms:
    """Assemble the objective, keeping every term separately reportable."""
    pairs = pair_divergence(
        apply_observation_operator(pred_pairs, S), obs_pairs, pair_weights, bin_weights
    )

    penalties = penalties or {}
    total = pairs + sum(penalties.values(), start=jnp.asarray(0.0))
    return LossTerms(total=total, pairs=pairs, penalties=penalties)
