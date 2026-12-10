"""Observation-side nuisance parameters for real data.

Applied to the predicted binned distributions after the forward solver and
before the loss; with every nuisance key absent, predictions pass through
unchanged. Order:

1. **time dilation** ``R(delta)`` (mutation-rate nuisance): a coalescence at
   model time ``t`` is recorded at ``t * e^delta``, with
   ``delta = log(mu_assumed / mu_true)``. Implemented as a mass-conserving
   rebinning onto the static bins, not by rescaling sizes (only first-order
   equivalent for a time-varying field, and it would redefine fitted dates).
   Per-dataset-pair classes get ``delta_class = delta_global + offset_class``,
   with class 0 (reference) pinned to offset zero.
2. **per-bin calibration** ``exp(c_b)``: absorbs per-bin bias of the upstream
   time estimator. ``c`` is mean-projected (a uniform shift cancels under row
   renormalisation) and regularised by a heavy second-difference penalty over
   the finite bins plus a small ridge. A small uniform dilation and a smooth
   per-bin factor are nearly collinear; keep the per-bin penalty heavy so
   delta owns the dilation direction.
3. renormalisation of each pair's row.

Modern-human contamination of archaic genomes is not modelled; ~1% of it is not
distinguishable from recent human->Neanderthal gene flow, so any inferred recent
H->N flow is an upper bound.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

_LARGE = 1.0e3   # log-time "infinity" for the open-ended target bins


def centred(c: jnp.ndarray) -> jnp.ndarray:
    """Mean-projected log bin factors -- the gauge direction removed."""
    return c - jnp.mean(c)


def _log_intervals(bin_edges: np.ndarray):
    """Static source/target intervals in u = log t for the rebin operator.

    ``bin_edges`` are the model's B left edges (edge 0 is t = 0; last bin is
    the open catch-all). Bin 0 has no log lower edge: it is given the log
    width of bin 1. The catch-all is given the log width of the last finite
    bin as its source interval (its target side is open, so rows still sum
    to one exactly).
    """
    e = np.asarray(bin_edges, dtype=float)
    B = len(e)
    u = np.log(e[1:])                       # u_1 .. u_{B-1}
    w0 = u[1] - u[0]
    w_last = u[-1] - u[-2]
    src_lo = np.concatenate([[u[0] - w0], u[:-1], [u[-1]]])
    src_hi = np.concatenate([[u[0]], u[1:], [u[-1] + w_last]])
    tgt_lo = np.concatenate([[-_LARGE], u])
    tgt_hi = np.concatenate([u, [_LARGE]])
    assert src_lo.shape == (B,) and tgt_lo.shape == (B,)
    return src_lo, src_hi, tgt_lo, tgt_hi


DILATION_SEED = 1e-3
"""Starting value for the dilation parameters, deliberately NOT zero.

The rebin operator is exact but piecewise linear in ``delta``, and at
``delta = 0`` every shifted source edge ties with a target edge at once:
the tie-breaking (sub)gradient evaluates to exactly zero, so a fit started
at "no dilation" cannot move. Starting a hair off zero sees the true
gradient; if the data genuinely want no dilation the optimiser settles back
onto the kink, which is then the correct answer. (A smoothed operator was
tried and rejected: soft min/max is biased by tau*log(2) at ties, which
breaks the exact-identity property systematically.)"""


def rebin_operator(bin_edges: np.ndarray, delta) -> jnp.ndarray:
    """``(B, B)`` operator moving binned mass to time-dilated bins.

    Mass in source bin b, assumed log-uniform on its log-time interval, is
    shifted by ``delta`` and re-apportioned to the target bins by interval
    overlap. ``R(0) = I`` and unit column sums exactly (up to one ulp);
    piecewise linear in ``delta`` -- see :data:`DILATION_SEED` for why fits
    must not start exactly at zero. Applied as ``pred @ R.T``.
    """
    src_lo, src_hi, tgt_lo, tgt_hi = _log_intervals(bin_edges)
    src_lo = jnp.asarray(src_lo) + delta
    src_hi = jnp.asarray(src_hi) + delta
    overlap = jnp.clip(
        jnp.minimum(src_hi[None, :], jnp.asarray(tgt_hi)[:, None])
        - jnp.maximum(src_lo[None, :], jnp.asarray(tgt_lo)[:, None]),
        0.0)
    return overlap / (src_hi - src_lo)[None, :]


def apply(pred: jnp.ndarray, theta: dict, bin_edges: np.ndarray,
          pair_classes: np.ndarray | None = None) -> jnp.ndarray:
    """Nuisance-calibrated predictions; identity when no nuisance key is in
    ``theta``. ``pred`` is ``(P, B)`` row-normalised; returns the same."""
    used = False
    if "log_time_dilation" in theta or "log_class_dilation" in theta:
        used = True
        delta0 = theta.get("log_time_dilation", jnp.asarray(0.0))
        if "log_class_dilation" in theta:
            if pair_classes is None:
                raise ValueError("log_class_dilation needs FitSpec.pair_classes")
            offsets = jnp.concatenate([jnp.zeros(1),
                                       jnp.asarray(theta["log_class_dilation"])])
            deltas = delta0 + offsets                    # (n_classes,)
            Rs = jax.vmap(lambda d: rebin_operator(bin_edges, d))(deltas)
            cls = jnp.asarray(np.asarray(pair_classes, dtype=int))
            pred = jnp.einsum("pb,pcb->pc", pred, Rs[cls])
        else:
            pred = pred @ rebin_operator(bin_edges, delta0).T
    if "log_bin_cal" in theta:
        used = True
        pred = pred * jnp.exp(centred(jnp.asarray(theta["log_bin_cal"])))[None, :]
    if used:
        pred = pred / pred.sum(axis=-1, keepdims=True)
    return pred


def penalty_terms(theta: dict, n_finite_bins: int) -> dict:
    """Regularisation terms for whichever nuisance keys are present.

    Weights come from ``FitSpec.penalty_weights`` with defaults set by the
    pipeline: heavy ``bin_cal_rw`` (delta owns the dilation direction), small
    ``bin_cal_ridge`` (pins the projected-out gauge mean), unit
    ``mu_prior`` (Gaussian, sigma = log 1.15 -- the published human
    mutation-rate spread) and ``class_dilation_ridge`` (offsets are
    residual; shrink to zero).
    """
    from ..regularize import penalties as pen

    terms = {}
    if "log_bin_cal" in theta:
        c = centred(jnp.asarray(theta["log_bin_cal"]))
        terms["bin_cal_rw"] = pen.rw_time(c[:n_finite_bins, None], order=2)
        terms["bin_cal_ridge"] = pen.ridge(jnp.asarray(theta["log_bin_cal"]))
    if "log_time_dilation" in theta:
        sigma = np.log(1.15)
        terms["mu_prior"] = (jnp.asarray(theta["log_time_dilation"]) / sigma) ** 2
    if "log_class_dilation" in theta:
        terms["class_dilation_ridge"] = pen.ridge(
            jnp.asarray(theta["log_class_dilation"]))
    return terms


DEFAULT_WEIGHTS = {"bin_cal_rw": 10.0, "bin_cal_ridge": 1e-2,
                   "mu_prior": 1.0, "class_dilation_ridge": 1.0}
