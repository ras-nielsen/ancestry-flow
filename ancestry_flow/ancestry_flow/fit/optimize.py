"""Optimisers and the annealing schedules they share.

:func:`fit_lbfgs` (scipy L-BFGS-B) is the default; :func:`fit_nelder_mead`
handles small kinked blocks; :func:`fit_lbfgs_batched` runs many independent
fits at once. Schedules are explicit callables rather than buried in the
objective, so a run can report the annealing state that produced it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from scipy.optimize import minimize


@dataclass
class Schedule:
    """A quantity annealed geometrically over a fraction of the run.

    With ``anneal_frac`` below 1 the final value is held for the remainder, so
    the last stretch of optimisation happens at the target sharpness.
    """

    start: float
    end: float
    anneal_frac: float = 0.7

    def __call__(self, progress: float) -> float:
        if self.anneal_frac <= 0:
            return self.end
        u = min(1.0, progress / self.anneal_frac)
        return float(np.exp(np.log(self.start) + u * (np.log(self.end) - np.log(self.start))))


@dataclass
class FitResult:
    params: object
    history: list = field(default_factory=list)

    def trace(self, key: str) -> np.ndarray:
        return np.array([h[key] for h in self.history if key in h])


def fit_lbfgs(
    loss_fn: Callable,
    init_params,
    *,
    max_iter: int = 500,
    schedules: dict[str, Schedule] | None = None,
    n_stages: int = 1,
    ftol: float = 1e-16,
    gtol: float = 1e-12,
    callback: Callable | None = None,
    bounds: tuple | None = None,
) -> FitResult:
    """Minimise ``loss_fn(params, **annealed) -> LossTerms`` with L-BFGS-B.

    ``bounds``, if given, is a pair ``(lower, upper)`` of pytrees matching
    ``init_params``; use ``+-inf`` for unbounded coordinates. Box constraints
    are native to L-BFGS-B (projected gradients), e.g. to cap scaled migration
    rates along directions the composite likelihood barely constrains.

    Annealing is run as a **continuation**: ``n_stages`` successive solves at
    annealed values, each warm-started from the previous solution. With no schedules, ``n_stages``
    should stay at 1. Each stage compiles its own value-and-gradient because the
    annealed constants are baked in as Python floats; fine for a few stages.

    ``gtol`` is far below scipy's default because gradients can be small in
    absolute terms purely through the parameterisation (e.g. arrival times in
    generations); with the default, L-BFGS can report convergence without moving.
    """
    x0, unravel = ravel_pytree(init_params)

    def make_fg(anneal):
        vg = jax.jit(jax.value_and_grad(lambda p: loss_fn(p, **anneal).total))

        def fg(x):
            v, g = vg(unravel(jnp.asarray(x)))
            return float(v), np.asarray(ravel_pytree(g)[0], dtype=float)

        return fg

    schedules = schedules or {}
    x = np.asarray(x0, dtype=float)
    history: list[dict] = []

    box = None
    if bounds is not None:
        lo = np.asarray(ravel_pytree(bounds[0])[0], dtype=float)
        hi = np.asarray(ravel_pytree(bounds[1])[0], dtype=float)
        if lo.shape != x.shape or hi.shape != x.shape:
            raise ValueError("bounds pytrees must match init_params in structure")
        box = [(None if not np.isfinite(l) else l, None if not np.isfinite(h) else h)
               for l, h in zip(lo, hi)]

    for stage in range(n_stages):
        progress = stage / max(1, n_stages - 1) if n_stages > 1 else 1.0
        anneal = {k: s(progress) for k, s in schedules.items()}
        res = minimize(
            make_fg(anneal), x, jac=True, method="L-BFGS-B", bounds=box,
            options={"maxiter": max_iter, "ftol": ftol, "gtol": gtol},
        )
        x = res.x

        params = unravel(jnp.asarray(x))
        terms = loss_fn(params, **anneal)
        entry = {
            "step": stage,
            "total": float(terms.total),
            "pairs": float(terms.pairs),
            "grad_norm": float(np.linalg.norm(res.jac)),
            "n_iter": int(res.nit),
            "converged": bool(res.success),
            **{f"penalty/{k}": float(v) for k, v in terms.penalties.items()},
            **{f"anneal/{k}": v for k, v in anneal.items()},
        }
        history.append(entry)
        if callback is not None:
            callback(entry, params)

    return FitResult(params=unravel(jnp.asarray(x)), history=history)


def fit_nelder_mead(
    loss_fn: Callable,
    init_params,
    *,
    max_iter: int = 2000,
    xatol: float = 1e-6,
    fatol: float = 1e-10,
    callback: Callable | None = None,
    bounds: tuple | None = None,
) -> FitResult:
    """Minimise without derivatives. For small, **kinked** blocks -- the front.

    Same contract as :func:`fit_lbfgs`.

    Occupancy is piecewise-linear in the colonisation parameters, with a kink each
    time a deme's arrival crosses a step boundary, so the criterion is
    piecewise-smooth with of order ``K * T`` kinks. Line-search methods stall on
    these kinks (L-BFGS-B reports convergence far from the optimum); the simplex
    does not, though multi-start is still needed.

    Only for small blocks: the simplex has ``n + 1`` points and no curvature
    model. Intended for a block scheme -- derivative-free on the front,
    :func:`fit_lbfgs` on the smooth parameters (e.g. migration rates).
    """
    x0, unravel = ravel_pytree(init_params)
    f = jax.jit(lambda p: loss_fn(p).total)

    # Box constraints, same pytree contract as fit_lbfgs; scipy's Nelder-Mead
    # supports bounds natively (the simplex is clipped).
    scipy_bounds = None
    if bounds is not None:
        lo, _ = ravel_pytree(bounds[0])
        hi, _ = ravel_pytree(bounds[1])
        if lo.shape != x0.shape or hi.shape != x0.shape:
            raise ValueError("bounds pytrees must match init_params")
        scipy_bounds = list(zip(np.asarray(lo, dtype=float),
                                np.asarray(hi, dtype=float)))
        x0 = jnp.clip(x0, lo, hi)

    res = minimize(
        lambda x: float(f(unravel(jnp.asarray(x)))),
        np.asarray(x0, dtype=float),
        method="Nelder-Mead",
        bounds=scipy_bounds,
        options={"maxiter": max_iter, "xatol": xatol, "fatol": fatol},
    )
    params = unravel(jnp.asarray(res.x))
    terms = loss_fn(params)
    entry = {
        "step": 0,
        "total": float(terms.total),
        "pairs": float(terms.pairs),
        "n_iter": int(res.nit),
        "n_eval": int(res.nfev),
        "converged": bool(res.success),
        **{f"penalty/{k}": float(v) for k, v in terms.penalties.items()},
    }
    if callback is not None:
        callback(entry)
    return FitResult(params=params, history=[entry])


def fit_lbfgs_batched(loss_fn: Callable, init_batch, *, data_batch=None,
                      max_iter: int = 300, bounds: tuple | None = None,
                      gtol: float = 1e-12, linesearch_steps: int = 20):
    """Many independent L-BFGS runs at once, as one batched computation.

    For multi-start, block bootstrap and replicate fits of a small model, where
    a single problem leaves a GPU mostly idle and batching is nearly free.
    Implemented as ``optax.lbfgs`` with a zoom line search, ``vmap``ped over the
    batch (scipy's optimiser in :func:`fit_lbfgs` cannot be traced).

    ``init_batch`` is a pytree whose leaves carry a leading batch axis.
    ``data_batch``, if given, is mapped alongside it, so replicate datasets can
    be fitted in the same call; ``loss_fn`` then takes ``(params, data)``.

    Uses ``lax.while_loop`` rather than ``scan``: under ``vmap`` it runs while
    any member is unconverged (masking finished members), so the cost is the
    slowest member rather than ``max_iter``.

    Convergence is ``max|grad| <= gtol``, small for the same reason as in
    :func:`fit_lbfgs`.

    Differences from :func:`fit_lbfgs`: box constraints are imposed by clipping
    after each update, not by an active set, so results differ where a bound
    binds; at an active bound the gradient test need not be met, so such a
    member runs to ``max_iter``. There is no ``ftol`` test. Check agreement with
    :func:`fit_lbfgs` before relying on it (``tests/test_optimize_batched.py``).

    Returns ``(params, final_values, n_iter)``; ``n_iter == max_iter`` means a
    member hit the cap instead of converging.
    """
    import optax

    lo_flat = hi_flat = None
    if bounds is not None:
        lo_flat = ravel_pytree(bounds[0])[0]
        hi_flat = ravel_pytree(bounds[1])[0]

    def run(init, data):
        flat0, unravel = ravel_pytree(init)

        def f(x):
            p = unravel(x)
            return loss_fn(p) if data is None else loss_fn(p, data)

        opt = optax.lbfgs(
            linesearch=optax.scale_by_zoom_linesearch(
                max_linesearch_steps=linesearch_steps))
        vg = optax.value_and_grad_from_state(f)

        def body(carry):
            i, x, state, _ = carry
            v, g = vg(x, state=state)
            updates, state = opt.update(g, state, x, value=v, grad=g, value_fn=f)
            x = optax.apply_updates(x, updates)
            if lo_flat is not None:
                x = jnp.clip(x, lo_flat, hi_flat)
            return i + 1, x, state, jnp.max(jnp.abs(g))

        def cond(carry):
            i, _, _, gnorm = carry
            return (i < max_iter) & (gnorm > gtol)

        init_carry = (jnp.asarray(0), flat0, opt.init(flat0), jnp.inf)
        i, x, _, _ = jax.lax.while_loop(cond, body, init_carry)
        return unravel(x), f(x), i

    mapped = jax.jit(jax.vmap(run, in_axes=(0, None if data_batch is None else 0)))
    params, final, n_iter = mapped(init_batch, data_batch)
    return params, np.asarray(final), np.asarray(n_iter)
