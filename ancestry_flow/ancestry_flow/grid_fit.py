"""Fit deme sizes and per-edge migration on a grid from a counts file.

    python -m ancestry_flow.grid_fit --counts counts.npz --grid lattice:3x3 --out fit

``--grid`` is ``lattice:RxC`` (4-neighbour rectangular lattice, deme id
``row * C + col``) or a grid npz from ``python -m ancestry_flow.grid.build``.
``counts.npz`` comes from ``python -m ancestry_flow.extract``; its epoch
boundaries (if any) make migration and sizes piecewise constant in time.

Writes ``fit.npz`` (all estimates), ``fit_migration.tsv`` (scaled migration
rate 2Nm per directed edge: 2 x size of the receiving deme x fraction of its
lineages from the source deme per generation, backward in time),
``fit_sizes.tsv`` (Ne per deme) with 95% Godambe intervals from genome blocks.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def load_grid(spec: str):
    from .grid import toy

    if spec.startswith("lattice:"):
        r, c = (int(x) for x in spec.split(":", 1)[1].lower().split("x"))
        return toy.rect_grid(r, c)
    from .grid.build import load_grid_npz

    return load_grid_npz(spec)[0]


def build_model(grid, counts_npz, n_steps: int = 2000):
    """Scenario for the cells, bins and epochs recorded in a counts file."""
    import jax.numpy as jnp

    from .bench.scenarios import Scenario
    from .model import samples as sm
    from .model.time_grid import build_time_grid
    from .params.edge_migration import EdgeMigration, EpochEdgeMigration
    from .params.time_basis import TimeBasis, epochs as epoch_basis

    z = np.load(counts_npz)
    bin_edges, t_spatial = np.asarray(z["bin_edges"]), float(z["t_spatial"])
    epochs = tuple(float(x) for x in np.asarray(z["epochs"]))
    K = grid.n_cells
    if np.asarray(z["cell_deme"]).max() >= K:
        raise ValueError(f"samples use deme {int(np.max(z['cell_deme']))}, "
                         f"grid has {K} demes")
    time = build_time_grid(bin_edges=bin_edges, t_spatial=t_spatial,
                           generation_time=1.0, dt_max=t_spatial / n_steps,
                           anc_steps_per_bin=4)
    edges = np.asarray(time.edges)
    cell_time = np.asarray(z["cell_time"], dtype=float)
    step = np.array([int(np.argmin(np.abs(edges[:-1] - t))) for t in cell_time])
    if np.any(cell_time >= t_spatial):
        raise ValueError("a sampling time is beyond t_spatial")
    cells = sm.SampleCells(pixel=np.asarray(z["cell_deme"], dtype=int), step=step,
                           n_pixels=K, n_steps=time.n_steps)
    base = EdgeMigration.build(grid)
    if epochs:
        em = EpochEdgeMigration(base, time, epochs)
        basis = epoch_basis(time, epochs)
    else:
        em, basis = base, TimeBasis(np.ones((time.n_steps + 1, 1)), "constant")
    scen = Scenario(name="data", grid=grid, time=time,
                    log_N=jnp.full((time.n_steps + 1, K), np.log(1e4)), log_D=None,
                    log_N_anc=jnp.full(time.n_anc_steps, np.log(1e4 * K)),
                    cells=cells, description=str(counts_npz))
    scen.edge_migration = em
    return scen, basis, np.asarray(z["counts"]), np.asarray(z["pair_a"]), np.asarray(z["pair_b"])


def kept_bins(scen, min_time: float = 0.0) -> np.ndarray:
    """1/0 per bin: bins lying entirely below ``min_time`` generations are left out."""
    upper = np.append(np.asarray(scen.time.bin_edges)[1:], np.inf)
    return (upper > min_time).astype(float)


def fit_grid(scen, basis, counts, pa, pb, *, n_starts=4, cap=100.0, max_iter=3000,
             min_time=0.0, smooth_ne=0.0, log=print):
    """Bounded L-BFGS from several migration levels, then a release pass for
    collapsed edges. Bins below ``min_time`` generations are left out (fit
    conditioned on the remaining bins). ``smooth_ne`` > 0 adds the penalty
    ``smooth_ne * sum over neighbouring demes (log Ne_i - log Ne_j)^2`` (per
    epoch). Returns ``(theta, spec, criterion)``."""
    import jax.numpy as jnp

    from .fit.optimize import fit_lbfgs
    from .fit.pipeline import FitSpec, data_log_N, make_objective

    spec = FitSpec(scenario=scen, basis=basis, pairs=(pa, pb), colonization=None,
                   monotone=None, fit_size=True,
                   edge_migration=scen.edge_migration, substep=False,
                   fit_anc_size=True,
                   penalty_weights={"laplacian_space": smooth_ne} if smooth_ne > 0 else {},
                   bin_weights=kept_bins(scen, min_time) if min_time > 0 else None)
    tot = counts.sum(axis=2).astype(float)
    if np.any(tot.sum(1) == 0):
        raise ValueError("a cell pair has no observations")
    obs = jnp.asarray(tot / tot.sum(1, keepdims=True))
    obj = make_objective(spec, obs)
    K, n_ep = scen.grid.n_cells, basis.n_coef
    moves = np.asarray(scen.edge_migration.moves())
    lo = {"log_two_Nm": np.full(moves.shape, -np.inf),
          "N": np.full((n_ep, K), np.log(10.0)), "N_anc": np.full((), np.log(10.0))}
    hi = {"log_two_Nm": np.full(moves.shape, np.log(cap)),
          "N": np.full((n_ep, K), np.log(1e8)), "N_anc": np.full((), np.log(1e9))}
    n0 = np.tile(data_log_N(obs, np.asarray(scen.time.bin_edges), pa, pb,
                            scen.cells, K), (n_ep, 1))
    best, best_c = None, np.inf
    for s in range(n_starts):
        level = float(np.exp(np.log(2.0) + 1.5 * (s - (n_starts - 1) / 2)))
        start = {"log_two_Nm": jnp.asarray(scen.edge_migration.zero_rates(level)),
                 "N": jnp.asarray(n0),
                 "N_anc": jnp.asarray(float(np.log(np.exp(n0[-1]).sum())))}
        r = fit_lbfgs(obj, start, max_iter=max_iter, bounds=(lo, hi)).params
        c = float(obj(r).total)
        log(f"start {s + 1}/{n_starts} (2Nm {level:.2f}): criterion {c:.6f}")
        if c < best_c:
            best, best_c = r, c
    x = np.asarray(best["log_two_Nm"])
    med = np.median(x[moves])
    lifted = np.where(moves & (x < med + np.log(0.01)), med, x)
    if (lifted != x).any():
        cand = dict(best, log_two_Nm=jnp.asarray(lifted))
        cand = fit_lbfgs(obj, cand, max_iter=max_iter, bounds=(lo, hi)).params
        c = float(obj(cand).total)
        log(f"release pass ({int((lifted != x).sum())} edges): criterion {c:.6f}")
        if c < best_c:
            best, best_c = cand, c
    return best, spec, best_c


def godambe_intervals(spec, theta, counts):
    """95% intervals from the block sandwich, or None with too few blocks."""
    from .fit.pipeline import make_predictor
    from .fit.uncertainty import equal_pair_totals, godambe, intervals

    n_blocks = counts.shape[2]
    if n_blocks < 10:
        return None
    moves = np.asarray(spec.edge_migration.moves()).reshape(-1)
    free = np.concatenate([np.ones(np.asarray(theta["N"]).size + 1, bool), moves])
    if n_blocks <= int(free.sum()):
        import warnings

        warnings.warn(f"{n_blocks} genome blocks for {int(free.sum())} parameters: "
                      "the block covariance cannot cover every parameter; use more "
                      "sequence or treat intervals as too narrow", UserWarning, stacklevel=2)
    predict = make_predictor(spec)
    blocks = np.moveaxis(counts, 2, 0)
    penalty, scale = None, 1.0
    if spec.penalty_weights.get("laplacian_space", 0.0) > 0:
        import jax.numpy as jnp

        from .regularize import penalties as pen

        edges = jnp.asarray(pen.edge_list(spec.scenario.grid))
        w_ls = spec.penalty_weights["laplacian_space"]

        def penalty(th):
            return w_ls * pen.laplacian_space(th["N"], edges)
    if spec.bin_weights is not None:  # condition on the retained bins, as the fit does
        w = np.asarray(spec.bin_weights)
        base, blocks = predict, blocks * w

        def predict(th):
            kept = base(th) * w
            return kept / kept.sum(axis=-1, keepdims=True)
    blocks = equal_pair_totals(blocks)  # the fit weights pairs equally, not by count
    if penalty is not None:  # objective is a sum of per-pair KL; put it on the count scale
        scale = float(blocks.sum(axis=(0, 2)).mean())
    sand = godambe(predict, theta, blocks, free, penalty=penalty, penalty_scale=scale)
    return intervals(theta, sand)


def write_tables(prefix, scen, theta, ci):
    em = scen.edge_migration
    idx = np.asarray(em.stencil.idx)
    moves = np.asarray(em.moves())
    two_nm = np.exp(np.asarray(theta["log_two_Nm"]))
    ne = np.exp(np.asarray(theta["N"]))
    n_ne = ne.size
    lo_hi = (lambda k: (ci["lo"][k], ci["hi"][k])) if ci else (lambda k: (np.nan, np.nan))
    with open(f"{prefix}_sizes.tsv", "w") as f:
        f.write("epoch\tdeme\tNe\tlo95\thi95\n")
        for e in range(ne.shape[0]):
            for k in range(ne.shape[1]):
                lo, hi = lo_hi(e * ne.shape[1] + k)
                f.write(f"{e}\t{k}\t{ne[e, k]:.1f}\t{lo:.1f}\t{hi:.1f}\n")
        lo, hi = lo_hi(n_ne)
        f.write(f"ancestral\t-\t{float(np.exp(theta['N_anc'])):.1f}\t{lo:.1f}\t{hi:.1f}\n")
    m3 = moves if moves.ndim == 3 else moves[None]
    v3 = two_nm if two_nm.ndim == 3 else two_nm[None]
    k_free = n_ne + 1
    with open(f"{prefix}_migration.tsv", "w") as f:
        f.write("epoch\tto_deme\tfrom_deme\ttwo_Nm\tlo95\thi95\n")
        for e in range(m3.shape[0]):
            for i in range(m3.shape[1]):
                for a in range(m3.shape[2]):
                    if m3[e, i, a]:
                        lo, hi = lo_hi(k_free)
                        k_free += 1
                        f.write(f"{e}\t{i}\t{idx[i, a]}\t{v3[e, i, a]:.4g}\t{lo:.4g}\t{hi:.4g}\n")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ancestry_flow.grid_fit",
                                 description=__doc__.split("\n\n")[0])
    ap.add_argument("--counts", required=True, type=Path)
    ap.add_argument("--grid", required=True, help="lattice:RxC or a grid npz")
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--steps", type=int, default=2000,
                    help="time steps before t_spatial (accuracy vs speed)")
    ap.add_argument("--starts", type=int, default=4)
    ap.add_argument("--cap", type=float, default=100.0, help="upper bound on 2Nm")
    ap.add_argument("--max-iter", type=int, default=3000)
    ap.add_argument("--min-time", type=float, default=0.0,
                    help="leave out bins younger than this (generations); see README")
    ap.add_argument("--smooth-ne", type=float, default=0.0,
                    help="weight of the penalty on log Ne differences between "
                         "neighbouring demes (default 0: none); see README")
    ap.add_argument("--no-ci", action="store_true", help="skip Godambe intervals")
    a = ap.parse_args(argv)

    from .config.device import Precision, configure
    from .fit.pipeline import save_fit

    configure(Precision.development())
    scen, basis, counts, pa, pb = build_model(load_grid(a.grid), a.counts, a.steps)
    print(f"{scen.grid.n_cells} demes, {len(pa)} cell pairs, {scen.time.n_bins} bins, "
          f"{scen.time.n_steps} steps, {basis.n_coef} epoch(s)", flush=True)
    if a.min_time > 0:
        n_out = int((kept_bins(scen, a.min_time) == 0).sum())
        print(f"leaving out {n_out} bin(s) younger than {a.min_time:g} generations", flush=True)
    theta, spec, crit = fit_grid(scen, basis, counts, pa, pb, n_starts=a.starts,
                                 cap=a.cap, max_iter=a.max_iter, min_time=a.min_time,
                                 smooth_ne=a.smooth_ne,
                                 log=lambda s: print(s, flush=True))
    save_fit(f"{a.out}.npz", theta, criterion=crit)
    ci = None if a.no_ci else godambe_intervals(spec, theta, counts)
    if ci is None and not a.no_ci:
        print("fewer than 10 genome blocks: no intervals", flush=True)
    write_tables(a.out, scen, theta, ci)
    print(f"wrote {a.out}.npz, {a.out}_sizes.tsv, {a.out}_migration.tsv", flush=True)


if __name__ == "__main__":
    main()
