"""Convert a model instance into an ``msprime.Demography``.

Used to validate the recursion against simulation. Limitation: migration rates
are derived from the model's own backward matrices ``M``, so errors in how
``M`` is built from ``(N, D)`` are not detected by this comparison.

The conversion is exact only as ``dt -> 0``: the model is a discrete chain
(coalesce, then migrate) while msprime runs the continuous-time structured
coalescent; the gap is first order in ``dt``. Rates are recovered from ``M``
by :func:`continuous_rates`.

The ancestral phase is a population split at ``T_spatial`` into one panmictic
ancestor, matching the model's exchangeable boundary condition exactly.
"""

from __future__ import annotations

import numpy as np

from ..model.time_grid import TimeGrid


def continuous_rates(M: np.ndarray, dt: float) -> np.ndarray:
    """Recover per-generation migration rates from one step's backward matrix.

    Leaving a deme is exponential -- ``M[i, i] = exp(-mu_i dt)`` and
    ``M[i, j] = (1 - exp(-mu_i dt)) m_ij / mu_i`` -- so the exact inverse is

        mu_i  = -log(M[i, i]) / dt
        m_ij  = mu_i * M[i, j] / (1 - M[i, i])

    ``M / dt`` is only first-order correct and understates the rate by
    ``(1 - exp(-mu dt)) / (mu dt)``, which matters when ``mu dt`` is not small.
    """
    M = np.asarray(M, dtype=float)
    stay = np.clip(np.diag(M), 1e-300, 1.0 - 1e-15)
    mu = -np.log(stay) / float(dt)
    leave = 1.0 - stay
    rate = M * (mu / np.where(leave > 0, leave, 1.0))[:, None]
    np.fill_diagonal(rate, 0.0)
    return rate

def demography_from_fields(
    log_N: np.ndarray,
    M: np.ndarray,
    time: TimeGrid,
    log_N_anc: np.ndarray,
    *,
    name_prefix: str = "p",
    ancestral_name: str = "anc",
) -> "msprime.Demography":  # noqa: F821
    """Build a demography from the model's own discretisation.

    Parameters
    ----------
    log_N : (T+1, K)
    M : (T, K, K)
        Backward migration matrices, already derived from ``N`` and ``D`` (the
        same ``M`` the recursion uses).
    time : TimeGrid
    log_N_anc : (T_anc,)

    Notes
    -----
    Emits ``O(T*K^2)`` demographic events; benchmark sizes only.
    """
    import msprime

    T, K = M.shape[0], M.shape[1]
    N = np.exp(np.asarray(log_N))
    M = np.asarray(M)
    dt = np.asarray(time.dt)
    edges = np.asarray(time.edges)

    dem = msprime.Demography()
    for k in range(K):
        dem.add_population(name=f"{name_prefix}{k}", initial_size=float(N[0, k]))
    dem.add_population(
        name=ancestral_name, initial_size=float(np.exp(np.asarray(log_N_anc)[0]))
    )

    rate0 = continuous_rates(M[0], dt[0])
    for i in range(K):
        for j in range(K):
            if i != j and rate0[i, j] > 0:
                dem.set_migration_rate(
                    source=f"{name_prefix}{i}", dest=f"{name_prefix}{j}", rate=float(rate0[i, j])
                )

    for t in range(1, T):
        for k in range(K):
            if N[t, k] != N[t - 1, k]:
                dem.add_population_parameters_change(
                    time=float(edges[t]),
                    population=f"{name_prefix}{k}",
                    initial_size=float(N[t, k]),
                )
        rate, prev = continuous_rates(M[t], dt[t]), continuous_rates(M[t - 1], dt[t - 1])
        for i in range(K):
            for j in range(K):
                if i != j and rate[i, j] != prev[i, j]:
                    dem.add_migration_rate_change(
                        time=float(edges[t]),
                        source=f"{name_prefix}{i}",
                        dest=f"{name_prefix}{j}",
                        rate=float(rate[i, j]),
                    )

    dem.add_population_split(
        time=float(edges[-1]),
        derived=[f"{name_prefix}{k}" for k in range(K)],
        ancestral=ancestral_name,
    )

    anc_edges = edges[-1] + np.concatenate([[0.0], np.cumsum(np.asarray(time.dt_anc))])
    N_anc = np.exp(np.asarray(log_N_anc))
    for a in range(1, len(N_anc)):
        if N_anc[a] != N_anc[a - 1]:
            dem.add_population_parameters_change(
                time=float(anc_edges[a]), population=ancestral_name, initial_size=float(N_anc[a])
            )

    dem.sort_events()
    return dem


def pairwise_coalescence_times(
    demography,
    pop_a: str,
    pop_b: str,
    n_replicates: int,
    seed: int = 0,
    time_a: float = 0.0,
    time_b: float = 0.0,
) -> np.ndarray:
    """Replicate TMRCAs for one lineage from each of two populations.

    Top-level ``ploidy=2`` gives coalescence rate ``1/(2N)`` (the model's
    convention); per-sample ``ploidy=1`` makes it exactly two lineages.
    """
    import msprime

    samples = [
        msprime.SampleSet(1, population=pop_a, time=time_a, ploidy=1),
        msprime.SampleSet(1, population=pop_b, time=time_b, ploidy=1),
    ]
    reps = msprime.sim_ancestry(
        samples=samples,
        demography=demography,
        ploidy=2,
        sequence_length=1,
        recombination_rate=0,
        num_replicates=n_replicates,
        random_seed=seed + 1,
    )
    out = np.empty(n_replicates)
    for i, ts in enumerate(reps):
        tree = ts.first()
        out[i] = tree.time(tree.root)
    return out


def binned_from_times(times: np.ndarray, time_grid: TimeGrid) -> np.ndarray:
    """Bin replicate coalescence times onto the model's bin edges.

    Returns proportions per bin (last bin open-ended).
    """
    edges = np.concatenate([np.asarray(time_grid.bin_edges), [np.inf]])
    counts, _ = np.histogram(times, bins=edges)
    return counts / counts.sum()


def demography_with_occupancy(scen, floor: float = 1e-8, name_prefix: str = "p",
                              ancestral_name: str = "anc",
                              founding_times: np.ndarray | None = None):
    """An ``msprime.Demography`` for a scenario with occupancy (colonisation).

    An unfounded deme is an inactive population (not a deme of infinite size,
    which would still hold lineages). At its founding time an admixture event
    moves its lineages into occupied demes, with proportions from the model's
    backward matrix. Demes with ``pi <= floor`` are treated as unoccupied.

    ``founding_times``, if given, founds each deme at that exact time instead of
    at the step edge where its occupancy first reaches zero; use it to compare
    against :mod:`model.substep`, whose arrival times are not snapped to steps.

    Emits ``O(T*K^2)`` events; benchmark sizes only.
    """
    import msprime

    import jax.numpy as jnp

    from ..model.transition import ancestral_weight, backward_matrix_dense

    time = scen.time
    T, K = time.n_steps, scen.grid.n_cells
    N = np.exp(np.asarray(scen.log_N))
    dt = np.asarray(time.dt)
    edges = np.asarray(time.edges)
    pi = np.ones((T + 1, K)) if scen.log_pi is None else np.exp(np.asarray(scen.log_pi))
    live = pi > floor

    # `scen.log_D` is None on the sparse path; this bridge needs the dense field.
    dense_log_D = scen.dense_log_D()
    M = np.stack([
        np.asarray(backward_matrix_dense(
            ancestral_weight(jnp.asarray(scen.log_N[t + 1]),
                             None if scen.log_pi is None else jnp.asarray(scen.log_pi[t + 1])),
            dense_log_D[t]))
        for t in range(T)
    ])

    # founding step: the first step (going into the past) at which the deme is gone
    founding = np.full(K, T, dtype=int)
    for k in range(K):
        gone = np.where(~live[:, k])[0]
        if gone.size:
            founding[k] = int(gone[0])

    dem = msprime.Demography()
    for k in range(K):
        dem.add_population(name=f"{name_prefix}{k}", initial_size=float(N[0, k]))
    dem.add_population(name=ancestral_name,
                       initial_size=float(np.exp(np.asarray(scen.log_N_anc)[0])))

    def both_live(t, i, j):
        return live[t, i] and live[t, j]

    rate0 = continuous_rates(M[0], dt[0])
    for i in range(K):
        for j in range(K):
            if i != j and rate0[i, j] > 0 and both_live(0, i, j):
                dem.set_migration_rate(source=f"{name_prefix}{i}",
                                       dest=f"{name_prefix}{j}", rate=float(rate0[i, j]))

    for t in range(1, T):
        for k in range(K):
            if live[t, k] and N[t, k] != N[t - 1, k]:
                dem.add_population_parameters_change(
                    time=float(edges[t]), population=f"{name_prefix}{k}",
                    initial_size=float(N[t, k]))
        # Vectorised over the K^2 pairs (a Python double loop is too slow at K ~ 100).
        now = np.where(np.outer(live[t], live[t]), continuous_rates(M[t], dt[t]), 0.0)
        was = np.where(np.outer(live[t - 1], live[t - 1]), continuous_rates(M[t - 1], dt[t - 1]), 0.0)
        np.fill_diagonal(now, 0.0)
        np.fill_diagonal(was, 0.0)
        # Tolerance, not `!=`: with dt varying between steps, a constant rate
        # recovered from M differs in the last bits, which would emit a huge
        # number of spurious rate-change events.
        for i, j in zip(*np.where(~np.isclose(now, was, rtol=1e-9, atol=0.0))):
            dem.add_migration_rate_change(
                time=float(edges[t]), source=f"{name_prefix}{int(i)}",
                dest=f"{name_prefix}{int(j)}", rate=float(now[i, j]))

    # founding events, deepest first so that a deme's sources are still active
    for k in sorted(range(K), key=lambda k: -founding[k]):
        t_f = founding[k]
        if t_f >= T:
            continue  # occupied throughout the spatial phase
        w = M[t_f - 1, k].copy() if t_f > 0 else M[0, k].copy()
        w[k] = 0.0
        w[~live[t_f]] = 0.0
        if w.sum() <= 0:
            raise ValueError(
                f"deme {k} is founded at step {t_f} with no occupied source; the "
                "scenario is not a valid colonisation history"
            )
        w /= w.sum()
        src = np.where(w > 0)[0]
        when = float(edges[t_f]) if founding_times is None else float(
            np.clip(np.asarray(founding_times)[k], edges[0] + 1e-9, edges[-1]))
        dem.add_admixture(
            time=when,
            derived=f"{name_prefix}{k}",
            ancestral=[f"{name_prefix}{int(j)}" for j in src],
            proportions=[float(w[j]) for j in src],
        )

    still = [f"{name_prefix}{k}" for k in range(K) if founding[k] >= T]
    _split_into(dem, still, ancestral_name, float(edges[-1]),
                float(np.exp(np.asarray(scen.log_N_anc)[0])))

    anc_edges = edges[-1] + np.concatenate([[0.0], np.cumsum(np.asarray(time.dt_anc))])
    N_anc = np.exp(np.asarray(scen.log_N_anc))
    for a in range(1, len(N_anc)):
        if N_anc[a] != N_anc[a - 1]:
            dem.add_population_parameters_change(
                time=float(anc_edges[a]), population=ancestral_name,
                initial_size=float(N_anc[a]))

    dem.sort_events()
    return dem


def _split_into(dem, derived, ancestral, time, size, limit: int = 99):
    """Population split, chunked so no single event exceeds msprime's limit.

    msprime allows at most 100 populations per event. Chunks of `limit` merge into
    intermediates, which merge into the ancestral at ``time * (1 + 1e-9)``; the
    offset only orders the events.
    """
    import msprime

    if len(derived) <= limit:
        dem.add_population_split(time=time, derived=list(derived), ancestral=ancestral)
        return
    chunks = [derived[i : i + limit] for i in range(0, len(derived), limit)]
    mids = []
    for c, chunk in enumerate(chunks):
        name = f"{ancestral}_g{c}"
        dem.add_population(name=name, initial_size=size)
        dem.add_population_split(time=time, derived=list(chunk), ancestral=name)
        mids.append(name)
    dem.add_population_split(time=time * (1.0 + 1e-9), derived=mids, ancestral=ancestral)


def simulate_pair_distributions(
    scen, pair_a, pair_b, n_loci: int, seed: int = 0, demography=None
) -> np.ndarray:
    """``(P, B)`` observed bin proportions from ``n_loci`` simulated genealogies.

    Two haploid samples per :class:`SampleCells` entry, so one tree gives every
    pair's coalescence time (pairs are correlated across loci, as in real data).
    Two are needed so a within-deme pair ``(i, i)`` uses two distinct lineages
    rather than one lineage with itself (tmrca 0).

    Loci are unlinked (one tree each, no recombination).
    """
    import msprime

    cells = scen.cells
    edges = np.asarray(scen.time.edges)
    samples = [
        msprime.SampleSet(
            2, population=f"p{int(cells.pixel[i])}",
            time=float(edges[int(cells.step[i])]), ploidy=1,
        )
        for i in range(len(cells.pixel))
    ]
    dem = demography_with_occupancy(scen) if demography is None else demography

    a = np.asarray(pair_a, dtype=int)
    b = np.asarray(pair_b, dtype=int)
    # cell i owns nodes 2i and 2i+1; a within-deme pair takes both of its own, a
    # between-deme pair takes the first of each.
    node_a, node_b = 2 * a, np.where(a == b, 2 * b + 1, 2 * b)
    times = np.empty((len(a), n_loci))
    reps = msprime.sim_ancestry(
        samples=samples, demography=dem, ploidy=2, sequence_length=1,
        recombination_rate=0, num_replicates=n_loci, random_seed=seed + 1,
    )
    for j, ts in enumerate(reps):
        if j == 0:
            # Verify msprime's sample node ordering: a mismatch would silently
            # relabel every pair.
            for i in range(len(cells.pixel)):
                want = dem.populations[int(cells.pixel[i])].name
                for node in (2 * i, 2 * i + 1):
                    got = dem.populations[ts.node(node).population].name
                    if got != want:
                        raise AssertionError(
                            f"sample node {node} is in {got}, expected {want}; "
                            "msprime's sample node ordering is not two-per-cell"
                        )
        tree = ts.first()
        for p in range(len(a)):
            times[p, j] = tree.tmrca(int(node_a[p]), int(node_b[p]))

    return np.stack([binned_from_times(times[p], scen.time) for p in range(len(a))])
