"""Tree sequences -> binned pairwise coalescence-time counts.

    python -m ancestry_flow.extract --samples samples.tsv \\
        --trees chr1.trees --trees chr2.trees \\
        --t-spatial 40000 --out counts.npz

``samples.tsv`` (tab-separated, header line) maps tskit sample node ids to demes:

    node    deme    time
    0       0       0
    1       0       0
    ...

``deme`` is the deme index on the grid used for fitting; ``time`` (optional,
generations, default 0) is the sampling time of ancient genomes. Samples with
the same deme and time form one *cell*; every pair of cells (including a cell
with itself, which needs at least two sample nodes) becomes one row.

Each ``--trees`` is one chromosome. A glob pattern (quoted) matching several
files is read as posterior draws of the same chromosome and pooled.

The pairwise coalescence time of every sample pair is read at evenly spaced
positions (``--step`` bp) and counted into time bins; counts are kept per
genome block (``--block-mb``) for block-bootstrap / Godambe uncertainty.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np

from .model.time_grid import geometric_bin_edges


def read_samples(path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(node, deme, time)`` arrays from a samples table."""
    with open(path) as f:
        header = f.readline().rstrip("\n").split("\t")
        if "node" not in header or "deme" not in header:
            raise ValueError(f"{path}: header must contain 'node' and 'deme'")
        rows = [dict(zip(header, ln.rstrip("\n").split("\t"))) for ln in f if ln.strip()]
    node = np.array([int(r["node"]) for r in rows])
    deme = np.array([int(r["deme"]) for r in rows])
    time = np.array([float(r.get("time", 0) or 0) for r in rows])
    if len(np.unique(node)) != len(node):
        raise ValueError(f"{path}: duplicate node ids")
    return node, deme, time


def model_bin_edges(t_spatial: float, n_spatial_bins: int = 15, n_anc_bins: int = 4,
                    t_first: float | None = None, epochs=()) -> np.ndarray:
    """Default bins: geometric up to ``t_spatial``, then ancestral bins to
    ``10 * t_spatial``; epoch boundaries are added as bin edges."""
    first = t_spatial / 400.0 if t_first is None else t_first
    bins = geometric_bin_edges(t_spatial, n_spatial_bins, t_spatial * 10,
                               n_anc_bins, t_first=first)
    return np.union1d(bins, np.asarray(epochs, dtype=float))


def _cells(deme, time):
    keys = sorted(set(zip(deme.tolist(), time.tolist())), key=lambda k: (k[1], k[0]))
    index = {k: i for i, k in enumerate(keys)}
    cell_of = np.array([index[(d, t)] for d, t in zip(deme.tolist(), time.tolist())])
    return np.array([k[0] for k in keys]), np.array([k[1] for k in keys]), cell_of


def _pair_gather(cell_of: np.ndarray):
    """Sample-index pairs grouped by cell pair, canonical upper triangle."""
    n_cell = cell_of.max() + 1
    members = [np.flatnonzero(cell_of == c) for c in range(n_cell)]
    ua, va, slot, pa, pb = [], [], [], [], []
    for a in range(n_cell):
        for b in range(a, n_cell):
            if a == b:
                m = members[a]
                if len(m) < 2:
                    continue
                x, y = np.triu_indices(len(m), k=1)
                xs, ys = m[x], m[y]
            else:
                xs = np.repeat(members[a], len(members[b]))
                ys = np.tile(members[b], len(members[a]))
            ua.append(xs)
            va.append(ys)
            slot.append(np.full(len(xs), len(pa)))
            pa.append(a)
            pb.append(b)
    return (np.concatenate(ua), np.concatenate(va), np.concatenate(slot),
            np.array(pa), np.array(pb))


def _tree_pair_times(tree, sample_index: np.ndarray, n: int, node_time: np.ndarray):
    """``(n, n)`` pairwise MRCA times of the listed samples in one tree
    (``inf`` where two samples are under different roots)."""
    M = np.full((n, n), np.inf)
    below = {}
    for u in tree.nodes(order="postorder"):
        own = [sample_index[u]] if sample_index[u] >= 0 else []
        sets = [below.pop(c) for c in tree.children(u)]
        sets = [s for s in sets if len(s)]
        tu = node_time[u]
        if own:
            for s in sets:  # a sample that is ancestral to other samples
                M[own[0], s] = tu
                M[s, own[0]] = tu
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                M[np.ix_(sets[i], sets[j])] = tu
                M[np.ix_(sets[j], sets[i])] = tu
        below[u] = np.concatenate([np.asarray(own, dtype=np.int64)] + sets) \
            if (own or sets) else np.empty(0, dtype=np.int64)
    return M


def extract_file(ts_path, node, bin_edges, step_bp, block_bp, gather):
    """``(P, B, n_blocks)`` counts from one tree sequence."""
    import tskit

    ts = tskit.load(str(ts_path))
    ua, va, slot, pa, _ = gather
    sample_index = np.full(ts.num_nodes, -1, dtype=np.int64)
    sample_index[node] = np.arange(len(node))
    node_time = ts.tables.nodes.time
    edges = np.concatenate([bin_edges, [np.inf]])
    P, B = len(pa), len(edges) - 1
    positions = np.arange(step_bp / 2.0, ts.sequence_length, step_bp)
    n_blocks = int(positions[-1] // block_bp) + 1
    counts = np.zeros((P, B, n_blocks), dtype=np.int64)
    k = 0
    for tree in ts.trees():
        right = tree.interval.right
        if k >= len(positions) or positions[k] >= right:
            continue
        if tree.num_edges == 0:  # missing data
            while k < len(positions) and positions[k] < right:
                k += 1
            continue
        M = _tree_pair_times(tree, sample_index, len(node), node_time)
        bins = np.clip(np.searchsorted(edges, M[ua, va], side="right") - 1, 0, B - 1)
        while k < len(positions) and positions[k] < right:
            np.add.at(counts, (slot, bins, int(positions[k] // block_bp)), 1)
            k += 1
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ancestry_flow.extract",
                                 description=__doc__.split("\n\n")[0])
    ap.add_argument("--samples", required=True, type=Path)
    ap.add_argument("--trees", required=True, action="append",
                    help="tree sequence of one chromosome; repeat per chromosome; "
                         "a quoted glob is pooled as posterior draws")
    ap.add_argument("--t-spatial", required=True, type=float,
                    help="generations; demes merge into one ancestral population beyond this")
    ap.add_argument("--n-bins", type=int, default=15, help="time bins before t-spatial")
    ap.add_argument("--n-anc-bins", type=int, default=4, help="time bins after t-spatial")
    ap.add_argument("--epochs", default="",
                    help="comma-separated epoch boundaries (generations), added as bin edges")
    ap.add_argument("--step", type=float, default=1000.0, help="bp between read positions")
    ap.add_argument("--block-mb", type=float, default=5.0, help="genome block length (Mb)")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)

    node, deme, time = read_samples(a.samples)
    cell_deme, cell_time, cell_of = _cells(deme, time)
    gather = _pair_gather(cell_of)
    epochs = [float(x) for x in a.epochs.split(",") if x.strip()]
    bin_edges = model_bin_edges(a.t_spatial, a.n_bins, a.n_anc_bins, epochs=epochs)

    blocks = []
    for pattern in a.trees:
        files = sorted(glob.glob(pattern)) or [pattern]
        chrom = None
        for f in files:
            c = extract_file(f, node, bin_edges, a.step, a.block_mb * 1e6, gather)
            chrom = c if chrom is None else chrom + c
            print(f"read {f}", flush=True)
        blocks.append(chrom)
    counts = np.concatenate(blocks, axis=2)
    np.savez_compressed(
        a.out, counts=counts, bin_edges=bin_edges, t_spatial=a.t_spatial,
        epochs=np.asarray(epochs), pair_a=gather[3], pair_b=gather[4],
        cell_deme=cell_deme, cell_time=cell_time)
    print(f"wrote {a.out}: {counts.shape[0]} cell pairs, {counts.shape[1]} bins, "
          f"{counts.shape[2]} blocks", flush=True)


if __name__ == "__main__":
    main()
