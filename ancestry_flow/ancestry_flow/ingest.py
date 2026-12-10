"""Real-data ingestion.

Loads the extractor's per-compartment counts and sample tables into the
objects a fit needs, with strict validation: a mislabelled dataset or a
mismatched pair count must fail here, not propagate into a fit.
Pure numpy; grids load from their npz caches so h3 is not required.

Conventions:
- counts npz: single key ``counts`` of shape ``(n_pairs, n_ext_bins,
  n_blocks)`` int64; sibling ``*_meta.json`` whose ``bin_edges`` are strings
  with a trailing ``"inf"``. Meta fields: ``individuals`` (ordered ids; pairs
  are the canonical upper triangle including self-pairs), ``dataset`` per
  individual, ``callable_span`` per pair (bp, within the compartment),
  ``compartment``, optional ``contam_proxy`` per individual (index of the
  matched modern; -1 for moderns).
- Model bin edges must be an exact-float subset of the extractor edges;
  coarsening then sums whole extractor bins (`assert`-checked, lossless).
- Per-pair callable spans cancel in the per-pair proportions the criterion
  consumes; they enter as pair WEIGHTS (effective independent blocks,
  ``span / mean(span)``) and through the Godambe block counts.
- The two compartments (``highB`` / ``rest``) are fitted separately with the
  same pipeline; never merged.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATASETS = ("1kGP", "HGDP", "MPI-archaic")
# exact strings expected in the meta ``compartment`` field
COMPARTMENTS = ("highB", "rest")


@dataclass(frozen=True)
class CompartmentData:
    counts: np.ndarray         # (P, B_ext, n_blocks) int64
    ext_edges: np.ndarray      # finite extractor edges (generations)
    individuals: list          # ordered ids; canonical upper-triangle pairs
    datasets: np.ndarray       # (n_ind,) str
    callable_span: np.ndarray  # (P,) float, bp
    compartment: str
    contam_proxy: np.ndarray   # (n_ind,) int, -1 for moderns

    @property
    def n_ind(self) -> int:
        return len(self.individuals)

    @property
    def n_pairs(self) -> int:
        return self.counts.shape[0]


def pair_index(n_ind: int) -> tuple[np.ndarray, np.ndarray]:
    """Canonical pair order: ``np.triu_indices`` over individuals,
    self-pairs included."""
    return np.triu_indices(n_ind)


def load_compartment(npz_path) -> CompartmentData:
    npz_path = Path(npz_path)
    z = np.load(npz_path)
    counts = z["counts"]
    meta = json.load(open(str(npz_path).replace(".npz", "_meta.json")))

    if counts.dtype != np.int64:
        raise ValueError(f"counts must be int64, got {counts.dtype}")
    if counts.min() < 0:
        raise ValueError("negative counts")
    edges_s = meta["bin_edges"]
    if edges_s[-1] != "inf":
        raise ValueError('meta bin_edges must end with "inf"')
    ext_edges = np.array([float(e) for e in edges_s[:-1]])
    if ext_edges[0] != 0.0 or np.any(np.diff(ext_edges) <= 0):
        raise ValueError("extractor edges must increase strictly from 0")
    if counts.shape[1] != len(ext_edges):
        raise ValueError(f"{counts.shape[1]} count bins vs "
                         f"{len(ext_edges)} finite edges")

    individuals = list(meta["individuals"])
    n = len(individuals)
    P = n * (n + 1) // 2
    if counts.shape[0] != P:
        raise ValueError(f"{counts.shape[0]} pairs for {n} individuals; "
                         f"expected the upper triangle incl. self-pairs, {P}")
    datasets = np.asarray(meta["dataset"])
    if len(datasets) != n:
        raise ValueError("one dataset label per individual required")
    unknown = set(datasets) - set(DATASETS)
    if unknown:
        raise ValueError(f"unknown dataset labels {sorted(unknown)}; "
                         f"known: {DATASETS}")
    span = np.asarray(meta["callable_span"], dtype=float)
    if len(span) != P or np.any(span <= 0):
        raise ValueError("callable_span must be one positive bp count per pair")
    compartment = meta["compartment"]
    if compartment not in COMPARTMENTS:
        raise ValueError(f"compartment must be one of {COMPARTMENTS}, "
                         f"got {compartment!r}")
    proxy = np.asarray(meta.get("contam_proxy", [-1] * n), dtype=int)
    if len(proxy) != n or np.any(proxy >= n):
        raise ValueError("contam_proxy must index individuals (or -1)")

    return CompartmentData(counts=counts, ext_edges=ext_edges,
                           individuals=individuals, datasets=datasets,
                           callable_span=span, compartment=compartment,
                           contam_proxy=proxy)


# ------------------------------------------------------------- coarsening ----
def coarsen(counts: np.ndarray, ext_edges: np.ndarray,
            model_edges: np.ndarray) -> np.ndarray:
    """(P, B_ext, n_blocks) -> (P, B_model, n_blocks), summing whole
    extractor bins. Every model edge must be an exact extractor edge (the
    lossless-superset contract)."""
    model_edges = np.asarray(model_edges, dtype=float)
    matched = np.isclose(model_edges[:, None], ext_edges[None, :],
                         rtol=1e-9, atol=1e-9).any(axis=1)
    if not matched.all():
        raise ValueError(
            f"model edges {model_edges[~matched]} are not extractor edges; "
            "the extractor grid must be a lossless superset")
    which = np.searchsorted(model_edges, ext_edges * (1 + 1e-12),
                            side="right") - 1
    out = np.zeros((counts.shape[0], len(model_edges), counts.shape[2]),
                   dtype=counts.dtype)
    for b in range(len(ext_edges)):
        out[:, which[b], :] += counts[:, b, :]
    assert out.sum() == counts.sum()
    return out


def obs_rows(coarse: np.ndarray) -> np.ndarray:
    """(P, B) observed bin proportions, rows summing to 1."""
    tot = coarse.sum(axis=2).astype(float)
    return tot / tot.sum(axis=1, keepdims=True)


def to_block_counts(coarse: np.ndarray) -> np.ndarray:
    """(n_blocks, P, B) float64 counts for ``fit.uncertainty.godambe``."""
    return np.moveaxis(coarse, 2, 0).astype(float)


# ---------------------------------------------------------------- samples ----
def build_sample_cells(sample_table, grid_npz, time, *,
                       snap_to_nearest: bool = False):
    """Sample table -> ``(SampleCells, pixel_of_individual, warnings)``.

    ``sample_table`` is a TSV path or a list of dicts with columns
    ``individual_id, dataset, population, deme_label, h3_cell, lat, lon,
    date_BP`` (0 = present; years before present otherwise). Pixels come
    from the cached grid's ``cell_ids`` (uint64 H3 ids); an unknown cell is
    an error unless ``snap_to_nearest`` (haversine to the nearest kept
    centroid, recorded in the returned warnings). Dates collapse to the
    nearest step edge; more than a quarter of the local step width away is
    an error (a date the grid cannot express is reported, not snapped)."""
    from .grid.build import haversine_km, load_grid_npz
    from .model import samples as sm

    grid, meta = load_grid_npz(grid_npz)
    cell_index = {int(c): i for i, c in enumerate(meta["cell_ids"])}

    if isinstance(sample_table, (str, Path)):
        rows = []
        with open(sample_table) as f:
            header = f.readline().rstrip("\n").split("\t")
            for line in f:
                rows.append(dict(zip(header, line.rstrip("\n").split("\t"))))
    else:
        rows = list(sample_table)

    warnings_ = []
    pixels, steps = [], []
    edges = np.asarray(time.edges)
    for row in rows:
        cid = int(row["h3_cell"], 16) if isinstance(row["h3_cell"], str) \
            and not str(row["h3_cell"]).isdigit() else int(row["h3_cell"])
        if cid in cell_index:
            px = cell_index[cid]
        elif snap_to_nearest:
            d = haversine_km(float(row["lat"]), float(row["lon"]),
                             grid.coords[:, 0], grid.coords[:, 1])
            px = int(np.argmin(d))
            warnings_.append(
                f"{row['individual_id']}: cell {row['h3_cell']} not in grid; "
                f"snapped {float(np.min(d)):.0f} km to pixel {px}")
        else:
            raise ValueError(
                f"{row['individual_id']}: h3 cell {row['h3_cell']} is not in "
                "the grid (coastal exclusion?); pass snap_to_nearest=True to "
                "accept nearest-centroid assignment")
        gens = float(row.get("date_BP", 0) or 0) / time.generation_time
        s = int(np.argmin(np.abs(edges - gens)))
        # tolerance: a quarter of the local step width; a date near the middle
        # of a step is ambiguous between two edges and is rejected
        width = float(edges[s + 1] - edges[s]) if s + 1 < len(edges) \
            else float(edges[s] - edges[s - 1])
        if abs(edges[s] - gens) > max(width / 4.0, 1e-9):
            raise ValueError(
                f"{row['individual_id']}: date {row['date_BP']} BP "
                f"({gens:.0f} gens) is {abs(edges[s]-gens):.0f} gens from "
                "the nearest step edge -- outside a quarter of a step; refine the "
                "time grid or fix the date")
        if s >= time.n_steps:
            raise ValueError(f"{row['individual_id']}: date deeper than the "
                             "spatial phase")
        pixels.append(px)
        steps.append(s)

    pixels = np.asarray(pixels, dtype=int)
    steps = np.asarray(steps, dtype=int)
    cells, inverse = sm.SampleCells.from_samples(
        pixels, steps, n_pixels=grid.n_cells, n_steps=time.n_steps)
    return cells, pixels, warnings_


# ----------------------------------------------------- classes and weights ----
def pair_classes(datasets: np.ndarray):
    """Unordered dataset-pair class per canonical pair; class 0 is always
    (1kGP, 1kGP), the reference for the per-class dilation gauge."""
    a, b = pair_index(len(datasets))
    labels = [tuple(sorted((datasets[i], datasets[j])))
              for i, j in zip(a, b)]
    ref = ("1kGP", "1kGP")
    order = [ref] + sorted(set(labels) - {ref})
    if ref not in set(labels) and labels:
        order = sorted(set(labels))
    lut = {lab: c for c, lab in enumerate(order)}
    return np.array([lut[lab] for lab in labels], dtype=int), order


def pair_weights(callable_span: np.ndarray) -> np.ndarray:
    """Per-pair weights for the composite criterion: the effective number of
    independent genomic blocks is proportional to the callable span at fixed
    block size, normalised to mean 1 so the criterion's overall scale (and
    its balance against the penalties) is unchanged."""
    span = np.asarray(callable_span, dtype=float)
    return span / span.mean()
