"""Real-data ingestion (ancestry_flow/ingest.py): synthetic round trips and
every validation failure the loader promises to raise."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ancestry_flow import ingest
from ancestry_flow.grid import build, toy
from ancestry_flow.model.time_grid import build_time_grid, geometric_bin_edges


def synthetic_compartment(tmp_path, n_ind=4, n_ext=12, n_blocks=5, **meta_over):
    rng = np.random.default_rng(0)
    P = n_ind * (n_ind + 1) // 2
    counts = rng.integers(0, 50, size=(P, n_ext, n_blocks)).astype(np.int64)
    ext_edges = np.concatenate([[0.0], np.geomspace(50, 5_000, n_ext - 1)])
    meta = {
        "bin_edges": [repr(float(e)) for e in ext_edges] + ["inf"],
        "individuals": [f"ind{i}" for i in range(n_ind)],
        "dataset": ["1kGP", "1kGP", "HGDP", "MPI-archaic"][:n_ind],
        "callable_span": (1e6 * (1 + rng.random(P))).tolist(),
        "compartment": "highB",
        "contam_proxy": [-1, -1, -1, 0][:n_ind],
    }
    meta.update(meta_over)
    npz = tmp_path / "hb_counts.npz"
    np.savez(npz, counts=counts)
    json.dump(meta, open(tmp_path / "hb_counts_meta.json", "w"))
    return npz, counts, ext_edges


def test_round_trip_and_coarsen(tmp_path):
    npz, counts, ext_edges = synthetic_compartment(tmp_path)
    d = ingest.load_compartment(npz)
    np.testing.assert_array_equal(d.counts, counts)
    np.testing.assert_allclose(d.ext_edges, ext_edges)
    model_edges = ext_edges[::3]          # exact subset
    coarse = ingest.coarsen(d.counts, d.ext_edges, model_edges)
    assert coarse.shape == (d.n_pairs, len(model_edges), counts.shape[2])
    assert coarse.sum() == counts.sum()
    rows = ingest.obs_rows(coarse)
    np.testing.assert_allclose(rows.sum(axis=1), 1.0)
    bc = ingest.to_block_counts(coarse)
    assert bc.shape == (counts.shape[2], d.n_pairs, len(model_edges))
    assert bc.sum() == counts.sum()


def test_validation_failures(tmp_path):
    cases = [
        (dict(dataset=["1kGP", "1kGP", "HGDP", "SGDP"]), "unknown dataset"),
        (dict(compartment="HIGH_B"), "compartment"),
        (dict(individuals=["a", "b", "c"]), "pairs"),
        (dict(contam_proxy=[-1, -1, -1, 9]), "contam_proxy"),
    ]
    for over, match in cases:
        p = tmp_path / match.replace(" ", "_")
        p.mkdir()
        npz, _, _ = synthetic_compartment(p, **over)
        with pytest.raises(ValueError, match=match):
            ingest.load_compartment(npz)
    p = tmp_path / "span"
    p.mkdir()
    npz, _, _ = synthetic_compartment(p)
    meta = json.load(open(str(npz).replace(".npz", "_meta.json")))
    meta["callable_span"][0] = 0.0
    json.dump(meta, open(str(npz).replace(".npz", "_meta.json"), "w"))
    with pytest.raises(ValueError, match="callable_span"):
        ingest.load_compartment(npz)


def test_coarsen_superset_violation(tmp_path):
    npz, counts, ext_edges = synthetic_compartment(tmp_path)
    bad = ext_edges[::3].copy()
    bad[1] *= 1.01
    with pytest.raises(ValueError, match="superset"):
        ingest.coarsen(counts, ext_edges, bad)


def test_pair_classes_and_weights():
    datasets = np.array(["1kGP", "1kGP", "HGDP", "MPI-archaic"])
    cls, labels = ingest.pair_classes(datasets)
    assert labels[0] == ("1kGP", "1kGP")
    a, b = ingest.pair_index(4)
    assert cls[0] == 0                        # (ind0, ind0): 1kGP-1kGP
    arch = [p for p, (i, j) in enumerate(zip(a, b))
            if "MPI-archaic" in (datasets[i], datasets[j])]
    assert len(set(cls[arch]) & {0}) == 0     # archaic pairs are never class 0
    span = np.array([1e6, 2e6, 3e6, 2e6, 1e6, 3e6, 2e6, 1e6, 2e6, 3e6])
    w = ingest.pair_weights(span)
    assert w.mean() == pytest.approx(1.0)
    assert np.argmax(w) in np.flatnonzero(span == span.max())


def test_build_sample_cells(tmp_path):
    # a toy grid saved through the real cache format
    grid = toy.rect_grid(2, 3)
    meta = {"res": 0, "region": "toy", "land_threshold": 0.0,
            "cell_ids": np.arange(6, dtype=np.uint64) + 100,
            "land_fraction": np.ones(6), "coastal": np.zeros(6, dtype=bool),
            "hex_area": np.ones(6)}
    path = tmp_path / "grid.npz"
    build.save_grid_npz(path, grid, meta)
    bins = geometric_bin_edges(1_000.0, 6, 10_000.0, 2, t_first=50.0)
    time = build_time_grid(bin_edges=bins, t_spatial=1_000.0,
                           generation_time=29.0, dt_max=50.0,
                           anc_steps_per_bin=2)
    edge_years = float(time.edges[3]) * 29.0
    rows = [dict(individual_id="a", dataset="1kGP", population="X",
                 deme_label="d", h3_cell="101", lat=0, lon=1, date_BP=0),
            dict(individual_id="b", dataset="1kGP", population="X",
                 deme_label="d", h3_cell="103", lat=1, lon=0,
                 date_BP=edge_years)]
    cells, pixels, warn = ingest.build_sample_cells(rows, path, time)
    assert pixels.tolist() == [1, 3]
    assert cells.n_cells == 2 and not warn
    assert sorted(cells.step.tolist()) == [0, 3]
    with pytest.raises(ValueError, match="not in"):
        ingest.build_sample_cells(
            [dict(rows[0], h3_cell="999")], path, time)
    _, _, warn2 = ingest.build_sample_cells(
        [dict(rows[0], h3_cell="999")], path, time, snap_to_nearest=True)
    assert warn2
    mid = (float(time.edges[3]) + float(time.edges[4])) / 2 * 29.0
    with pytest.raises(ValueError, match="step edge"):
        ingest.build_sample_cells([dict(rows[0], date_BP=mid)], path, time)
