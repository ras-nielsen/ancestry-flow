"""H3 real-geography grid construction (grid/build.py).

The build itself needs h3 (skipped where absent); the npz round-trip is
additionally checked to load with numpy alone."""

from __future__ import annotations

import numpy as np
import pytest

from ancestry_flow.grid import build

h3 = pytest.importorskip("h3")


@pytest.fixture(scope="module")
def built():
    return build.build_h3_grid(res=1, region="africa_eurasia")


def test_cell_count_and_region(built):
    grid, meta = built
    # ~250 land cells globally at res 1; Africa+Eurasia is ~55% of land
    assert 100 <= grid.n_cells <= 160, grid.n_cells
    lat, lon = grid.coords[:, 0], grid.coords[:, 1]
    assert np.all((lon >= -26) & (lon <= 180))
    assert np.all((lat >= -40) & (lat <= 78))
    # Australia excluded
    assert not np.any((lon > 112) & (lon < 155) & (lat < -11))
    assert np.all((meta["land_fraction"] >= 0.5)
                  & (meta["land_fraction"] <= 1.0))


def test_neighbours_symmetric_and_connected(built):
    grid, _ = built
    for i, nb in enumerate(grid.neighbours):
        for j in nb:
            assert i in grid.neighbours[j], (i, j)
        assert i not in nb
    seen, stack = set(), [0]
    while stack:
        i = stack.pop()
        if i in seen:
            continue
        seen.add(i)
        stack.extend(grid.neighbours[i])
    assert len(seen) == grid.n_cells
    grid.stencil()          # symmetric by construction, would raise otherwise


def test_haversine_spot_check():
    # Paris (48.85N, 2.35E) to Cairo (30.04N, 31.24E): ~3,215 km
    d = build.haversine_km(48.85, 2.35, 30.04, 31.24)
    assert abs(float(d) - 3215) < 40


def test_distances_are_great_circle(built):
    grid, _ = built
    assert np.allclose(grid.distance, grid.distance.T)
    assert np.all(np.diag(grid.distance) == 0)
    # neighbouring res-1 cells are roughly one hexagon apart (~900-1400 km)
    d_nb = [grid.distance[i, j] for i, nb in enumerate(grid.neighbours)
            for j in nb]
    assert 500 < np.median(d_nb) < 1600


def test_known_cells(built):
    grid, meta = built
    lat, lon = grid.coords[:, 0], grid.coords[:, 1]
    # something deep in continental Asia, far from any coast, is present
    # and not coastal; the Sahara interior is present
    interior = (lat > 50) & (lat < 60) & (lon > 70) & (lon < 90)
    assert interior.any()
    assert not meta["coastal"][interior].all()
    sahara = (lat > 18) & (lat < 28) & (lon > 0) & (lon < 20)
    assert sahara.any()


def test_water_crossing():
    paths = build._land_paths()
    med = (-7.5, 38.5, 30.0, 46.5)
    # Tunis -> Rome crosses the open Mediterranean
    assert build.water_crossing((36.8, 10.2), (41.9, 12.5), paths, med, 20.0)
    # Ankara -> Aleppo goes overland through Anatolia
    assert not build.water_crossing((39.9, 32.9), (36.2, 37.1), paths,
                                    med, 20.0)
    # box-gated: the same crossing with a far-away box does not count
    assert not build.water_crossing((36.8, 10.2), (41.9, 12.5), paths,
                                    (100.0, 120.0, 0.0, 20.0), 20.0)
    # gap-gated: a huge tolerance ignores the crossing
    assert not build.water_crossing((36.8, 10.2), (41.9, 12.5), paths,
                                    med, 2000.0)


def test_parse_barrier_and_edge():
    assert build._parse_barrier("-7.5,38.5,30,46.5") == \
        ((-7.5, 38.5, 30.0, 46.5), 20.0)
    assert build._parse_barrier("0,1,2,3,55")[1] == 55.0
    with pytest.raises(ValueError):
        build._parse_barrier("0,1,2")
    assert build._parse_edge("40.3,-3.7,33.7,-0.5") == \
        ((40.3, -3.7), (33.7, -0.5))
    with pytest.raises(ValueError):
        build._parse_edge("1,2,3")


def test_barrier_cuts_western_mediterranean(tmp_path):
    build.REGIONS["_test_wmed"] = {"box": (-10.0, 16.0, 30.0, 47.0),
                                   "cutouts": []}
    try:
        grid, meta = build.build_h3_grid(
            res=1, region="_test_wmed", land_threshold=0.2,
            barriers=[((-7.5, 38.5, 30.0, 46.5), 20.0)])
    finally:
        del build.REGIONS["_test_wmed"]
    assert len(meta["cut_edges"]) >= 1
    for i, nb in enumerate(grid.neighbours):     # pruning kept symmetry
        for j in nb:
            assert i in grid.neighbours[j]
    path = tmp_path / "g.npz"
    build.save_grid_npz(path, grid, meta)
    _, meta2 = build.load_grid_npz(path)
    np.testing.assert_array_equal(meta2["cut_edges"], meta["cut_edges"])
    np.testing.assert_array_equal(meta2["barriers"], meta["barriers"])


def test_npz_round_trip(built, tmp_path):
    grid, meta = built
    path = tmp_path / "grid.npz"
    build.save_grid_npz(path, grid, meta)
    grid2, meta2 = build.load_grid_npz(path)
    np.testing.assert_array_equal(grid2.coords, grid.coords)
    np.testing.assert_array_equal(grid2.distance, grid.distance)
    np.testing.assert_array_equal(grid2.area, grid.area)
    assert grid2.neighbours == grid.neighbours
    np.testing.assert_array_equal(meta2["cell_ids"], meta["cell_ids"])
    np.testing.assert_array_equal(meta2["land_fraction"],
                                  meta["land_fraction"])
    assert meta2["res"] == 1 and meta2["region"] == "africa_eurasia"
