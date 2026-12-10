"""H3 real-geography grids.

Builds a land-masked H3 hexagon grid over a named region, caches it to a
plain-numpy ``.npz``, and reconstructs :class:`grid.base.Grid` objects from
the cache. Only :func:`build_h3_grid` needs the ``h3`` package; the cache
loads with numpy alone, so fits never depend on h3 being importable.

Land masking uses the vendored Natural Earth 1:110m land polygons
(``grid/data/ne_110m_land.npz``, public domain; provenance:
``grid/data/make_land_npz.py``), coarse but far finer than a res-1 cell
(~870 km across). ``land_fraction`` is the fraction of a cell's res+2
child-cell centroids that fall on land (49 probes per cell at res 1).
Polygon holes (lakes) are ignored.

Distances are great-circle kilometres, computed dense. The ``Grid`` is
constructed directly, not through ``toy.from_neighbours``, which would replace
them with Euclidean degree distances. Hand-specified region graphs should use
``toy.from_neighbours``; nothing downstream assumes hexagons.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import Grid

_DATA = Path(__file__).resolve().parent / "data" / "ne_110m_land.npz"

EARTH_RADIUS_KM = 6371.0

# Region membership: centroid inside `box` and inside none of `cutouts`,
# all (lon_min, lon_max, lat_min, lat_max). Generous at res-1 granularity;
# recorded in the cache meta.
REGIONS = {
    "africa_eurasia": {
        "box": (-26.0, 180.0, -40.0, 78.0),
        # Australia + New Zealand (Sunda/SE Asia stays: lat >= -11)
        "cutouts": [(110.0, 180.0, -50.0, -11.0)],
    },
    "global": {"box": (-180.0, 180.0, -90.0, 90.0), "cutouts": []},
}


def _land_paths():
    from matplotlib.path import Path as MplPath

    z = np.load(_DATA)
    coords, offsets = z["coords"], z["offsets"]
    return [MplPath(coords[offsets[r]:offsets[r + 1]])
            for r in range(len(offsets) - 1)]


def _on_land(lonlat: np.ndarray, paths) -> np.ndarray:
    """(n,) bool: inside any land ring (holes ignored)."""
    hit = np.zeros(len(lonlat), dtype=bool)
    for p in paths:
        todo = ~hit
        if not todo.any():
            break
        hit[todo] = p.contains_points(lonlat[todo])
    return hit


def _in_region(lon: np.ndarray, lat: np.ndarray, region: str) -> np.ndarray:
    spec = REGIONS[region]
    lo, hi, la, lb = spec["box"]
    keep = (lon >= lo) & (lon <= hi) & (lat >= la) & (lat <= lb)
    for (clo, chi, cla, clb) in spec["cutouts"]:
        keep &= ~((lon >= clo) & (lon <= chi) & (lat >= cla) & (lat <= clb))
    return keep


def _geodesic_points(a_latlng, b_latlng, step_km: float = 10.0) -> np.ndarray:
    """(n, 2) lat/lon samples along the great circle from a to b."""
    def unit(latlng):
        la, lo = np.radians(latlng)
        return np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo),
                         np.sin(la)])

    u, v = unit(a_latlng), unit(b_latlng)
    ang = np.arccos(np.clip(u @ v, -1.0, 1.0))
    n = max(int(np.ceil(ang * EARTH_RADIUS_KM / step_km)), 2) + 1
    t = np.linspace(0.0, 1.0, n)[:, None]
    if ang < 1e-12:
        pts = np.repeat(u[None, :], n, axis=0)
    else:
        pts = (np.sin((1 - t) * ang) * u + np.sin(t * ang) * v) / np.sin(ang)
    lat = np.degrees(np.arcsin(np.clip(pts[:, 2], -1.0, 1.0)))
    lon = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    return np.column_stack([lat, lon])


def water_crossing(a_latlng, b_latlng, paths, box, max_gap_km: float,
                   step_km: float = 10.0) -> bool:
    """True if the great circle from a to b has a contiguous open-water
    stretch longer than ``max_gap_km`` whose midpoint lies inside ``box``
    (lon_min, lon_max, lat_min, lat_max). Short gaps -- straits narrower
    than ``max_gap_km``, coastline-resolution noise -- do not count."""
    pts = _geodesic_points(a_latlng, b_latlng, step_km)
    land = _on_land(pts[:, [1, 0]], paths)
    lo, hi, la, lb = box
    i = 0
    while i < len(land):
        if land[i]:
            i += 1
            continue
        j = i
        while j < len(land) and not land[j]:
            j += 1
        if (j - i) * step_km > max_gap_km:
            mid = pts[(i + j) // 2]
            if la <= mid[0] <= lb and lo <= mid[1] <= hi:
                return True
        i = j
    return False


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def _nearest_probe_pair(pa: np.ndarray, pb: np.ndarray):
    """The closest (lat, lon) pair between two sets of probe points."""
    d = haversine_km(pa[:, 0][:, None], pa[:, 1][:, None],
                     pb[:, 0][None, :], pb[:, 1][None, :])
    i, j = np.unravel_index(np.argmin(d), d.shape)
    return pa[i], pb[j]


def build_h3_grid(res: int = 1, region: str = "africa_eurasia",
                  land_threshold: float = 0.5,
                  barriers: list | None = None,
                  force_cut: list | None = None,
                  force_keep: list | None = None) -> tuple[Grid, dict]:
    """Land-masked H3 grid over a named region; returns ``(Grid, meta)``.

    Cells whose ``land_fraction >= land_threshold`` are kept, then restricted
    to the largest connected component (isolated islands would be demes no
    front can reach); dropped-cell counts are recorded in ``meta``. ``area``
    is hexagon area times land fraction -- the quantity deme sizes live on.

    ``barriers`` is a list of ``(box, max_gap_km)`` sea barriers: a neighbour
    edge is removed when the great circle between the two cells' NEAREST
    pair of on-land probe points crosses a contiguous open-water stretch
    longer than ``max_gap_km`` km whose midpoint lies inside ``box``
    (lon_min, lon_max, lat_min, lat_max). Probes rather than centroids so a
    cell whose centroid falls in the sea keeps its genuine land corridors
    (e.g. a strait narrower than ``max_gap_km`` is a corridor, not a
    barrier). Cut edges are recorded in ``meta["cut_edges"]`` as cell-id
    pairs.

    ``force_cut`` / ``force_keep`` override the automatic test for specific
    edges: each entry is ``((lat1, lon1), (lat2, lon2))`` and names the edge
    between the two cells containing those points. Needed where a cell
    straddles the barrier (has land on both shores), which the probe test
    deliberately treats as contiguous.
    """
    import h3

    if region not in REGIONS:
        raise ValueError(f"unknown region {region!r}; have {sorted(REGIONS)}")
    paths = _land_paths()

    cells = sorted(c for c0 in h3.get_res0_cells()
                   for c in h3.cell_to_children(c0, res))
    latlng = np.array([h3.cell_to_latlng(c) for c in cells])
    lat, lon = latlng[:, 0], latlng[:, 1]
    in_reg = _in_region(lon, lat, region)
    cells = [c for c, k in zip(cells, in_reg) if k]

    land_fraction = np.empty(len(cells))
    land_probes = []
    for i, c in enumerate(cells):
        probes = np.array([h3.cell_to_latlng(ch)
                           for ch in h3.cell_to_children(c, res + 2)])
        on = _on_land(probes[:, [1, 0]], paths)
        land_fraction[i] = on.mean()
        land_probes.append(probes[on])
    keep = land_fraction >= land_threshold
    kept = [c for c, k in zip(cells, keep) if k]
    land_probes = [p for p, k in zip(land_probes, keep) if k]
    land_fraction = land_fraction[keep]

    index = {c: i for i, c in enumerate(kept)}
    neighbours = [sorted(index[n] for n in h3.grid_ring(c, 1) if n in index)
                  for c in kept]
    coastal = np.array([any(n not in index for n in h3.grid_ring(c, 1))
                        for c in kept])

    def edge_of(points):
        pair = []
        for (la, lo) in points:
            c = h3.latlng_to_cell(la, lo, res)
            if c not in index:
                raise ValueError(f"point ({la}, {lo}) is not in a grid cell")
            pair.append(index[c])
        if pair[0] == pair[1]:
            raise ValueError(f"both points of {points} fall in the same cell")
        return tuple(sorted(pair))

    keep_set = {edge_of(p) for p in (force_keep or [])}
    cut_edges = []

    def cut(i, j):
        neighbours[i].remove(j)
        neighbours[j].remove(i)
        cut_edges.append((h3.str_to_int(kept[i]), h3.str_to_int(kept[j])))

    if barriers:
        for i in range(len(kept)):
            for j in list(neighbours[i]):
                if j <= i or (i, j) in keep_set:
                    continue
                a, b = _nearest_probe_pair(land_probes[i], land_probes[j])
                if any(water_crossing(a, b, paths, box, gap)
                       for box, gap in barriers):
                    cut(i, j)
    for p in (force_cut or []):
        i, j = edge_of(p)
        if j not in neighbours[i]:
            raise ValueError(f"cells of {p} are not neighbours (or the edge "
                             "was already cut)")
        cut(i, j)

    # largest connected component
    seen, comps = set(), []
    for start in range(len(kept)):
        if start in seen:
            continue
        comp, stack = [], [start]
        while stack:
            i = stack.pop()
            if i in seen:
                continue
            seen.add(i)
            comp.append(i)
            stack.extend(neighbours[i])
        comps.append(sorted(comp))
    main_comp = max(comps, key=len)
    n_dropped_component = len(kept) - len(main_comp)
    remap = {old: new for new, old in enumerate(main_comp)}
    kept = [kept[i] for i in main_comp]
    land_fraction = land_fraction[main_comp]
    coastal = coastal[main_comp]
    neighbours = [[remap[n] for n in neighbours[i] if n in remap]
                  for i in main_comp]

    latlng = np.array([h3.cell_to_latlng(c) for c in kept])
    K = len(kept)
    dist = haversine_km(latlng[:, 0][:, None], latlng[:, 1][:, None],
                        latlng[:, 0][None, :], latlng[:, 1][None, :])
    np.fill_diagonal(dist, 0.0)
    hex_area = np.array([h3.cell_area(c, unit="km^2") for c in kept])
    parent = np.array([h3.str_to_int(h3.cell_to_parent(c, max(res - 1, 0)))
                       for c in kept], dtype=np.uint64)
    _, parent_of = np.unique(parent, return_inverse=True)

    grid = Grid(coords=latlng, neighbours=neighbours, distance=dist,
                area=hex_area * land_fraction,
                name=f"h3_r{res}_{region}", parent_of=parent_of)
    meta = {"res": res, "region": region, "land_threshold": land_threshold,
            "n_cells": K, "n_dropped_component": n_dropped_component,
            "cell_ids": np.array([h3.str_to_int(c) for c in kept],
                                 dtype=np.uint64),
            "land_fraction": land_fraction, "coastal": coastal,
            "hex_area": hex_area,
            "barriers": np.array([list(box) + [gap]
                                  for box, gap in (barriers or [])],
                                 dtype=float).reshape(-1, 5),
            "cut_edges": np.array(cut_edges, dtype=np.uint64).reshape(-1, 2)}
    return grid, meta


def save_grid_npz(path, grid: Grid, meta: dict) -> None:
    nb_indptr = np.concatenate([[0], np.cumsum([len(n)
                                                for n in grid.neighbours])])
    nb_indices = np.concatenate([np.asarray(n, dtype=int)
                                 for n in grid.neighbours]) \
        if nb_indptr[-1] else np.zeros(0, dtype=int)
    np.savez_compressed(
        path, coords=grid.coords, distance=grid.distance, area=grid.area,
        nb_indptr=nb_indptr, nb_indices=nb_indices,
        parent_of=(np.full(grid.n_cells, -1) if grid.parent_of is None
                   else grid.parent_of),
        name=np.array(grid.name),
        cell_ids=meta["cell_ids"], land_fraction=meta["land_fraction"],
        coastal=meta["coastal"], hex_area=meta["hex_area"],
        res=np.array([meta["res"]]),
        region=np.array(meta["region"]),
        land_threshold=np.array([meta["land_threshold"]]),
        barriers=meta.get("barriers",
                          np.zeros((0, 5))),
        cut_edges=meta.get("cut_edges",
                           np.zeros((0, 2), dtype=np.uint64)))


def _parse_box(s: str):
    v = [float(x) for x in s.split(",")]
    if len(v) != 4:
        raise ValueError("a box is lon_min,lon_max,lat_min,lat_max")
    return tuple(v)


def _parse_barrier(s: str):
    v = [float(x) for x in s.split(",")]
    if len(v) not in (4, 5):
        raise ValueError(
            "a barrier is lon_min,lon_max,lat_min,lat_max[,max_gap_km]")
    return tuple(v[:4]), (v[4] if len(v) == 5 else 20.0)


def _parse_edge(s: str):
    v = [float(x) for x in s.split(",")]
    if len(v) != 4:
        raise ValueError("an edge is lat1,lon1,lat2,lon2")
    return (v[0], v[1]), (v[2], v[3])


def main(argv=None):
    """Command-line grid builder, so no build choice requires a code edit.

        python -m ancestry_flow.grid.build --res 1 --region africa_eurasia \\
            --land-threshold 0.2 --out grid.npz
        python -m ancestry_flow.grid.build --res 2 \\
            --box=-26,180,-40,78 --cutout=110,180,-50,-11 --out custom.npz
    """
    import argparse

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--res", type=int, default=1,
                    help="H3 resolution (0-3 sensible; default 1)")
    ap.add_argument("--region", default="africa_eurasia",
                    choices=sorted(REGIONS),
                    help="named region preset (ignored if --box is given)")
    ap.add_argument("--box", type=_parse_box, default=None,
                    help="custom region: lon_min,lon_max,lat_min,lat_max")
    ap.add_argument("--cutout", type=_parse_box, action="append", default=[],
                    help="rectangle to exclude (repeatable), same format")
    ap.add_argument("--land-threshold", type=float, default=0.5,
                    help="keep cells with land_fraction >= this (default 0.5;"
                         " the production Africa+Eurasia cache uses 0.2 so"
                         " island/coastal cells like Britain, Japan and Sri"
                         " Lanka are represented)")
    ap.add_argument("--barrier", type=_parse_barrier, action="append",
                    default=[], metavar="LON0,LON1,LAT0,LAT1[,GAP_KM]",
                    help="sea barrier (repeatable): remove neighbour edges "
                         "whose great circle crosses a contiguous open-water "
                         "stretch longer than GAP_KM km (default 20) with "
                         "midpoint inside the lon/lat box, e.g. the "
                         "Mediterranean: --barrier=-7.5,38.5,30,46.5")
    ap.add_argument("--cut-edge", type=_parse_edge, action="append",
                    default=[], metavar="LAT1,LON1,LAT2,LON2",
                    help="force-remove the edge between the cells containing "
                         "these two points (repeatable); for cells that "
                         "straddle a barrier with land on both shores")
    ap.add_argument("--keep-edge", type=_parse_edge, action="append",
                    default=[], metavar="LAT1,LON1,LAT2,LON2",
                    help="exempt the edge between the cells containing these "
                         "two points from barrier cuts (repeatable)")
    ap.add_argument("--out", required=True, help="output .npz path")
    args = ap.parse_args(argv)

    region = args.region
    if args.box is not None:
        region = "custom"
        REGIONS["custom"] = {"box": args.box, "cutouts": list(args.cutout)}
    grid, meta = build_h3_grid(res=args.res, region=region,
                               land_threshold=args.land_threshold,
                               barriers=args.barrier,
                               force_cut=args.cut_edge,
                               force_keep=args.keep_edge)
    save_grid_npz(args.out, grid, meta)
    print(f"{grid.n_cells} cells ({meta['n_dropped_component']} dropped as "
          f"disconnected, {len(meta['cut_edges'])} edges cut by barriers) "
          f"-> {args.out}")


def load_grid_npz(path) -> tuple[Grid, dict]:
    """Reconstruct ``(Grid, meta)`` from the cache. Needs only numpy."""
    z = np.load(path)
    indptr, indices = z["nb_indptr"], z["nb_indices"]
    neighbours = [sorted(int(j) for j in indices[indptr[i]:indptr[i + 1]])
                  for i in range(len(indptr) - 1)]
    parent_of = z["parent_of"]
    grid = Grid(coords=z["coords"], neighbours=neighbours,
                distance=z["distance"], area=z["area"],
                name=str(z["name"]),
                parent_of=None if np.all(parent_of < 0) else parent_of)
    meta = {"res": int(z["res"][0]), "region": str(z["region"]),
            "land_threshold": float(z["land_threshold"][0]),
            "n_cells": grid.n_cells, "cell_ids": z["cell_ids"],
            "land_fraction": z["land_fraction"], "coastal": z["coastal"],
            "hex_area": z["hex_area"],
            "barriers": z["barriers"] if "barriers" in z.files
            else np.zeros((0, 5)),
            "cut_edges": z["cut_edges"] if "cut_edges" in z.files
            else np.zeros((0, 2), dtype=np.uint64)}
    return grid, meta


if __name__ == "__main__":
    main()
