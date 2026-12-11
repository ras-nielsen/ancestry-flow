"""Assign samples to demes of an H3 grid by latitude/longitude.

    python -m ancestry_flow.grid.assign --table samples.tsv --grid grid.npz \\
        --out samples_demes.tsv [--max-snap-km 900] [--no-snap]

``samples.tsv`` (tab-separated, header) needs columns ``sample``, ``latitude``,
``longitude``; other columns are copied through. Output adds ``deme`` and
``snapped_km``. A sample whose cell was removed from the grid (e.g. coastal,
dropped by the land mask) is moved to the nearest deme, refused beyond
``--max-snap-km``.
"""

from __future__ import annotations

import argparse

import numpy as np

from .build import haversine_km, load_grid_npz


def assign(table, grid_npz, out_tsv, max_snap_km=900.0, snap=True):
    import h3

    grid, meta = load_grid_npz(grid_npz)
    index = {int(c): i for i, c in enumerate(meta["cell_ids"])}
    with open(table) as f:
        header = f.readline().rstrip("\n").split("\t")
        rows = [dict(zip(header, ln.rstrip("\n").split("\t"))) for ln in f if ln.strip()]
    for col in ("sample", "latitude", "longitude"):
        if col not in header:
            raise SystemExit(f"{table}: missing column {col!r}")
    out = []
    for r in rows:
        lat, lon = float(r["latitude"]), float(r["longitude"])
        cid = h3.str_to_int(h3.latlng_to_cell(lat, lon, meta["res"]))
        if cid in index:
            deme, km = index[cid], 0.0
        else:
            if not snap:
                raise SystemExit(f"{r['sample']}: outside the grid and --no-snap given")
            d = haversine_km(lat, lon, grid.coords[:, 0], grid.coords[:, 1])
            deme, km = int(np.argmin(d)), float(np.min(d))
            if max_snap_km is not None and km > max_snap_km:
                raise SystemExit(f"{r['sample']}: nearest deme {km:.0f} km away "
                                 f"(> --max-snap-km {max_snap_km:g})")
        out.append([r[h] for h in header] + [str(deme), f"{km:.1f}"])
    with open(out_tsv, "w") as f:
        f.write("\t".join(header + ["deme", "snapped_km"]) + "\n")
        f.writelines("\t".join(row) + "\n" for row in out)
    n_demes = len({row[-2] for row in out})
    n_snapped = sum(row[-1] != "0.0" for row in out)
    print(f"{len(out)} samples -> {n_demes} demes; {n_snapped} snapped")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ancestry_flow.grid.assign",
                                 description=__doc__.split("\n\n")[0])
    ap.add_argument("--table", required=True)
    ap.add_argument("--grid", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-snap-km", type=float, default=900.0)
    ap.add_argument("--no-snap", action="store_true")
    a = ap.parse_args(argv)
    assign(a.table, a.grid, a.out, a.max_snap_km, snap=not a.no_snap)


if __name__ == "__main__":
    main()
