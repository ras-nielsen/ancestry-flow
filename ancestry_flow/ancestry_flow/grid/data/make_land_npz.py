"""Provenance: build grid/data/ne_110m_land.npz from Natural Earth.

Source: Natural Earth 1:110m "land" polygons (public domain),
https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_land.geojson
(127 polygon features, exterior rings only -- interior holes are ignored,
which at H3 res-1 granularity (~600 km cells) is immaterial).

Stored as flat vertex arrays + ring offsets so `grid/build.py` needs only
numpy to read it:

    coords  (n_vertices, 2)  lon, lat in degrees
    offsets (n_rings + 1,)   ring r is coords[offsets[r]:offsets[r+1]]

    python ancestry_flow/grid/data/make_land_npz.py path/to/ne_110m_land.geojson
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main(geojson_path: str):
    g = json.load(open(geojson_path))
    rings = []
    for feat in g["features"]:
        geom = feat["geometry"]
        polys = ([geom["coordinates"]] if geom["type"] == "Polygon"
                 else geom["coordinates"])
        for poly in polys:
            rings.append(np.asarray(poly[0], dtype=float))  # exterior only
    offsets = np.concatenate([[0], np.cumsum([len(r) for r in rings])])
    coords = np.concatenate(rings, axis=0)
    out = Path(__file__).resolve().parent / "ne_110m_land.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, coords=coords, offsets=offsets)
    print(f"{len(rings)} rings, {len(coords)} vertices -> {out} "
          f"({out.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main(sys.argv[1])
