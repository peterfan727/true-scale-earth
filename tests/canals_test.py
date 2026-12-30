# True Scale Earth, © 2026 Isaiah Macadam and contributors. AGPL-3.0-or-later with additional terms: LICENSE-EXCEPTION.md
"""Run: python3 tests/canals_test.py. A canal whose bed lies below the sea gets water, also where the map outlines only a part of it, and a street across it stays whole."""
import sys, pathlib; sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1] / "pipeline")]
import numpy as np
from shapely import LineString, Point, box
import common, raster, canals

X, Y = common.X0 - common.OX, common.Y0 - common.OY; sea = common.CFG["sea_level"]; W, H = round(common.X1 - common.X0), round(common.Y1 - common.Y0)
g = np.full((H, W), sea + 2., np.float32); g[100:106, 50:250] = sea - 1; g[300:310, 50:250] = sea + 1.
at = lambda x0, y0, x1, y1: box(X + x0, Y + y0, X + x1, Y + y1); line = lambda y: LineString([(X + 50, Y + y), (X + 250, Y + y)])
row = lambda q, c="drain": {"class": c, "geometry": q}; street = at(140, 80, 150, 130)
got = canals.open_water([row(line(103)), row(at(50, 99, 90, 107), "canal"), row(line(305))], g, street, (X, Y)); all_ = canals.shapely.union_all([r["geometry"] for r in got])
assert all(r["class"] == "canal" for r in got) and len(got) == 2, [r["geometry"].bounds for r in got]
assert all_.contains(Point(X + 200, Y + 103)) and all_.contains(Point(X + 70, Y + 103)), "the bed that the scan shows is dry"
assert all_.distance(street) > 1.4, "the water reaches the street above it"
assert not all_.intersects(at(50, 295, 250, 315)), "a ditch above the sea got water"
assert canals.open_water([], g, street, (X, Y)) == []
print("ok     canals below the sea have water")
