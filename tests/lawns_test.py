# True Scale Earth, © 2026 Isaiah Macadam and contributors. AGPL-3.0-or-later with additional terms: LICENSE-EXCEPTION.md
"""A lawn that no map knows is found by its bright echo, and paving stays paving. Run: python tests/lawns_test.py"""
import os, sys, tempfile
from pathlib import Path
os.environ.setdefault("CITY", "vancouver"); sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
import numpy as np, shapely
import lawns
from common import H, OX, OY, RES, W, X0, Y0

m = np.zeros((H, W), np.uint8); y0, x0 = Y0 - OY, X0 - OX
def lay(x, y, w, h, v): m[int((y - y0) / RES):int((y + h - y0) / RES), int((x - x0) / RES):int((x + w - x0) / RES)] = v
lay(0, 0, 100, 100, 130); lay(0, 40, 100, 10, 100)            # a paved block with a street
lay(10, 60, 30, 20, 190); lay(20, 60, 5, 6, 0)                 # a lawn, and a tree at its edge that hides the ground
lay(60, 60, 4, 4, 190); lay(60, 75, 12, 12, 140); lay(5, 10, 60, 1, 200)      # a car, light concrete, a painted line
with tempfile.TemporaryDirectory() as d:
    lawns.CACHE = Path(d); street = shapely.box(0, 40, 100, 50); free = shapely.box(0, 0, 100, 100).difference(street)
    assert lawns.found(street, free).is_empty, "without the scan nothing changes"
    np.savez_compressed(Path(d) / "shine.npz", shine=m); out = lawns.found(street, free)
    want = shapely.box(10, 60, 40, 80); assert out.symmetric_difference(want).area < 40, out.wkt[:300]
    assert out.contains(shapely.Point(22, 62)), "the lawn goes on below the tree"
    strip = lawns.found(street, free.difference(shapely.box(0, 57, 100, 58.8))); assert strip.contains(shapely.Point(30, 59.4)), "no strip of paving along the edge"
    assert not out.intersects(shapely.box(0, 40, 100, 55)), "the street and what lies beside it stay"
    np.savez_compressed(Path(d) / "shine.npz", shine=np.where(m > 0, 100, 0).astype(np.uint8)); assert lawns.found(street, free).is_empty, "a place without a lawn is an answer, not a stop"
    # some surveys store the strength of an echo on a scale of a few hundred: the lawn is as clear there, and a full scale gives what it always gave
    n = np.ones((60, 60), np.float32); full = np.full((60, 60), 25600, np.float32); full[20:40, 20:40] = 48640; full[:4] = 0; n[:4] = 0
    def shine(total): lawns.write(total, n); return np.load(Path(d) / "shine.npz")["shine"]
    a, b = shine(full), shine(full / 200); assert a[30, 30] == 190 and a[50, 50] == 100 and a[0, 0] == 0, "a full scale stays in steps of 256"
    assert abs(b[30, 30] / b[50, 50] - 1.9) < .03 and b[50, 50] > 40 and b[0, 0] == 0, "a faint scan keeps the difference between grass and asphalt"
# the quick way to cut a block out of the map stops at some corners (three small test areas did): then the thorough one gives the same
ring = shapely.box(0, 0, 100, 100).difference(shapely.box(20, 20, 40, 60)); quick = lawns.within(ring, 10, 10, 50, 50); clip = shapely.clip_by_rect
def stops(*_): raise shapely.errors.GEOSException("Invalid number of points in LinearRing")
shapely.clip_by_rect = stops; slow = lawns.within(shapely.union_all([ring, shapely.box(50, 0, 60, 5)]), 10, 10, 50, 50); touch = lawns.within(ring, 100, 0, 120, 50); shapely.clip_by_rect = clip
assert abs(quick.area - 1000) < 1e-6 and quick.symmetric_difference(slow).area < 1e-6 and touch.is_empty, "only areas, no lines where it just touches"
print("lawns ok")
