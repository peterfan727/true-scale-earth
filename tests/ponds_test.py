# True Scale Earth, © 2026 Isaiah Macadam and contributors. AGPL-3.0-or-later with additional terms: LICENSE-EXCEPTION.md
"""How high the water of ponds stands, and what holds it in. Run: python tests/ponds_test.py"""
import os, sys
from pathlib import Path
os.environ.setdefault("CITY", "vancouver"); sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
import ponds

rnd = np.random.default_rng(3); flat = lambda h: lambda x, y: np.full(np.shape(x), float(h)); top = lambda l: round(l["z"] + ponds.LIFT, 2)
long = lambda l, k: sum(LineString(np.array(e[1:]).reshape(-1, 2)).length for e in l.get(k, []))


def scan(height, share=.4):
    """Echoes of a water: some of the places in it, a little rough, and trees over a tenth of them."""
    def at(b):
        x, y = [v.ravel() for v in np.meshgrid(np.arange(np.floor(b[0]) + .5, b[2]), np.arange(np.floor(b[1]) + .5, b[3]))]; k = rnd.random(len(x)) < share; x, y = x[k], y[k]
        return np.c_[x, y, height(x, y) + rnd.normal(0, .02, len(x)) + (rnd.random(len(x)) < .1) * rnd.uniform(1, 9, len(x))]
    return at


# water below its banks, and nothing round it: up to 30 cm above what the scan says, if the banks allow it, or they would look like the walls of a pit
[l] = ponds.lakes([box(0, 0, 30, 20)], flat(4), scan(flat(3.8))); assert abs(top(l) - 3.9) < .02 and "edge" not in l and "fall" not in l
[l] = ponds.lakes([box(0, 0, 30, 20)], flat(4), scan(flat(3.2))); assert abs(top(l) - 3.5) < .05
# a basin that stands above the land on one side gets a stone edge there and only there
low = lambda x, y: np.where(np.asarray(y) < 0, 3.6, 4.2); [l] = ponds.lakes([box(0, 0, 30, 20)], low, scan(flat(3.9))); e = np.array(l["edge"][0][1:]).reshape(-1, 2)
assert len(l["edge"]) == 1 and abs(long(l, "edge") - 30) < 3 and np.abs(e[:, 1]).max() < 1.1 and l["edge"][0][0] > top(l) + .1, l["edge"]
# pools that step down: level each, with a fall between two, and never one that runs uphill
steps = lambda x, y: np.select([np.asarray(x) < 15, np.asarray(x) < 32], [3., 3.8], 4.9); r = ponds.lakes([box(0, 0, 50, 14)], lambda x, y: steps(x, y) + .2, scan(steps)); at = sorted(top(l) for l in r)
assert len(r) == 3 and np.allclose(at, [3, 3.8, 4.9], atol=.12), at; assert not any("swift" in l for l in r), "the pools of a garden fall over stone, a river runs in rapids"
assert sorted(round(long(l, "fall")) for l in r) == [0, 14, 14] and abs(sum(Polygon(np.array(l["p"]).reshape(-1, 2)).area for l in r) - 700) < 3
for l in r:
    for f in l.get("fall", []): assert f[0] < top(l) - .5 and round(f[0], 2) in at
# a wet meadow on a slope is not a chain of pools, but a long narrow creek is, and it needs no wall
slope = lambda x, y: 5 + np.asarray(x) * .03; assert len(ponds.lakes([box(0, 0, 45, 40)], lambda x, y: slope(x, y) + .3, scan(slope, 1.))) == 1
creek = ponds.lakes([box(0, 0, 120, 12)], lambda x, y: slope(x, y) + .1, scan(slope, 1.)); assert len(creek) > 3 and not any("edge" in l for l in creek)
# a winding river falls along its course, whichever way that turns, and a tall wood over one stretch lifts none of its water
bend = LineString([(0, 0), (150, 0), (150, 100), (0, 100)]); wind = bend.buffer(7, cap_style="flat"); along = lambda x, y: shapely.line_locate_point(bend, shapely.points(np.c_[np.ravel(x), np.ravel(y)])).reshape(np.shape(x)); bed = lambda x, y: 20 - along(x, y) * .02
wood = lambda x, y: bed(x, y) + 9. * ((along(x, y) > 90) & (along(x, y) < 106)); run = ponds.lakes([wind], lambda x, y: bed(x, y) + 2, scan(wood, 1.), courses=[bend])
for l in run:
    q = Polygon(np.array(l["p"]).reshape(-1, 2)).representative_point(); assert abs(top(l) - float(bed(q.x, q.y))) < .9, (top(l), q)
assert len(run) > 6 and abs(sum(Polygon(np.array(l["p"]).reshape(-1, 2)).area for l in run) - wind.area) < 5 and not any("edge" in l for l in run)
# a river that runs on past the edge of the map ends there, and isn't left out
[cut] = ponds.outlines([{"geometry": box(0, 0, 200, 12)}], Polygon(), box(-99, -99, 120, 99)); assert cut.bounds == (0, 0, 120, 12)
# under a long wood the scan sees no water: there the low banks say where it stands, and the rest of the river isn't pulled off its height
dark = lambda x, y: bed(x, y) + 9. * ((along(x, y) > 60) & (along(x, y) < 260)); run = ponds.lakes([wind], lambda x, y: bed(x, y) + .3, scan(dark, 1.), courses=[bend])
for l in run:
    q = Polygon(np.array(l["p"]).reshape(-1, 2)).representative_point(); assert abs(top(l) - float(bed(q.x, q.y))) < .6, (top(l), q)
# two pieces of a river side by side are one water, without a wall between them. An island between two pieces stays land, and a pond beside the river its own
piece = lambda g, c="river": {"geometry": g, "class": c}; every = box(-99, -99, 199, 99); a, b = box(0, 0, 100, 12), box(40, 12, 70, 20); [one] = ponds.outlines([piece(a), piece(b)], Polygon(), every); assert abs(one.area - 1440) < 1
assert len(ponds.outlines([piece(a), piece(b, "pond")], Polygon(), every)) == 2
c = box(30, 12, 80, 40).difference(box(40, 11, 70, 30)); [one] = ponds.outlines([piece(a), piece(c)], Polygon(), every); assert len(one.interiors) == 1
# what the map only calls water belongs to the river if it lies along it, and not if the river only runs out of it
assert len(ponds.outlines([piece(a), piece(box(20, 12, 60, 20), "water")], Polygon(), every)) == 1 and len(ponds.outlines([piece(a), piece(box(-90, -40, 0, 50), "water")], Polygon(), every)) == 2
# where the map ends is no bank: the bed of the river there doesn't pull the water down
here = box(-20, -50, 100, 50); [cut] = ponds.outlines([{"geometry": box(-10, -7, 300, 7)}], Polygon(), here); banks = lambda x, y: np.where((np.abs(y) < 7) & (np.asarray(x) >= -10), 7., 12.)
[l] = ponds.lakes([cut], banks, scan(flat(10)), courses=[LineString([(-10, 0), (300, 0)])], area=here); assert abs(top(l) - 10) < .05, top(l)
# the small rest of a river at the edge of the map has water too, a puddle has none
assert len(ponds.outlines([{"geometry": box(-100, 10, 4, 20)}], Polygon(), box(0, 0, 100, 100))) == 1 and not ponds.outlines([{"geometry": box(10, 10, 14, 20)}], Polygon(), box(0, 0, 100, 100))
# a middle line that the map cut into pieces, with a creek that joins it, gives the same river as one line
fall = lambda x, y: 20 - np.asarray(x) * .03; long_ = box(0, -5, 320, 5); near = lambda x, y: fall(x, y) + 2; pools = [ponds.lakes([long_], near, scan(fall, 1.), courses=c) for c in ([LineString([(0, 0), (320, 0)])], [LineString([(0, 0), (160, 0)]), LineString([(320, 0), (160, 0)]), LineString([(160, 0), (165, 40)])])]
assert len(pools[0]) == len(pools[1]) > 9 and np.allclose(sorted(map(top, pools[0])), sorted(map(top, pools[1])), atol=.05), [len(q) for q in pools]
# a creek through a pond leaves it a pond, and one through a river's outline is its middle line
water = lambda c: [{"geometry": box(0, 0, 120, 10), "class": c}, {"geometry": LineString([(-30, 5), (150, 5)]), "class": "stream"}]; assert not ponds.courses(water("pond")) and ponds.courses(water("river"))[0].length > 119
# where the scan saw a roof, or nothing at all, the water stays below the land. Where the tide runs in it stands at the sea
[l] = ponds.lakes([box(0, 0, 30, 20)], flat(4), scan(flat(9))); assert abs(top(l) - 3.9) < .02 and "edge" not in l
[l] = ponds.lakes([box(0, 0, 30, 20)], flat(4)); assert abs(top(l) - 3.9) < .02
[l] = ponds.lakes([box(0, 0, 30, 20)], flat(.1), scan(flat(-.4)), sea=0); assert 0 < top(l) < .1 and "edge" not in l
# a fountain on ground that a landmark model lays has its own water
row = [{"geometry": box(0, 0, 30, 20)}]; assert len(ponds.outlines(row, Polygon(), box(-99, -99, 99, 99))) == 1 and not ponds.outlines(row, Polygon(), box(-99, -99, 99, 99), box(-1, -1, 31, 21))
# the corners of a pond in a lawn become curves, but beside a path the edge stays as it is mapped; a basin with straight sides stays too
kite = Polygon([(0, 0), (30, -6), (44, 18), (20, 34), (-8, 20)]); path = LineString([(-20, -10), (60, -10)]).buffer(2).union(LineString([(30, -30), (30, -6)]).buffer(1.5)); rows = [{"geometry": kite}, {"geometry": box(100, 0, 130, 20)}]; far, before, after = ponds.soften(rows, path); g = rows[0]["geometry"]
assert before >= 4 and after == 0 and rows[1]["geometry"].equals(box(100, 0, 130, 20)), (before, after); assert max(kite.exterior.distance(q) for q in map(Point, g.exterior.coords)) < ponds.MOST + .1 and abs(g.area / kite.area - 1) < .05
assert g.exterior.distance(Point(30, -6)) < .1, "where the path meets the water nothing moves"
# where grass and wood grow down to the water there is a bank: no stub of stone in it, and none of bank between stones
lawn, wood = box(-9, -9, 60, 0).difference(box(20, -9, 22, 0)), box(-9, 20, 60, 29); [l] = ponds.lakes([Polygon([(x, 0) for x in range(0, 51)] + [(50, 20), (0, 20)])], flat(4), scan(flat(3.8)), green=[(2, lawn), (9, wood)])
assert l["bank"] == [2, 0, 50, 9, 51, 52], l["bank"]
[l] = ponds.lakes([box(0, 0, 30, 20)], flat(4), scan(flat(3.8)), green=[(2, box(-9, -9, 39, 29))]); assert l["bank"] == [2, 0, 4]
[l] = ponds.lakes([box(0, 0, 30, 20)], low, scan(flat(3.9)), green=[(2, box(-9, -9, 39, 29))]); assert sorted(k % 4 for k in l["bank"][1:]) and l["bank"][2] - l["bank"][1] == 3, "no bank where stone holds the water in"
# a path that got its own height after the water was set leaves a part of the shore open: stone there, joined over short gaps, and the bank ends at it
pond = lambda: ponds.lakes([box(0, 0, 30, 20)], flat(4), scan(flat(3.8)), green=[(2, box(-9, -9, 39, 29))]); l = pond(); south = [[x + .5, 0] for x in range(30) if x not in (12, 13)]
assert abs(ponds.hold(l, [dict(lake=0, at=south)]) - 30) < .1 and len(l[0]["edge"]) == 1 and abs(l[0]["edge"][0][0] - top(l[0]) - ponds.EDGE) < .02, l[0]["edge"]
q = np.array(l[0]["edge"][0][1:]).reshape(-1, 2); assert np.abs(q[:, 1]).max() < .01 and q[0, 0] < q[-1, 0], "the water lies on its left"
assert l[0]["bank"][2] - l[0]["bank"][1] == 3; was = [list(e) for e in l[0]["edge"]]; assert ponds.hold(l, []) == 0 and l[0]["edge"] == was
l = pond(); assert abs(ponds.hold(l, [dict(lake=0, at=[[x + .5, y] for x in range(30) for y in (0, 20)] + [[x, y + .5] for y in range(20) for x in (0, 30)])]) - 100) < .1 and "bank" not in l[0] and len(l[0]["edge"]) == 1
# a side channel stands as high as the river beside it: every fall goes on past the island, from shore to shore, and no pool covers the island
bow = box(0, 0, 320, 12).union(box(80, 12, 240, 50).difference(box(92, 11, 228, 38))); run = ponds.lakes([bow], lambda x, y: 20 - np.asarray(x) * .02 + .3, scan(lambda x, y: 20 - np.asarray(x) * .02, 1.), courses=[LineString([(0, 6), (320, 6)])])
pools = [(Polygon(np.array(l["p"]).reshape(-1, 2)), l) for l in run]; all_ = shapely.union_all([p for p, _ in pools]); assert len(pools) > 8 and abs(all_.area - bow.area) < 5 and not all_.contains(Point(160, 25))
assert all(l.get("swift") for _, l in pools)
wavy = shapely.transform(shapely.segmentize(bow, .5), lambda q: q + np.c_[0 * q[:, 0], .08 * np.sin(q[:, 0] * 3)]); grown = ponds.lakes([wavy], lambda x, y: 20 - np.asarray(x) * .02 + .3, scan(lambda x, y: 20 - np.asarray(x) * .02, 1.), green=[(2, bow.buffer(20))], courses=[LineString([(0, 6), (320, 6)])]); side = 0.
for l in grown:      # a bank of earth runs right up to a rapid: no stub of stone between them
    c = np.array(l["p"]).reshape(-1, 2); n = len(c); had = np.zeros(n, bool)
    for i, j in zip(l["bank"][1::3], l["bank"][2::3]): had[np.arange(i, j) % n] = True
    d = np.roll(c, -1, 0) - c; side += sum(np.hypot(*d[k]) for k in range(n) if not had[k] and wavy.boundary.distance(Point(c[k] + d[k] / 2)) < .05)
assert side < 1, f"{side:.1f} m of stone beside the rapids"
tip = Polygon([(0, 0), (40, 0), (40, 30), (22, 30), (20.4, 10.2), (20, 10), (19.6, 10.2), (18, 30), (0, 30)]); pool = np.array([(0, 0), (40, 0), (40, 10.2), (20.4, 10.2), (20, 10), (19.6, 10.2), (0, 10.2)], float); grass = Polygon([(21.9, 30), (20.2, 10.6), (19.8, 10.6), (18.1, 30)])
assert ponds.banks(pool, tip, [(2, grass)], [], swift=True) == [2, 3, 5] and not ponds.banks(pool, tip, [(2, grass)], []), "the tip of an island between two rapids is no wall"
assert all(bow.boundary.distance(Point(e[k:k + 2])) < .1 for _, l in pools for e in l.get("fall", []) for k in (1, len(e) - 2)) and not any("edge" in l for _, l in pools)
for a, l in pools:
    for b, m in pools:
        if a.distance(b) < .05 and abs(l["z"] - m["z"]) > .05: assert shapely.union_all([LineString(np.array(e[1:]).reshape(-1, 2)) for q in (l, m) for e in q.get("fall", [])]).buffer(.1).contains(a.buffer(.03).intersection(b.buffer(.03)).buffer(-.02)), "a step without a fall"
print("ok")

# a creek that the map cut into two pieces: no sliver of land where they meet
line = [(20, 0), (24, 7), (21, 15), (26, 22), (22, 30)]; west, east = Polygon([(0, 0), *line, (0, 34)]), Polygon([(60, 3), *line[::-1][:-1], (20, 0)][:1] + line + [(58, 27)]); rows = [{"geometry": west}, {"geometry": east}]
ponds.soften(rows, box(900, 900, 901, 901)); both = shapely.union_all([r["geometry"] for r in rows]); assert both.geom_type == "Polygon" and not both.interiors, f"{len(shapely.get_parts(both))} pieces, {len(getattr(both, 'interiors', []))} slivers of land in a creek"
curl = [(40 + 9 * np.sin(y / 5), y) for y in np.arange(0, 61, 1.5)]; rows = [{"geometry": Polygon([(0, 0), *curl, (0, 60)])}, {"geometry": Polygon([(80, 9), *curl[2:-6], (85, 40)])}]; ponds.soften(rows, box(900, 900, 901, 901)); both = shapely.union_all([r["geometry"] for r in rows])
assert both.buffer(.03, join_style="mitre").buffer(-.03, join_style="mitre").difference(both).area < .02, "a slit of land between two pieces is a wall in the water"
print("pieces of a creek meet")
