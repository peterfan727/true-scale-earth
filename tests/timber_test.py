# True Scale Earth, © 2026 Isaiah Macadam and contributors. AGPL-3.0-or-later with additional terms: LICENSE-EXCEPTION.md
"""Walks of wood: which ones they are, which lie on the land, and where the boards go. python tests/timber_test.py"""
import importlib, sys
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point, box

sys.path.insert(0, str(Path(__file__).parent.parent / "pipeline"))
import paving, timber

way = lambda line, cls="footway", w=1.2: dict(g=LineString(line), cls=cls, w=w)
mapped = lambda line, **tags: dict(geometry=LineString(line), source_tags=list(tags.items()))

# the map's word for it, on the whole way and not only on a piece of it
ways = timber.mark([way([(0, 0), (40, 0)]), way([(0, 9), (40, 9)]), way([(0, 18), (40, 18)]), way([(0, 27), (40, 27)], "residential", 4), way([(0, 36), (40, 36)])],
                   [mapped([(0, 0), (40, 0)], bridge="yes", surface="wood"), mapped([(0, 9), (40, 9)], bridge="boardwalk", surface="wood"), mapped([(0, 18), (40, 18)], bridge="yes", surface="concrete"),
                    mapped([(0, 27), (40, 27)], bridge="yes", surface="wood"), mapped([(0, 36), (10, 36)], bridge="yes", surface="wood"), dict(geometry=Point(3, 0), source_tags=None)])
assert [r["wood"] for r in ways] == [True, True, False, False, False] and [r["low"] for r in ways] == [False, True, False, False, False]
assert [r["w"] for r in ways] == [timber.NARROW, timber.NARROW, 1.2, 4, 1.2]
assert timber.mark([way([(0, 0), (9, 0)])], [])[0]["wood"] is False

# a slope and a low bump need no bridge, a hollow does
line = LineString([(0, 0), (60, 0)])
assert timber.on_land(line, lambda c: c[:, 0] * .3)
assert timber.on_land(line, lambda c: np.where(abs(c[:, 0] - 30) < 5, 3., 0.))
assert not timber.on_land(line, lambda c: np.where(abs(c[:, 0] - 30) < 5, -3., 0.))

# the boards take the whole deck up to its end, and leave another way its own
wood, other = ways[0], way([(20, -20), (20, 20)]); other["wood"] = False
deck = LineString([(-3, 0), (43, 0)]).buffer(1.2, cap_style="flat")
assert timber.area([wood], deck).symmetric_difference(deck).area < .1
crossed = timber.area([wood, other], deck.union(other["g"].buffer(1.9)))
assert not crossed.intersects(other["g"].buffer(1.8)) and crossed.contains(box(0, -.5, 15, .5))
assert timber.area([other], deck).is_empty
assert timber.BOARDS == paving.SURFACE["boards"]

# at a bank that rises above its end the boards begin on the land and go down evenly from there, elsewhere they stay as they are
z = np.full(20, 5.); land_ = np.zeros(20); assert (timber.over_land(z, land_, 2.) == z).all()
land_[-3:] = 6, 7, 8; up = timber.over_land(z, land_, 2.)
assert (up >= land_).all() and up[-1] == 8 and up[0] == 5 and np.abs(np.diff(up)).max() <= 1 + 1e-9

# past its end a boardwalk lies on rising land, and a rail is open where a way comes onto it at that height
deck_ = np.full((20, 40), 5., np.float32); land_ = np.tile(np.where(np.arange(40) < 30, 0., np.arange(40) * .25 - 2), (20, 1)); low = dict(g=LineString([(5, 10), (30, 10)]), low=True)
timber.onto_land([dict(low, low=False)], deck_, land_, 0, 0); assert (deck_ == 5).all()
timber.onto_land([low], deck_, land_, 0, 0); assert (deck_[:, :21] == 5).all() and 6 <= deck_[10, 32] < 6.2 and deck_[10, 39] == 5 and np.abs(np.diff(deck_[10, :33])).max() < .3
edge = [(LineString([(0, 0), (20, 0)]), timber.EDGE)]; cross_ = [LineString([(10, -5), (10, 5)])]
cut = timber.openings(edge, cross_, lambda q: True); assert sorted((k, round(g.length, 1)) for g, k in cut) == [(12, 8.7), (12, 8.7), (140, 2.6)]
assert [k for _, k in timber.openings(edge, cross_, lambda q: False)] == [12] and [k for _, k in timber.openings(edge, [], lambda q: True)] == [12]

# a trail that passes below a deck keeps its boards there, one that climbs onto it does not
trails = importlib.import_module("23_trails")
assert trails.below(line, [[20, 24]], lambda x, y: 9.) == []
assert trails.below(line, [[20, 50]], lambda x, y: .1 if x < 25 else 4.) == [[20, 50]]
assert trails.below(line, [[0, 0], [30, 60]], lambda x, y: 9.) == [[0, 0], [30, 60]]
print("ok")
