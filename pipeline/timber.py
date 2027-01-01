# True Scale Earth, © 2026 Isaiah Macadam and contributors. AGPL-3.0-or-later with additional terms: LICENSE-EXCEPTION.md
"""Footbridges and raised walks of wood. OpenStreetMap says which ones are: a bridge with `surface=wood`.

Such a walk has boards, slim beams and a wooden railing, and no columns of concrete. One that the map calls a boardwalk
lies low over the land, so where nothing but boardwalks meet, the land there gives their height and not a tree crown."""
import numpy as np, shapely
from scipy import ndimage as ndi
from shapely import STRtree

WOODEN = ("wood", "wood:planks", "planks", "boards")
BOARDS = 25                                              # kind of ground, SURFACE["boards"] in paving.py
EDGE = 12                                                # kind of edge, see `dedge` in src/city/bridge.js


WIDE, NARROW = 1.6, .9                                   # m from the middle to the edge at least: any other walkway, and one of wood. The second is a guess, the bridges between trees are narrower still


def half(r): return max(r["w"], WIDE) if not r.get("wood") else r["w"]


def mark(ways, infra, on_foot=("footway", "path", "pedestrian", "steps", "cycleway")):
    """Gives each way on a bridge `wood`, and `low` where it is a boardwalk."""
    rows = [(r["geometry"], dict(r["source_tags"] or [])) for r in infra if r["geometry"].geom_type.endswith("LineString")]
    rows = [(g.buffer(.5), t["bridge"] == "boardwalk") for g, t in rows if t.get("surface") in WOODEN and t.get("bridge", "no") != "no"]
    tree = STRtree([g for g, _ in rows])
    for r in ways:
        near = [rows[k] for k in tree.query(r["g"], "intersects")] if r["cls"] in on_foot and rows else []
        over = lambda q: q and shapely.union_all([g for g, _ in q]).intersection(r["g"]).length > .8 * r["g"].length
        r["wood"] = bool(over(near)); r["low"] = bool(over([q for q in near if q[1]]))
        if r["wood"] and r["cls"] != "cycleway": r["w"] = NARROW
    return ways


STEEP = .28                                              # how far a boardwalk climbs per metre: on a slope it has steps that the map leaves out. A guess
HOLLOW, REACH = 1.2, 15                                  # m: a dip this deep needs a bridge, if its two rims lie at most twice this far from its middle


def on_land(line, ground):
    """Whether a boardwalk can lie on the land all the way: there is no hollow below it that it would have to cross."""
    n = max(3, int(line.length) + 1); z = np.asarray(ground(shapely.get_coordinates(shapely.line_interpolate_point(line, np.linspace(0, line.length, n)))), float); w = 2 * REACH * 2 + 1
    return bool((ndi.grey_closing(np.pad(z, w, mode="edge"), w)[w:-w] - z).max() < HOLLOW)


def over_land(z, land, step):
    """The height of a boardwalk, never below the land under its middle: it comes out of a steep bank at the height of the bank and
    goes down from there. Without that one would ride below the land and come out of it with a jump."""
    h = np.maximum(z, land); far = np.abs(np.subtract.outer(np.arange(len(h)), np.arange(len(h)))) * step
    return (h - far * STEEP).max(1)


def onto_land(ways, deck, drawn, x0, y0, run=9., most=3.):
    """Past the end of a boardwalk its deck carries on for a few metres. Where the land `drawn` rises there, it lies on the land.
    Changes `deck`, heights on a grid of 1 m from x0, y0, in place."""
    for r in ways:
        if not r.get("low"): continue
        line = r["g"]
        for end in (0, 1):
            p, q = (np.array(line.interpolate(k if end == 0 else line.length - k).coords[0][:2]) for k in (0, min(1., line.length))); u = (p - q) / max(np.hypot(*(p - q)), 1e-6); a, b = p - run; c, d = p + run
            i0, j0, i1, j1 = max(0, int(a - x0)), max(0, int(b - y0)), min(deck.shape[1], int(c - x0) + 1), min(deck.shape[0], int(d - y0) + 1)
            if i1 <= i0 or j1 <= j0: continue
            X, Y = np.meshgrid(np.arange(i0, i1) + .5 + x0 - p[0], np.arange(j0, j1) + .5 + y0 - p[1]); z, land = deck[j0:j1, i0:i1], drawn[j0:j1, i0:i1]
            along, aside = X * u[0] + Y * u[1], np.abs(Y * u[0] - X * u[1]); near = np.isfinite(z) & (aside < 3) & (np.hypot(X, Y) < run)
            on = near & (along > -.5) & (land > z) & (land < z + most); z[on] = land[on]
            # the land can have a ledge right there: the last boards climb to its top
            for t in np.arange(0, 4.1, .5):
                x, y = p + u * t; h = z[min(max(int(y - y0) - j0, 0), z.shape[0] - 1), min(max(int(x - x0) - i0, 0), z.shape[1] - 1)] - np.abs(along - t) * STEEP; up = near & (along < t) & (h > z) & (h < z + most); z[up] = h[up]


def openings(edges, lines, near, room=1.3):
    """The edges [line, kind] of wood, with those pieces set apart, by the sign of a gangway, where one of the `lines` comes onto the boards."""
    if not edges: return edges
    tree = STRtree(lines); out = []
    for l, kind in edges:
        at = [q for k in (tree.query(l, "intersects") if len(lines) else ()) for q in shapely.get_parts(lines[k].intersection(l)) if near(q)]
        door = shapely.union_all([q.buffer(room) for q in at]); out += [(q, kind | extra) for g, extra in ((l.intersection(door), 128), (l.difference(door), 0)) for q in shapely.get_parts(shapely.line_merge(g) if g.geom_type == "MultiLineString" else g) if q.geom_type == "LineString" and q.length > .05]
    return out


def area(ways, deck):
    """The part of the decks that is of wood. Where a walk of another kind meets it, that one keeps its own half width."""
    band = lambda want, x: shapely.union_all([r["g"].buffer(half(r) + x) for r in ways if bool(r.get("wood")) == want and "g" in r])
    wood = band(True, .9)
    if wood.is_empty: return wood
    other = band(False, .3); wood = wood.difference(other).intersection(deck)
    # a deck reaches a few metres past the end of its line, up to the land: where no other way runs on that piece, it is of wood too
    ends = [p for p in shapely.get_parts(deck.difference(shapely.union_all([wood, other]))) if p.area < 40 and p.intersects(wood) and not p.buffer(.05).intersects(other)]
    return shapely.union_all([wood.buffer(.01), *(p.buffer(.01) for p in ends)]).intersection(deck)
