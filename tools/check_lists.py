# True Scale Earth, © 2026 Isaiah Macadam and contributors. AGPL-3.0-or-later with additional terms: LICENSE-EXCEPTION.md
"""Compares the trees and street lamps in the game with the city's own lists: whatever the city has written down stands in the game, at its true place.

usage: python tools/check_lists.py [city]        lists the places where too many are missing, and exits with an error if there are any

The lists come from the sources in cities/<city>/city.json each time ("open_data"), so nobody can submit a list of their own. A tree or a lamp is there
when one stands within 3 m of its listed place, and each one counts once. What a hand-made model sets itself isn't seen. Up to a quarter of a square of 100 m may be missing: lists are older than some streets. A square where
they are really gone, or where a model brings its own, goes into exceptions.json with the rule "list". Needs Python with numpy, requests, pyproj and scipy, plus shapely for District files. Takes half a minute."""
import json, os, sys, tempfile
from pathlib import Path
import numpy as np, requests
from pyproj import Transformer
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "pipeline"))
import container

NEAR, SQUARE, SHARE, FEW = 3.0, 100, .25, 4      # m, m, the part of a square that may be missing, and how many are too few to judge
LAMPS = (8, 11, 22, 23, 24, 25, 26, 38, 40, 45, 46)      # LIGHTS in src/world/props.js. + 64 stands on a terrace
CITY_SAYS = 16                                   # in the kind of a tree: it comes from the city's list


def sources(conf):
    data = conf.get("open_data", {})
    return [data, *data.get("sources", {}).values()]


def download(url, path, **options):
    response = requests.get(url, timeout=300, **options)
    response.raise_for_status()
    path.write_bytes(response.content)


def portal(conf, source, name, columns, path):
    ask = source["sets"][name]
    if isinstance(ask, str): ask = {"id": ask}
    params = {"select": ",".join(["geo_point_2d", *columns])}
    if "where" in ask: params["where"] = ask["where"]
    download(f"{source['portal']}/api/explore/v2.1/catalog/datasets/{ask['id']}/exports/json", path, params=params)
    rows = [q for q in json.loads(path.read_bytes()) if q["geo_point_2d"]]
    points = [r["geo_point_2d"] for r in rows]
    x, y = Transformer.from_crs(4326, conf["crs"], always_xy=True).transform([p["lon"] for p in points], [p["lat"] for p in points])
    return np.column_stack([x, y]) - conf["origin"], rows


def district(conf, url, name, path):
    if not url.startswith("https://"): raise ValueError(f"Expected an HTTPS address for {name}")
    download(url, path)
    # common reads CITY on first import. An accuracy report may already have loaded another city.
    previous = os.environ.get("CITY")
    try:
        os.environ["CITY"] = conf["id"]
        import open_data
    finally:
        if previous is None: del os.environ["CITY"]
        else: os.environ["CITY"] = previous
    saved = open_data.CFG, open_data.OX, open_data.OY
    try:
        open_data.CFG = conf
        open_data.OX, open_data.OY = conf["origin"]
        rows = list(open_data.district_rows(path, name))
    finally:
        open_data.CFG, open_data.OX, open_data.OY = saved
    return np.array([(r["g"].x, r["g"].y) for r in rows]).reshape(-1, 2), rows


def listed(conf, name, columns):
    """Read fresh copies in source order, never the pipeline cache. Keep places and rows paired."""
    ox, oy = conf["origin"]
    x0, y0, x1, y1 = conf["extent"]
    places, rows = [np.empty((0, 2))], []
    with tempfile.TemporaryDirectory() as folder:
        for i, source in enumerate(sources(conf)):
            if name not in source.get("sets", {}): continue
            kind = source.get("format", "opendatasoft")
            if kind == "dnv-shp":
                xy, records = district(conf, source["sets"][name], name, Path(folder, f"{i}.zip"))
            elif kind == "opendatasoft":
                xy, records = portal(conf, source, name, columns, Path(folder, f"{i}.json"))
            else:
                raise ValueError(f"Unsupported open data format {kind} for {name}")
            x, y = xy.T
            keep = (x > x0 - ox) & (x < x1 - ox) & (y > y0 - oy) & (y < y1 - oy)
            # Vancouver has always counted trees with an unrecorded height. Other lists follow step 06.
            if name == "trees" and (kind == "dnv-shp" or source.get("portal") != "https://opendata.vancouver.ca"):
                keep &= np.array([bool(r.get("genus_name")) and (r.get("height_m") or 0) >= 1.5 for r in records], bool)
            places.append(xy[keep])
            rows.extend(r for r, ok in zip(records, keep) if ok)
    return np.concatenate(places), rows


def drawn(city):
    """Trees and things on the street as the finished city has them: east, north, kind."""
    out = ROOT / f"public/data/{city}"; trees, things = [np.zeros((0, 3))], [np.zeros((0, 3))]
    for f in sorted((out / "tiles").glob("*.bin")):
        m, a = container.unpack(f.read_bytes())
        for to, at, kind in ((trees, "txy", "tk"), (things, "oxy", "ok")):
            if at in a: to.append(np.column_stack([a[at].reshape(-1, 2) / 50 + [m["x"], m["y"]], a[kind]]))
    by_hand = ROOT / f"cities/{city}/greenery.json"
    if by_hand.exists(): trees.append(np.array([(*t["at"], t["kind"]) for p in json.loads(by_hand.read_text())["places"] for t in p["trees"]], float).reshape(-1, 3))
    return np.concatenate(trees), np.concatenate(things)


def alone(places, there):
    """True for every listed place that is left without a tree or lamp of its own."""
    if not len(places) or not len(there): return np.ones(len(places), bool)
    near = cKDTree(places).query_ball_point(there, NEAR); b = np.concatenate([[k] * len(n) for k, n in enumerate(near)]).astype(int); a = np.concatenate(near).astype(int)
    return maximum_bipartite_matching(csr_matrix((np.ones(len(a)), (a, b)), (len(places), len(there))), "column") < 0


def missing(places, there, rules=(), what="tree"):
    """How many of the listed places have nothing of their own near them, and the squares where that is too many: middle, how many, of how many."""
    gone = alone(places, there); squares = []
    for at in np.unique(np.floor(places[gone] / SQUARE), axis=0):
        here = (np.floor(places / SQUARE) == at).all(1); n, of = int((gone & here).sum()), int(here.sum()); x, y = (int(v) for v in at * SQUARE + SQUARE / 2)
        if n >= FEW and n > SHARE * of and not any(e["rule"] == "list" and e["what"] == what and e["at"] == [x, y] and n <= e["value"] for e in rules): squares.append(((x, y), n, of))
    return int(gone.sum()), sorted(squares, key=lambda s: -s[1])


def columns(conf, name): return ["height_m", "genus_name"] if name == "trees" else []
def standing(rows): return np.array([(q.get("height_m") is None or q["height_m"] >= 1.5) and q.get("genus_name") not in ("STUMP", "PLANTING") for q in rows], bool)      # a stump or an empty planting place is no tree
def lamps(things): return things[np.isin(things[:, 2].astype(int) & ~64, LAMPS), :2]


def main():
    city = next((a for a in sys.argv[1:] if not a.startswith("-")), "vancouver"); conf = json.loads((ROOT / f"cities/{city}/city.json").read_text()); sets = {key for source in sources(conf) for key in source.get("sets", {})}; bad = False
    file = ROOT / f"cities/{city}/exceptions.json"; rules = json.loads(file.read_text())["list"] if file.exists() else []; trees, things = drawn(city)
    for name, what in (("trees", "tree"), ("lamps", "lamp")):
        if name not in sets: print(f"{city} names no official list of {name}. Is there one? Then it belongs in city.json, and in the game"); continue
        places, rows = listed(conf, name, columns(conf, name)); places = places[standing(rows)] if name == "trees" else places
        there = trees[:, :2] if name == "trees" else lamps(things); n, squares = missing(places, there, rules, what)
        print(f"{name}: {len(places)} in the city's list, {1 - n / max(len(places), 1):.1%} of them stand in the game, within {NEAR:g} m")
        for (x, y), k, of in squares: bad = True; print(f"WRONG {what}s of the city's list that are missing in the 100 m around, at {x}, {y}: {k} of {of}")
        if name == "trees" and (trees[:, 2].astype(int) & CITY_SAYS).any():
            own = trees[(trees[:, 2].astype(int) & CITY_SAYS) > 0, :2]; far = own[(cKDTree(places).query(own)[0] if len(places) else np.full(len(own), np.inf)) > 6];
            print(f"trees marked as the city's own: {len(own)}, {len(far)} of them are not in its list")
            for x, y in far: bad = True; print(f"WRONG tree marked as the city's own, but not in its list, at {x:.1f}, {y:.1f}: 1 tree")
    return int(bad)


if __name__ == "__main__": sys.exit(main())
