# True Scale Earth, © 2026 Isaiah Macadam and contributors. AGPL-3.0-or-later with additional terms: LICENSE-EXCEPTION.md
"""City open data portals (Opendatasoft): download, cache, and read in local metres.

Which datasets a city offers is listed in cities/<city>/city.json under "open_data": the portal, its licence and a map
from our name to the portal's dataset id, or to {"id", "select", "where"} when only some columns or rows are needed. A city without a portal simply leaves it out, and every step that uses
city_layer() falls back to OpenStreetMap and the laser scan. Run this file to download everything that is listed: a list that is named
there but not on disk stops the build, because the city once lost all its real street lamps that way."""
import json, re, subprocess, time, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from common import *

DATA = CFG.get("open_data", {})
DIR = CACHE / "open"


def sources():
    yield DIR, DATA
    for key, source in DATA.get("sources", {}).items():
        if not re.fullmatch(r"[a-z0-9_-]+", key): raise ValueError(f"Invalid open data source name: {key}")
        yield DIR / key, source


def datasets():
    for folder, source in sources():
        for name, spec in source.get("sets", {}).items():
            yield name, folder / f"{name}.parquet", source, spec


def fetch(dataset):
    name, f, source, spec = dataset
    f.parent.mkdir(parents=True, exist_ok=True)
    if f.exists() and f.stat().st_size > 0: return f"{name}: kept"
    ask = dict(spec) if isinstance(spec, dict) else {"id": spec}
    url = f"{source['portal']}/api/explore/v2.1/catalog/datasets/{ask.pop('id')}/exports/parquet"
    if ask: url += "?" + urllib.parse.urlencode(ask)
    tmp = f.with_suffix(".part")
    subprocess.run(["curl", "-fsS", "--retry", "3", "-m", "600", "-o", str(tmp), url], check=True)
    tmp.rename(f)
    f.with_suffix(".json").write_text(json.dumps(dict(source=url, licence=source["licence"], fetched=time.strftime("%Y-%m-%d"))))
    return f"{name}: {f.stat().st_size >> 10} KB"


def portal_rows(f):
    import pyarrow.parquet as pq, shapely
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, CFG["crs"], always_xy=True)
    for r in pq.read_table(f).to_pylist():
        g = r.pop("geom", None) or r.get("geo_point_2d")
        if not g: continue
        g = shapely.transform(shapely.from_wkb(g), lambda c: np.column_stack(tr.transform(c[:, 0], c[:, 1])) - [OX, OY])
        r["g"] = g
        yield r


def city_layer(name, inside=True):
    """Rows in source order with geometry in local metres. Every configured list is required."""
    out = []
    for layer, f, source, spec in datasets():
        if layer != name: continue
        if not f.exists() or not f.stat().st_size:
            raise SystemExit(f'The city list "{name}" is named in city.json, but {f} is missing. Run python3 pipeline/open_data.py first. Without it the map gets made-up objects in place of the real ones.')
        for r in portal_rows(f):
            g = r["g"]
            if inside and not (X0 - OX < g.centroid.x < X1 - OX and Y0 - OY < g.centroid.y < Y1 - OY): continue
            out.append(r)
    return out


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as ex:
        for line in ex.map(fetch, datasets()): print(line)
