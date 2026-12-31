# True Scale Earth, © 2026 Isaiah Macadam and contributors. AGPL-3.0-or-later with additional terms: LICENSE-EXCEPTION.md
"""Download city lists and read them in local metres. See docs/DATA_FORMAT.md for open_data.
A named list missing from disk stops the build. Otherwise real street lamps can silently disappear."""
import json, re, struct, subprocess, time, urllib.parse, zipfile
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
            if not re.fullmatch(r"[a-z0-9_-]+", name): raise ValueError(f"Invalid list name: {name}")
            kind = source.get("format", "opendatasoft")
            if kind == "dnv-shp" and name in ("trees", "lamps"):
                yield name, folder / f"{name}.zip", source, spec
            elif kind == "opendatasoft":
                yield name, folder / f"{name}.parquet", source, spec
            else:
                raise ValueError(f"Unsupported open data format {kind} for {name}")


def fetch(dataset):
    name, f, source, spec = dataset
    f.parent.mkdir(parents=True, exist_ok=True)
    if f.exists() and f.stat().st_size > 0: return f"{name}: kept"
    if f.suffix == ".zip":
        url = spec
        if not url.startswith("https://"): raise ValueError(f"Expected an HTTPS address for {name}")
    else:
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


def points(shp):
    """Point, PointZ or PointM. Keep null shapes in step with their DBF records."""
    header = shp.read(100)
    if len(header) != 100 or struct.unpack_from(">I", header)[0] != 9994:
        raise ValueError("Invalid shapefile header")
    kind = struct.unpack_from("<I", header, 32)[0]
    if kind not in (1, 11, 21): raise ValueError("Expected a point shapefile")
    while record := shp.read(8):
        number, words = struct.unpack(">II", record)
        if words not in (2, 10, 14, 18): raise ValueError(f"Invalid point size at record {number}")
        body = shp.read(2 * words)
        if len(body) != 2 * words: raise ValueError(f"Truncated point {number}")
        shape = struct.unpack_from("<I", body)[0]
        if shape == 0: yield None
        elif shape == kind: yield struct.unpack_from("<dd", body, 4)
        else: raise ValueError(f"Unexpected shape at record {number}")


def attributes(dbf, encoding, wanted):
    """Read the matching dBASE records, including a placeholder for deleted ones."""
    count, start, size = struct.unpack_from("<IHH", dbf.read(32), 4)
    if start < 33 or (start - 33) % 32: raise ValueError("Invalid DBF header")
    fields = {}
    offset = 1
    for _ in range((start - 33) // 32):
        field = dbf.read(32)
        key = field[:11].split(b"\0")[0].decode("ascii").upper()
        width = field[16]
        if key in wanted: fields[key] = slice(offset, offset + width)
        offset += width
    if dbf.read(1) != b"\r" or offset != size: raise ValueError("Invalid DBF record layout")
    for _ in range(count):
        row = dbf.read(size)
        if len(row) != size: raise ValueError("Truncated DBF record")
        if row.startswith(b"*"): yield None
        else: yield {k: row[col].strip(b" \0").decode(encoding) or None for k, col in fields.items()}


TALLEST = 75      # m. One hornbeam of the District's list is 615 m high, and its tallest other tree 30
SPELLED = {"SYTRAX": "STYRAX", "GINKO": "GINKGO", "GINGKO": "GINKGO", "CERICIDIPHYLLUM": "CERCIDIPHYLLUM", "CERCIDOPHYLLUM": "CERCIDIPHYLLUM", "CERCIDPHYLLUM": "CERCIDIPHYLLUM",
           "PSUEDOTSUGA": "PSEUDOTSUGA", "LIQIDAMBAR": "LIQUIDAMBAR", "ILLEX": "ILEX", "DOGWOOD": "CORNUS"}      # as the District's list has them: a misspelled genus would lose its shape and its seasons


def cultivar(species):
    """The District writes the cultivar behind the species: "rubrum 'Armstrong'", "Robur fastigiata"."""
    s = re.sub(r"^x\s+", "", species or "", flags=re.I)
    if quoted := re.search(r"[\"'](.+)[\"']$", s): return quoted[1]
    return s.split(None, 1)[1] if " " in s else None


def tree_fields(row):
    removed = (row.get("REMOVED") or "").upper()
    if removed in ("Y", "F"): return None                 # F: the tree failed
    if removed not in ("", "N"):
        raise ValueError(f"Unknown REMOVED value {removed!r}")

    def measure(key):
        value = row.get(key)
        return float(value) if value and value.strip("*") else None

    genus = (row.get("GENUS") or "").upper() or None; tall = measure("HEIGHT_M")
    return dict(genus_name=SPELLED.get(genus, genus), species_name=row.get("SPECIES"), cultivar_name=cultivar(row.get("SPECIES")),
                diameter_cm=measure("DBH_CM"), height_m=tall if tall is None or tall <= TALLEST else None)


def district_rows(f, name):
    from pyproj import CRS, Transformer
    from shapely import Point
    with zipfile.ZipFile(f) as archive:
        files = {path.lower(): path for path in archive.namelist() if not Path(path).name.startswith("._")}
        shapes = [path[:-4] for path in files if path.endswith(".shp")]
        if len(shapes) != 1: raise ValueError(f"{f} must contain one point shapefile")
        base = shapes[0]
        for ext in (".dbf", ".prj"):
            if base + ext not in files: raise ValueError(f"{f} is missing {base + ext}")
        crs = CRS.from_wkt(archive.read(files[base + ".prj"]).decode("utf-8-sig"))
        tr = Transformer.from_crs(crs, CFG["crs"], always_xy=True)
        encoding = "cp1252"
        if base + ".cpg" in files:
            code = archive.read(files[base + ".cpg"]).decode("utf-8-sig").strip()
            encoding = "cp" + code if code.isdigit() else code
        wanted = {"GENUS", "SPECIES", "DBH_CM", "HEIGHT_M", "REMOVED"} if name == "trees" else set()
        with archive.open(files[base + ".shp"]) as shp, archive.open(files[base + ".dbf"]) as dbf:
            for xy, row in zip(points(shp), attributes(dbf, encoding, wanted), strict=True):
                if xy is None or row is None: continue
                fields = tree_fields(row) if name == "trees" else {}
                if fields is None: continue
                x, y = tr.transform(*xy, errcheck=True)
                yield dict(fields, g=Point(x - OX, y - OY))


def city_layer(name, inside=True):
    """Rows in source order with geometry in local metres. Every configured list is required."""
    out = []
    for layer, f, source, spec in datasets():
        if layer != name: continue
        if not f.exists() or not f.stat().st_size:
            raise SystemExit(f'The city list "{name}" is named in city.json, but {f} is missing. Run python3 pipeline/open_data.py first. Without it the map gets made-up objects in place of the real ones.')
        rows = district_rows(f, name) if f.suffix == ".zip" else portal_rows(f)
        for r in rows:
            g = r["g"]
            if inside and not (X0 - OX < g.centroid.x < X1 - OX and Y0 - OY < g.centroid.y < Y1 - OY): continue
            out.append(r)
    return out


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as ex:
        for line in ex.map(fetch, datasets()): print(line)
