# True Scale Earth, © 2026 Isaiah Macadam and contributors. AGPL-3.0-or-later with additional terms: LICENSE-EXCEPTION.md
"""Compare two built maps in their shared projected coordinates, without rebuilding either.

Requires Node and the pipeline dependencies. Only interior ground and road changes fail.
Sidewalk, bike and path changes help explain what replaced a road.
"""
import argparse, filecmp, json, subprocess, sys, tempfile
from pathlib import Path

import numpy as np
from scipy import ndimage
import shapely

CODE = ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import container


class City:
    def __init__(self, name):
        if Path(name).name != name or name in ("", ".."): raise ValueError("Expected a city folder name")
        self.name = name
        self.folder = ROOT / "public/data" / name
        plan = json.loads((ROOT / "cities" / name / "city.json").read_text())
        self.man = json.loads((self.folder / "city.json").read_text())
        self.extent, self.crs = plan["extent"], plan["crs"]
        self.origin = self.man["origin"]
        actual = np.array(self.man["extent"]) + self.origin * 2
        if self.man["crs"] != self.crs or not np.allclose(actual, self.extent, rtol=0, atol=1e-6):
            raise ValueError(f"{name}: built map and city plan disagree on extent or crs")

    def heights(self):
        """Undo the packed prediction errors as in Terrain.unpack. Keep centimetres for the 5 cm test."""
        meta, arrays = container.unpack((self.folder / "terrain.bin").read_bytes())
        w, h, cell = (meta[k] for k in ("w", "h", "cell"))
        x, y, right, top = self.extent
        if cell <= 0 or (w * cell, h * cell) != (right - x, top - y):
            raise ValueError(f"{self.name}: terrain grid does not cover its extent")
        delta = container.unfold(arrays["ground"], np.dtype("<i2"), w * h).reshape(h, w)
        return delta.cumsum(0, dtype=np.uint16).cumsum(1, dtype=np.uint16), cell


def overlap(a, b):
    if a.crs != b.crs: raise ValueError(f"Different crs: {a.crs} and {b.crs}")
    x, y = np.maximum(a.extent[:2], b.extent[:2]).tolist()
    right, top = np.minimum(a.extent[2:], b.extent[2:]).tolist()
    if right <= x or top <= y: raise ValueError(f"{a.name} and {b.name} do not overlap")
    return [x, y, right, top]


def samples(city, grid, cell, xs, ys):
    # Grid values are at cell centres. Different local origins need no interpolation.
    u = (xs - city.extent[0]) / cell - .5
    v = (ys - city.extent[1]) / cell - .5
    if np.all(u == np.rint(u)) and np.all(v == np.rint(v)):
        return grid[np.ix_(v.astype(int), u.astype(int))].astype(np.int32)
    # When the grids themselves are staggered, interpolate at the same projected points.
    return ndimage.map_coordinates(grid, np.broadcast_arrays(v[:, None], u), order=1, mode="nearest", output=float)


def ground(a, b, bounds, inside):
    x, y, right, top = bounds
    ga, ca = a.heights()
    gb, cb = b.heights()
    cell = min(ca, cb)
    xs, ys = np.arange(x + cell / 2, right, cell), np.arange(y + cell / 2, top, cell)
    if not len(xs) or not len(ys): raise ValueError("Overlap too narrow for a ground sample")
    diff = np.abs(samples(a, ga, ca, xs, ys) - samples(b, gb, cb, xs, ys))
    edge = (np.minimum(xs - x, right - xs) < inside) | (np.minimum(ys - y, top - ys)[:, None] < inside)
    stats, places = {}, []
    for zone, mask in (("edge", edge), ("rest", ~edge)):
        values = diff[mask]
        stats[zone] = dict(samples=int(values.size), over_5cm=int(np.count_nonzero(values > 5)))
        if not values.size:
            print(f"Ground {zone}: no samples")
            continue
        median, p95, largest = np.percentile(values, [50, 95, 100]) / 100
        stats[zone].update(median_m=median, p95_m=p95, max_m=largest)
        share = stats[zone]["over_5cm"] / values.size
        print(f"Ground {zone}: {values.size} samples, median {median:.3f} m, 95th percentile {p95:.3f} m, "
              f"largest {largest:.3f} m, {stats[zone]['over_5cm']} over 5 cm ({share:.1%})")
        labels, count = ndimage.label(mask & (diff > 5), structure=np.ones((3, 3)))
        if not count: continue
        sizes = np.bincount(labels.ravel())
        peaks = ndimage.maximum_position(diff, labels, np.arange(1, count + 1))
        for i, (j, k) in enumerate(peaks, 1):
            places.append(dict(kind="ground", zone=zone, at=[xs[k], ys[j]], samples=int(sizes[i]),
                               area_m2=float(sizes[i] * cell**2), max_m=float(diff[j, k] / 100)))
    return stats, places


# Use the same binary reader as surface.mjs and the tile worker's ground triangles.
# Keep integer centimetres through the handoff, including narrow slivers along a kerb.
READ_STREETS = """
import {readFileSync, writeFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {parse} from './src/city/format.js';
import {streets} from './src/city/fill.js';
import {ROAD} from './src/city/joints.js';

const [base, out, bounds] = process.argv.slice(1), man = JSON.parse(readFileSync(base + '/city.json'));
const [west, south, east, north] = JSON.parse(bounds), [ox, oy] = man.origin;
const kinds = {road: ROAD, sidewalk: new Set([1]), bike: new Set([6]), path: new Set([3])};
for (const [i, j] of man.tiles) {
  if (man.grid && man.tile) {
    const x = ox + man.grid[0] + i * man.tile, y = oy + man.grid[1] + j * man.tile;
    if (x >= east || x + man.tile <= west || y >= north || y + man.tile <= south) continue;
  }
  const b = gunzipSync(readFileSync(base + '/tiles/' + i + '_' + j + '.bin'));
  const d = parse(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
  const x = ox + d.meta.x, y = oy + d.meta.y;
  for (const [kind, materials] of Object.entries(kinds)) {
    const xy = Array.from(streets(d, materials)?.xy ?? []);
    // The worker draws uncut 8 m cells separately from the indexed triangles.
    d.cells.forEach((m, k) => {
      if (!materials.has(m)) return;
      const a = k % 50 * 800, b = Math.floor(k / 50) * 800;
      xy.push(a, b, a + 800, b, a + 800, b + 800, a, b, a + 800, b + 800, a, b + 800);
    });
    if (xy.length) writeFileSync(out + '/' + kind + '_' + x + '_' + y, new Uint16Array(xy));
  }
}
"""


def paving(city, bounds, folder):
    folder.mkdir()
    subprocess.run(["node", "--input-type=module", "-e", READ_STREETS, city.folder, folder, json.dumps(bounds)],
                   cwd=CODE, check=True)
    return {p.name: p for p in folder.iterdir()}


def surface(files, keys, clip):
    tiles = []
    for key in sorted(keys):
        if key not in files: continue
        _, x, y = key.split("_")
        xy = np.fromfile(files[key], np.uint16).reshape(-1, 3, 2) + np.rint(np.array([float(x), float(y)]) * 100)
        triangles = shapely.polygons(xy)
        shape = shapely.union_all(triangles[shapely.area(triangles) > 0])
        tiles.append(shape.intersection(clip))
    return shapely.union_all(tiles)


def streets(a, b, bounds, inside):
    """Compare surface coverage, so a change of triangulation alone costs nothing."""
    # Integer centimetres keep a 1 m² patch exactly on the reporting threshold.
    clip = shapely.box(*(np.array(bounds) * 100))
    rest = clip.buffer(-inside * 100, join_style="mitre")
    zones = [("edge", clip.difference(rest)), ("rest", rest)]
    places = []
    with tempfile.TemporaryDirectory() as temp:
        left = paving(a, bounds, Path(temp, "a"))
        right = paving(b, bounds, Path(temp, "b"))
        # Matching tiles in the same map coordinates cannot contribute to a difference.
        changed = {k for k in left.keys() | right.keys()
                   if k not in left or k not in right or not filecmp.cmp(left[k], right[k], shallow=False)}
        for kind in ("road", "sidewalk", "bike", "path"):
            keys = [k for k in changed if k.startswith(kind + "_")]
            if not keys: continue
            first, second = surface(left, keys, clip), surface(right, keys, clip)
            for city, extra in ((a, first.difference(second)), (b, second.difference(first))):
                for zone, region in zones:
                    for part in shapely.get_parts(extra.intersection(region)):
                        if part.area <= 10000: continue
                        point = part.representative_point()
                        places.append(dict(kind=kind, zone=zone, only_in=city.name, at=[point.x / 100, point.y / 100],
                                           bounds=[v / 100 for v in part.bounds], area_m2=part.area / 10000))
    return places


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("city")
    parser.add_argument("other")
    parser.add_argument("--inside", type=float, default=20, help="width of the non-failing edge strip in metres")
    parser.add_argument("--write-points", type=Path, help="write statistics and places in map coordinates")
    args = parser.parse_args(argv)
    if not np.isfinite(args.inside) or args.inside < 0: parser.error("--inside must be finite and non-negative")
    try:
        a, b = City(args.city), City(args.other)
        bounds = overlap(a, b)
        print(f"{a.name} and {b.name}, {a.crs}: overlap {bounds}, edge strip {args.inside:g} m")
        stats, places = ground(a, b, bounds, args.inside)
        changes = streets(a, b, bounds, args.inside)
        for zone in ("edge", "rest"):
            print(f"Streets {zone}: {sum(p['zone'] == zone for p in changes)} places over 1 m²")
        places.extend(changes)
        places.sort(key=lambda p: -p["area_m2"])
        for p in places:
            x, y = p["at"]
            detail = (f"{p['samples']} samples, largest {p['max_m']:.3f} m" if p["kind"] == "ground"
                      else f"only in {p['only_in']}")
            print(f"{p['kind']} {p['zone']} at {x:.2f}, {y:.2f}: {p['area_m2']:.4f} m², {detail}")
        if args.write_points:
            report = dict(cities=[a.name, b.name], crs=a.crs, extent=bounds, inside=args.inside, ground=stats, places=places)
            args.write_points.write_text(json.dumps(report, indent=2) + "\n")
        return int(any(p["zone"] == "rest" and p["kind"] in ("ground", "road") for p in places))
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
