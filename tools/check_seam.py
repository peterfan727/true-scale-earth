# True Scale Earth, © 2026 Isaiah Macadam and contributors. AGPL-3.0-or-later with additional terms: LICENSE-EXCEPTION.md
"""Compare two built maps in their shared projected coordinates, without rebuilding either."""
import argparse, json, sys
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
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
        print(f"Ground {zone}: {values.size} samples, median {median:.3f} m, 95th percentile {p95:.3f} m, "
              f"largest {largest:.3f} m, {stats[zone]['over_5cm']} over 5 cm")
        labels, count = ndimage.label(mask & (diff > 5), structure=np.ones((3, 3)))
        if not count: continue
        sizes = np.bincount(labels.ravel())
        peaks = ndimage.maximum_position(diff, labels, np.arange(1, count + 1))
        for i, (j, k) in enumerate(peaks, 1):
            places.append(dict(kind="ground", zone=zone, at=[xs[k], ys[j]], samples=int(sizes[i]),
                               area_m2=float(sizes[i] * cell**2), max_m=float(diff[j, k] / 100)))
    return stats, places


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
        places.sort(key=lambda p: -p["area_m2"])
        for p in places:
            x, y = p["at"]
            print(f"{p['kind']} {p['zone']} at {x:.2f}, {y:.2f}: {p['samples']} samples, {p['area_m2']:g} m², largest {p['max_m']:.3f} m")
        if args.write_points:
            report = dict(cities=[a.name, b.name], crs=a.crs, extent=bounds, inside=args.inside, ground=stats, places=places)
            args.write_points.write_text(json.dumps(report, indent=2) + "\n")
        return int(any(p["zone"] == "rest" for p in places))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
