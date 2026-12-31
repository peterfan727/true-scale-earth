# True Scale Earth, © 2026 Isaiah Macadam and contributors. AGPL-3.0-or-later with additional terms: LICENSE-EXCEPTION.md
"""Run python tests/check_seam_test.py. Only temporary built maps are used."""
import io, json, sys, tempfile, unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_seam as seam
from container import fold, pack


class Seam(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(seam, "ROOT", self.root))
        self.out = self.root / "points.json"
        self.build("south", 0, [1000, 2000])
        self.build("north", 320, [1213, 2607])

    def build(self, name, offset, origin, changes=(), crs="EPSG:3157"):
        plan = self.root / "cities" / name
        folder = self.root / "public/data" / name
        plan.mkdir(parents=True, exist_ok=True)
        (folder / "tiles").mkdir(parents=True, exist_ok=True)
        extent = [1000, 2000 + offset, 1400, 2400 + offset]
        local = (np.array(extent) - origin * 2).tolist()
        (plan / "city.json").write_text(json.dumps(dict(crs=crs, extent=extent, origin=origin)))
        man = dict(crs=crs, extent=local, origin=origin, tile=400, grid=local[:2], tiles=[])
        (folder / "city.json").write_text(json.dumps(man))
        j, i = np.indices((100, 100))
        cm = 2200 + i + 2 * (j + offset // 4)
        for row, col, raise_cm in changes: cm[row, col] += raise_cm
        delta = np.diff(np.diff(cm, axis=0, prepend=0), axis=1, prepend=0)
        ground = np.frombuffer(fold(delta.astype(np.int16)), np.uint8)
        (folder / "terrain.bin").write_bytes(pack(dict(w=100, h=100, cell=4), dict(ground=ground)))

    def pave(self, name, rectangles=(), cells=()):
        """Patches in projected metres. Each cut patch has its own pair of local triangle indices."""
        folder = self.root / "public/data" / name
        manifest = folder / "city.json"
        man = json.loads(manifest.read_text())
        man["tiles"] = [[0, 0]]
        manifest.write_text(json.dumps(man))
        x, y = man["extent"][:2]
        ox, oy = man["origin"]
        whole = np.full((50, 50), 255, np.uint8)
        for kind, west, south in cells:
            whole[(south - oy - y) // 8, (west - ox - x) // 8] = kind
        vertices, kinds = [], []
        for kind, west, south, w, h in rectangles:
            a, b = west - ox - x, south - oy - y
            kinds.append(kind)
            vertices.extend([(a, b), (a + w, b), (a + w, b + h), (a, b + h)])
        n = len(kinds)
        arrays = dict(cells=whole, gmat=np.array(kinds, np.uint8), gnv=np.full(n, 4, np.uint32),
                      gni=np.full(n, 6, np.uint32), gv=np.rint(np.array(vertices) * 100).astype(np.uint16),
                      gi=np.array([0, 1, 2, 0, 2, 3] * n, np.uint16))
        (folder / "tiles/0_0.bin").write_bytes(pack(dict(x=x, y=y), arrays, dict(gv=2, gi=1)))

    def compare(self, status, *options):
        with redirect_stdout(io.StringIO()) as log:
            result = seam.main(["south", "north", "--write-points", str(self.out), *options])
        self.assertEqual(result, status, log.getvalue())
        return json.loads(self.out.read_text())

    def test_same_slope_different_origins(self):
        report = self.compare(0)
        self.assertEqual(report["extent"], [1000, 2320, 1400, 2400])
        self.assertEqual(report["places"], [])
        self.assertEqual(report["ground"]["rest"]["samples"], 900)
        self.assertEqual(report["ground"]["edge"]["max_m"], 0)

    def test_raised_patch_and_exact_threshold(self):
        self.build("north", 320, [1213, 2607], [(7, 20, 40), (7, 21, 462), (8, 21, 7), (9, 30, 5), (9, 40, 6)])
        report = self.compare(1)
        patch, single = report["places"]
        self.assertEqual(patch, dict(kind="ground", zone="rest", at=[1086, 2350], samples=3, area_m2=48, max_m=4.62))
        self.assertEqual(single["samples"], 1)
        self.assertEqual(report["ground"]["rest"]["over_5cm"], 4)

    def test_both_edges_and_custom_strip(self):
        self.build("north", 320, [1213, 2607], [(1, 20, 50), (19, 20, 40)])
        self.assertEqual([p["zone"] for p in self.compare(0)["places"]], ["edge", "edge"])
        self.assertEqual(self.compare(1, "--inside", "0")["ground"]["edge"]["samples"], 0)

    def test_road_gap_in_middle(self):
        self.pave("south", [(0, 1040, 2352, 8, 4)])
        self.pave("north", [(0, 1040, 2352, 2, 4), (0, 1045, 2352, 3, 4)])
        gap, = self.compare(1)["places"]
        self.assertEqual(gap, dict(kind="road", zone="rest", only_in="south", at=[1043.5, 2354],
                                   bounds=[1042, 2352, 1045, 2356], area_m2=12))

    def test_edge_road_and_strict_area(self):
        self.pave("north", [(0, 1040, 2321, 3, 4), (0, 1040, 2352, 1, 1)])
        gap, = self.compare(0)["places"]
        self.assertEqual((gap["zone"], gap["area_m2"], gap["only_in"]), ("edge", 12, "north"))
        self.assertEqual(self.compare(1, "--inside", "0")["places"][0]["zone"], "rest")

    def test_whole_cells_and_cut_triangles_line_up(self):
        self.pave("south", cells=[(0, 1040, 2352), (1, 1048, 2352), (6, 1056, 2352), (3, 1064, 2352)])
        self.pave("north", [(27, 1040, 2352, 8, 8), (1, 1048, 2352, 8, 8),
                            (6, 1056, 2352, 8, 8), (3, 1064, 2352, 8, 8)])
        self.assertEqual(self.compare(0)["places"], [])
        self.pave("north", [(27, 1040, 2352, 8, 8)])
        self.assertEqual({p["kind"] for p in self.compare(0)["places"]}, {"sidewalk", "bike", "path"})

    def test_narrow_road_over_one_square_metre(self):
        self.pave("south", [(0, 1040, 2352, .2, 5), (0, 1044, 2352, .2, 5.05)])
        gap, = self.compare(1)["places"]
        self.assertEqual(gap["area_m2"], 1.01)

    def test_split_before_measuring(self):
        self.pave("south", [(0, 1018, 2352, 5, 2)])
        rest, edge = self.compare(1)["places"]
        self.assertEqual((rest["zone"], rest["area_m2"]), ("rest", 6))
        self.assertEqual((edge["zone"], edge["area_m2"]), ("edge", 4))

    def test_incompatible_maps(self):
        for y, crs, why in [(400, "EPSG:3157", "do not overlap"), (320, "EPSG:4326", "Different crs")]:
            self.build("north", y, [0, 0], crs=crs)
            with redirect_stderr(io.StringIO()) as log, self.assertRaises(SystemExit) as error:
                seam.main(["south", "north"])
            self.assertEqual(error.exception.code, 2)
            self.assertIn(why, log.getvalue())


if __name__ == "__main__":
    unittest.main()
