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

    def test_incompatible_maps(self):
        for y, crs, why in [(400, "EPSG:3157", "do not overlap"), (320, "EPSG:4326", "Different crs")]:
            self.build("north", y, [0, 0], crs=crs)
            with redirect_stderr(io.StringIO()) as log, self.assertRaises(SystemExit) as error:
                seam.main(["south", "north"])
            self.assertEqual(error.exception.code, 2)
            self.assertIn(why, log.getvalue())


if __name__ == "__main__":
    unittest.main()
