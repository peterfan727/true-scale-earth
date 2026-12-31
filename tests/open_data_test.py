# True Scale Earth, © 2026 Isaiah Macadam and contributors. AGPL-3.0-or-later with additional terms: LICENSE-EXCEPTION.md
"""Run with python tests/open_data_test.py. All lists are made here."""
import sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import pyarrow as pa
import pyarrow.parquet as pq
from pyproj import Transformer
from shapely import Point

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import open_data as data


class Lists(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.sources = {}
        config = dict(portal="https://example.org", sets=dict(trees="public-trees", lamps="poles"), sources=self.sources)
        self.enterContext(patch.multiple(data, DIR=self.folder, DATA=config, CFG={"crs": "EPSG:3157"},
                                         OX=491200, OY=5459100, X0=491100, X1=491300, Y0=5459000, Y1=5459200))

    def portal(self, folder, column, label):
        folder.mkdir(exist_ok=True)
        point = Point(-123.121, 49.284)
        pq.write_table(pa.table({column: [point.wkb, None], "label": [label, "no point"]}), folder / "trees.parquet")
        x, y = Transformer.from_crs(4326, 3157, always_xy=True).transform(point.x, point.y)
        row = dict(label=label, g=Point(x - data.OX, y - data.OY))
        if column == "geo_point_2d": row[column] = point.wkb
        return row

    def test_original_and_additional_portals(self):
        first = self.portal(self.folder, "geom", "first")
        self.assertEqual(data.city_layer("trees", inside=False), [first])
        self.assertEqual(data.city_layer("unknown"), [])
        self.sources["second"] = dict(portal="https://example.net", sets=dict(trees="trees"))
        with self.assertRaisesRegex(SystemExit, "second/trees.parquet"):
            data.city_layer("trees")
        second = self.portal(self.folder / "second", "geo_point_2d", "second")
        self.assertEqual(data.city_layer("trees", inside=False), [first, second])


if __name__ == "__main__":
    unittest.main()
