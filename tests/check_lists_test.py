# True Scale Earth, © 2026 Isaiah Macadam and contributors. AGPL-3.0-or-later with additional terms: LICENSE-EXCEPTION.md
"""Offline checks of the official tree and lamp lists. Run python tests/check_lists_test.py."""
import io, json, os, struct, sys, tempfile, unittest, zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
import numpy as np
from pyproj import CRS, Transformer
from requests import Response

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_lists as lists

OX, OY = 492000, 5460000
TREE = "https://district.example/trees.zip"
LAMP = "https://district.example/lamps.zip"


def points(records):
    """A UTM point shapefile and its DBF table, all in memory."""
    shp = bytearray(100)
    struct.pack_into(">I20xI", shp, 0, 9994, 50 + 14 * len(records))
    struct.pack_into("<II", shp, 28, 1000, 1)
    dbf = bytearray(struct.pack("<B3xIHH20x", 3, len(records), 129, 29))
    for key, width in [(b"GENUS", 16), (b"HEIGHT_M", 10), (b"REMOVED", 2)]:
        dbf.extend(struct.pack("<11sc4xB15x", key, b"C", width))
    dbf.extend(b"\r")
    for i, (x, genus, height, removed) in enumerate(records, 1):
        shp.extend(struct.pack(">II", i, 10) + struct.pack("<Idd", 1, OX + x, OY + 10))
        dbf.extend(f" {genus:16}{height:<10}{removed:2}".encode())
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("list.shp", shp)
        z.writestr("list.dbf", dbf)
        z.writestr("list.prj", CRS.from_epsg(3157).to_wkt("WKT1_ESRI"))
    return buf.getvalue()


def tree(x, height=None, genus="ACER"):
    lon, lat = Transformer.from_crs(3157, 4326, always_xy=True).transform(OX + x, OY + 10)
    return dict(geo_point_2d=dict(lon=lon, lat=lat), height_m=height, genus_name=genus)


class Official(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(lists, "ROOT", root))
        self.enterContext(patch.object(sys, "argv", ["check_lists.py", "sample"]))
        self.enterContext(patch.dict(os.environ, CITY="wrong-city"))
        self.file = root / "cities/sample/city.json"
        self.file.parent.mkdir(parents=True)
        self.data = dict(portal="https://opendata.vancouver.ca", sets=dict(trees=dict(id="trees", where="active")))
        self.conf = dict(id="vancouver", crs="EPSG:3157", origin=[OX, OY], extent=[OX, OY, OX + 200, OY + 200], open_data=self.data)
        self.urls = []
        self.portal = [tree(110), tree(120, 1), tree(130, 5, "STUMP"), tree(140, 3, "PLANTING"), tree(210, 3)]
        self.enterContext(patch.object(lists.requests, "get", self.get))

    def get(self, url, **options):
        self.urls.append(url)
        r = Response()
        r.status_code = 200
        if url == TREE:
            r._content = points(self.records)
        elif url == LAMP:
            r._content = points([(10, "", "", "")])
        else:
            self.assertEqual(url, "https://opendata.vancouver.ca/api/explore/v2.1/catalog/datasets/trees/exports/json")
            self.assertEqual(options["params"], dict(select="geo_point_2d,height_m,genus_name", where="active"))
            r._content = json.dumps(self.portal).encode()
        return r

    def check(self, trees, lamps=()):
        self.file.write_text(json.dumps(self.conf))
        drawn = (np.array([(x, 10, 16) for x in trees]).reshape(-1, 3), np.array([(x, 10, 8) for x in lamps]).reshape(-1, 3))
        with patch.object(lists, "drawn", return_value=drawn), redirect_stdout(io.StringIO()) as log:
            status = lists.main()
        self.assertEqual(os.environ["CITY"], "wrong-city")
        return status, log.getvalue()

    def test_one_portal_keeps_missing_height(self):
        status, out = self.check([110])
        self.assertEqual(status, 0)
        self.assertIn("trees: 1 in the city's list, 100.0%", out)
        self.assertIn("names no official list of lamps", out)

    def test_additional_portal_and_single_missing_tree(self):
        self.data["sources"] = dict(other=dict(portal="https://other.example", sets=dict(trees="street")))
        other = Response()
        other.status_code = 200
        other._content = json.dumps([tree(20, 2), tree(30), tree(40, 3, None)]).encode()
        with patch.object(lists.requests, "get", side_effect=lambda url, **kw: other if url.startswith("https://other.example/") else self.get(url, **kw)):
            status, out = self.check([110])
        self.assertEqual(status, 0)  # One missing tree changes the count but stays below the square limit.
        self.assertIn("trees: 2 in the city's list, 50.0%", out)

    def test_combined_lists_and_fresh_downloads(self):
        self.data["sources"] = dict(dnv=dict(format="dnv-shp", sets=dict(trees=TREE, lamps=LAMP)))
        self.records = [(10, "Acer", 1.5, "N"), (20, "", 3, ""), (30, "STUMP", 3, ""), (40, "PLANTING", 3, ""),
                        (50, "Acer", 1.4, ""), (60, "Acer", "", ""), (70, "Acer", 615, ""), (80, "Acer", 4, "F"),
                        (90, "Acer", 5, "Y"), (200, "Acer", 3, "")]
        status, out = self.check([10, 110], [10])
        self.assertEqual(status, 0, out)
        self.assertIn("trees: 2 in the city's list, 100.0%", out)
        self.assertIn("lamps: 1 in the city's list, 100.0%", out)
        self.records = [(x, "Acer", 4, "N") for x in (10, 20, 30, 40, 50)]
        status, out = self.check([10, 110, 180], [10])
        self.assertEqual(status, 1)
        self.assertIn("WRONG trees of the city's list that are missing in the 100 m around, at 50, 50: 4 of 5", out)
        self.assertIn("WRONG tree marked as the city's own, but not in its list, at 180.0, 10.0", out)
        self.assertEqual(self.urls.count(TREE), 2)
        self.assertEqual(self.urls.count(LAMP), 2)


if __name__ == "__main__":
    unittest.main()
