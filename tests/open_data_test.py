# True Scale Earth, © 2026 Isaiah Macadam and contributors. AGPL-3.0-or-later with additional terms: LICENSE-EXCEPTION.md
"""Run with python tests/open_data_test.py. All lists are made here."""
import json, struct, sys, tempfile, unittest, zipfile
from pathlib import Path
from unittest.mock import patch
import pyarrow as pa
import pyarrow.parquet as pq
from pyproj import CRS, Transformer
from shapely import Point

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import open_data as data


def archive(path, coords, fields, rows, crs=3157):
    """Tiny ESRI point file and its dBASE table, written independently of the reader."""
    path.parent.mkdir(exist_ok=True)
    shp = bytearray(100)
    struct.pack_into(">I", shp, 0, 9994)
    struct.pack_into("<II", shp, 28, 1000, 1)
    xs, ys = zip(*(xy for xy in coords if xy))
    struct.pack_into("<4d", shp, 36, min(xs), min(ys), max(xs), max(ys))
    for i, xy in enumerate(coords, 1):
        body = struct.pack("<Idd", 1, *xy) if xy else struct.pack("<I", 0)
        shp.extend(struct.pack(">II", i, len(body) // 2) + body)
    struct.pack_into(">I", shp, 24, len(shp) // 2)
    dbf = bytearray(32)
    struct.pack_into("<B3xIHH", dbf, 0, 3, len(rows), 33 + 32 * len(fields), 1 + 16 * len(fields))
    for key in fields:
        kind = b"N" if key in ("HEIGHT_M", "DBH_CM") else b"C"
        dbf.extend(struct.pack("<11sc4xBB14x", key.encode(), kind, 16, 1 if kind == b"N" else 0))
    dbf.extend(b"\r")
    for row in rows:
        dbf.extend(b"*" if row is None else b" ")
        for key in fields:
            dbf.extend(str((row or {}).get(key, "")).encode().ljust(16))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("Data/List.SHP", shp)
        z.writestr("Data/List.dbf", dbf + b"\x1a")
        z.writestr("Data/List.cpg", "65001")
        if crs: z.writestr("Data/List.PRJ", CRS.from_epsg(crs).to_wkt("WKT1_ESRI"))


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


    def district(self, name):
        self.sources["dnv"] = dict(format="dnv-shp", licence="Open Government Licence - North Vancouver",
                                   sets={name: "https://example.org/list.zip"})
        return self.folder / "dnv" / (name + ".zip")

    def test_trees_keep_records_together(self):
        first = self.portal(self.folder, "geom", "first")
        path = self.district("trees")
        fields = ["COMMONNAME", "GENUS", "SPECIES", "DBH_CM", "HEIGHT_M", "REMOVED"]
        xy = (491201, 5459102)
        archive(path, [xy, None, xy, xy, (491300, 5459100)], fields,
                [None, dict(GENUS="Null"), dict(REMOVED="Y"),
                 dict(GENUS="Acer", SPECIES="rubrum", DBH_CM=23.5, HEIGHT_M=8, REMOVED="N"),
                 dict(COMMONNAME="Maple")])
        rows = data.city_layer("trees", inside=False)
        self.assertEqual(rows, [first, dict(g=Point(1, 2), genus_name="ACER", species_name="rubrum",
                                           cultivar_name=None, diameter_cm=23.5, height_m=8),
                                dict(g=Point(100, 0), genus_name=None, species_name=None, cultivar_name=None,
                                     diameter_cm=None, height_m=None)])
        self.assertEqual(data.city_layer("trees"), rows[:2])

    def test_what_the_real_list_holds(self):
        row = lambda **k: data.tree_fields(dict(GENUS="Acer", REMOVED="N", **k))
        self.assertIsNone(data.tree_fields(dict(GENUS="Acer", REMOVED="F")))      # "Tree Failure"
        self.assertIsNotNone(data.tree_fields(dict(GENUS="Acer")))
        self.assertIsNone(row(HEIGHT_M="615")["height_m"])
        self.assertEqual(row(HEIGHT_M="30")["height_m"], 30)
        self.assertEqual(data.tree_fields(dict(GENUS="Psuedotsuga"))["genus_name"], "PSEUDOTSUGA")
        for species, kind in (("rubrum 'Armstrong Gold'", "Armstrong Gold"), ("Robur fastigiata", "fastigiata"), ("x yeodensis 'Akebono'", "Akebono"),
                              ("\"Eddie's White Wonder\"", "Eddie's White Wonder"), ("x grandiflora", None), ("rubra", None), (None, None)):
            self.assertEqual(data.cultivar(species), kind)

    def test_lamps_use_projection_and_keep_portal_attributes(self):
        first = self.portal(self.folder, "geom", "lamp")
        (self.folder / "trees.parquet").rename(self.folder / "lamps.parquet")
        path = self.district("lamps")
        xy = Transformer.from_crs(3157, 3857, always_xy=True).transform(491210, 5459115)
        archive(path, [xy], ["POLE_HEIGH", "POLE_TYPE", "POLE_ARM"], [dict(POLE_ARM="double")], 3857)
        original, lamp = data.city_layer("lamps", inside=False)
        self.assertEqual(original, first)
        self.assertEqual(set(lamp), {"g"})
        self.assertLess(lamp["g"].distance(Point(10, 15)), .01)
        self.assertEqual(data.city_layer("lamps"), [first, lamp])

    def test_bad_archive_stops_build(self):
        self.portal(self.folder, "geom", "tree")
        path = self.district("trees")
        xy = [(491201, 5459102)]
        archive(path, xy, ["GENUS"], [{}], None)
        with self.assertRaisesRegex(ValueError, "prj"): data.city_layer("trees")
        archive(path, xy, ["GENUS"], [])
        with self.assertRaisesRegex(ValueError, "zip"): data.city_layer("trees")
        archive(path, xy, ["REMOVED"], [dict(REMOVED="unknown")])
        with self.assertRaisesRegex(ValueError, "REMOVED"): data.city_layer("trees")

    def test_fetch_keeps_separate_files_and_licences(self):
        path = self.district("trees")
        data.DATA["licence"] = "portal licence"
        def download(args, check):
            Path(args[args.index("-o") + 1]).write_bytes(b"download")
        with patch.object(data.subprocess, "run", side_effect=download) as curl:
            for _ in range(2):
                for dataset in data.datasets(): data.fetch(dataset)
        self.assertEqual(curl.call_count, 3)
        info = json.loads(path.with_suffix(".json").read_text())
        self.assertEqual(info["licence"], self.sources["dnv"]["licence"])
        self.assertEqual(info["source"], "https://example.org/list.zip")
        old = json.loads((self.folder / "trees.json").read_text())
        self.assertEqual(old["source"], "https://example.org/api/explore/v2.1/catalog/datasets/public-trees/exports/parquet")
        self.assertEqual(old["licence"], "portal licence")


if __name__ == "__main__":
    unittest.main()
