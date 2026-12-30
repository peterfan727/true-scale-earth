# True Scale Earth, © 2026 Isaiah Macadam and contributors. AGPL-3.0-or-later with additional terms: LICENSE-EXCEPTION.md
"""Run: python3 tests/ditch_test.py. A mapped ditch may lie below the sea, dry land beside it may not."""
import contextlib, io, pathlib, runpy, sys, tempfile; ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "pipeline")]
import numpy as np, shapely
import common
from common import H, OX, OY, W, X0, Y0

line = shapely.LineString([(X0 - OX + 100, Y0 - OY + 200), (X0 - OX + 160, Y0 - OY + 200)])


def check(kind, *pits):
    """What the check says about pits below the sea, with one mapped line of water of this kind."""
    g = np.full((H // 2, W // 2), common.CFG["sea_level"] + 2, np.float32)
    for y in pits: g[y - 6:y + 6, 105:155] = common.CFG["sea_level"] - .7
    common.layer = lambda name: [{"class": kind, "geometry": line}] if name == "water" else []
    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as said:
        common.CACHE = pathlib.Path(folder); np.save(common.CACHE / "ground.npy", g); np.save(common.CACHE / "sea.npy", np.zeros(g.shape, bool))
        try: runpy.run_path(str(ROOT / "pipeline/check_land.py"), run_name="__main__")
        except SystemExit as end: return bool(end.code), said.getvalue()


for kind in ("drain", "ditch", "canal", "stream"): assert not check(kind, 200)[0], f"the bed of a {kind} counts as a fault"
assert check("swimming_pool", 200)[0], "any water hides a hole"
wrong, said = check("ditch", 200, 300); assert wrong and said.count("WRONG") == 1, "a hole away from the ditch is missed"
print("ok     ditches may be low, dry land may not")
