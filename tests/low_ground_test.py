# True Scale Earth, © 2026 Isaiah Macadam and contributors. AGPL-3.0-or-later with additional terms: LICENSE-EXCEPTION.md
"""Run: python3 tests/low_ground_test.py. Low land that is real stays where the scan saw it, once its city says so. Elsewhere it is filled as before."""
import importlib, sys, pathlib; sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1] / "pipeline")]
import numpy as np
import common
terrain = importlib.import_module("03_terrain")

N = 120; none = np.zeros((N, N), bool); terrain.layer = lambda name: []; terrain.burn = lambda shapes, res: none; terrain.edges.banks = lambda: none
sea = common.CFG["sea_level"]; g = np.full((N, N), sea + 2., np.float32); g[20:60, 20:60] = sea + .7; g[80:110, 80:110] = sea - 1.5


def filled(**says):
    common.CFG.pop("low_ground", None); common.CFG.update(says); return terrain.drowned(g, none)


usual = filled(); assert usual[40, 40] and usual[95, 95], "without a word from the city, low ground is no longer filled"
assert np.array_equal(usual, filled(low_ground=.95)), "the usual height is no longer 0.95 m"
low = filled(low_ground=0.); assert not low[20:60, 20:60].any(), "real low land was filled"
assert low[95, 95], "water below the city's own height stays a hole"
assert not filled(low_ground=-2.).any(), "ground above the city's own height was filled"
print("ok     low land stays where the scan saw it")
