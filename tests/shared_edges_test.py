# True Scale Earth, © 2026 Isaiah Macadam and contributors. AGPL-3.0-or-later with additional terms: LICENSE-EXCEPTION.md
"""Run: python3 tests/shared_edges_test.py. Two surfaces of the ground that share an edge share its corners too, so that no gap and no double strip lies between them."""
import importlib, sys, pathlib; sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1] / "pipeline")]
import numpy as np
ground = importlib.import_module("05_ground")

ring = lambda *p: np.array(p, np.int64); CELL = 800
def area(v, i): a, b, c = (v[i[:, k]].astype(float) for k in range(3)); return ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) / 2


# where the edge between lawn and path crosses the line x = 800 each of them rounded that corner for itself, 2 cm apart
lawn, path = ring((0, 0), (800, 0), (800, 401), (0, 300)), ring((0, 300), (800, 403), (800, 800), (0, 800))
out = ground.fitted([(2, 0, [lawn]), (11, 0, [path])], CELL); assert set(out) == {2, 11}
parts = {m: area(v, i) for m, (v, i) in out.items()}; assert all((a > 0).all() for a in parts.values()), "a triangle lies upside down"
assert sum(a.sum() for a in parts.values()) == CELL ** 2, "there is a gap, or a strip that lies double"
on_line = {m: {tuple(p) for p in v.tolist() if p[0] == 800 and 0 < p[1] < 800} for m, (v, _) in out.items()}; assert on_line[2] == on_line[11] and len(on_line[2]) == 1, on_line
# a corner that only one of them has, in the middle of the edge that they share
three = ring((0, 300), (400, 351), (800, 401), (800, 800), (0, 800)); out = ground.fitted([(2, 0, [lawn]), (11, 0, [three])], CELL)
assert [400, 351] in out[2][0].tolist(), "the lawn runs past a corner of its neighbour"
# what lies further apart stays apart, and corners inside a cell stay where they are
far = ground.fitted([(2, 0, [ring((0, 0), (800, 0), (800, 390), (0, 300))]), (11, 0, [path])], CELL); assert [800, 390] in far[2][0].tolist() and [800, 403] in far[11][0].tolist()
assert not ground.fitted([], CELL)
# a hole keeps its room
v, i = ground.fitted([(2, 0, [ring((0, 0), (800, 0), (800, 800), (0, 800)), ring((200, 200), (200, 400), (400, 400), (400, 200))])], CELL)[2]; assert area(v, i).sum() == 800 ** 2 - 200 ** 2
print("ok     surfaces that share an edge share its corners")
