// True Scale Earth, © 2026 Isaiah Macadam and contributors. AGPL-3.0-or-later with additional terms: LICENSE-EXCEPTION.md
// A walk of wood: beams, a railing that stops somebody, posts below a low one, and no concrete. Drawn on a deck of the real map, with one edge of our own
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { parse } from '../src/city/format.js';
import { Terrain } from '../src/city/terrain.js';
import { lay } from '../src/city/tile.worker.js';

const read = (name) => readFileSync(new URL(`../public/data/vancouver/${name}`, import.meta.url));
const raw = (name) => parse(Uint8Array.from(gunzipSync(read(name + '.bin'))).buffer);
const { extent } = JSON.parse(read('city.json')), T = new Terrain(raw('terrain'), extent), tile = raw('tiles/3_11');
await globalThis.onmessage({ data: { init: { terrain: T.parts(), extent } } });
const WOOD = 12, CONCRETE = 14, PLANKS = 15, x = -1070 - tile.meta.x, y = 2493 - tile.meta.y;
const draw = (kind, exact = true) => lay({ ...tile, dedgen: [2], dedgek: [kind], dedge: [(x - 3) * 50, y * 50, (x + 3) * 50, y * 50] }, exact);
// what the edge adds to the tile, by material: [height above the deck, ...]
const plain = lay({ ...tile, dedgen: [], dedgek: [], dedge: [] }, true).ground;
const count = ({ mat }, m) => { let n = 0; for (let i = 0; i < mat.length; i += 4) n += mat[i] === m; return n; };
const heights = ({ pos, mat }) => { const out = []; for (let i = 0; i < pos.length / 3; i++) if (mat[i * 4] === PLANKS) out.push(pos[i * 3 + 1] - T.deck(pos[i * 3] + tile.meta.x, -pos[i * 3 + 2] + tile.meta.y)); return out; };

test('its edge is of wood alone, with a rail 1.1 m above the boards that stops a rider', () => {
  const { ground, railSeg } = draw(WOOD);
  assert.equal(count(ground, CONCRETE), count(plain, CONCRETE));
  const h = heights(ground); assert.ok(h.length > 100);
  assert.ok(Math.abs(Math.max(...h) - 1.1) < .03);
  assert.ok(railSeg.length >= 6);
  for (let i = 0; i < railSeg.length; i += 6) assert.ok(Math.abs(railSeg[i + 4] - T.deck(railSeg[i], railSeg[i + 1]) - 1.1) < .1);
});

test('posts reach the land below a low walk, and nothing hangs down from a high one', async () => {
  const { HANGS, BEAM } = await import('../src/city/bridge.js'), low = Math.min(...heights(draw(WOOD).ground)), room = T.deck(-1070, 2493) - T.ground(-1070, 2493);
  if (room < HANGS - .5) assert.ok(low < -room + .5); else assert.ok(low > -BEAM - .2, `${low} below a deck ${room} m high`);
});

test('from afar there is one rail, and a gangway leaves only the beam', () => {
  assert.ok(heights(draw(WOOD, false).ground).length < heights(draw(WOOD).ground).length);
  const open = draw(WOOD | 128); assert.ok(Math.max(...heights(open.ground)) < .1); assert.equal(open.railSeg.length, 0);
});
