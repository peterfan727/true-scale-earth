// True Scale Earth, © 2026 Isaiah Macadam and contributors. AGPL-3.0-or-later with additional terms: LICENSE-EXCEPTION.md
// A new city has no records of its apartment buildings. Its tiles are drawn all the same, and nobody hears of a lost file.
import test from 'node:test';
import assert from 'node:assert/strict';
import { news } from '../src/city/format.js';
import { homesOf } from '../src/city/homes.js';

test('a city without records of its homes has lost nothing', async () => {
  const real = globalThis.fetch; globalThis.fetch = async () => new Response('', { status: 404 }); const was = news.missed;
  try { assert.equal(await homesOf('https://example.org/data/newtown/tiles/0_0.bin'), null); assert.equal(news.missed, was); } finally { globalThis.fetch = real; }
});
