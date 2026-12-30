// True Scale Earth, © 2026 Isaiah Macadam and contributors. AGPL-3.0-or-later with additional terms: LICENSE-EXCEPTION.md
// The check for grass on paths (tools/check-paths.mjs) has to wait until the map of the lawns is finished, however slow the computer is.
import test from 'node:test'; import assert from 'node:assert/strict';
import { checkPaths } from '../tools/check-paths.mjs'; import { U } from '../src/core/shared.js';

test('the lawn check compares a finished map', async () => {
  const was = U.uTime.value, all = await checkPaths('vancouver', undefined, ['5_6']);
  assert.ok(all.grass > 5000, `${all.grass} m² of lawn`); assert.ok(all.length < 50, `${all.length} places: the map of the lawns was half done`); assert.equal(U.uTime.value, was);
});
