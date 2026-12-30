// True Scale Earth, © 2026 Isaiah Macadam and contributors. AGPL-3.0-or-later with additional terms: LICENSE-EXCEPTION.md
// What tools/check-ground.mjs takes for a fault: paving that runs down into water needs water, and a tree in a courtyard is not in the house.
import test from 'node:test'; import assert from 'node:assert/strict';
import { byWater, housedIn } from '../tools/check-ground.mjs';

test('paving runs down into the water only where there is some', () => {
  const man = { water: [[0, 0, 100, 0, 100, 100, 0, 100]], lakes: [{ z: 1, p: [300, 0, 320, 0, 320, 20, 300, 20] }] };
  for (const [x, y] of [[50, 50], [101, 50], [125, 50], [310, 10], [340, 10]]) assert.ok(byWater(man, x, y), `${x}, ${y} is by the water`);
  for (const [x, y] of [[150, 50], [200, 200], [260, 10]]) assert.ok(!byWater(man, x, y), `${x}, ${y} is not`);
  assert.ok(!byWater({ water: [] }, 0, 0));
});

test('a courtyard is not inside the building', () => {
  const ring = (a, b) => [[a, a], [b, a], [b, b], [a, b]], houses = [[ring(0, 50), ring(10, 40)], [ring(20, 25)]];
  assert.ok(housedIn(houses, 5, 5)); assert.ok(!housedIn(houses, 15, 15)); assert.ok(housedIn(houses, 22, 22), 'a house in the courtyard'); assert.ok(!housedIn(houses, 60, 5));
});
