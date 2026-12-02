// pipeline.js against the fixtures made by make_fixtures.py from the Python chain, without network:
// tile choice, the cell plan, and the model inputs from the fixtures' raw values.
//
//     node --test demo/web/test/pipeline.test.mjs

import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import * as pipeline from "../pipeline.js";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const FIXTURES = path.join(HERE, "fixtures");
const SCENES_FILE = path.join(HERE, "../../../data/final_ensemble/scenes_2025.json");
const NAMES = fs.readdirSync(FIXTURES).filter((f) => f.endsWith(".json")).map((f) => f.slice(0, -5)).sort();

const scenes2025 = JSON.parse(fs.readFileSync(SCENES_FILE, "utf8"));
await pipeline.loadScenesFile(scenes2025);

export function readFixture(name) {
  const record = JSON.parse(fs.readFileSync(path.join(FIXTURES, `${name}.json`), "utf8"));
  const bytes = (suffix) => fs.readFileSync(path.join(FIXTURES, `${name}.${suffix}.bin`));
  const asArray = (buffer, Type) => new Type(buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength));
  return {
    record,
    x: asArray(bytes("x"), Float32Array),
    mask: asArray(bytes("mask"), Uint8Array),
    raw: asArray(bytes("raw"), Uint16Array),
    scl: asArray(bytes("scl"), Uint8Array),
  };
}

// GeoJSON Polygon / MultiPolygon coordinates -> rings per part
export function parts(geometry) {
  return geometry.type === "Polygon" ? [geometry.coordinates] : geometry.coordinates;
}

// the fixture's raw values as the scenes readScenes would keep: b10 [cells, 4, 4], b20 [cells, 6], scl [cells]
export function keptFromRaw(fixture) {
  const { record, raw, scl } = fixture;
  const n = record.cells.row.length;
  return record.scenes.map((scene, k) => {
    const start = k * n * 22;
    return {
      sceneId: scene.scene_id, datetime: scene.datetime,
      b10: raw.slice(start, start + n * 16), b20: raw.slice(start + n * 16, start + n * 22), scl: scl.slice(k * n, (k + 1) * n),
    };
  });
}

for (const name of NAMES) {
  test(`${name}: tile and cell plan`, async () => {
    const { record } = readFixture(name);
    // offline: a tile the dataset lacks is added from the fixture, as find_tiles would add it
    if (!(record.tile in pipeline.tiles())) pipeline.tiles()[record.tile] = record.grid;
    const [tile, polygonTile] = await pipeline.pickTile(parts(record.polygon), record.crs, { fetchFn: () => { throw new Error("no network here"); } });
    assert.equal(tile, record.tile);
    const cells = pipeline.planCells(polygonTile, pipeline.tiles()[tile]);
    assert.equal(cells.cellsTotal, record.cells.cells_total);
    assert.deepEqual(Array.from(cells.row), record.cells.row);
    assert.deepEqual(Array.from(cells.col), record.cells.col);
    assert.deepEqual(Array.from(cells.x), record.cells.x);
    assert.deepEqual(Array.from(cells.y), record.cells.y);
    let worst = 0;
    cells.coverage.forEach((v, i) => { worst = Math.max(worst, Math.abs(v - record.cells.coverage[i])); });
    assert.ok(worst <= 1e-6, `coverage differs by ${worst}`);
    record.cells.full_inside.forEach((full, i) => { if (full) assert.equal(cells.coverage[i], 1); });
    const sameCoverage = cells.coverage.filter((v, i) => v === Math.fround(record.cells.coverage[i])).length;
    console.log(`${name}: tile ${tile}, ${cells.row.length} of ${cells.cellsTotal} cells, coverage: largest difference ${worst.toExponential(2)}, ` +
      `${sameCoverage} of ${cells.row.length} identical`);
  });

  test(`${name}: model inputs from the raw values`, () => {
    const fixture = readFixture(name);
    const { record } = fixture;
    const n = record.cells.row.length;
    const kept = keptFromRaw(fixture);
    const { x, mask, days } = pipeline.modelInputs(kept, n);
    assert.equal(x.length, fixture.x.length);
    const ours = new Uint32Array(x.buffer), theirs = new Uint32Array(fixture.x.buffer);
    let differing = 0;
    for (let i = 0; i < ours.length; i++) if (ours[i] !== theirs[i]) differing += 1;
    assert.equal(differing, 0, `${differing} of ${ours.length} values of x differ`);
    assert.deepEqual(mask, fixture.mask);
    assert.deepEqual(Array.from(days), record.days);
    kept.forEach((scene, k) => {
      const clear = Array.from(scene.scl).filter((v) => v === 4 || v === 5).length;
      let valid = 0;
      for (let i = 0; i < n; i++) valid += mask[i * kept.length + k];
      assert.equal(clear, record.scenes[k].clear_cells);
      assert.equal(valid, record.scenes[k].valid_cells);
    });
    console.log(`${name}: x ${ours.length} values bit for bit, mask ${mask.length}, ${kept.length} dates`);
  });
}

// without Math.f16round the reference is missing: the test shows as skipped, not as passed
const noReference = typeof Math.f16round !== "function" && "needs a node with Math.f16round";
test("float16 rounding: edge cases and a million random float32 values against Math.f16round", { skip: noReference }, () => {
  const cases = [0, -0, 1, -1, 65504, 65519.99, 65520, 1e9, 2 ** -14, 2 ** -24, 2 ** -25, 3 * 2 ** -26, 2 ** -26, 1 + 2 ** -11, 1 + 3 * 2 ** -11, 0.1, -0.1, NaN];
  for (const v of cases) {
    const f = Math.fround(v);
    assert.ok(Object.is(pipeline.float16Round(f), Math.f16round(f)), `value ${v}`);
  }
  assert.equal(pipeline.float16Round(1 + 2 ** -11), 1); // a tie goes to the even neighbour
  assert.equal(pipeline.float16Round(1 + 3 * 2 ** -11), 1 + 2 ** -9);
  const bits = new Uint32Array(1), value = new Float32Array(bits.buffer);
  let seed = 12345;
  for (let i = 0; i < 1_000_000; i++) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    bits[0] = seed;
    if (Number.isNaN(value[0])) continue;
    assert.ok(Object.is(pipeline.float16Round(value[0]), Math.f16round(value[0])), `bits ${seed}`);
  }
});

test("catalogue times are written as Python writes them", () => {
  assert.equal(pipeline.pythonIsoformat("2025-03-19T09:54:05.364Z"), "2025-03-19T09:54:05.364000+00:00");
  assert.equal(pipeline.pythonIsoformat("2025-03-19T09:54:05Z"), "2025-03-19T09:54:05+00:00");
  assert.equal(pipeline.pythonIsoformat("2025-03-19T09:54:05.000000Z"), "2025-03-19T09:54:05+00:00");
  assert.equal(pipeline.pythonIsoformat("2025-03-19T09:54:05.1234567Z"), "2025-03-19T09:54:05.123456+00:00");
  assert.equal(pipeline.windowOf("2025-03-15T00:00:00+00:00", 2025), 0);
  assert.equal(pipeline.windowOf("2025-03-25T00:00:00+00:00", 2025), 1);
  assert.equal(pipeline.windowOf("2025-03-14T23:00:00+00:00", 2025), -1);
  assert.equal(pipeline.dayOfYear("2025-03-19T09:43:58.227000+00:00"), 78);
});

test("thinned pictures: every step-th value, the 10 m picture padded with 0 to twice the 20 m one", () => {
  // a window of 106 x 99 cells with step 2, as a cached drawn area of tile 33UVV had: the server's 10 m
  // picture is 106 x 99 values (ceil(212 / 2), ceil(198 / 2)) padded to 106 x 100
  const rows = 106, cols = 99, step = 2;
  const ten = new Uint16Array(4 * rows * cols).map((_, i) => (i * 7) % 65521 + 1);
  const twenty = new Uint16Array(rows * cols).map((_, i) => (i * 3) % 65521 + 1);
  const classes = new Uint8Array(rows * cols).map((_, i) => i % 12);
  const scene = {
    view10: [0, 1, 2, 3].map(() => pipeline.thin(ten, 2 * rows, 2 * cols, step)),
    view20: [0, 1, 2, 3, 4, 5].map(() => pipeline.thin(twenty, rows, cols, step)),
    viewScl: pipeline.thin(classes, rows, cols, step),
  };
  const picture = pipeline.pictures([scene, scene]);
  assert.equal(picture.rows, 53);
  assert.equal(picture.cols, 50);
  assert.equal(picture.bands10.length, 2 * 4 * 106 * 100);
  for (let a = 0; a < 106; a++) {
    for (let b = 0; b < 100; b++) {
      const expected = b < 99 ? ten[a * step * 2 * cols + b * step] : 0;
      assert.equal(picture.bands10[(1 * 4 + 3) * 106 * 100 + a * 100 + b], expected);
    }
  }
  for (let a = 0; a < 53; a++) {
    for (let b = 0; b < 50; b++) {
      assert.equal(picture.bands20[(1 * 6 + 5) * 53 * 50 + a * 50 + b], twenty[a * step * cols + b * step]);
      assert.equal(picture.scl[53 * 50 + a * 50 + b], classes[a * step * cols + b * step]);
    }
  }
});

test("a stalled catalogue answer is given up after 30 s and asked again", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  let calls = 0;
  const fetchFn = (url, { signal }) => new Promise((resolve, reject) => {
    calls += 1;
    if (calls > 1) resolve(new Response(JSON.stringify({ features: [] })));
    else signal.addEventListener("abort", () => reject(signal.reason)); // the first answer never comes
  });
  const polygon = [[[[24, 58], [24.01, 58], [24.01, 58.01], [24, 58]]]];
  const added = pipeline.findTiles(polygon, { fetchFn });
  const settle = () => new Promise((resolve) => setImmediate(resolve));
  await settle();
  t.mock.timers.tick(30_000); // the first request times out
  await settle();
  t.mock.timers.tick(1_000); // the pause before the second
  assert.equal(await added, 0);
  assert.equal(calls, 2);
});

test("a place with no tile at all is told apart from a polygon across two tiles", () => {
  assert.equal(pipeline.tileNear([[[[-140, 10], [-139.99, 10], [-139.99, 10.01], [-140, 10]]]], 4326), false);
  assert.equal(pipeline.tileNear([[[[24, 58.5], [24.01, 58.5], [24.01, 58.51], [24, 58.5]]]], 4326), true);
});
