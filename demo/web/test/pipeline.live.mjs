// pipeline.js against the fixtures with network: the whole prepare() of every case, read from the
// Sentinel-2 bucket (and the catalogue for the drawn cases), compared with what the Python chain read.
// A stand downloads about 200 MB, so run a few at a time.
//
//     node demo/web/test/pipeline.live.mjs                    every fixture
//     node demo/web/test/pipeline.live.mjs stand_2174770 ...  only these

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import * as pipeline from "../pipeline.js";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const FIXTURES = path.join(HERE, "fixtures");
const SCENES_FILE = path.join(HERE, "../../../data/final_ensemble/scenes_2025.json");

function readFixture(name) {
  const record = JSON.parse(fs.readFileSync(path.join(FIXTURES, `${name}.json`), "utf8"));
  const bytes = (suffix) => fs.readFileSync(path.join(FIXTURES, `${name}.${suffix}.bin`));
  const asArray = (buffer, Type) => new Type(buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength));
  return { record, x: asArray(bytes("x"), Float32Array), mask: asArray(bytes("mask"), Uint8Array),
    raw: asArray(bytes("raw"), Uint16Array), scl: asArray(bytes("scl"), Uint8Array) };
}

const parts = (geometry) => (geometry.type === "Polygon" ? [geometry.coordinates] : geometry.coordinates);

const names = process.argv.slice(2).length ? process.argv.slice(2)
  : fs.readdirSync(FIXTURES).filter((f) => f.endsWith(".json")).map((f) => f.slice(0, -5)).sort();
const scenes2025 = JSON.parse(fs.readFileSync(SCENES_FILE, "utf8"));
let failed = 0;

for (const name of names) {
  const fixture = readFixture(name);
  const { record } = fixture;
  const stages = {};
  try {
    const prepared = await pipeline.prepare({
      polygon: parts(record.polygon), crs: record.crs, trainingSceneList: record.training_scene_list, scenesFile: scenes2025,
      onProgress: ({ stage, done, total }) => { stages[stage] = `${done}/${total}`; },
    });
    assert.equal(prepared.tile, record.tile);
    assert.deepEqual(prepared.grid, record.grid);
    assert.deepEqual(Array.from(prepared.cells.row), record.cells.row);
    assert.deepEqual(Array.from(prepared.cells.col), record.cells.col);
    // the scenes kept, their order, rank and counts
    assert.deepEqual(prepared.scenes.map((s) => [s.sceneId, s.datetime, s.window, s.rank ?? null, s.clearCells, s.validCells]),
      record.scenes.map((s) => [s.scene_id, s.datetime, s.window, s.rank, s.clear_cells, s.valid_cells]));
    // the raw values: b10 then b20 per date, and the classes
    const n = record.cells.row.length;
    prepared.scenes.forEach((scene, k) => {
      const start = k * n * 22;
      assert.deepEqual(scene.b10, fixture.raw.slice(start, start + n * 16), `${scene.sceneId}: 10 m values`);
      assert.deepEqual(scene.b20, fixture.raw.slice(start + n * 16, start + n * 22), `${scene.sceneId}: 20 m values`);
      assert.deepEqual(scene.scl, fixture.scl.slice(k * n, (k + 1) * n), `${scene.sceneId}: classes`);
    });
    assert.deepEqual(new Uint32Array(prepared.x.buffer), new Uint32Array(fixture.x.buffer), "x bit for bit");
    assert.deepEqual(prepared.mask, fixture.mask);
    assert.deepEqual(Array.from(prepared.days), record.days);
    const view = prepared.view;
    assert.deepEqual([view.row0, view.col0, view.rows, view.cols, view.step, view.xLeft, view.yTop],
      [record.view.row0, record.view.col0, record.view.rows, record.view.cols, record.view.step, record.view.x_left, record.view.y_top]);
    const { pictures } = prepared, dates = prepared.scenes.length;
    assert.equal(pictures.bands10.length, dates * 4 * 4 * pictures.rows * pictures.cols);
    assert.equal(pictures.bands20.length, dates * 6 * pictures.rows * pictures.cols);
    assert.equal(pictures.scl.length, dates * pictures.rows * pictures.cols);
    const s = prepared.stats;
    console.log(`ok   ${name}: tile ${prepared.tile}, ${n} cells, ${dates} dates of ${s.scenesLookedAt} looked at, ` +
      `${s.filesRead} files, ${s.requests} requests, ${s.megabytes} MB, ${s.seconds} s (${JSON.stringify(stages)})`);
  } catch (error) {
    failed += 1;
    console.log(`FAIL ${name}: ${error.message}`);
  }
}
process.exitCode = failed ? 1 : 0;
