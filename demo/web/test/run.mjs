// end to end in node: a few test stands of the site's data, the whole chain as the browser runs it
// (the polygon from the square file, the dataset's scene list, a read from the Sentinel-2 bucket,
// the model), compared with the corrected shares the site stores for them. every stand downloads
// about 200 MB.
//
//     node demo/web/test/run.mjs                 three stands on three tiles (the default)
//     node demo/web/test/run.mjs --stands 1      the quick check deploy.sh runs
//     node demo/web/test/run.mjs --ids 2174770,11119229
//
// the offline checks against the fixtures are the other test files (node --test demo/web/test/*.test.mjs);
// this file needs dist/data/ (build_site.py) and the network.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import * as pipeline from "../pipeline.js";
import { loadModel } from "../model.js";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DATA = path.resolve(HERE, "../../../dist/data") + "/";
const TOLERANCE_PP = 0.01;

const args = process.argv.slice(2);
const option = (name) => (args.includes(name) ? args[args.indexOf(name) + 1] : null);
const wanted = Number(option("--stands") ?? 3);
const givenIds = option("--ids") ? option("--ids").split(",").map(Number) : null;

const json = (name) => JSON.parse(fs.readFileSync(DATA + name, "utf8"));
const bytes = (name) => {
  const file = fs.readFileSync(DATA + name);
  return file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength);
};

// the index: ids sorted, sets as a bit mask, cells
const layout = json("index.json");
const buffer = bytes("index.bin");
const column = {};
for (const field of layout.fields) {
  const Type = { uint32: Uint32Array, int16: Int16Array, uint8: Uint8Array, float32: Float32Array }[field.type];
  column[field.name] = new Type(buffer, field.offset, layout.count);
}
const TEST = layout.set_bits.test;

function squareFile(k) {
  return json(`squares/${column.square_x[k]}_${column.square_y[k]}.json`);
}

function standAt(k) {
  return squareFile(k).find((stand) => stand.id === column.id[k]);
}

function chooseStands() {
  if (givenIds) {
    return givenIds.map((id) => {
      const k = column.id.indexOf(id);
      if (k < 0) throw new Error(`stand ${id} is not in the index`);
      return standAt(k);
    });
  }
  // test stands of 10 to 60 cells that are no fixture, one per tile, tiles the fixtures do not use first;
  // the order is a fixed shuffle (a multiplicative hash of the position)
  const fixtureIds = new Set(fs.readdirSync(path.join(HERE, "fixtures")).filter((f) => /^stand_\d+\.json$/.test(f)).map((f) => Number(f.slice(6, -5))));
  const fixtureTiles = new Set([...fixtureIds].map((id) => standAt(column.id.indexOf(id)).tile));
  const order = Array.from({ length: layout.count }, (_, k) => k).sort((a, b) => ((a * 2654435761) >>> 0) - ((b * 2654435761) >>> 0));
  const chosen = [];
  const tiles = new Set();
  for (const avoidFixtureTiles of [true, false]) {
    for (const k of order) {
      if (chosen.length === wanted) return chosen;
      if (!(column.sets[k] & TEST) || fixtureIds.has(column.id[k]) || column.cells[k] < 10 || column.cells[k] > 60) continue;
      const stand = standAt(k);
      if (tiles.has(stand.tile) || (avoidFixtureTiles && fixtureTiles.has(stand.tile))) continue;
      tiles.add(stand.tile);
      chosen.push(stand);
    }
  }
  return chosen;
}

const scenes = json("scenes_2025.json");
const model = await loadModel(DATA, async (file) => new Response(fs.readFileSync(String(file).replace(/^file:\/\//, ""))));

let worst = 0;
let failed = 0;
const seconds = [];
for (const stand of chooseStands()) {
  const started = performance.now();
  try {
    const prepared = await pipeline.prepare({ polygon: stand.polygon, crs: 3301, trainingSceneList: true, scenesFile: scenes });
    const read = (performance.now() - started) / 1000;
    const out = await model.predict({ x: prepared.x, mask: prepared.mask, days: prepared.days, coverage: prepared.cells.coverage,
      cells: prepared.cells.row.length, dates: prepared.scenes.length });
    const total = (performance.now() - started) / 1000;
    const difference = 100 * Math.max(...stand.corrected.map((share, k) => Math.abs(share - out.shares[k])));
    const expectedDifference = Math.abs(stand.expected_error_pp - out.expectedErrorPp);
    worst = Math.max(worst, difference);
    seconds.push(total);
    const verdict = difference < TOLERANCE_PP ? "ok  " : "FAIL";
    if (verdict === "FAIL") failed += 1;
    console.log(`${verdict} ${stand.id} (${stand.tile}, ${prepared.cells.row.length} cells, ${prepared.scenes.length} dates, ${prepared.stats.megabytes} MB): ` +
      `largest difference to the stored shares ${difference.toFixed(5)} pp, expected error ${out.expectedErrorPp.toFixed(4)} against ${stand.expected_error_pp} (${expectedDifference.toFixed(4)} pp), ` +
      `${read.toFixed(1)} s reading + ${(total - read).toFixed(1)} s model = ${total.toFixed(1)} s`);
  } catch (error) {
    failed += 1;
    console.log(`FAIL ${stand.id} (${stand.tile}): ${error.message}`);
  }
}
const mean = seconds.length ? seconds.reduce((a, b) => a + b, 0) / seconds.length : NaN;
console.log(`largest difference over ${seconds.length} stands: ${worst.toFixed(5)} pp (tolerance ${TOLERANCE_PP}), mean ${mean.toFixed(1)} s per stand`);
process.exitCode = failed ? 1 : 0;
