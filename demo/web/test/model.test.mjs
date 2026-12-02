// model.js against the python chain: for every fixture the four members, the ensemble, the
// correction, the spread, the two heads and the expected error from the fixture's own inputs.
//
//   node --test demo/web/test/model.test.mjs
//
// the model files come from <data>/model/ with data = $SAT2PUU_DATA (default dist/data/, the built
// site; demo/web/test/tmp/ after .venv/bin/python -m demo.web.test.export_model_for_tests)

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile, readdir } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import path from "node:path";

import { loadModel, erf, gelu, softplus, sigmoid, softmax, applyCorrection } from "../model.js";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "../../..");
const FIXTURES = path.join(HERE, "fixtures");
const DATA = process.env.SAT2PUU_DATA ?? path.join(ROOT, "dist/data/");

const readAsResponse = async (file) => new Response(await readFile(file));

async function loadFixture(name) {
  const record = JSON.parse(await readFile(path.join(FIXTURES, `${name}.json`), "utf-8"));
  const [cells, dates] = record.shapes.mask;
  const x = new Float32Array((await readFile(path.join(FIXTURES, `${name}.x.bin`))).buffer.slice(0));
  const mask = new Uint8Array(await readFile(path.join(FIXTURES, `${name}.mask.bin`)));
  return { record, input: { x, mask, days: Float32Array.from(record.days), coverage: record.cells.coverage, cells, dates } };
}

function largestDifference(a, b) {
  const flat = (v) => (typeof v === "number" ? [v] : Array.from(v).flatMap(flat));
  const fa = flat(a), fb = flat(b);
  assert.equal(fa.length, fb.length);
  return Math.max(...fa.map((v, i) => Math.abs(v - fb[i])));
}

const names = (await readdir(FIXTURES)).filter((f) => f.endsWith(".json")).map((f) => f.slice(0, -5)).sort();
const model = await loadModel(DATA, readAsResponse);
const worst = {};

for (const name of names) {
  test(`fixture ${name}`, async () => {
    const { record, input } = await loadFixture(name);
    const started = performance.now();
    const result = await model.predict(input);
    const seconds = (performance.now() - started) / 1000;
    const want = record.outputs;
    const differences = {
      members: largestDifference(result.members, want.members),
      uncorrected: largestDifference(result.uncorrected, want.uncorrected),
      corrected: largestDifference(result.shares, want.corrected),
      spread: largestDifference(result.spread, want.spread),
      dominant_head: largestDifference(result.dominantHead, want.dominant_head),
      purity_head: largestDifference(result.purityHead, want.purity_head),
      expected_error_pp: Math.abs(result.expectedErrorPp - want.expected_error_pp),
    };
    for (const [key, value] of Object.entries(differences)) worst[key] = Math.max(worst[key] ?? 0, value);
    console.log(`${name}: ${input.cells} cells x ${input.dates} dates, ${seconds.toFixed(2)} s, ` +
      Object.entries(differences).map(([k, v]) => `${k} ${v.toExponential(1)}`).join(", "));
    for (const key of ["members", "uncorrected", "corrected", "spread", "dominant_head", "purity_head"]) {
      assert.ok(differences[key] < 1e-5, `${key} differs by ${differences[key]}`);
    }
    assert.ok(differences.expected_error_pp < 0.01, `expected error differs by ${differences.expected_error_pp} pp`);
    assert.equal(result.confidence, want.expected_error_pp < 10 ? "high" : want.expected_error_pp < 20 ? "medium" : "low");
  });
}

test("largest differences over all fixtures", () => {
  console.log("largest:", Object.entries(worst).map(([k, v]) => `${k} ${v.toExponential(2)}`).join(", "));
});

test("masked entries of x do not matter, a stand without observations gives the priors", async () => {
  const { input } = await loadFixture("stand_11119229");
  const before = await model.predict(input);
  const x = Float32Array.from(input.x);
  for (let i = 0; i < input.mask.length; i++) if (!input.mask[i]) x.fill(NaN, i * 14, (i + 1) * 14);
  const after = await model.predict({ ...input, x });
  assert.deepEqual(after.shares, before.shares);
  const empty = await model.predict({ ...input, mask: new Uint8Array(input.mask.length) });
  assert.ok(largestDifference(empty.members[0], model.members[0].compositionPrior) === 0);
  assert.ok(Number.isFinite(empty.expectedErrorPp));
});

test("an empty date slot, an unobserved cell or another date order change nothing", async () => {
  const { input } = await loadFixture("stand_2174770");
  const { cells, dates } = input;
  const before = await model.predict(input);
  // one more date that no cell observed (day 200, NaN values) and one more cell with no observation
  const x = new Float32Array((cells + 1) * (dates + 1) * 14).fill(NaN);
  const mask = new Uint8Array((cells + 1) * (dates + 1));
  const order = Array.from({ length: dates }, (_, t) => dates - 1 - t);   // dates reversed
  for (let c = 0; c < cells; c++) {
    order.forEach((t, slot) => {
      mask[c * (dates + 1) + slot] = input.mask[c * dates + t];
      x.set(input.x.subarray((c * dates + t) * 14, (c * dates + t + 1) * 14), (c * (dates + 1) + slot) * 14);
    });
  }
  const days = Float32Array.from([...order.map((t) => input.days[t]), 200]);
  const coverage = [...input.coverage, 0.5];
  const after = await model.predict({ x, mask, days, coverage, cells: cells + 1, dates: dates + 1 });
  assert.ok(largestDifference(after.members, before.members) < 1e-6);
  assert.ok(Math.abs(after.expectedErrorPp - before.expectedErrorPp) < 1e-3);
});

test("inputs of the wrong size are refused", async () => {
  const { input } = await loadFixture("stand_2174770");
  await assert.rejects(model.predict({ ...input, dates: input.dates - 1 }), /do not match/);
});

test("erf against python's math.erf", () => {
  // [x, math.erf(x)] from python, across the branch points of the approximation
  const reference = [[0, 0.0], [1e-300, 1.1283791670955125e-300], [1e-10, 1.1283791670955125e-10], [1e-05, 1.1283791670579e-05],
    [0.1, 0.1124629160182849], [0.5, 0.5204998778130465], [0.84375, 0.7672256612323416], [0.84374, 0.7672201241832407],
    [0.9, 0.7969082124228322], [1.0, 0.8427007929497148], [1.25, 0.9229001282564582], [1.2499, 0.9228764731875319],
    [1.5, 0.9661051464753108], [2, 0.9953222650189527], [2.5, 0.999593047982555], [2.857142857142857, 0.9999466876886116],
    [2.86, 0.9999475988269556], [3, 0.9999779095030015], [4, 0.9999999845827421], [5, 0.9999999999984626], [5.9, 1.0],
    [6, 1.0], [6.5, 1.0], [10, 1.0], [27, 1.0]];
  for (const [x, want] of reference) {
    assert.ok(Math.abs(erf(x) - want) <= 2e-16 * Math.max(1, Math.abs(want)) || Math.abs(erf(x) - want) / Math.abs(want) < 1e-15, `erf(${x})`);
    assert.equal(erf(-x), -erf(x));
  }
  assert.equal(erf(Infinity), 1);
  assert.equal(erf(-Infinity), -1);
  assert.ok(Number.isNaN(erf(NaN)));
});

test("gelu, softplus, sigmoid and softmax on edge values", () => {
  assert.equal(gelu(0), 0);
  assert.equal(gelu(10), 10);
  assert.equal(gelu(-10), -0);
  assert.equal(gelu(1), Math.fround(0.8413447460685429));          // 0.5 (1 + erf(1 / sqrt 2))
  assert.equal(gelu(-1), Math.fround(-0.15865525393145707));
  assert.equal(gelu(-5), Math.fround(-1.4332578593959725e-06));     // -2.5 erfc(5 / sqrt 2): no cancellation in 1 + erf
  assert.equal(gelu(1e30), Math.fround(1e30));
  assert.equal(softplus(100), 100);
  assert.equal(softplus(-100), Math.log1p(Math.exp(-100)));
  assert.equal(softplus(0), Math.log(2));
  assert.equal(sigmoid(-1000), 0);
  assert.equal(sigmoid(1000), 1);
  const big = softmax([1000, 1000, -1000]);
  assert.deepEqual(Array.from(big), [0.5, 0.5, 0]);
  const sums = softmax([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]).reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sums - 1) < 1e-6);
});

test("the correction keeps a share at the floor and sums to one", () => {
  const shares = applyCorrection({ thresholds_pp: [2, 2, 2, 2, 2, 2, 2], power: 0.9 }, [1, 0, 0, 0, 0, 0, 0]);
  assert.ok(Math.abs(shares.reduce((a, b) => a + b, 0) - 1) < 1e-15);
  assert.ok(shares[0] > 0.9999 && shares[1] > 0);
});
