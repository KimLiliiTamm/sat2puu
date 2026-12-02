// checks of static_api.js against what demo/server.py answers (through test/server_answers.py):
// the stored results from dist/data/, the error texts, the drawn-area limits, and the register
// asked live (a few WFS requests, by both sides). needs dist/data/ (build_site.py).
//     node --test demo/web/test/static_api.test.mjs

import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import proj4 from "proj4";

globalThis.proj4 = proj4; // in the browser vendor/proj4.js puts it there
const { handle, useDataFetch, internals } = await import("../static_api.js");

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const DATA = `${ROOT}dist/data/`;
if (!existsSync(`${DATA}meta.json`)) throw new Error("dist/data/ is missing: run .venv/bin/python -m demo.web.build_site");
useDataFetch(async (name) => {
  try {
    return new Response(await readFile(DATA + name));
  } catch (error) {
    return new Response("", { status: 404 });
  }
});

function server(cases) {
  // [status, body] per case, from the server's own code
  const out = execFileSync(`${ROOT}.venv/bin/python`, ["-m", "demo.web.test.server_answers"], { cwd: ROOT, input: JSON.stringify(cases), maxBuffer: 1 << 28 });
  return JSON.parse(out);
}

async function site(path, query = {}) {
  const answer = await handle({ method: "GET", path, query: new URLSearchParams(query), body: null, signal: null });
  return [answer.status, answer.body];
}

function close(actual, expected, tolerance, what) {
  // numbers, or nested lists of numbers, within tolerance
  if (Array.isArray(expected)) {
    assert.equal(actual.length, expected.length, `${what}: length`);
    expected.forEach((value, k) => close(actual[k], value, tolerance, `${what}[${k}]`));
    return;
  }
  assert.ok(Math.abs(actual - expected) <= tolerance, `${what}: ${actual} vs ${expected}`);
}

const publicRole = (role) => (role === "protected" ? "not used" : role);
// a register stand's role on the site: only the stands with a stored result have one (the roster is not shipped)
const siteRoleFits = (site, server) => (["test", "validation", "calibration"].includes(server) ? site === server : site === null || site === "not used");

test("meta and overview: the server's answers (plus the site's sets)", async () => {
  const [[, meta], [, overview]] = server([["get", "/api/meta", {}], ["get", "/api/overview", { set: "young" }]]);
  const [, siteMeta] = await site("meta");
  const { sets, ...rest } = siteMeta;
  assert.deepEqual(rest, meta);
  assert.deepEqual(sets.map((s) => s.name), ["test", "validation", "calibration", "young"]);
  assert.deepEqual((await site("overview", { set: "young" }))[1], overview);
});

test("scored: the squares of two viewports give the store's features in the store's stable order", async () => {
  const views = [
    { bbox: "26.65,58.33,26.8,58.41", sets: "test,validation", limit: "3000" }, // Tartu, all
    { bbox: "24.95,58.45,25.7,58.85", sets: "young,test,calibration,validation", limit: "700" }, // zoom 11 in Järva, cut
  ];
  const expected = server(views.map((view) => ["get", "/api/scored", view]));
  for (const [k, view] of views.entries()) {
    const [status, answer] = await site("scored", view);
    const [, want] = expected[k];
    assert.equal(status, 200);
    assert.equal(answer.matched, want.matched, `matched, view ${k}`);
    assert.equal(answer.truncated, want.truncated);
    assert.deepEqual(answer.features.map((f) => `${f.properties.stand_id}/${f.properties.set}`), want.features.map((f) => `${f.properties.stand_id}/${f.properties.set}`));
    answer.features.forEach((feature, i) => {
      const [p, q] = [feature.properties, want.features[i].properties];
      for (const name of ["dominant_register", "dominant_predicted", "cells", "stage", "confidence"]) assert.equal(p[name], q[name], `${name} of ${p.stand_id}`);
      close(p.error_pp, q.error_pp, 1e-4, "error_pp");
      close(p.expected_error_pp, q.expected_error_pp, 1e-4, "expected_error_pp");
      close(feature.geometry.coordinates, want.features[i].geometry.coordinates, 1.5e-7, `geometry of ${p.stand_id}`);
    });
    console.log(`view ${k}: ${answer.features.length} of ${answer.matched} features, the same as the store's`);
  }
});

test("scored/<id>: the index lookup and the record equal the server's", async () => {
  const index = JSON.parse(await readFile(`${DATA}index.json`, "utf8"));
  const ids = new Uint32Array((await readFile(`${DATA}index.bin`)).buffer.slice(0, 4 * index.count));
  const picked = [ids[0], ids[ids.length - 1], ids[Math.floor(ids.length / 2)], 2174770, 11119229, 11977120, 11637708, 1];
  const expected = server(picked.map((id) => ["get", `/api/scored/${id}`, {}]));
  for (const [k, id] of picked.entries()) {
    const [status, record] = await site(`scored/${id}`);
    const [wantStatus, want] = expected[k];
    assert.equal(status, wantStatus, `status of ${id}`);
    if (status !== 200) {
      assert.deepEqual(record, want);
      continue;
    }
    for (const name of ["stand_id", "sets", "species", "dominant_register", "dominant_predicted", "cells", "usable_dates", "stage", "inventory_date",
      "county", "tile", "square", "stage_name", "confidence", "in_scope", "scope_reasons"]) assert.deepEqual(record[name], want[name], `${name} of ${id}`);
    assert.equal(record.role, publicRole(want.role));
    assert.equal(record.badge, want.badge);
    for (const name of ["register_shares", "corrected", "members"]) close(record[name], want[name], 1e-6, name);
    for (const name of ["error_pp", "expected_error_pp", "area_ha"]) close(record[name], want[name], 1e-4, name);
    close(record.uncorrected, want.uncorrected, 1e-5, "uncorrected");
    close(record.error_uncorrected_pp, want.error_uncorrected_pp, 1e-3, "error_uncorrected_pp");
    close(record.spread, want.spread, 1e-5, "spread");
    for (const [name, serverName] of [["thesis", "liis"], ["own", "own"]]) { // the site calls the thesis baseline "thesis"
      close(record.baselines[name].corrected, want.baselines[serverName].corrected, 1e-6, name);
      close(record.baselines[name].error_pp, want.baselines[serverName].error_pp, 1e-4, name);
    }
    close([record.lon, record.lat], [want.lon, want.lat], 1e-5, "point inside");
    close(record.bbox, want.bbox, 1.5e-7, "bbox");
    close(record.geometry.coordinates, want.geometry.coordinates, 1.5e-7, "geometry");
    assert.equal(record.peers.species, want.peers.species);
    assert.equal(record.peers.stands, want.peers.stands);
    close(record.peers.typical_error_pp, want.peers.typical_error_pp, 1e-6, "typical error");
    // error_pp has 4 decimals in the square files; near 0 the test stands pile up (confident pure stands
    // sit at about 0.003 pp), so that rounding alone moves the rank there by a few percent
    const allowed = want.error_pp < 0.01 ? 10 : 1;
    close(record.peers.better_than_percent, want.peers.better_than_percent, allowed, `better than, stand ${id}`);
    if (record.peers.better_than_percent !== want.peers.better_than_percent) {
      console.log(`stand ${id} (error ${want.error_pp.toFixed(6)} pp): better than ${record.peers.better_than_percent} % on the site, ${want.peers.better_than_percent} % on the server`);
    }
  }
  console.log(`${picked.length} ids looked up (first, last, middle of ${ids.length.toLocaleString("en")}, four fixtures, one unknown): equal`);
});

test("find and random: scored stands", async () => {
  const [[, want]] = server([["get", "/api/find", { id: "11119229" }]]);
  const [, found] = await site("find", { id: "11119229" });
  assert.equal(found.source, "scored");
  close([found.lon, found.lat], [want.lon, want.lat], 1e-5, "find point");
  close(found.bbox, want.bbox, 1.5e-7, "find bbox");
  const [status, random] = await site("scored/random", { set: "young", min_cells: "20" });
  assert.equal(status, 200);
  const [, record] = await site(`scored/${random.stand_id}`);
  assert.ok(record.sets.includes("young") && record.cells >= 20);
});

test("errors: the same status and text as the server", async () => {
  const cases = [
    ["scored", {}], ["scored", { bbox: "1,2,3" }], ["scored", { bbox: "inf,0,1,1" }], ["scored", { bbox: "2,0,1,1" }],
    ["scored", { bbox: "24,58,25,59", limit: "0" }], ["scored", { bbox: "24,58,25,59", limit: "abc" }],
    ["scored/abc", {}], ["scored/0", {}], ["scored/99999999999999999999", {}], ["scored/random", { min_cells: "500" }],
    ["find", {}], ["register", { bbox: "24,58,25,59" }], ["register/stand", { lon: "30", lat: "50" }],
    ["register/stand", { lon: "x", lat: "58" }], ["jobs/abc", {}], ["jobs/abc/pixels", {}], ["nothing", {}],
  ];
  const expected = server(cases.map(([path, query]) => ["get", `/api/${path}`, query]));
  for (const [k, [path, query]] of cases.entries()) assert.deepEqual(await site(path, query), expected[k], `${path} ${JSON.stringify(query)}`);
  const post = await handle({ method: "POST", path: "predict", query: new URLSearchParams(), body: "{bad", signal: null });
  assert.deepEqual([post.status, post.body], [400, { error: "the request body is not valid JSON" }]);
  console.log(`${cases.length} bad requests: the same answers`);
});

test("drawn areas: the server's limits and its area in the UTM zone", () => {
  const box = (west, south, east, north) => ({ type: "Polygon", coordinates: [[[west, south], [east, south], [east, north], [west, north], [west, south]]] });
  const many = { type: "Polygon", coordinates: [Array.from({ length: 2001 }, (_, k) => [25 + 0.001 * Math.cos(k / 318.47), 58 + 0.001 * Math.sin(k / 318.47)])] };
  many.coordinates[0].push(many.coordinates[0][0]);
  const cases = [
    box(26.7, 58.3, 26.71, 58.305), // 32 ha in Estonia
    box(8.198, 48.549, 8.202, 48.551), // Germany
    box(-70.01, -33.01, -70, -33), // Chile, south of the equator
    { type: "MultiPolygon", coordinates: [box(26.7, 58.3, 26.701, 58.301).coordinates, box(26.71, 58.3, 26.711, 58.301).coordinates] },
    box(26, 58, 26.05, 58.03), // too large
    box(26, 58, 26.1, 58.0004), // too long
    box(179.9, 10, 180, 10.01), box(-179, 10, 179, 10.001), box(10, 85, 10.01, 85.01),
    { type: "Polygon", coordinates: [[[26, 58], [26.01, 58], [26, 58]]] }, { type: "Polygon", coordinates: [[[26, 58], [26.01, 58]]] },
    { type: "Polygon", coordinates: [[[26.7, 58.3], [26.71, 58.3], [26.71, 58.305], [26.7, 58.305]]] }, // not closed: shapely closes it
    { type: "Point", coordinates: [26, 58] }, many,
    { type: "Polygon", coordinates: [] },
  ];
  const expected = server(cases.map((geometry) => ["drawn", geometry]));
  cases.forEach((geometry, k) => {
    let answer;
    try {
      answer = [200, internals.drawnPolygon(geometry).hectares];
    } catch (error) {
      answer = [error.status, { error: error.message }];
    }
    if (expected[k][0] === 200) {
      assert.equal(answer[0], 200, `case ${k}: ${JSON.stringify(answer)}`);
      close(answer[1], expected[k][1], 1e-6 * expected[k][1], `hectares of case ${k}`);
    } else {
      assert.deepEqual(answer, expected[k], `case ${k}`);
    }
  });
  console.log(`${cases.length} drawn areas: accepted and refused as the server does, areas within 1e-6 relative`);
});

test("peers: the quantile estimate within one percent of the server's count", () => {
  const cases = [];
  for (const shares of [[1, 0, 0, 0, 0, 0, 0], [0.5, 0.5, 0, 0, 0, 0, 0], [0.4, 0.3, 0.3, 0, 0, 0, 0], [0.3, 0.3, 0.2, 0.2, 0, 0, 0], [0.2, 0.2, 0.2, 0.2, 0.1, 0.1, 0]]) {
    for (const error of [0, 0.5, 3.2, 9.9, 15, 27.5, 60, 99]) cases.push([shares, error]);
  }
  const expected = server(cases.map(([shares, error]) => ["peers", shares, error]));
  return Promise.all(cases.map(async ([shares, error], k) => {
    const ours = await internals.peers(shares, error);
    const want = expected[k][1];
    assert.equal(ours.species, want.species);
    assert.equal(ours.stands, want.stands);
    assert.ok(Math.abs(ours.better_than_percent - want.better_than_percent) <= 1, `${JSON.stringify(ours)} vs ${JSON.stringify(want)}`);
  }));
});

test("register, live: three stands by id, one by point, and a map box, as the server builds them", async () => {
  // a test stand, a stand whose first-layer rows are doubled (sum 200), a young one with the same
  const ids = ["2174770", "11979657", "11979728"];
  const point = { lon: "24.813967", lat: "59.554802" }; // inside 2174770
  const box = { bbox: "26.7,58.3,26.72,58.31" };
  const cases = [...ids.map((id) => ["get", "/api/register/stand", { id }]), ["get", "/api/register/stand", point], ["get", "/api/register", box]];
  const expected = server(cases);
  const answers = [...await Promise.all(ids.map((id) => site("register/stand", { id }))), await site("register/stand", point), await site("register", box)];
  for (let k = 0; k < 4; k++) {
    const [status, record] = answers[k];
    const [wantStatus, want] = expected[k];
    assert.equal(status, wantStatus);
    for (const name of ["properties", "elements", "shares", "first_layer_sum", "layer_names", "stage", "notes", "stage_name", "in_scope", "scope_reasons"]) {
      assert.deepEqual(record[name], want[name], `${name} of case ${k}`);
    }
    // the site also gives English names to the register's minor species, which the server leaves null
    assert.deepEqual(Object.keys(record.species_names), Object.keys(want.species_names));
    for (const [code, names] of Object.entries(want.species_names)) {
      assert.equal(record.species_names[code].et, names.et);
      if (names.en !== null) assert.equal(record.species_names[code].en, names.en);
    }
    assert.ok(siteRoleFits(record.role, want.role), `role ${record.role} of case ${k} (server ${want.role})`);
    assert.equal(record.geometry.type, want.geometry.type);
    // make_valid(method="structure") may start a ring at another vertex: compare each ring's vertices in sorted order
    const sortedRings = (geometry) => (geometry.type === "Polygon" ? [geometry.coordinates] : geometry.coordinates)
      .flat().map((ring) => ring.slice(1).sort((a, b) => a[0] - b[0] || a[1] - b[1]));
    close(sortedRings(record.geometry), sortedRings(want.geometry), 1e-9, "geometry");
    assert.ok(Math.abs(record.area_ha - want.area_ha) <= 1e-9 * want.area_ha, `area ${record.area_ha} vs ${want.area_ha}`);
    console.log(`register stand ${want.properties.id}: ${record.area_ha.toFixed(6)} ha (server ${want.area_ha.toFixed(6)}), shares and scope equal: ${want.in_scope ? "in scope" : want.scope_reasons.join("; ")}`);
  }
  const [status, collection] = answers[4];
  const [, want] = expected[4];
  assert.equal(status, 200);
  assert.equal(collection.numberMatched, want.numberMatched);
  const without = (properties) => ({ ...properties, role: undefined });
  assert.deepEqual(collection.features.map((f) => without(f.properties)), want.features.map((f) => without(f.properties)));
  collection.features.forEach((f, k) => assert.ok(siteRoleFits(f.properties.role, want.features[k].properties.role), `role of feature ${k}`));
  console.log(`register box: ${collection.numberReturned} stands with their roles, the same as the server's`);
});

test("find, live: a register stand that is not scored", async () => {
  const id = "1736340"; // in the register, not in the site's data
  assert.equal((await site(`scored/${id}`))[0], 404);
  const [[wantStatus, want]] = server([["get", "/api/find", { id }]]);
  const [status, found] = await site("find", { id });
  assert.equal(status, wantStatus);
  if (status !== 200) return; // the stand left the register since the dataset was made
  assert.equal(found.source, "register");
  close(found.bbox, want.bbox, 1e-6, "bbox");
  const [w, s, e, n] = found.bbox;
  assert.ok(found.lon > w && found.lon < e && found.lat > s && found.lat < n);
  console.log(`find ${id}: from the register, bbox equal, point inside (server ${want.lon}, ${want.lat}; site ${found.lon}, ${found.lat})`);
});

test("register lookup with a signal still works where AbortSignal.any is missing", async () => {
  const any = AbortSignal.any;
  delete AbortSignal.any;
  try {
    const answer = await handle({ method: "GET", path: "register/stand", query: new URLSearchParams({ id: "1736340" }), body: null, signal: new AbortController().signal });
    assert.equal(answer.status, 200);
  } finally {
    AbortSignal.any = any;
  }
});

test("a run that is stopped ends as stopped, also while it waits in the queue", async () => {
  const post = (path, body) => handle({ method: "POST", path, query: new URLSearchParams(), body: JSON.stringify(body), signal: null });
  const first = (await post("predict", { stand_id: 1736340 })).body.job_id;
  const second = (await post("predict", { stand_id: 1736330 })).body.job_id;
  assert.equal((await post(`jobs/${second}/stop`)).status, 200); // waits behind the first
  assert.equal((await post(`jobs/${first}/stop`)).status, 200);
  for (const id of [first, second]) {
    let job;
    for (let k = 0; k < 100 && (job = (await site(`jobs/${id}`))[1]).status === "running"; k++) await new Promise((resolve) => setTimeout(resolve, 100));
    assert.deepEqual([job.status, job.error], ["error", "stopped"]);
  }
  assert.equal((await post("jobs/nothing/stop")).status, 404);
});

test("a stand without a stored result has no role, a scored one has", async () => {
  assert.equal(await internals.roleOf(1736340), null);
  const [, stand] = await site("scored/2174770");
  assert.equal(await internals.roleOf(2174770), stand.role);
});
