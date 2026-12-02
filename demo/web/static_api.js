// the demo's api in the browser: answers the page's api/... requests with the same JSON, status codes
// and error texts as demo/server.py (shapes in demo/API.md), from the static data files under data/
// (written by build_site.py), the forest register's WFS asked directly, and live runs of
// pipeline.js and model.js in the page. boot.js hands every api/ request to handle().
// needs proj4 as a global (vendor/proj4.js, loaded by index.html before boot.js).

const DATA_URL = new URL("data/", import.meta.url);
const WFS = "https://gsavalik.envir.ee/geoserver/metsaregister/wfs";

const SPECIES = ["MA", "KS", "KU", "LV", "LM", "HB", "OTHER"];
const BADGES = { test: "test stand", validation: "validation stand", calibration: "calibration stand", "not used": "not used" };
const USED_ROLES = ["test", "validation", "calibration"];
const CONFIDENCE_HIGH_BELOW = 10; // expected error in pp
const CONFIDENCE_MEDIUM_BELOW = 20;
const ESTONIA = [21.5, 57.3, 28.5, 60.0]; // west, south, east, north: the box the register lookup accepts
const SQUARE_M = 5000;
const MAX_VERTICES = 2000;
const MAX_HECTARES = 400;
const MAX_SPAN_M = 5000;
const MAX_REGISTER_KM2 = 25;
const REGISTER_LIMIT = 5000;
const MAX_BODY_BYTES = 2000000;
const MAX_CELLS = 128;
const KEEP_JOBS = 200;
const KEEP_PIXELS = 20; // finished runs whose pictures stay in memory
const RES = 20; // metres, the cell grid

// the register (demo/register.py)
const MAP_TIMEOUT = 15; // seconds, the bbox query behind the map
const TIMEOUT = 20; // seconds, everything else
const SPECIES_EN = { MA: "pine", KS: "birch", KU: "spruce", LV: "grey alder", LM: "black alder", HB: "aspen", OTHER: "other",
  // the register's other species, which the model counts as "other"
  NU: "fir", LH: "larch", SD: "Siberian pine", TS: "Douglas fir", TA: "oak", SA: "ash", VA: "maple", JA: "elm", KP: "white elm",
  PN: "lime", PP: "poplar", RE: "goat willow", PA: "willow", TM: "bird cherry", PI: "rowan", SP: "hazel", PK: "alder buckthorn",
  KD: "juniper", JP: "yew", TO: "other conifers", TL: "other broadleaves", TP: "other shrubs" };
const MAP_FIELDS = ["id", "invent_kp", "pindala", "arengukl_kood", "peapuuliik_kood", "keskm_vanus"];
const MIN_AREA_HA = 0.25;
const LATER_STAGES = ["L", "K", "V", "Y"];
const FIRST_INVENTORY = "2022-01-01";
const LAST_INVENTORY = "2025-12-31";
const STAGE_NAMES = { A: "clearing", S: "regenerating", N: "young", L: "pole", K: "middle-aged", V: "maturing", Y: "mature" };
const STAGE_SCOPE = { L: "later stage: the model was trained and tested on these", K: "later stage: the model was trained and tested on these",
  V: "later stage: the model was trained and tested on these", Y: "later stage: the model was trained and tested on these",
  N: "young stand: left out of the model's training" };

const SCL_NAMES = { 0: "no data", 1: "saturated or defective", 2: "dark area", 3: "cloud shadow", 4: "vegetation",
  5: "not vegetated", 6: "water", 7: "unclassified", 8: "cloud medium probability",
  9: "cloud high probability", 10: "thin cirrus", 11: "snow or ice" };
const BAND_NAMES = ["Blue", "Green", "Red", "Near infrared", "Red edge 1", "Red edge 2", "Red edge 3", "Narrow NIR", "SWIR 1", "SWIR 2"];

// pipeline errors in plain words; the page shows them after "Could not run the model:"
const PLAIN_ERRORS = [["no Sentinel-2 tile covers", "Sentinel-2 takes no pictures of this place (open sea or the polar regions)"],
  ["no Sentinel-2 tile contains", "the area lies across two satellite tiles; draw it a little smaller or move it"],
  ["the polygon covers no 20 m cell", "the area is too small for the model; draw a larger one"],
  ["no scene of the season has a clear cell", "no clear satellite picture of this area in 2025"],
  ["no valid observation", "no usable satellite data over this area in 2025"],
  ["the catalogue has no usable scenes", "no satellite pictures of this area in 2025"]];

// ---------------------------------------------------------------- errors

class ApiError extends Error {
  // an error the client caused: status code, readable text, extra fields
  constructor(status, message, extra = {}) {
    super(message);
    this.status = status;
    this.extra = extra;
  }
}

class RegisterError extends Error {} // the register could not be reached or refused the query

// ---------------------------------------------------------------- the entry point

// {method, path ("scored/123"), query (URLSearchParams), body (text or null), signal} -> {status, body}
export async function handle({ method, path, query, body, signal }) {
  const full = `/api/${path}`;
  try {
    if (method === "POST") {
      if (path === "predict") return { status: 200, body: postPredict(body) };
      if (path.startsWith("jobs/") && path.endsWith("/stop")) return { status: 200, body: stopJob(path.slice("jobs/".length, -"/stop".length)) };
      throw new ApiError(404, `no endpoint ${full}`);
    }
    return { status: 200, body: await routeGet(path, full, query, signal) };
  } catch (error) {
    if (error instanceof ApiError) return { status: error.status, body: { error: error.message, ...error.extra } };
    if (error instanceof RegisterError) return { status: 502, body: { error: error.message } };
    if (error && error.name === "AbortError") throw error; // the page gave up on this request
    console.error(error);
    return { status: 500, body: { error: `internal error: ${error.name}: ${error.message}` } };
  }
}

async function routeGet(path, full, query, signal) {
  if (path === "meta") return getMeta();
  if (path === "scored") return getScored(query);
  if (path === "scored/random") return getScoredRandom(query);
  if (path.startsWith("scored/")) return getScoredStand(parseStandId(path.slice("scored/".length)));
  if (path === "overview") return getOverview(query);
  if (path === "find") return getFind(query, signal);
  if (path === "register") return getRegister(query, signal);
  if (path === "register/stand") return getRegisterStand(query, signal);
  if (path.startsWith("jobs/") && path.endsWith("/pixels")) return getPixels(path.slice("jobs/".length, -"/pixels".length));
  if (path.startsWith("jobs/")) return getJob(path.slice("jobs/".length));
  throw new ApiError(404, `no endpoint ${full}`);
}

// ---------------------------------------------------------------- data files

// fetch of a file under data/ by its name; node tests replace it with one that reads from disk
let dataFetch = (name) => fetch(new URL(name, DATA_URL));
export function useDataFetch(fetchByName) {
  dataFetch = fetchByName;
  loaded.clear();
}

const loaded = new Map(); // name -> promise of its content, so every file is fetched once

function dataFile(name, kind) {
  if (!loaded.has(name)) {
    const promise = dataFetch(name).then((response) => {
      if (!response.ok) throw new Error(`could not load ${name} (HTTP ${response.status})`);
      return kind === "json" ? response.json() : response.arrayBuffer();
    });
    promise.catch(() => loaded.delete(name)); // a failed load is tried again next time
    loaded.set(name, promise);
  }
  return loaded.get(name);
}

const meta = () => dataFile("meta.json", "json");

async function publicSets() {
  return (await meta()).sets.map((set) => set.name);
}

let squareSet = null; // "x,y" of the 5 km squares that hold scored stands
async function occupiedSquares() {
  if (!squareSet) squareSet = new Set((await meta()).squares.map(([x, y]) => `${x},${y}`));
  return squareSet;
}

// a binary file of column blocks described by its json: {count, fields: [{name, type, offset (bytes)}]}
const ARRAYS = { uint32: Uint32Array, int16: Int16Array, uint8: Uint8Array, float32: Float32Array };

async function columns(name) {
  const [layout, buffer] = await Promise.all([dataFile(`${name}.json`, "json"), dataFile(`${name}.bin`, "bytes")]);
  const out = { layout, count: layout.count };
  for (const field of layout.fields) out[field.name] = new ARRAYS[field.type](buffer, field.offset, layout.count);
  return out;
}

let indexPromise = null;
const scoredIndex = () => (indexPromise = indexPromise || columns("index").catch((error) => { indexPromise = null; throw error; }));

function search(ids, id) {
  // position of id in the sorted ids, or -1
  let low = 0;
  let high = ids.length - 1;
  while (low <= high) {
    const middle = (low + high) >> 1;
    if (ids[middle] === id) return middle;
    if (ids[middle] < id) low = middle + 1;
    else high = middle - 1;
  }
  return -1;
}

const SET_ROLES = { test: "test", validation: "validation", calibration: "calibration", young: "not used" };

async function roleOf(id) {
  // the stand's role in the final run, known only for the stands the site has results for (else null)
  const index = await scoredIndex();
  const k = search(index.id, id);
  if (k < 0) return null;
  const bits = index.layout.set_bits;
  return SET_ROLES[Object.keys(bits).find((name) => index.sets[k] & bits[name])];
}

async function scoredStand(id) {
  // {stand, at (row in the index), index} of a scored stand, or null
  const index = await scoredIndex();
  const at = search(index.id, id);
  if (at < 0) return null;
  const stands = await squareStands(index.square_x[at], index.square_y[at]);
  return { stand: stands.find((s) => s.id === id), at, index };
}

const squareStands = (x, y) => dataFile(`squares/${x}_${y}.json`, "json");

// ---------------------------------------------------------------- projections

const EPSG_3301 = "+proj=lcc +lat_1=59.33333333333334 +lat_2=58 +lat_0=57.51755393055556 +lon_0=24 +x_0=500000 +y_0=6375000 +ellps=GRS80 +towgs84=0,0,0,0,0,0,0 +units=m +no_defs";

function projection(epsg) {
  // proj4 definition of 3301 or a WGS84 UTM zone (326xx north, 327xx south)
  if (epsg === 3301) return EPSG_3301;
  if (epsg === 4326) return "+proj=longlat +datum=WGS84 +no_defs";
  if ((epsg > 32600 && epsg <= 32660) || (epsg > 32700 && epsg <= 32760)) {
    return `+proj=utm +zone=${epsg % 100}${epsg > 32700 ? " +south" : ""} +datum=WGS84 +units=m +no_defs`;
  }
  throw new Error(`no projection for EPSG:${epsg}`);
}

function transformer(from, to) {
  // [x, y] -> [x, y]; proj4 is asked on first use, so this module loads before it
  let converter = null;
  return (point) => {
    converter = converter || globalThis.proj4(projection(from), projection(to));
    return converter.forward([point[0], point[1]]);
  };
}

const to3301 = transformer(4326, 3301);
const from3301 = transformer(3301, 4326);

function moveParts(parts, move, digits) {
  // every vertex of [part][ring][point] moved, rounded to digits when given
  const round = digits === undefined ? (v) => v : (v) => roundTo(v, digits);
  return parts.map((part) => part.map((ring) => ring.map((point) => move(point).map(round))));
}

// ---------------------------------------------------------------- geometry (parts -> rings -> [x, y])

function partsOf(geometry) {
  return geometry.type === "Polygon" ? [geometry.coordinates] : geometry.coordinates;
}

function geojsonOf(parts) {
  return parts.length === 1 ? { type: "Polygon", coordinates: parts[0] } : { type: "MultiPolygon", coordinates: parts };
}

function ringArea(ring) {
  // shoelace, signed
  let sum = 0;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) sum += (ring[j][0] - ring[i][0]) * (ring[j][1] + ring[i][1]);
  return sum / 2;
}

function area(parts) {
  // exteriors minus holes, as shapely's area of a valid polygon
  let total = 0;
  for (const [exterior, ...holes] of parts) {
    total += Math.abs(ringArea(exterior));
    for (const hole of holes) total -= Math.abs(ringArea(hole));
  }
  return total;
}

function centroid(parts) {
  // area-weighted centroid, holes subtracted
  let sumArea = 0;
  let sumX = 0;
  let sumY = 0;
  for (const part of parts) {
    part.forEach((ring, k) => {
      let a = 0;
      let cx = 0;
      let cy = 0;
      for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
        const cross = ring[j][0] * ring[i][1] - ring[i][0] * ring[j][1];
        a += cross;
        cx += (ring[j][0] + ring[i][0]) * cross;
        cy += (ring[j][1] + ring[i][1]) * cross;
      }
      if (a === 0) return;
      const sign = (k === 0 ? 1 : -1) * Math.sign(a);
      sumArea += (sign * a) / 2;
      sumX += (sign * cx) / 6;
      sumY += (sign * cy) / 6;
    });
  }
  if (sumArea === 0) {
    // no area: the mean of the vertices
    const points = parts.flat(2);
    return [points.reduce((s, p) => s + p[0], 0) / points.length, points.reduce((s, p) => s + p[1], 0) / points.length];
  }
  return [sumX / sumArea, sumY / sumArea];
}

function bounds(parts) {
  let west = Infinity;
  let south = Infinity;
  let east = -Infinity;
  let north = -Infinity;
  for (const part of parts) for (const ring of part) for (const [x, y] of ring) {
    west = Math.min(west, x);
    south = Math.min(south, y);
    east = Math.max(east, x);
    north = Math.max(north, y);
  }
  return [west, south, east, north];
}

function pointInside(parts) {
  // a point inside the polygon as GEOS's interior point does it: a horizontal line through the middle
  // that misses every vertex, and the middle of its widest stretch inside
  let best = null;
  for (const part of parts) {
    const ys = part[0].map((p) => p[1]);
    const middle = (Math.min(...ys) + Math.max(...ys)) / 2;
    let above = Math.max(...ys);
    let below = Math.min(...ys);
    for (const ring of part) for (const [, y] of ring) {
      if (y > middle && y < above) above = y;
      if (y <= middle && y > below) below = y;
    }
    const scan = (above + below) / 2;
    const crossings = [];
    for (const ring of part) {
      for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
        const [x1, y1] = ring[j];
        const [x2, y2] = ring[i];
        if (y1 > scan !== y2 > scan) crossings.push(x1 + ((scan - y1) * (x2 - x1)) / (y2 - y1));
      }
    }
    crossings.sort((a, b) => a - b);
    for (let k = 0; k + 1 < crossings.length; k += 2) {
      const width = crossings[k + 1] - crossings[k];
      if (!best || width > best.width) best = { width, point: [(crossings[k] + crossings[k + 1]) / 2, scan] };
    }
  }
  return best ? best.point : centroid(parts);
}

function location(parts) {
  // lon, lat of a point inside a WGS84 polygon, and its bounding box (server.location)
  const [lon, lat] = pointInside(parts);
  return { lon: roundTo(lon, 6), lat: roundTo(lat, 6), bbox: bounds(parts).map((v) => roundTo(v, 6)) };
}

// ---------------------------------------------------------------- small helpers

function roundTo(value, digits) {
  const factor = 10 ** digits;
  return Math.round(value * factor) / factor;
}

function roundHalfEven(value) {
  // python's round() to an integer
  const floor = Math.floor(value);
  const rest = value - floor;
  if (rest > 0.5) return floor + 1;
  if (rest < 0.5) return floor;
  return floor % 2 === 0 ? floor : floor + 1;
}

function one(query, name, fallback) {
  // the first value of a parameter; parse_qs drops empty values, so an empty one counts as missing
  const value = query.get(name);
  if (value === null || value === "") {
    if (fallback === undefined) throw new ApiError(400, `parameter ${name} is missing`);
    return fallback;
  }
  return value;
}

function parseInteger(text, name, low, high) {
  // python int(): digits with an optional sign and surrounding spaces; low and high are BigInts
  const trimmed = String(text).trim();
  if (!/^[+-]?\d+$/.test(trimmed)) throw new ApiError(400, `${name} must be an integer`);
  const value = BigInt(trimmed.replace(/^\+/, ""));
  if (value < low || value > high) throw new ApiError(400, `${name} must be between ${low} and ${high}`);
  return Number(value);
}

function parseStandId(text) {
  return parseInteger(text, "stand id", 1n, 2n ** 62n);
}

function pythonFloat(text) {
  // python float(): a decimal number, inf or nan, with surrounding spaces; null when it is none of these
  const trimmed = String(text).trim();
  if (/^[+-]?(inf|infinity)$/i.test(trimmed)) return trimmed.startsWith("-") ? -Infinity : Infinity;
  if (/^[+-]?nan$/i.test(trimmed)) return NaN;
  if (/^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(trimmed)) return Number(trimmed);
  return null;
}

function parseBbox(text) {
  // west,south,east,north in degrees
  const values = String(text).split(",").map(pythonFloat);
  if (values.length !== 4 || values.includes(null)) throw new ApiError(400, "bbox must be four numbers: west,south,east,north");
  const [west, south, east, north] = values;
  if (!values.every(Number.isFinite) || !(west < east && south < north) || !(-180 <= west && east <= 180 && -90 <= south && north <= 90)) {
    throw new ApiError(400, "bbox must be west,south,east,north in degrees with west < east and south < north");
  }
  return values;
}

async function parseSet(text) {
  const sets = await publicSets();
  if (!sets.includes(text)) throw new ApiError(400, `unknown set '${text}'; sets are ${sets.join(", ")}`);
  return text;
}

function bboxKm2(west, south, east, north) {
  const middle = (((south + north) / 2) * Math.PI) / 180;
  return (east - west) * 111.32 * Math.cos(middle) * (north - south) * 110.57;
}

function inEstonia(lon, lat) {
  const [west, south, east, north] = ESTONIA;
  return west <= lon && lon <= east && south <= lat && lat <= north;
}

function confidence(expectedErrorPp) {
  if (expectedErrorPp < CONFIDENCE_HIGH_BELOW) return "high";
  if (expectedErrorPp < CONFIDENCE_MEDIUM_BELOW) return "medium";
  return "low";
}

function shareError(shares, label) {
  // half the summed absolute difference, in percentage points
  let sum = 0;
  for (let k = 0; k < 7; k++) sum += Math.abs(shares[k] - label[k]);
  return 50 * sum;
}

function applyCorrection(correction, shares) {
  // sat2puu.calibration.apply_correction for one stand
  const kept = shares.map((share, k) => Math.max(share - correction.thresholds_pp[k] / 100, 1e-6));
  const total = kept.reduce((a, b) => a + b, 0);
  const powered = kept.map((v) => (v / total) ** correction.power);
  const sum = powered.reduce((a, b) => a + b, 0);
  return powered.map((v) => v / sum);
}

async function correction() {
  return (await dataFile("model/model.json", "json")).correction;
}

async function peers(labelShares, errorPp) {
  // how this stand's error compares with the test stands of as many species (server.peers), from the
  // 1,001 quantiles of peers.json: the share of stands with a larger error by linear interpolation
  const count = Math.min(labelShares.filter((share) => share >= 0.05).length, 5);
  const group = (await dataFile("peers.json", "json")).species_counts[String(count)];
  if (!group || errorPp === null || errorPp === undefined) return null;
  const q = group.quantiles;
  let below; // share of stands with a smaller error (numpy.interp of the levels, 0 left, 1 right)
  if (errorPp < q[0]) below = 0;
  else if (errorPp >= q[q.length - 1]) below = 1;
  else {
    let j = 0;
    while (q[j + 1] <= errorPp) j += 1;
    below = (j + (errorPp - q[j]) / (q[j + 1] - q[j])) / (q.length - 1);
  }
  return { species: count, or_more: count === 5, stands: group.stands, better_than_percent: roundHalfEven(100 * (1 - below)), typical_error_pp: q[500] };
}

function stageName(code) {
  return STAGE_NAMES[code] || null;
}

function badge(role) {
  return BADGES[role] || null;
}

// ---------------------------------------------------------------- scored stands

const standShapes = new WeakMap(); // stand -> {parts (WGS84), bbox}

function standShape(stand) {
  // the stand's polygon in WGS84 (rounded to 1e-7 degrees, as the store keeps it; a MultiPolygon as the
  // dataset's are) and its bounding box
  if (!standShapes.has(stand)) {
    const parts = moveParts(stand.polygon, from3301, 7);
    standShapes.set(stand, { parts, geometry: { type: "MultiPolygon", coordinates: parts }, bbox: bounds(parts) });
  }
  return standShapes.get(stand);
}

function sampleOrder(id) {
  // (id * 2654435761) mod 2^32, the store's fixed hash: a cut at the limit is a stable, even sample
  return Math.imul(id, 2654435761 | 0) >>> 0;
}

async function squaresMeeting(west, south, east, north) {
  // the occupied 5 km squares whose stands can meet the box: the squares under the box's corners in
  // EPSG:3301, one more on every side (a stand reaches at most 3.3 km beyond its square)
  const corners = [[west, south], [east, south], [east, north], [west, north]].map(to3301);
  const xs = corners.map((c) => Math.floor(c[0] / SQUARE_M));
  const ys = corners.map((c) => Math.floor(c[1] / SQUARE_M));
  const [x0, x1, y0, y1] = [Math.min(...xs) - 1, Math.max(...xs) + 1, Math.min(...ys) - 1, Math.max(...ys) + 1];
  return (await meta()).squares.filter(([x, y]) => x >= x0 && x <= x1 && y >= y0 && y <= y1);
}

export async function scoredInBbox(west, south, east, north, sets, limit) {
  // store.scored_in_bbox: stands whose bounding box meets the box, one feature per stand and set
  const squares = await squaresMeeting(west, south, east, north);
  const lists = await Promise.all(squares.map(([x, y]) => squareStands(x, y)));
  const rows = [];
  for (const list of lists) {
    for (const stand of list) {
      const [w, s, e, n] = standShape(stand).bbox;
      if (!(w <= east && e >= west && s <= north && n >= south)) continue;
      for (const set of stand.sets) if (sets.includes(set)) rows.push({ stand, set, order: sampleOrder(stand.id) });
    }
  }
  rows.sort((a, b) => a.order - b.order || (a.set < b.set ? -1 : a.set > b.set ? 1 : 0));
  const features = rows.slice(0, limit).map(({ stand, set }) => ({
    type: "Feature",
    geometry: standShape(stand).geometry,
    properties: { stand_id: stand.id, set, error_pp: stand.error_pp, dominant_register: stand.dominant_register,
      dominant_predicted: stand.dominant_predicted, cells: stand.cells, stage: stand.stage, expected_error_pp: stand.expected_error_pp },
  }));
  return { type: "FeatureCollection", features, matched: rows.length, truncated: rows.length > features.length };
}

async function scoredRecord(id) {
  // store.scored_record in the server's shape, from the square file; fields the site does not carry are null
  const found = await scoredStand(id);
  if (!found) return null;
  const { stand, at, index } = found;
  const shape = standShape(stand);
  const uncorrected = SPECIES.map((_, k) => stand.members.reduce((sum, member) => sum + member[k], 0) / stand.members.length);
  return {
    stand_id: stand.id, sets: stand.sets, species: SPECIES, role: stand.role,
    register_shares: stand.register, corrected: stand.corrected, uncorrected,
    members: stand.members, dominant_head: null, purity_head: null,
    error_pp: stand.error_pp, error_uncorrected_pp: shareError(uncorrected, stand.register), expected_error_pp: stand.expected_error_pp,
    dominant_register: stand.dominant_register, dominant_predicted: stand.dominant_predicted,
    baselines: {
      thesis: { uncorrected: null, corrected: stand.xgb_thesis.corrected, error_pp: stand.xgb_thesis.error_pp },
      own: { uncorrected: null, corrected: stand.xgb_own.corrected, error_pp: stand.xgb_own.error_pp },
    },
    cells: stand.cells, usable_dates: stand.usable_dates, stage: stand.stage, area_ha: stand.area_ha,
    inventory_date: stand.inventory_date, county: stand.county, tile: stand.tile, used_earlier: null, block: null, target_status: null,
    lon: roundTo(index.lon[at], 6), lat: roundTo(index.lat[at], 6), bbox: shape.bbox,
    square: [index.square_x[at], index.square_y[at]], geometry: shape.geometry,
  };
}

async function scoredLocation(id) {
  const found = await scoredStand(id);
  if (!found) return null;
  const { stand, at, index } = found;
  return { stand_id: id, lon: roundTo(index.lon[at], 6), lat: roundTo(index.lat[at], 6), bbox: standShape(stand).bbox };
}

// ---------------------------------------------------------------- GET endpoints

async function getMeta() {
  const { squares, ...answer } = await meta(); // the squares are the site's own business
  return answer;
}

async function getScored(query) {
  const [west, south, east, north] = parseBbox(one(query, "bbox"));
  const sets = [];
  for (const name of one(query, "sets", "test").split(",")) if (name) sets.push(await parseSet(name));
  const limit = parseInteger(one(query, "limit", "3000"), "limit", 1n, 20000n);
  const answer = await scoredInBbox(west, south, east, north, sets, limit);
  for (const feature of answer.features) feature.properties.confidence = confidence(feature.properties.expected_error_pp);
  return answer;
}

async function getScoredRandom(query) {
  const set = await parseSet(one(query, "set", "test"));
  const minCells = parseInteger(one(query, "min_cells", "1"), "min_cells", 1n, BigInt(MAX_CELLS));
  const index = await scoredIndex();
  const bit = index.layout.set_bits[set];
  const fitting = [];
  for (let k = 0; k < index.count; k++) if (index.sets[k] & bit && index.cells[k] >= minCells) fitting.push(k);
  if (fitting.length === 0) throw new ApiError(404, `no stand of the ${set} set has at least ${minCells} cells`);
  const k = fitting[Math.floor(Math.random() * fitting.length)];
  return { stand_id: index.id[k], lon: roundTo(index.lon[k], 6), lat: roundTo(index.lat[k], 6) };
}

async function getScoredStand(id) {
  const record = await scoredRecord(id);
  if (!record) throw new ApiError(404, `stand ${id} was not scored in the final run`);
  // stands the run used are in scope; the others scored here are the young set
  const reasons = [];
  if (!USED_ROLES.includes(record.role) && !LATER_STAGES.includes(record.stage)) {
    reasons.push(`${stageName(record.stage) || "unknown"} stage; trained on pole to mature stands`);
  }
  const fixed = await correction();
  return { ...record, spread: record.members.map((member) => applyCorrection(fixed, member)), ineligibility_reason: null,
    stage_name: stageName(record.stage), confidence: confidence(record.expected_error_pp),
    in_scope: reasons.length === 0, scope_reasons: reasons, badge: badge(record.role),
    peers: await peers(record.register_shares, record.error_pp) };
}

async function getOverview(query) {
  const set = await parseSet(one(query, "set", "test"));
  return dataFile(`overview_${set}.json`, "json");
}

async function getFind(query, signal) {
  const id = parseStandId(one(query, "id"));
  const where = await scoredLocation(id);
  if (where) return { ...where, source: "scored" };
  const record = await registerStand(id, signal);
  if (record) return { stand_id: id, ...location(partsOf(record.geometry)), source: "register" };
  throw new ApiError(404, `stand ${id} is neither among the scored stands nor in the register`);
}

async function getRegister(query, signal) {
  const [west, south, east, north] = parseBbox(one(query, "bbox"));
  const km2 = bboxKm2(west, south, east, north);
  if (km2 > MAX_REGISTER_KM2) {
    throw new ApiError(400, `the area is about ${km2.toFixed(0)} km2; register stands are loaded for at most ${MAX_REGISTER_KM2} km2, zoom in`, { too_large: true });
  }
  const collection = await standsInBbox(west, south, east, north, REGISTER_LIMIT, signal);
  for (const feature of collection.features) feature.properties.role = await roleOf(Number(feature.properties.id));
  return collection;
}

async function getRegisterStand(query, signal) {
  let record;
  if (query.has("id")) {
    record = await registerStand(parseStandId(one(query, "id")), signal);
  } else {
    const lon = pythonFloat(one(query, "lon"));
    const lat = pythonFloat(one(query, "lat"));
    if (lon === null || lat === null) throw new ApiError(400, "lon and lat must be numbers");
    if (!inEstonia(lon, lat)) throw new ApiError(400, "the register covers Estonia only");
    record = await registerStandAt(lon, lat, signal);
  }
  if (!record) throw new ApiError(404, "no register stand found");
  const role = await roleOf(Number(record.properties.id));
  const [inScope, reasons] = scope(record.properties, record.area_ha, record.shares, record.first_layer_sum);
  const { geometry_3301, ...answer } = record;
  return { ...answer, role, ineligibility_reason: null, stage_name: stageName(record.properties.arengukl_kood),
    in_scope: inScope, scope_reasons: reasons, badge: badge(role) };
}

// ---------------------------------------------------------------- the register (demo/register.py)

function htmlUnescape(text) {
  const named = { amp: "&", lt: "<", gt: ">", quot: '"', apos: "'", nbsp: " " };
  return text.replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (whole, code) => {
    if (code[0] === "#") return String.fromCodePoint(code[1] === "x" || code[1] === "X" ? parseInt(code.slice(2), 16) : Number(code.slice(1)));
    return named[code.toLowerCase()] !== undefined ? named[code.toLowerCase()] : whole;
  });
}

function eitherSignal(first, second) {
  // a signal that aborts when either does (AbortSignal.any is missing in browsers before 2023)
  if (AbortSignal.any) return AbortSignal.any([first, second]);
  const both = new AbortController();
  for (const signal of [first, second]) {
    if (signal.aborted) both.abort(signal.reason);
    else signal.addEventListener("abort", () => both.abort(signal.reason), { once: true });
  }
  return both.signal;
}

async function getFeatures(layer, params, timeout = TIMEOUT, signal = null) {
  // GetFeature on one layer as GeoJSON. one retry on a timeout or a 5xx answer; an OGC exception
  // report, an unreachable service or a second failure raise RegisterError
  const query = new URLSearchParams({ service: "WFS", version: "2.0.0", request: "GetFeature",
    typeNames: `metsaregister:${layer}`, outputFormat: "application/json", ...params });
  let response = null;
  let text = "";
  for (const attempt of [1, 2]) {
    const timer = new AbortController();
    const clock = setTimeout(() => timer.abort(), timeout * 1000);
    try {
      response = await fetch(`${WFS}?${query}`, { signal: signal ? eitherSignal(signal, timer.signal) : timer.signal });
      text = await response.text();
    } catch (error) {
      if (signal && signal.aborted) throw error; // the page gave up: an AbortError
      if (timer.signal.aborted) {
        if (attempt === 2) throw new RegisterError(`the register did not answer within ${timeout} s`);
        continue;
      }
      throw new RegisterError("the register is unreachable");
    } finally {
      clearTimeout(clock);
    }
    if (response.status >= 500 && attempt === 1) continue;
    break;
  }

  const head = text.slice(0, 3000);
  if (head.includes("ExceptionReport") || head.includes("ServiceException")) {
    const found = head.match(/<(?:ows:)?ExceptionText>([\s\S]*?)<\//);
    const detail = found ? htmlUnescape(htmlUnescape(found[1])).trim().split(/\r\n|\r|\n/)[0] : "no details";
    throw new RegisterError(`the register refused the query: ${detail.slice(0, 200)}`);
  }
  if (response.status !== 200) throw new RegisterError(`the register answered HTTP ${response.status}`);
  try {
    return JSON.parse(text);
  } catch (error) {
    throw new RegisterError("the register answered with something other than GeoJSON");
  }
}

const codeLists = new Map(); // layer -> promise of a Map {kood: kirjeldus} in the service's order

function codeList(layer) {
  if (!codeLists.has(layer)) {
    const promise = getFeatures(layer, {}).then((data) => new Map(data.features.map((f) => [f.properties.kood, f.properties.kirjeldus])));
    promise.catch(() => codeLists.delete(layer));
    codeLists.set(layer, promise);
  }
  return codeLists.get(layer);
}

function cleanDate(value) {
  // the service writes dates as 2023-01-16Z; keep YYYY-MM-DD
  return value ? value.slice(0, 10) : value;
}

async function standsInBbox(west, south, east, north, limit, signal) {
  // register stands in a lon/lat box as WGS84 GeoJSON with light properties; the box goes to the
  // service as the EPSG:3301 envelope of its four corners
  const corners = [[west, south], [east, south], [east, north], [west, north]].map(to3301);
  const xs = corners.map((c) => c[0]);
  const ys = corners.map((c) => c[1]);
  const params = {
    CQL_FILTER: `BBOX(shape,${Math.min(...xs)},${Math.min(...ys)},${Math.max(...xs)},${Math.max(...ys)},'EPSG:3301')`,
    srsName: "EPSG:4326",
    propertyName: ["shape", ...MAP_FIELDS].join(","),
    count: String(limit),
  };
  const data = await getFeatures("eraldis", params, MAP_TIMEOUT, signal);
  const features = data.features.map((feature) => {
    const properties = {};
    for (const name of MAP_FIELDS) properties[name] = feature.properties[name] ?? null;
    properties.invent_kp = cleanDate(properties.invent_kp);
    return { type: "Feature", id: properties.id, geometry: feature.geometry, properties };
  });
  return { type: "FeatureCollection", features, numberMatched: data.numberMatched, numberReturned: features.length };
}

async function registerStand(id, signal) {
  // the full register record of one stand, or null; the stand row and its element rows are asked for at once
  const params = { CQL_FILTER: `"id" IN (${id})`, srsName: "EPSG:3301" };
  const [stands, elements] = await Promise.allSettled([
    getFeatures("eraldis", params, TIMEOUT, signal),
    getFeatures("eraldis_element", { CQL_FILTER: `eraldis_id IN (${id})` }, TIMEOUT, signal),
  ]);
  if (stands.status === "rejected") throw stands.reason;
  if (stands.value.features.length === 0) return null;
  if (elements.status === "rejected") throw elements.reason;
  return record(stands.value.features, elements.value.features, signal);
}

async function registerStandAt(lon, lat, signal) {
  const [x, y] = to3301([lon, lat]);
  const params = { CQL_FILTER: `INTERSECTS(shape,SRID=3301;POINT(${x} ${y}))`, srsName: "EPSG:3301" };
  const features = (await getFeatures("eraldis", params, TIMEOUT, signal)).features;
  return features.length ? record(features, null, signal) : null;
}

async function record(features, elementFeatures, signal) {
  // attributes, geometry, element rows and first-layer shares of a stand (register.record)
  const notes = [];
  if (features.length > 1) {
    const ids = features.map((f) => String(f.properties.id)).join(", ");
    notes.push(`the register returned ${features.length} stand rows (ids ${ids}); the one with the latest version is shown`);
  }
  const feature = features.reduce((best, f) => (f.properties.versioon > best.properties.versioon ? f : best));
  const properties = { ...feature.properties, invent_kp: cleanDate(feature.properties.invent_kp) };
  const standId = properties.id;

  const parts3301 = partsOf(feature.geometry);
  const geometry = geojsonOf(moveParts(parts3301, from3301)); // one part is a Polygon, as shapely's make_valid leaves it

  if (elementFeatures === null) {
    elementFeatures = (await getFeatures("eraldis_element", { CQL_FILTER: `eraldis_id IN (${standId})` }, TIMEOUT, signal)).features;
  }
  const rows = elementFeatures.map((f) => f.properties);
  const layerNames = await codeList("kl_rinne");
  const layers = [...layerNames.keys()]; // -, 1, 2, J, Y, A in the service's order
  const layerRank = (code) => (layers.includes(code) ? layers.indexOf(code) : layers.length);
  const compare = (a, b) => (a < b ? -1 : a > b ? 1 : 0);
  rows.sort((a, b) => layerRank(a.rinne_kood) - layerRank(b.rinne_kood) || -(a.osakaal || 0) + (b.osakaal || 0) || compare(a.puuliik_kood || "", b.puuliik_kood || ""));

  const [shares, firstLayerSum] = firstLayerShares(rows);
  if (shares !== null && firstLayerSum !== 100) notes.push(duplicateNote(rows, firstLayerSum, shares));

  const speciesNames = await codeList("kl_puuliik");
  const codes = new Set(rows.map((r) => r.puuliik_kood));
  codes.add(properties.peapuuliik_kood);
  codes.delete(null);
  codes.delete(undefined);
  const species_names = {};
  for (const code of [...codes].sort(compare)) species_names[code] = { et: speciesNames.get(code) ?? null, en: SPECIES_EN[code] ?? null };
  const layer_names = {};
  for (const code of [...new Set(rows.map((r) => r.rinne_kood))].sort(compare)) layer_names[code] = layerNames.get(code) ?? null;
  const stage = properties.arengukl_kood;
  return {
    properties,
    geometry_3301: parts3301,
    geometry,
    elements: rows,
    shares,
    first_layer_sum: firstLayerSum,
    area_ha: area(parts3301) / 10000,
    species_names,
    layer_names,
    stage: { code: stage, scope: STAGE_SCOPE[stage] || "outside the model's training scope" },
    notes,
  };
}

function firstLayerShares(rows) {
  // the seven first-layer shares as fractions {MA..OTHER} and the raw osakaal sum of those rows;
  // shares are null when no first-layer row has a species and a share above 0
  const totals = Object.fromEntries(SPECIES.map((code) => [code, 0]));
  for (const row of rows) {
    if (row.rinne_kood === "1" && row.puuliik_kood && (row.osakaal || 0) > 0) {
      totals[SPECIES.slice(0, -1).includes(row.puuliik_kood) ? row.puuliik_kood : "OTHER"] += row.osakaal;
    }
  }
  const sum = SPECIES.reduce((s, code) => s + totals[code], 0);
  if (sum === 0) return [null, sum];
  return [Object.fromEntries(SPECIES.map((code) => [code, totals[code] / sum])), sum];
}

function duplicateNote(rows, firstLayerSum, shares) {
  // why the first-layer sum is not 100: rows that repeat species, share, age, height and sowing year
  const keys = rows.filter((r) => r.rinne_kood === "1").map((r) => JSON.stringify([r.puuliik_kood, r.osakaal, r.vanus, r.korgus, r.sunniaasta]));
  const repeated = keys.filter((key) => keys.indexOf(key) !== keys.lastIndexOf(key)).length;
  let note = `the first-layer shares sum to ${firstLayerSum} in the register, not 100`;
  if (repeated) note += `; ${repeated} of ${keys.length} first-layer rows are exact repeats (duplicated register records)`;
  const used = SPECIES.filter((code) => shares[code] > 0).map((code) => `${code} ${roundHalfEven(100 * shares[code])} %`).join(", ");
  return `${note}. The rows below are as in the register; the label used for comparison divides them by their sum (${used}).`;
}

function scope(properties, areaHa, shares, firstLayerSum) {
  // whether the stand meets the conditions the model was trained and tested under (register.in_scope)
  const reasons = [];
  if (areaHa < MIN_AREA_HA) reasons.push(`smaller than ${MIN_AREA_HA} ha`);
  const stage = properties.arengukl_kood;
  if (!LATER_STAGES.includes(stage)) reasons.push(`${stageName(stage) || "unknown"} stage; trained on pole to mature stands`);
  const date = cleanDate(properties.invent_kp);
  if (!date || !(FIRST_INVENTORY <= date && date <= LAST_INVENTORY)) reasons.push(`inventoried ${date ? date.slice(0, 4) : "never"}; trained on 2022-2025 inventories`);
  if (shares === null) reasons.push("no species shares in the register");
  else if (firstLayerSum !== 100) reasons.push(`register shares sum to ${firstLayerSum}, not 100`);
  return [reasons.length === 0, reasons];
}

// ---------------------------------------------------------------- prediction jobs

const jobs = new Map(); // job id -> job, oldest first
const withPixels = []; // ids of finished jobs that still hold their pictures, oldest first
const finishedRuns = new Map(); // request key -> {result, pixels} of the session's runs, for an instant repeat
let queue = Promise.resolve(); // runs go one at a time
let modelPromise = null;

function postPredict(body) {
  if (body !== null && body.length > MAX_BODY_BYTES) throw new ApiError(400, "the request body is too large");
  let value;
  try {
    value = JSON.parse(body || "null");
  } catch (error) {
    throw new ApiError(400, "the request body is not valid JSON");
  }
  return { job_id: createJob(validatePredict(value)) };
}

function validatePredict(body) {
  // {stand_id} or {geometry}; other keys are ignored
  if (body === null || typeof body !== "object" || Array.isArray(body)) throw new ApiError(400, "the request body must be a JSON object");
  if ("stand_id" in body) {
    const id = body.stand_id;
    if (typeof id !== "number" || !Number.isInteger(id) || id < 1 || id > 2 ** 62) throw new ApiError(400, "stand_id must be a positive integer");
    return { kind: "stand", stand_id: id, key: `stand:${id}` };
  }
  if ("geometry" in body) return { kind: "drawn", polygon: drawnPolygon(body.geometry).parts, key: `drawn:${JSON.stringify(body.geometry)}` };
  throw new ApiError(400, "send stand_id or geometry");
}

function readableParts(geometry) {
  // the parts of a GeoJSON Polygon or MultiPolygon, or null when shapely could not read it
  const isPoint = (p) => Array.isArray(p) && p.length >= 2 && p.every((v) => typeof v === "number");
  const isRing = (r) => Array.isArray(r) && (r.length === 0 || r.length >= 3) && r.every(isPoint); // shapely closes a ring of 3
  const isPart = (part) => Array.isArray(part) && part.every(isRing);
  const c = geometry.coordinates;
  if (!Array.isArray(c)) return null;
  const parts = geometry.type === "Polygon" ? [c] : c;
  if (!parts.every(isPart)) return null;
  const closed = (ring) => (ring.length && (ring[0][0] !== ring[ring.length - 1][0] || ring[0][1] !== ring[ring.length - 1][1]) ? [...ring, ring[0]] : ring);
  return parts.map((part) => part.map(closed));
}

function drawnPolygon(geometry) {
  // a drawn GeoJSON Polygon or MultiPolygon (WGS84), checked; area and span are measured in the UTM
  // zone of its centroid, so the limits hold anywhere on Earth. returns its parts and its area
  if (geometry === null || typeof geometry !== "object" || !["Polygon", "MultiPolygon"].includes(geometry.type)) {
    throw new ApiError(400, "geometry must be a GeoJSON Polygon or MultiPolygon");
  }
  const parts = readableParts(geometry);
  if (parts === null) throw new ApiError(400, "geometry is not readable GeoJSON");
  const points = parts.flat(2);
  if (points.length > MAX_VERTICES) throw new ApiError(400, `the polygon has more than ${MAX_VERTICES} vertices`);
  if (points.length === 0 || !points.every((p) => Number.isFinite(p[0]) && Number.isFinite(p[1]))) throw new ApiError(400, "the polygon has no usable coordinates");
  if (!points.every((p) => Math.abs(p[0]) <= 180)) throw new ApiError(400, "the polygon must lie between 180 W and 180 E");
  if (!points.every((p) => p[1] >= -80 && p[1] <= 84)) throw new ApiError(400, "the polygon must lie between 80 S and 84 N");
  const [west, , east] = bounds(parts);
  const tooWide = `the polygon spans more than ${MAX_SPAN_M / 1000} km; draw a stand-sized area`;
  if (east - west > 1) throw new ApiError(400, tooWide); // a ring across the 180th meridian is a very wide one in degrees
  const [lon, lat] = centroid(parts);
  const zone = (Math.floor((lon + 180) / 6) % 60) + 1;
  const utm = (lat >= 0 ? 32600 : 32700) + zone;
  const moved = moveParts(parts, transformer(4326, utm));
  const hectares = area(moved) / 10000;
  if (hectares <= 0) throw new ApiError(400, "the polygon has no area");
  if (hectares > MAX_HECTARES) throw new ApiError(400, `the polygon is ${hectares.toFixed(0)} ha; at most ${MAX_HECTARES} ha are allowed`);
  const [left, bottom, right, top] = bounds(moved);
  if (Math.max(right - left, top - bottom) > MAX_SPAN_M) throw new ApiError(400, tooWide); // the read window follows the bounding box
  return { parts: parts.map((part) => part.map((ring) => ring.map((p) => [p[0], p[1]]))), hectares };
}

function createJob(request) {
  const id = crypto.randomUUID().replace(/-/g, "");
  const job = { id, status: "running", stopper: new AbortController(), request, progress: { stage: "waiting in the queue", done: 0, total: 0 }, error: null, result: null, pixels: null };
  jobs.set(id, job);
  const finished = [...jobs.values()].filter((old) => old.status !== "running");
  for (const old of finished.slice(0, Math.max(0, finished.length - KEEP_JOBS))) jobs.delete(old.id);
  queue = queue.then(() => work(job));
  return id;
}

async function work(job) {
  try {
    const { result, pixels } = await runJob(job);
    job.result = result;
    keepPixels(job, pixels);
    job.status = "done";
  } catch (error) {
    job.status = "error";
    if (job.stopper.signal.aborted) {
      job.error = "stopped";
      return;
    }
    job.error = errorText(error);
    if (!(error instanceof RegisterError) && error.name !== "Error") console.error(error);
  }
}

function errorText(error) {
  // plain sentences for people, as the server's worker writes them
  if (error instanceof RegisterError) return error.message;
  if (error.name === "Error") {
    const plain = PLAIN_ERRORS.find(([start]) => error.message.startsWith(start));
    return plain ? plain[1] : error.message;
  }
  if (error.name === "TypeError" && /fetch|network|load/i.test(error.message)) return `a request to a service failed (${error.message})`;
  return `the prediction failed: ${error.name}: ${error.message}`;
}

function keepPixels(job, pixels) {
  // keep the pictures of this job and drop those of jobs older than the last KEEP_PIXELS
  job.pixels = pixels;
  withPixels.push(job.id);
  while (withPixels.length > KEEP_PIXELS) {
    const old = jobs.get(withPixels.shift());
    if (old) old.pixels = null;
  }
}

function jobView(job) {
  const view = { status: job.status, progress: job.progress };
  if (job.status === "error") view.error = job.error;
  if (job.status === "done") view.result = job.result;
  return view;
}

function stopJob(id) {
  // the site only: the visitor gave up on a run, waiting or reading. its downloads stop at once
  const job = jobs.get(id);
  if (!job) throw new ApiError(404, "no such job");
  job.stopper.abort(new Error("stopped"));
  return jobView(job);
}

function getJob(id) {
  const job = jobs.get(id);
  if (!job) throw new ApiError(404, "no such job; run the model again");
  return jobView(job);
}

function getPixels(id) {
  const job = jobs.get(id);
  if (!job) throw new ApiError(404, "no such job; run the model again");
  if (job.status === "running") throw new ApiError(409, "the job is not finished");
  if (job.status === "error") throw new ApiError(404, "the job failed, so it has no pictures");
  if (!job.pixels) throw new ApiError(410, "the pictures of this run are gone; run the model again");
  const answer = { ...job.pixels };
  for (const name of ["bands10", "bands20", "scl", "valid"]) answer[name] = base64(job.pixels[name]);
  return answer;
}

function base64(array) {
  // the array's bytes (little-endian, as every browser stores them) as base64
  const bytes = new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
  let text = "";
  for (let i = 0; i < bytes.length; i += 0x8000) text += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  return btoa(text);
}

async function standPolygonAndLabel(id, signal) {
  // the polygon of a stand (the dataset's own when the site has the stand, else the register's, both
  // in EPSG:3301), its label {shares, inventoried} or null, and the stored corrected shares or null
  const found = await scoredStand(id);
  if (found) {
    const { stand } = found;
    return { polygon: stand.polygon, label: { shares: stand.register, inventoried: stand.inventory_date }, stored: stand.corrected };
  }
  const record = await registerStand(id, signal);
  if (!record) throw new Error(`stand ${id} was not found in the register`);
  const label = record.shares === null ? null : { shares: SPECIES.map((code) => record.shares[code]), inventoried: record.properties.invent_kp };
  return { polygon: record.geometry_3301, label, stored: null };
}

function loadModelOnce() {
  if (!modelPromise) {
    modelPromise = import("./model.js").then(({ loadModel }) => loadModel(DATA_URL.href, (url) => dataFetch(String(url).slice(DATA_URL.href.length))));
    modelPromise.catch(() => (modelPromise = null));
  }
  return modelPromise;
}

async function runJob(job) {
  // one prediction: polygon -> Sentinel-2 values -> the model -> the api's result and the pictures
  const started = performance.now();
  const request = job.request;
  const signal = job.stopper.signal;
  signal.throwIfAborted();
  const repeat = finishedRuns.get(request.key);
  if (repeat) {
    // the same stand or area again in this session: the earlier run's answer
    const seconds = roundTo((performance.now() - started) / 1000, 1);
    return { result: { ...repeat.result, stats: { ...repeat.result.stats, seconds, from_cache: true } }, pixels: repeat.pixels };
  }

  job.progress = { stage: "polygon", done: 0, total: 1 };
  const { prepare } = await import("./pipeline.js");
  const onProgress = (state) => (job.progress = { stage: state.stage, done: state.done, total: state.total });
  let label = null;
  let stored = null;
  let prepared;
  if (request.kind === "stand") {
    const stand = await standPolygonAndLabel(request.stand_id, signal);
    label = stand.label;
    stored = stand.stored;
    prepared = await prepare({ polygon: stand.polygon, crs: 3301, trainingSceneList: true, onProgress, signal });
  } else {
    prepared = await prepare({ polygon: request.polygon, crs: 4326, trainingSceneList: false, onProgress, signal });
  }

  job.progress = { stage: "model", done: 0, total: 1 };
  const model = await loadModelOnce();
  const cells = prepared.cells;
  const dateCount = prepared.scenes.length;
  const prediction = await model.predict({ x: prepared.x, mask: prepared.mask, days: prepared.days, coverage: cells.coverage, cells: cells.row.length, dates: dateCount });
  const shares = Array.from(prediction.shares);
  const spread = Array.from(prediction.spread, (member) => Array.from(member));
  const expected = prediction.expectedErrorPp;

  const errorPp = label ? shareError(shares, label.shares) : null;
  const matches = stored ? 100 * Math.max(...shares.map((share, k) => Math.abs(share - stored[k]))) <= 0.01 : null;

  const [lon, lat] = transformer(prepared.epsg, 4326)(centroid(prepared.polygonTile));
  const outside = await outsideEstonia(lon, lat);

  const order = [...prepared.scenes.keys()].sort((a, b) => compareText(prepared.scenes[a].datetime, prepared.scenes[b].datetime));
  const dates = order.map((k) => {
    const scene = prepared.scenes[k];
    return { date: scene.datetime.slice(0, 10), clear_cells: scene.clearCells, valid_cells: scene.validCells };
  });

  const result = {
    kind: request.kind, tile: prepared.tile,
    cells: { used: cells.row.length, total: cells.cellsTotal, geojson: cellSquares(cells, prepared.epsg) },
    dates, shares, spread, expected_error_pp: expected, confidence: confidence(expected),
    label, error_pp: errorPp, peers: label ? await peers(label.shares, errorPp) : null,
    matches_stored: matches, outside_estonia: outside,
    stats: { seconds: roundTo((performance.now() - started) / 1000, 1), files_read: prepared.stats.filesRead, megabytes: prepared.stats.megabytes, from_cache: false },
  };
  const pixels = pictures(prepared, order, dates);
  finishedRuns.set(request.key, { result, pixels });
  while (finishedRuns.size > KEEP_PIXELS) finishedRuns.delete(finishedRuns.keys().next().value);
  return { result, pixels };
}

function compareText(a, b) {
  return a < b ? -1 : a > b ? 1 : 0;
}

async function outsideEstonia(lon, lat) {
  // true when the point is not in or next to a 5 km square that holds a stand of the dataset
  const [x, y] = to3301([lon, lat]);
  if (!Number.isFinite(x) || !Number.isFinite(y)) return true;
  const squares = await occupiedSquares();
  const [sx, sy] = [Math.floor(x / SQUARE_M), Math.floor(y / SQUARE_M)];
  for (const dx of [-1, 0, 1]) for (const dy of [-1, 0, 1]) if (squares.has(`${sx + dx},${sy + dy}`)) return false;
  return true;
}

function cellSquares(cells, epsg) {
  // the used cells as 20 m squares in WGS84, in the order the model reads them
  const toWgs84 = transformer(epsg, 4326);
  const half = RES / 2;
  const features = [];
  for (let i = 0; i < cells.row.length; i++) {
    const [x, y] = [cells.x[i], cells.y[i]];
    const ring = [[x - half, y - half], [x + half, y - half], [x + half, y + half], [x - half, y + half], [x - half, y - half]]
      .map((corner) => toWgs84(corner).map((v) => roundTo(v, 7)));
    features.push({ type: "Feature", geometry: { type: "Polygon", coordinates: [ring] }, properties: { index: i, coverage: roundTo(cells.coverage[i], 4) } });
  }
  return { type: "FeatureCollection", features };
}

function pictures(prepared, order, dates) {
  // the window's pictures of every date (scenes in time order), the polygon's outline and the read
  // cells in picture coordinates: x right, y down, in units of 20 m * step from the top-left
  const view = prepared.view;
  const step = view.step;
  const source = prepared.pictures; // [dates, ...] in the order of prepared.scenes
  const { rows, cols } = source; // of the 20 m picture, thinned by step
  const count = order.length;
  if (source.scl.length !== count * rows * cols) throw new Error("the pictures do not match the window");

  const inTimeOrder = (array) => {
    const size = array.length / count; // values per date
    const out = new array.constructor(array.length);
    order.forEach((k, d) => out.set(array.subarray(k * size, (k + 1) * size), d * size));
    return out;
  };

  const size = RES * step;
  const outline = [];
  for (const part of prepared.polygonTile) {
    for (const ring of part) outline.push(ring.map(([x, y]) => [roundTo((x - view.xLeft) / size, 3), roundTo((view.yTop - y) / size, 3)]));
  }
  const cells = prepared.cells;
  const read = Array.from(cells.row, (row, k) => [(cells.col[k] - view.col0) / step, (row - view.row0) / step]); // plain lists for JSON

  // which of the read cells went into the model on each date (clear and complete): [dates, cells], 1 or 0
  const n = cells.row.length;
  const datesRead = prepared.mask.length / n;
  const valid = new Uint8Array(count * n);
  order.forEach((k, d) => {
    for (let c = 0; c < n; c++) valid[d * n + c] = prepared.mask[c * datesRead + k] ? 1 : 0;
  });

  return { rows, cols, step, dates, band_names: BAND_NAMES,
    bands10: inTimeOrder(source.bands10), bands20: inTimeOrder(source.bands20), scl: inTimeOrder(source.scl),
    scl_names: SCL_NAMES, outline, cells: read, valid, scale: 0.0001, offset: -0.1 };
}

// for the node checks: the pure parts
export const internals = { search, sampleOrder, squaresMeeting, area, centroid, pointInside, bounds, firstLayerShares, scope, duplicateNote,
  peers, applyCorrection, drawnPolygon, parseBbox, roleOf, scoredRecord, registerStand, partsOf, moveParts, to3301, from3301 };
