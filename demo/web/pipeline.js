// One polygon -> the model's inputs, in the browser: the port of demo/pipeline.py, step for step.
//
//     pickTile        pick_tile (the dataset's tile grids first, then the catalogue) and find_tiles
//     planCells       plan_cells and maximin, the covered share of each cell
//     searchScenes    search_scenes, chooseScenes = choose_scenes, trainingScenes = training_scenes
//     readScenes      read_scenes and read_window: only the polygon's window of every file
//     features        features and modelInputs = model_inputs, with numpy's float16 rounding
//
// Libraries: geotiff.js (range reads of the Sentinel-2 files) and proj4 (projections). In the
// browser the page loads vendor/geotiff.js and vendor/proj4.js as classic scripts before this
// module, so they sit on globalThis; in node (the tests) they are imported from node_modules.
// No build step either way.

const { GeoTIFF, proj4 } = await loadLibraries();

async function loadLibraries() {
  if (typeof document !== "undefined" && !globalThis.GeoTIFF) {
    // the page does not load geotiff.js (160 KB) before the first run needs it
    await new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = new URL("vendor/geotiff.js", import.meta.url).href;
      script.onload = resolve;
      script.onerror = () => reject(new Error("could not load vendor/geotiff.js"));
      document.head.append(script);
    });
  }
  if (globalThis.GeoTIFF && globalThis.proj4) {
    return { GeoTIFF: globalThis.GeoTIFF, proj4: globalThis.proj4 };
  }
  const geotiff = await import("geotiff");
  const proj = await import("proj4");
  return { GeoTIFF: geotiff, proj4: proj.default };
}

export const STAC = "https://earth-search.aws.element84.com/v1/search";
export const COLLECTION = "sentinel-2-c1-l2a";
export const RES = 20; // metres, the cell grid
export const MAX_CELLS = 128;
export const N_WINDOWS = 24; // ten-day windows from 15 March
const MAX_CLOUD = 80;
const MIN_SUN = 12;
const CLEAR_SCL = [4, 5]; // vegetation, not vegetated
export const B10 = ["blue", "green", "red", "nir"];
export const B20 = ["rededge1", "rededge2", "rededge3", "nir08", "swir16", "swir22"];
export const BANDS = [...B10, ...B20];
const SUBPIXELS = [[0, 0], [0, 1], [1, 0], [1, 1]]; // (row, col) offsets of the 10 m pixels inside a 20 m cell
const VIEW_MARGIN = 2; // cells of surroundings around the polygon in the pictures
const VIEW_MAX_CELLS = 10_000; // a larger window is thinned to about this many 20 m cells for the pictures
const YEAR = 2025;

// reading: the bucket answers under five host names, each with its own six connections in a browser
const BUCKET_HOSTS = [
  "https://e84-earth-search-sentinel-data.s3.us-west-2.amazonaws.com/",
  "https://e84-earth-search-sentinel-data.s3.amazonaws.com/",
  "https://e84-earth-search-sentinel-data.s3.dualstack.us-west-2.amazonaws.com/",
  "https://s3.us-west-2.amazonaws.com/e84-earth-search-sentinel-data/",
  "https://s3-us-west-2.amazonaws.com/e84-earth-search-sentinel-data/",
];
const PARALLEL_READS = 30; // files read at once: five hosts x six connections
const BLOCK_SIZE = 65536; // geotiff.js reads in blocks of this size: the header of a file is one block
const RETRIES = 3; // per request, for network errors and 429 / 5xx answers
const TIMEOUT_MS = 30_000; // one request with its body: a stalled read is tried again, not waited for

const EPSG_3301 = "+proj=lcc +lat_0=57.5175539305556 +lon_0=24 +lat_1=59.3333333333333 +lat_2=58 " +
  "+x_0=500000 +y_0=6375000 +ellps=GRS80 +towgs84=0,0,0,0,0,0,0 +units=m +no_defs";

// the scene file of the national dataset (tile grids and scene lists); TILES grows with find_tiles
let SCENES_2025 = null;
let TILES = null;

// source: the URL of scenes_2025.json (loaded once) or the parsed object
export async function loadScenesFile(source = "data/scenes_2025.json", fetchFn = globalThis.fetch) {
  const isUrl = typeof source === "string" || source instanceof URL;
  if (SCENES_2025 && (isUrl || source === SCENES_2025)) return SCENES_2025;
  let scenes = source;
  if (isUrl) {
    const response = await fetchFn(source);
    if (!response.ok) throw new Error(`the scene list ${source} could not be loaded (HTTP ${response.status})`);
    scenes = await response.json();
  }
  SCENES_2025 = scenes;
  TILES = { ...scenes.tiles, ...(TILES || {}) };
  return SCENES_2025;
}

export function tiles() {
  return TILES;
}

// ---------------------------------------------------------------- geometry
// a polygon is a list of parts, a part a list of rings (exterior first), a ring a list of [x, y]

export function projDef(epsg) {
  if (epsg === 3301) return EPSG_3301;
  if (epsg === 4326) return "+proj=longlat +datum=WGS84 +no_defs";
  if (epsg > 32600 && epsg <= 32660) return `+proj=utm +zone=${epsg - 32600} +datum=WGS84 +units=m +no_defs`;
  if (epsg > 32700 && epsg <= 32760) return `+proj=utm +zone=${epsg - 32700} +south +datum=WGS84 +units=m +no_defs`;
  throw new Error(`projection EPSG:${epsg} is not known here`);
}

const converters = new Map();

export function converter(source, target) {
  const key = `${source}>${target}`;
  if (!converters.has(key)) converters.set(key, proj4(projDef(source), projDef(target)));
  return converters.get(key);
}

export function transformPoint(x, y, source, target) {
  if (source === target) return [x, y];
  return converter(source, target).forward([x, y]);
}

export function toCrs(polygon, source, target) {
  const forward = source === target ? (p) => [p[0], p[1]] : converter(source, target).forward;
  return polygon.map((part) => part.map((ring) => closeRing(ring).map((p) => forward([p[0], p[1]]))));
}

function closeRing(ring) {
  const first = ring[0], last = ring[ring.length - 1];
  return first[0] === last[0] && first[1] === last[1] ? ring : [...ring, first];
}

export function bounds(polygon) {
  let left = Infinity, bottom = Infinity, right = -Infinity, top = -Infinity;
  for (const part of polygon) {
    for (const [x, y] of part[0]) { // holes lie inside the exterior
      left = Math.min(left, x); right = Math.max(right, x);
      bottom = Math.min(bottom, y); top = Math.max(top, y);
    }
  }
  return [left, bottom, right, top];
}

// the area-weighted centroid as GEOS computes it: triangles from the first point of the first exterior
export function centroid(polygon) {
  const [bx, by] = polygon[0][0][0];
  let area = 0, cx = 0, cy = 0;
  for (const part of polygon) {
    part.forEach((ring, k) => {
      let ringArea = 0, ringX = 0, ringY = 0;
      for (let i = 0; i < ring.length - 1; i++) {
        const [x1, y1] = ring[i], [x2, y2] = ring[i + 1];
        const a2 = (x1 - bx) * (y2 - by) - (x2 - bx) * (y1 - by);
        ringArea += a2;
        ringX += a2 * (bx + x1 + x2);
        ringY += a2 * (by + y1 + y2);
      }
      // the exterior counts positive and the holes negative, whatever the ring's direction
      const sign = (k === 0) === (ringArea >= 0) ? 1 : -1;
      area += sign * ringArea;
      cx += sign * ringX;
      cy += sign * ringY;
    });
  }
  return [cx / 3 / area, cy / 3 / area];
}

export function area(polygon) {
  let total = 0;
  for (const part of polygon) {
    part.forEach((ring, k) => {
      const a = Math.abs(ringArea(ring, ring[0][0], ring[0][1]));
      total += k === 0 ? a : -a;
    });
  }
  return total;
}

function ringArea(ring, ox, oy) {
  let a2 = 0;
  for (let i = 0; i < ring.length - 1; i++) {
    a2 += (ring[i][0] - ox) * (ring[i + 1][1] - oy) - (ring[i + 1][0] - ox) * (ring[i][1] - oy);
  }
  return a2 / 2;
}

// shapely's make_valid is not ported: a drawn ring that crosses itself is refused instead
export function crossesItself(polygon) {
  for (const part of polygon) {
    for (const ring of part) {
      const n = ring.length - 1;
      for (let i = 0; i < n; i++) {
        for (let j = i + 2; j < n; j++) {
          if (i === 0 && j === n - 1) continue; // the closing segment meets the first one
          if (segmentsCross(ring[i], ring[i + 1], ring[j], ring[j + 1])) return true;
        }
      }
    }
  }
  return false;
}

function orientation(a, b, c) {
  return Math.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));
}

function segmentsCross(a, b, c, d) {
  const o1 = orientation(a, b, c), o2 = orientation(a, b, d);
  const o3 = orientation(c, d, a), o4 = orientation(c, d, b);
  return o1 * o2 < 0 && o3 * o4 < 0; // a proper crossing, touching does not count
}

// where a point lies against a ring: 1 inside, 0 on the boundary, -1 outside
function locateInRing(ring, x, y) {
  let inside = false;
  for (let i = 0; i < ring.length - 1; i++) {
    const [ax, ay] = ring[i], [bx, by] = ring[i + 1];
    const cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax);
    if (cross === 0 && x >= Math.min(ax, bx) && x <= Math.max(ax, bx) && y >= Math.min(ay, by) && y <= Math.max(ay, by)) {
      return 0;
    }
    if ((ay > y) !== (by > y)) {
      const xCross = ax + (y - ay) * (bx - ax) / (by - ay);
      if (x < xCross) inside = !inside;
    }
  }
  return inside ? 1 : -1;
}

// shapely.intersects_xy: the point is inside or on the boundary of some part
export function covers(polygon, x, y) {
  for (const part of polygon) {
    if (locateInRing(part[0], x, y) < 0) continue;
    let inHole = false;
    for (let k = 1; k < part.length; k++) {
      if (locateInRing(part[k], x, y) > 0) { inHole = true; break; }
    }
    if (!inHole) return true;
  }
  return false;
}

// the area a ring has in common with the square [0, size] x [0, size] (coordinates already shifted to
// the square's lower-left corner): Sutherland-Hodgman clipping against the four sides, then the shoelace
function clippedRingArea(points, size) {
  let ring = points;
  const sides = [
    (p) => p[0] >= 0, (p) => p[0] <= size, (p) => p[1] >= 0, (p) => p[1] <= size,
  ];
  const cuts = [
    (a, b) => [0, a[1] + (b[1] - a[1]) * (0 - a[0]) / (b[0] - a[0])],
    (a, b) => [size, a[1] + (b[1] - a[1]) * (size - a[0]) / (b[0] - a[0])],
    (a, b) => [a[0] + (b[0] - a[0]) * (0 - a[1]) / (b[1] - a[1]), 0],
    (a, b) => [a[0] + (b[0] - a[0]) * (size - a[1]) / (b[1] - a[1]), size],
  ];
  for (let s = 0; s < 4; s++) {
    const keep = sides[s], cut = cuts[s];
    const out = [];
    for (let i = 0; i < ring.length; i++) {
      const a = ring[i], b = ring[(i + 1) % ring.length];
      const aIn = keep(a), bIn = keep(b);
      if (aIn) out.push(a);
      if (aIn !== bIn) out.push(cut(a, b));
    }
    ring = out;
    if (ring.length === 0) return 0;
  }
  let a2 = 0;
  for (let i = 0; i < ring.length; i++) {
    const p = ring[i], q = ring[(i + 1) % ring.length];
    a2 += p[0] * q[1] - q[0] * p[1];
  }
  return Math.abs(a2) / 2;
}

// the area of the polygon inside the axis-aligned square with lower-left corner (x0, y0)
export function squareOverlap(polygon, x0, y0, size) {
  let total = 0;
  for (const part of polygon) {
    part.forEach((ring, k) => {
      const shifted = ring.slice(0, -1).map((p) => [p[0] - x0, p[1] - y0]);
      const a = clippedRingArea(shifted, size);
      total += k === 0 ? a : -a;
    });
  }
  return total;
}

// ---------------------------------------------------------------- tiles and cells

/** Among the tiles whose grid contains the whole polygon, the one whose centre is nearest to the
 * polygon's centroid, both in the tile's own projection. Returns [tile, polygon in that projection]
 * or [null, null]. The dataset's tiles come first; outside them the catalogue is asked. */
export async function pickTile(polygon, crs = 3301, { fetchFn = globalThis.fetch, signal } = {}) {
  for (const attempt of ["dataset tiles", "catalogue"]) {
    let best = null, bestDistance = Infinity, bestPolygon = null;
    const byEpsg = new Map();
    const names = Object.keys(TILES).sort((a, b) => TILES[a].epsg - TILES[b].epsg || (a < b ? -1 : a > b ? 1 : 0));
    for (const tile of names) {
      const grid = TILES[tile];
      if (!byEpsg.has(grid.epsg)) byEpsg.set(grid.epsg, toCrs(polygon, crs, grid.epsg));
      const moved = byEpsg.get(grid.epsg);
      const x0 = grid.x0, y1 = grid.y0; // y0 of the grid is its top edge
      const x1 = x0 + grid.width * RES, y0 = y1 - grid.height * RES;
      const [left, bottom, right, top] = bounds(moved);
      const inside = left >= x0 && right <= x1 && bottom >= y0 && top <= y1;
      const [cx, cy] = centroid(moved);
      const distance = Math.hypot(cx - (x0 + x1) / 2, cy - (y0 + y1) / 2);
      if (inside && distance < bestDistance) {
        best = tile; bestDistance = distance; bestPolygon = moved;
      }
    }
    if (best !== null || attempt === "catalogue" || !(await findTiles(toCrs(polygon, crs, 4326), { fetchFn, signal }))) {
      return [best, bestPolygon];
    }
  }
  return [null, null];
}

/** True when the grid of some known tile overlaps the polygon's bounding box: false for open sea
 * and the poles, where the catalogue has no tile at all. */
export function tileNear(polygon, crs = 3301) {
  return Object.values(TILES).some((grid) => {
    const [left, bottom, right, top] = bounds(toCrs(polygon, crs, grid.epsg));
    return left < grid.x0 + grid.width * RES && right > grid.x0 && bottom < grid.y0 && top > grid.y0 - grid.height * RES;
  });
}

/** Ask the catalogue which Sentinel-2 tiles cover a place outside the known tiles and add their
 * 20 m grids to TILES. Returns how many tiles were new. */
export async function findTiles(polygonWgs84, { fetchFn = globalThis.fetch, signal } = {}) {
  const [west, south, east, north] = bounds(polygonWgs84);
  const body = {
    collections: [COLLECTION], bbox: [west, south, east, north],
    datetime: "2025-06-01T00:00:00Z/2025-07-15T23:59:59Z", limit: 100,
  };
  const page = await stacRequest("POST", STAC, body, { fetchFn, signal });
  let added = 0;
  for (const item of page.features) {
    const p = item.properties, scl = item.assets.scl || {};
    const tile = (p["grid:code"] || "").replace(/^MGRS-/, "");
    const transform = scl["proj:transform"], shape = scl["proj:shape"];
    const code = p["proj:epsg"] || scl["proj:epsg"] || (p["proj:code"] || scl["proj:code"] || ":").split(":")[1];
    if (!tile || tile in TILES || !transform || !code || transform[0] !== RES || transform[4] !== -RES) continue;
    TILES[tile] = {
      epsg: Number(code), x0: Number(transform[2]), y0: Number(transform[5]),
      height: Number(shape[0]), width: Number(shape[1]),
    };
    added += 1;
  }
  return added;
}

/** Order up to MAX_CELLS cells so that every prefix is spread out: start at the cell nearest the
 * centroid, then repeatedly add the cell farthest from all cells picked so far. */
export function maximin(rows, cols, centroidRow, centroidCol) {
  const n = rows.length;
  let first = 0, firstDistance = Infinity;
  for (let i = 0; i < n; i++) {
    const dr = rows[i] + 0.5 - centroidRow, dc = cols[i] + 0.5 - centroidCol;
    const d = dr * dr + dc * dc;
    if (d < firstDistance) { first = i; firstDistance = d; } // ties keep the earliest, as np.argmin
  }
  const picked = [first];
  const nearest = new Float64Array(n);
  for (let i = 0; i < n; i++) nearest[i] = (rows[i] - rows[first]) ** 2 + (cols[i] - cols[first]) ** 2;
  for (let k = 0; k < Math.min(n, MAX_CELLS) - 1; k++) {
    let following = 0;
    for (let i = 1; i < n; i++) if (nearest[i] > nearest[following]) following = i; // ties keep the earliest
    picked.push(following);
    for (let i = 0; i < n; i++) {
      const d = (rows[i] - rows[following]) ** 2 + (cols[i] - cols[following]) ** 2;
      if (d < nearest[i]) nearest[i] = d;
    }
  }
  return picked;
}

/** The polygon's 20 m cells: those whose centre the polygon covers, at most 128 in maximin order,
 * with the share of each cell's area inside the polygon. Null when no centre is covered. */
export function planCells(polygon, grid) {
  const { x0, y0, height, width } = grid;
  const clip = (v, low, high) => Math.min(Math.max(v, low), high);
  const [left, bottom, right, top] = bounds(polygon);
  const c0 = clip(Math.floor((left - x0) / RES), 0, width - 1);
  const c1 = clip(Math.ceil((right - x0) / RES) - 1, 0, width - 1);
  const r0 = clip(Math.floor((y0 - top) / RES), 0, height - 1);
  const r1 = clip(Math.ceil((y0 - bottom) / RES) - 1, 0, height - 1);

  // row-major over the bounding box, as in the pipeline: keep the cells whose centre is covered
  const rows = [], cols = [];
  for (let r = r0; r <= r1; r++) {
    for (let c = c0; c <= c1; c++) {
      if (covers(polygon, x0 + (c + 0.5) * RES, y0 - (r + 0.5) * RES)) { rows.push(r); cols.push(c); }
    }
  }
  const total = rows.length;
  if (total === 0) return null;
  const [cx, cy] = centroid(polygon);
  const order = maximin(rows, cols, (y0 - cy) / RES, (cx - x0) / RES);

  const n = order.length;
  const cells = {
    row: new Int32Array(n), col: new Int32Array(n), x: new Float64Array(n), y: new Float64Array(n),
    coverage: new Float32Array(n), cellsTotal: total,
  };
  order.forEach((i, k) => {
    const x = x0 + (cols[i] + 0.5) * RES, y = y0 - (rows[i] + 0.5) * RES;
    cells.row[k] = rows[i];
    cells.col[k] = cols[i];
    cells.x[k] = x;
    cells.y[k] = y;
    // a square the polygon covers comes out as exactly 400 m2, so its share is exactly 1 as in the pipeline
    const share = squareOverlap(polygon, x - RES / 2, y - RES / 2, RES) / (RES * RES);
    cells.coverage[k] = clip(Math.fround(share), 0, 1);
  });
  return cells;
}

// ---------------------------------------------------------------- scenes

// a catalogue datetime as Python's datetime.fromisoformat(...).isoformat() writes it
export function pythonIsoformat(text) {
  const m = /^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})(?:[.,](\d+))?(Z|[+-]\d{2}:\d{2})?$/.exec(text);
  if (!m) throw new Error(`unreadable scene time ${text}`);
  const micro = (m[3] || "").slice(0, 6).padEnd(6, "0");
  const zone = !m[4] ? "" : m[4] === "Z" ? "+00:00" : m[4];
  return `${m[1]}T${m[2]}${Number(micro) ? `.${micro}` : ""}${zone}`;
}

function dayNumber(isoDate) {
  const [y, m, d] = isoDate.slice(0, 10).split("-").map(Number);
  return Date.UTC(y, m - 1, d) / 86_400_000;
}

export function windowOf(isoDate, year) {
  return Math.floor((dayNumber(isoDate) - dayNumber(`${year}-03-15`)) / 10);
}

export function dayOfYear(isoDatetime) {
  return dayNumber(isoDatetime) - dayNumber(`${isoDatetime.slice(0, 4)}-01-01`) + 1;
}

/** The rank 1 and rank 2 scenes of 2025 that the national dataset used on this tile. */
export function trainingScenes(tile) {
  return (SCENES_2025.chosen[tile] || []).map((scene) => ({
    sceneId: scene.scene_id, datetime: scene.datetime, window: scene.window, rank: scene.rank, hrefs: { ...scene.hrefs },
  }));
}

async function stacRequest(method, url, body, { fetchFn, signal }) {
  for (let attempt = 0; ; attempt++) {
    const options = { method, signal };
    if (body != null) {
      options.headers = { "Content-Type": "application/json" };
      options.body = JSON.stringify(body);
    }
    let response, page;
    try {
      [response, page] = await fetchWithin(fetchFn, url, options, (answer) => (answer.ok ? answer.json() : null));
    } catch (error) { // a network error or a stalled answer: try again unless stopped
      if (signal?.aborted || attempt === RETRIES) throw error;
      await sleep(1000 * 2 ** attempt, signal);
      continue;
    }
    if (response.ok) return page;
    if (![502, 503, 504].includes(response.status) || attempt === RETRIES) {
      throw new Error(`the Sentinel-2 catalogue answered HTTP ${response.status}`);
    }
    await sleep(1000 * 2 ** attempt, signal);
  }
}

/** fetch and read the body, stopped by the caller's signal or after TIMEOUT_MS. Returns [response, body]. */
async function fetchWithin(fetchFn, url, options, readBody) {
  const outer = options.signal;
  outer?.throwIfAborted();
  const own = new AbortController();
  const onAbort = () => own.abort(outer.reason);
  outer?.addEventListener("abort", onAbort, { once: true });
  const timer = setTimeout(() => own.abort(new Error(`no answer within ${TIMEOUT_MS / 1000} s`)), TIMEOUT_MS);
  try {
    const response = await fetchFn(url, { ...options, signal: own.signal });
    return [response, await readBody(response)];
  } finally {
    clearTimeout(timer);
    outer?.removeEventListener("abort", onAbort);
  }
}

function sleep(ms, signal) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(resolve, ms);
    signal?.addEventListener("abort", () => { clearTimeout(timer); reject(signal.reason); }, { once: true });
  });
}

/** Candidate scenes of one tile and season from the public catalogue, with the pipeline's filters:
 * cloud below 80 %, sun at least 12 degrees, the newest version per acquisition time, and the
 * same 20 m grid as the tile. */
export async function searchScenes(tile, year = YEAR, { fetchFn = globalThis.fetch, signal } = {}) {
  const grid = TILES[tile];
  const start = `${year}-03-15`;
  const end = new Date(Date.UTC(year, 2, 15) + (10 * N_WINDOWS - 1) * 86_400_000).toISOString().slice(0, 10);
  const body = {
    collections: [COLLECTION], query: { "grid:code": { eq: `MGRS-${tile}` } },
    datetime: `${start}T00:00:00Z/${end}T23:59:59Z`, limit: 100,
  };
  const items = [];
  let request = ["POST", STAC, body];
  while (request) {
    const [method, url, payload] = request;
    const page = await stacRequest(method, url, payload, { fetchFn, signal });
    items.push(...page.features);
    const link = (page.links || []).find((l) => l.rel === "next");
    request = null;
    if (link && page.features.length) {
      let following = link.body ?? null;
      if (following !== null && link.merge) following = { ...payload, ...following };
      request = [link.method || "GET", link.href, following];
    }
  }

  const newest = new Map();
  for (const item of items) {
    const p = item.properties, assets = item.assets;
    if (!((p["eo:cloud_cover"] ?? 100) < MAX_CLOUD && (p["view:sun_elevation"] ?? 0) >= MIN_SUN)) continue;
    if ([...BANDS, "scl"].some((asset) => !(asset in assets))) continue;
    const scl = assets.scl;
    const transform = scl["proj:transform"], shape = scl["proj:shape"];
    const expected = [RES, 0, grid.x0, 0, -RES, grid.y0];
    if (!transform || expected.some((v, i) => transform[i] !== v) || !shape || shape[0] !== grid.height || shape[1] !== grid.width) continue;
    const datetime = pythonIsoformat(p.datetime);
    const scene = {
      sceneId: item.id, datetime, window: windowOf(datetime, year),
      hrefs: Object.fromEntries([...BANDS, "scl"].map((asset) => [asset, assets[asset].href])),
      version: [p.updated || p.created || "", p["s2:processing_baseline"] || "", item.id],
    };
    if (!(scene.window >= 0 && scene.window < N_WINDOWS)) continue;
    const known = newest.get(p.datetime);
    if (!known || compareTuples(scene.version, known.version) > 0) newest.set(p.datetime, scene);
  }
  const scenes = [...newest.values()].sort((a, b) => compareTuples([a.datetime, a.sceneId], [b.datetime, b.sceneId]));
  for (const scene of scenes) delete scene.version;
  return scenes;
}

function compareTuples(a, b) {
  for (let i = 0; i < a.length; i++) {
    if (a[i] < b[i]) return -1;
    if (a[i] > b[i]) return 1;
  }
  return 0;
}

/** Rank 1 and 2 per ten-day window, on this polygon's own cells: rank 1 the scene with the most
 * clear cells, rank 2 the second-clearest (with at least one clear cell). clear: per scene a
 * Uint8Array over the cells. Returns [the chosen scenes in time order with their rank, their positions]. */
export function chooseScenes(scenes, clear) {
  const chosen = [];
  for (let w = 0; w < N_WINDOWS; w++) {
    const columns = scenes.map((scene, i) => (scene.window === w ? i : -1)).filter((i) => i >= 0); // earliest first, so ties go early
    if (!columns.length) continue;
    const nClear = columns.map((i) => clear[i].reduce((sum, v) => sum + v, 0));
    const first = argmax(nClear);
    if (nClear[first] === 0) continue;
    chosen.push([columns[first], 1]);
    const gain = nClear.slice();
    gain[first] = 0;
    const second = argmax(gain);
    if (gain[second] > 0) chosen.push([columns[second], 2]);
  }
  chosen.sort((a, b) => a[0] - b[0]);
  return [chosen.map(([i, rank]) => ({ ...scenes[i], rank })), chosen.map(([i]) => i)];
}

function argmax(values) {
  let best = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
  return best;
}

// ---------------------------------------------------------------- reading

let hostTurn = 0;

// a geotiff.js client for one file: every request goes to the next of the bucket's host names
// (Content-Range is not exposed to pages by the bucket, geotiff.js does not need it)
function bucketClient(href, net) {
  const prefix = BUCKET_HOSTS.find((host) => href.startsWith(host));
  const path = prefix ? href.slice(prefix.length) : null;

  class Answer extends GeoTIFF.BaseResponse {
    constructor(response, data) { super(); this.response = response; this.data = data; }
    get status() { return this.response.status; }
    getHeader(name) { return this.response.headers.get(name) || undefined; }
    async getData() { return this.data; }
  }

  const fetchFn = net.fetchFn; // called bare: a browser's fetch refuses another `this`
  class Client extends GeoTIFF.BaseClient {
    async request({ headers, signal } = {}) {
      try {
        return await this.attempts(headers, signal);
      } catch (error) {
        this.problem = error.message; // geotiff.js reports a failed block only as "Request failed"
        throw error;
      }
    }

    async attempts(headers, signal) {
      for (let attempt = 0; ; attempt++) {
        const url = path === null ? href : BUCKET_HOSTS[hostTurn++ % BUCKET_HOSTS.length] + path;
        let response, data;
        try {
          [response, data] = await fetchWithin(fetchFn, url, { headers, signal }, (answer) => (answer.ok ? answer.arrayBuffer() : null));
        } catch (error) { // a network error: try again unless stopped
          if (signal?.aborted || attempt === RETRIES) throw error;
          await sleep(1000 * 2 ** attempt, signal);
          continue;
        }
        net.requests += 1;
        if (response.ok) {
          net.bytes += data.byteLength;
          return new Answer(response, data);
        }
        const again = response.status === 429 || response.status >= 500;
        if (!again || attempt === RETRIES) throw new Error(`HTTP ${response.status}`);
        await sleep(1000 * 2 ** attempt, signal);
      }
    }
  }
  return new Client(href);
}

function allclose(a, b) { // np.allclose with its defaults
  return a.every((v, i) => Math.abs(v - b[i]) <= 1e-8 + 1e-5 * Math.abs(b[i]));
}

/** One file's values over the polygon's window. factor: 1 for a 20 m file, 2 for a 10 m file.
 * window: [first row, first column, rows, columns] on the 20 m grid. Returns {values, scaling}
 * (scaling [scale, offset, nodata] only when asked for: the band files). */
export async function readWindow(href, grid, factor, window, { net, signal, scaling = false }) {
  const [row0, col0, rows, cols] = window;
  const client = bucketClient(href, net);
  try {
    const tiff = await GeoTIFF.fromCustomClient(client, { blockSize: BLOCK_SIZE }, signal);
    const image = await tiff.getImage();
    const resolution = RES / factor;
    const origin = image.getOrigin(), size = image.getResolution();
    const expected = [resolution, 0, grid.x0, 0, -resolution, grid.y0];
    if (image.getGeoKeys().ProjectedCSTypeGeoKey !== grid.epsg || image.getHeight() !== grid.height * factor ||
        image.getWidth() !== grid.width * factor || !allclose([size[0], 0, origin[0], 0, size[1], origin[1]], expected)) {
      throw new Error(`${href}: not on the tile grid`);
    }
    const box = [col0 * factor, row0 * factor, (col0 + cols) * factor, (row0 + rows) * factor];
    const [values] = await image.readRasters({ window: box, samples: [0], signal });
    let info = null;
    if (scaling) {
      // GDAL reads scale and offset from the GDAL_METADATA tag (1 and 0 when absent) and nodata from GDAL_NODATA
      const metadata = (await image.getGDALMetadata(0)) || {};
      info = [metadata.SCALE === undefined ? 1 : Number(metadata.SCALE),
        metadata.OFFSET === undefined ? 0 : Number(metadata.OFFSET), image.getGDALNoData()];
    }
    return { values, scaling: info };
  } catch (error) {
    if (signal?.aborted) throw signal.reason ?? error;
    if (error.message.endsWith("not on the tile grid")) throw error;
    throw new Error(`reading ${href.split("/").slice(-2).join("/")} failed: ${client.problem || error.message}`);
  }
}

function checkScaling(scene, band, [scale, offset, nodata]) {
  // the recipe assumes reflectance = value * 0.0001 - 0.1 and 0 for no data, as in all 599 training scenes
  if (!(Math.abs(scale - 0.0001) < 1e-10 && Math.abs(offset + 0.1) < 1e-8 && nodata === 0)) {
    throw new Error(`${scene.sceneId} ${band}: scale ${scale}, offset ${offset}, nodata ${nodata}; ` +
      "the model's inputs assume 0.0001, -0.1 and 0");
  }
}

// runs async tasks with at most `limit` of them at once
function limiter(limit) {
  let active = 0;
  const waiting = [];
  function next() {
    if (active >= limit || !waiting.length) return;
    active += 1;
    const { task, resolve, reject } = waiting.shift();
    task().then(resolve, reject).finally(() => { active -= 1; next(); });
  }
  return (task) => new Promise((resolve, reject) => { waiting.push({ task, resolve, reject }); next(); });
}

// the values of a window thinned by step: every step-th row and column, starting at the first
export function thin(values, rows, cols, step) {
  const h = Math.ceil(rows / step), w = Math.ceil(cols / step);
  const out = new values.constructor(h * w);
  for (let i = 0; i < h; i++) for (let j = 0; j < w; j++) out[i * w + j] = values[i * step * cols + j * step];
  return { data: out, h, w };
}

/** Raw values of the polygon's cells in every scene: first the scene classification of all scenes,
 * then the ten bands of the scenes worth reading (with choose the rank 1 and 2 scenes per window,
 * otherwise every scene with at least one clear cell). Returns {kept, stats}: the scenes kept (in
 * time order, each with b10 Uint16Array [cells, 4, 4], b20 [cells, 6], scl Uint8Array [cells] and
 * the window's pictures) and the counts. */
export async function readScenes(scenes, cells, grid, { onProgress, signal, fetchFn = globalThis.fetch, choose = false } = {}) {
  const n = cells.row.length;
  const rowMin = Math.min(...cells.row), rowMax = Math.max(...cells.row);
  const colMin = Math.min(...cells.col), colMax = Math.max(...cells.col);
  // the window read: the polygon's cells and a few cells of surroundings for the pictures
  const row0 = Math.max(rowMin - VIEW_MARGIN, 0), col0 = Math.max(colMin - VIEW_MARGIN, 0);
  const row1 = Math.min(rowMax + VIEW_MARGIN, grid.height - 1), col1 = Math.min(colMax + VIEW_MARGIN, grid.width - 1);
  const window = [row0, col0, row1 - row0 + 1, col1 - col0 + 1];
  const [, , rows, cols] = window;
  const step = Math.max(1, Math.ceil(Math.sqrt(rows * cols / VIEW_MAX_CELLS))); // large windows are thinned for the pictures
  const r = Array.from(cells.row, (v) => v - row0), c = Array.from(cells.col, (v) => v - col0);
  const report = (stage, done, total) => onProgress && onProgress({ stage, done, total });

  // one failed read stops the others: they share this controller with the caller's signal
  signal?.throwIfAborted();
  const stop = new AbortController();
  const onAbort = () => stop.abort(signal.reason);
  signal?.addEventListener("abort", onAbort, { once: true });
  const net = { fetchFn, requests: 0, bytes: 0 };
  const run = limiter(PARALLEL_READS);
  let done = 0;
  const submit = (href, factor, stage, total, scaling = false) => {
    const job = run(async () => {
      stop.signal.throwIfAborted();
      const answer = await readWindow(href, grid, factor, window, { net, signal: stop.signal, scaling });
      report(stage, ++done, total);
      return answer;
    });
    job.catch((error) => stop.abort(error)); // the first failure stops the rest
    return job;
  };

  try {
    report("scene classification", 0, scenes.length);
    const sclJobs = scenes.map((scene) => submit(scene.hrefs.scl, 1, "scene classification", scenes.length));
    const scl = [], sclViews = [], clear = [];
    for (const job of sclJobs) {
      const { values } = await job;
      const own = new Uint8Array(n);
      const isClear = new Uint8Array(n);
      for (let i = 0; i < n; i++) {
        own[i] = values[r[i] * cols + c[i]];
        isClear[i] = CLEAR_SCL.includes(own[i]) ? 1 : 0;
      }
      scl.push(own);
      clear.push(isClear);
      sclViews.push(thin(values, rows, cols, step));
    }
    let files = scenes.length;

    let kept, positions;
    if (choose) {
      [kept, positions] = chooseScenes(scenes, clear);
    } else {
      positions = scenes.map((_, i) => i).filter((i) => clear[i].some((v) => v));
      kept = positions.map((i) => ({ ...scenes[i] }));
    }

    const total = kept.length * BANDS.length;
    report("bands", 0, total);
    done = 0;
    const bandJobs = kept.map((scene) => BANDS.map((band) => submit(scene.hrefs[band], B10.includes(band) ? 2 : 1, "bands", total, true)));
    for (let k = 0; k < kept.length; k++) {
      const scene = kept[k];
      const b10 = new Uint16Array(n * 16), b20 = new Uint16Array(n * 6);
      const view10 = [], view20 = [];
      for (let b = 0; b < B10.length; b++) {
        const { values, scaling } = await bandJobs[k][b];
        checkScaling(scene, B10[b], scaling);
        const width = 2 * cols;
        for (let i = 0; i < n; i++) {
          SUBPIXELS.forEach(([dr, dc], s) => { b10[i * 16 + b * 4 + s] = values[(2 * r[i] + dr) * width + 2 * c[i] + dc]; });
        }
        view10.push(thin(values, 2 * rows, 2 * cols, step));
      }
      for (let b = 0; b < B20.length; b++) {
        const { values, scaling } = await bandJobs[k][B10.length + b];
        checkScaling(scene, B20[b], scaling);
        for (let i = 0; i < n; i++) b20[i * 6 + b] = values[r[i] * cols + c[i]];
        view20.push(thin(values, rows, cols, step));
      }
      scene.b10 = b10;
      scene.b20 = b20;
      scene.scl = scl[positions[k]];
      scene.view10 = view10;
      scene.view20 = view20;
      scene.viewScl = sclViews[positions[k]];
    }
    files += total;
    const view = { row0, col0, rows, cols, step };
    return { kept, stats: { scenesLookedAt: scenes.length, filesRead: files, requests: net.requests, bytes: net.bytes, view } };
  } catch (error) {
    stop.abort(error);
    throw signal?.aborted ? signal.reason ?? error : error;
  } finally {
    signal?.removeEventListener("abort", onAbort);
  }
}

// ---------------------------------------------------------------- features

const f16Buffer = new Float32Array(1);

/** A float32 value rounded to float16 (round to nearest, ties to even), as numpy's astype(float16). */
export function float16Round(value) {
  f16Buffer[0] = value;
  const v = f16Buffer[0];
  if (Number.isNaN(v) || v === 0 || !Number.isFinite(v)) return v;
  const size = Math.abs(v);
  if (size >= 65520) return v > 0 ? Infinity : -Infinity; // halfway to 2^16 and above round to infinity
  let exponent = Math.floor(Math.log2(size));
  if (2 ** exponent > size) exponent -= 1;
  if (2 ** (exponent + 1) <= size) exponent += 1;
  const quantum = 2 ** (Math.max(exponent, -14) - 10); // subnormals below 2^-14 share the step 2^-24
  const scaled = size / quantum; // exact: a power of two
  const floor = Math.floor(scaled), rest = scaled - floor;
  const rounded = rest > 0.5 || (rest === 0.5 && floor % 2 !== 0) ? floor + 1 : floor;
  return v > 0 ? rounded * quantum : -(rounded * quantum); // a tiny negative value rounds to -0
}

/** The 14 channels of one scene that the model reads, as the release was packed: ten band values
 * (a 10 m band is the mean of its four sub-pixels) and four population standard deviations over
 * the sub-pixels, float64 arithmetic then float32. A cell is valid when its class is 4 or 5 and
 * none of its 22 values is 0 (no data). Returns {values Float32Array [cells, 14], valid Uint8Array}. */
export function features(b10, b20, scl) {
  const n = scl.length;
  const values = new Float32Array(n * 14);
  const valid = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    let ok = CLEAR_SCL.includes(scl[i]);
    for (let j = 0; j < 16; j++) if (b10[i * 16 + j] === 0) ok = false;
    for (let j = 0; j < 6; j++) if (b20[i * 6 + j] === 0) ok = false;
    valid[i] = ok ? 1 : 0;
    if (!ok) { values.fill(NaN, i * 14, i * 14 + 14); continue; }
    for (let b = 0; b < 4; b++) {
      const ten = [0, 1, 2, 3].map((s) => b10[i * 16 + b * 4 + s] * 0.0001 - 0.1);
      const mean = (((-0 + ten[0]) + ten[1]) + ten[2]) + ten[3]; // numpy sums four values in order
      const m = mean / 4;
      const d = ten.map((t) => (t - m) * (t - m));
      values[i * 14 + b] = m;
      values[i * 14 + 10 + b] = Math.sqrt(((((-0 + d[0]) + d[1]) + d[2]) + d[3]) / 4);
    }
    for (let b = 0; b < 6; b++) values[i * 14 + 4 + b] = b20[i * 6 + b] * 0.0001 - 0.1;
  }
  return { values, valid };
}

/** x Float32Array [cells, dates, 14] (0 where invalid, rounded through float16 as the training cache
 * was), mask Uint8Array [cells, dates] and the day of year of every date (Float32Array). */
export function modelInputs(kept, n) {
  const dates = kept.length;
  const x = new Float32Array(n * dates * 14);
  const mask = new Uint8Array(n * dates);
  const days = new Float32Array(dates);
  kept.forEach((scene, k) => {
    const { values, valid } = features(scene.b10, scene.b20, scene.scl);
    for (let i = 0; i < n; i++) {
      mask[i * dates + k] = valid[i];
      for (let f = 0; f < 14; f++) x[(i * dates + k) * 14 + f] = valid[i] ? float16Round(values[i * 14 + f]) : 0;
    }
    days[k] = dayOfYear(scene.datetime);
  });
  return { x, mask, days };
}

// ---------------------------------------------------------------- one polygon

// the window's pictures of every date: bands10 [dates, 4, 2*rows', 2*cols'] (a thinned 10 m picture
// padded with 0 as the server does), bands20 [dates, 6, rows', cols'], scl [dates, rows', cols']
export function pictures(kept) {
  const { h: rows, w: cols } = kept[0].viewScl;
  const dates = kept.length;
  const bands10 = new Uint16Array(dates * 4 * 2 * rows * 2 * cols);
  const bands20 = new Uint16Array(dates * 6 * rows * cols);
  const scl = new Uint8Array(dates * rows * cols);
  kept.forEach((scene, k) => {
    scene.view10.forEach(({ data, h, w }, b) => {
      const base = (k * 4 + b) * 4 * rows * cols;
      for (let i = 0; i < h; i++) bands10.set(data.subarray(i * w, (i + 1) * w), base + i * 2 * cols);
    });
    scene.view20.forEach(({ data }, b) => bands20.set(data, (k * 6 + b) * rows * cols));
    scl.set(scene.viewScl.data, k * rows * cols);
  });
  return { rows, cols, bands10, bands20, scl };
}

/** Everything the model needs for one polygon (rings per part, in EPSG:3301 or `crs`). With
 * trainingSceneList on one of the dataset's tiles the scenes are the national dataset's own;
 * otherwise they are searched and chosen for this polygon. scenesFile: the URL of scenes_2025.json
 * or the parsed object. Progress goes to onProgress as {stage, done, total}. */
export async function prepare({ polygon, crs = 3301, trainingSceneList = true, onProgress, signal, fetch: fetchFn = globalThis.fetch,
  scenesFile = "data/scenes_2025.json" }) {
  const started = performance.now();
  await loadScenesFile(scenesFile, fetchFn);
  polygon = polygon.map((part) => part.map(closeRing));
  if (crossesItself(polygon)) throw new Error("the polygon crosses itself; draw it without crossing edges");
  const [tile, polygonTile] = await pickTile(polygon, crs, { fetchFn, signal });
  if (tile === null && !tileNear(polygon, crs)) throw new Error("no Sentinel-2 tile covers this place");
  if (tile === null) throw new Error("no Sentinel-2 tile contains this polygon whole (it may lie across two tiles)");
  const grid = TILES[tile];
  const cells = planCells(polygonTile, grid);
  if (cells === null) throw new Error("the polygon covers no 20 m cell centre (it is too small or too narrow)");
  const ownList = trainingSceneList && tile in SCENES_2025.chosen;

  onProgress && onProgress({ stage: "scene list", done: 0, total: 1 });
  const scenes = ownList ? trainingScenes(tile) : await searchScenes(tile, YEAR, { fetchFn, signal });
  if (!scenes.length) throw new Error(`the catalogue has no usable scenes of tile ${tile} for ${YEAR}`);
  onProgress && onProgress({ stage: "scene list", done: 1, total: 1 });
  const { kept, stats } = await readScenes(scenes, cells, grid, { onProgress, signal, fetchFn, choose: !ownList });
  if (!kept.length) throw new Error("no scene of the season has a clear cell over this polygon");

  const n = cells.row.length;
  const { x, mask, days } = modelInputs(kept, n);
  if (!mask.some((v) => v)) throw new Error("no valid observation over this polygon");
  kept.forEach((scene, k) => {
    scene.clearCells = scene.scl.reduce((sum, v) => sum + (CLEAR_SCL.includes(v) ? 1 : 0), 0);
    let validCells = 0;
    for (let i = 0; i < n; i++) validCells += mask[i * kept.length + k];
    scene.validCells = validCells;
  });
  const picture = pictures(kept); // {rows, cols, bands10, bands20, scl}
  for (const scene of kept) { delete scene.view10; delete scene.view20; delete scene.viewScl; }
  // where the pictures sit: the window's top-left corner in the tile's projection, cells of 20 m x step
  const view = { ...stats.view, xLeft: grid.x0 + stats.view.col0 * RES, yTop: grid.y0 - stats.view.row0 * RES };
  return {
    tile, epsg: grid.epsg, grid, year: YEAR, trainingSceneList: ownList, cells, scenes: kept, x, mask, days, view,
    pictures: picture, polygonTile,
    stats: {
      filesRead: stats.filesRead, scenesLookedAt: stats.scenesLookedAt, requests: stats.requests,
      megabytes: Math.round(stats.bytes / 1e5) / 10, seconds: Math.round((performance.now() - started) / 100) / 10,
    },
  };
}
