// the demo page: a map of forest stands, a panel for one stand or drawn area, and live model runs
// through the server's job API (see demo/API.md)

"use strict";

// ---------------------------------------------------------------- constants

const ZOOM_SCORED = 11; // below it the 5 km squares
const ZOOM_REGISTER = 14; // from it the register's stand boundaries
const SCORED_LIMIT = 3000;
const POLL_MS = 500;
const OTHER_SETS = ["validation", "calibration", "benchmark", "blocks", "young"];
// the static site (demo/web) has fewer sets: it lists them in meta.sets, and boot.js sets the flag
let scoredSets = ["test", ...OTHER_SETS];
const STATIC_SITE = Boolean(window.DEMO_STATIC_SITE);
const ESTONIA = { west: 21.5, south: 57.3, east: 28.5, north: 60 }; // the box the register lookup accepts

// error bins in pp and the sequential blue ramp (light = small error)
const ERROR_BREAKS = [5, 10, 15, 25, 40];
const ERROR_COLOURS = ["#b6d5f8", "#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"];

// main species on the map: three hues pass the all-pairs colour check, the rest share one grey
const MAIN_COLOURS = { MA: "#f47230", KS: "#257de0", KU: "#00b894" };
const MAIN_REST = "#a7acb1";

// development stages: plain word, Estonian name for the hover
const STAGES = {
  A: ["clearing", "lage ala"],
  S: ["regenerating", null],
  N: ["young", "noorendik"],
  L: ["pole", "latimets"],
  K: ["middle-aged", "keskealine"],
  V: ["maturing", "valmiv"],
  Y: ["mature", "küps"],
};

// the badge of a stand by its role in the final run
const BADGES = {
  test: ["test stand", "The model never saw this stand; it was used to measure accuracy."],
  fit: ["training stand", "The model saw this stand's label during training."],
  validation: ["validation stand", "Used to choose the model's settings, not to train it."],
  calibration: ["calibration stand", "Used to fine-tune the model's output after training."],
  protected: ["not used", "Kept apart for a comparison with earlier work; the model never saw it."],
  "not used": ["not used", "In the dataset, but not used for training or testing."],
};

// the scored sets in plain words, for the map tooltip
const SET_WORDS = { test: "test", validation: "validation", calibration: "calibration", benchmark: "benchmark", blocks: "comparison squares", young: "young" };

const BASELINES = {
  liis: ["XGBoost (thesis)", "XGBoost with the recipe of an earlier master's thesis, Sentinel-2 features only"],
  own: ["XGBoost (ours)", "XGBoost on our own stand features"],
};

const CONFIDENCE_WORDS = { high: "high", medium: "medium", low: "low" };
// the same colours as --high, --medium, --low in style.css
const CONFIDENCE_COLOURS = { high: "#0aac23", medium: "#e09a00", low: "#dc3c3d" };
// a 5 km square's average expected error, as a gradient between the three confidence colours
const SQUARE_CONFIDENCE_BREAKS = [10, 12.5, 15, 17.5, 20];
const SQUARE_CONFIDENCE_COLOURS = ["#0aac23", "#6bb516", "#b5ad0a", "#e09a00", "#de6b1f", "#dc3c3d"];

const PROGRESS_WORDS = {
  "waiting in the queue": "waiting for another run",
  polygon: "finding the stand",
  "scene list": "finding satellite passes",
  "scene classification": "checking for clouds",
  bands: "reading satellite data",
  model: "running the model",
};

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const MONTHS_LONG = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];

// ---------------------------------------------------------------- view options

// map things, remembered in localStorage; keys stored by older versions are ignored and dropped on the next save
const VIEW_KEY = "forest-demo-view";
const VIEW_DEFAULTS = {
  boundaries: true,
  test: true,
  all: false, // every scored set at once
  validation: false,
  calibration: false,
  benchmark: false,
  blocks: false,
  young: false,
  colour: "error", // error | main | confidence | none
  squares: true,
  cells: true,
  legend: true,
};

function loadStored(storage, key, defaults) {
  // stored values of the right type over the defaults
  try {
    const saved = JSON.parse(storage.getItem(key) || "{}");
    const values = { ...defaults };
    for (const name of Object.keys(defaults)) if (typeof saved[name] === typeof defaults[name]) values[name] = saved[name];
    return values;
  } catch (error) {
    return { ...defaults };
  }
}

function loadView() {
  const view = loadStored(localStorage, VIEW_KEY, VIEW_DEFAULTS);
  if (!["error", "main", "confidence", "none"].includes(view.colour)) view.colour = VIEW_DEFAULTS.colour;
  return view;
}

function saveView() {
  localStorage.setItem(VIEW_KEY, JSON.stringify(state.view));
}

// side panel blocks open or closed and the chart toggles, remembered for the session only
const PANEL_KEY = "forest-demo-panel";
const PANEL_DEFAULTS = {
  register: true, // register details open
  passes: true, // satellite passes open
  technical: false, // technical details open
  spread: true, // model spread ticks on the chart
  xgboost: false, // the two XGBoost bars on the chart
};

function setPanelOption(key, value) {
  state.panel[key] = value;
  sessionStorage.setItem(PANEL_KEY, JSON.stringify(state.panel));
}

// ---------------------------------------------------------------- state

const state = {
  meta: null,
  species: [], // [{code, name_en, name_et}] in model order
  view: loadView(),
  panel: loadStored(sessionStorage, PANEL_KEY, PANEL_DEFAULTS),
  selection: null,
  runs: new Map(), // selection key -> run
  requests: {}, // AbortController by layer
  overview: null,
  photo: false, // a photo base layer: light outlines
  drawnLayer: null,
  drawnCount: 0,
  justDrew: 0,
  pick: 0, // counts selections and lookups; a lookup that is no longer the latest is dropped
  lookups: 0, // counts map-click lookups, for their status line
};

// ---------------------------------------------------------------- small helpers

function el(tag, attributes, ...children) {
  // builds DOM with textContent only, so register text never becomes markup
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (name === "class") node.className = value;
    else if (name === "style") node.setAttribute("style", value);
    else if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (value === true) node.setAttribute(name, "");
    else node.setAttribute(name, value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function svg(tag, attributes, ...children) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes || {})) node.setAttribute(name, value);
  for (const child of children.flat()) if (child) node.append(child);
  return node;
}

async function getJSON(url, options) {
  // one API answer; a non-2xx answer throws with the server's {error} text
  const response = await fetch(url, options);
  let body = null;
  try {
    body = await response.json();
  } catch (error) {
    body = null;
  }
  // aborted while the body was read: an abort, not an empty answer
  if (options && options.signal) options.signal.throwIfAborted();
  if (!response.ok) {
    const failure = new Error(body && body.error ? body.error : `the request failed (HTTP ${response.status})`);
    failure.status = response.status;
    failure.body = body;
    throw failure;
  }
  return body;
}

const pp = (value) => `${value.toFixed(1)} pp`;
const count = (n) => n.toLocaleString("en-US");
const sentence = (text) => (text ? text.charAt(0).toUpperCase() + text.slice(1).replace(/\.?$/, ".") : "");

function speciesName(code) {
  const found = state.species.find((s) => s.code === code);
  return found ? found.name_en : code;
}

function errorColour(value) {
  let k = 0;
  while (k < ERROR_BREAKS.length && value >= ERROR_BREAKS[k]) k += 1;
  return ERROR_COLOURS[k];
}

function formatDate(text) {
  // "2025-05-12" -> "12 May 2025"
  const [y, m, d] = String(text).slice(0, 10).split("-").map(Number);
  return `${d} ${MONTHS[m - 1]} ${y}`;
}

function shortDate(text) {
  // "2025-05-12" -> "12 May"
  const [, m, d] = String(text).slice(0, 10).split("-").map(Number);
  return `${d} ${MONTHS[m - 1]}`;
}

function bboxParam() {
  const b = map.getBounds();
  return [b.getWest(), b.getSouth(), b.getEast(), b.getNorth()].map((v) => v.toFixed(6)).join(",");
}

function hint(text, title, extra) {
  // a value with a hover explanation, marked by a dotted underline
  return el("span", { class: `hint${extra ? ` ${extra}` : ""}`, title, tabindex: "0" }, text);
}

// ---------------------------------------------------------------- tooltip

// one small tooltip for the whole page (the viewer included): the text of an element's title,
// shown after a short delay on hover or keyboard focus; the title moves to data-tip so that the
// browser's own, slower tooltip does not follow. Leaflet's map tooltips are separate.
// While a tip is pending or shown, a light timer checks that it still belongs on screen: its element
// is in the page, visible, and under the pointer (or focused, for a keyboard tip); otherwise it goes.
const TIP_DELAY_MS = 150;
const TIP_CHECK_MS = 120;
const TIP_TOUCH_MS = 3000;
const tip = el("div", { class: "page-tip", role: "tooltip", hidden: true });
document.body.append(tip);
let tipTarget = null; // the element whose text is pending or shown
let tipMode = null; // how it was asked for: "pointer", "focus" or "touch"
let tipTimer = null; // the delay before showing; for a touch tip, its time on screen
let tipCheck = null;
let tipDismissed = null; // closed by a click, Escape, wheel or scroll: stays closed until the pointer leaves the element
let tapHadTip = null; // a second tap on the same element closes its tip
const lastPointer = { x: -1, y: -1, type: "mouse" };

function tipSource(node) {
  // the nearest element with a hover text, or null
  const found = node instanceof Element ? node.closest("[title], [data-tip]") : null;
  if (!found) return null;
  if (found.hasAttribute("title")) {
    const text = found.getAttribute("title");
    found.removeAttribute("title");
    if (!text) {
      // an emptied title means no hover text
      found.removeAttribute("data-tip");
      return null;
    }
    found.dataset.tip = text;
    // the text stays available to assistive technology: as the name of an element without one, else as its description
    const slot = found.dataset.tipAria || (found.hasAttribute("aria-label") || found.textContent.trim() ? "aria-description" : "aria-label");
    found.dataset.tipAria = slot;
    if (!(slot === "aria-description" && found.getAttribute("aria-label") === text)) found.setAttribute(slot, text);
  }
  return found;
}

function scheduleTip(target, mode) {
  if (target !== tipDismissed || mode === "touch") tipDismissed = null; // the pointer has left the dismissed element
  if (target === tipTarget || target === tipDismissed) return;
  hideTip();
  if (!target) return;
  tipTarget = target;
  tipMode = mode;
  tipTimer = setTimeout(showTip, mode === "touch" ? 0 : TIP_DELAY_MS);
  tipCheck = setInterval(checkTip, TIP_CHECK_MS);
}

function tipBelongs() {
  // the element is in the page, has a text and is the topmost thing at the pointer
  // (a keyboard or touch tip: at the element's own centre, and a keyboard tip's element still has focus)
  if (!tipTarget || !tipTarget.isConnected || !tipTarget.dataset.tip) return false;
  if (tipMode === "focus" && !tipTarget.contains(document.activeElement)) return false;
  let { x, y } = lastPointer;
  if (tipMode !== "pointer") {
    const r = tipTarget.getBoundingClientRect();
    x = r.left + r.width / 2;
    y = r.top + r.height / 2;
  }
  const top = document.elementFromPoint(x, y);
  return Boolean(top && tipTarget.contains(top));
}

function checkTip() {
  if (tipTarget && tipTarget.hasAttribute("title")) tipSource(tipTarget); // a title set again meanwhile
  if (!tipBelongs()) {
    hideTip();
    return;
  }
  if (tip.hidden) return;
  if (tip.textContent !== tipTarget.dataset.tip) tip.textContent = tipTarget.dataset.tip;
  placeTip(); // follows the element when the layout moves it
}

function showTip() {
  if (!tipBelongs()) {
    hideTip();
    return;
  }
  tip.textContent = tipTarget.dataset.tip;
  tip.hidden = false;
  placeTip();
  if (tipMode === "touch") tipTimer = setTimeout(hideTip, TIP_TOUCH_MS);
}

function placeTip() {
  // above the element, or below when there is no room; always inside the window
  const r = tipTarget.getBoundingClientRect();
  const w = tip.offsetWidth;
  const h = tip.offsetHeight;
  let top = r.top - h - 6;
  if (top < 4) top = r.bottom + 6;
  top = Math.min(top, window.innerHeight - h - 4);
  const left = Math.max(4, Math.min(r.left + r.width / 2 - w / 2, window.innerWidth - w - 4));
  tip.style.left = `${Math.round(left)}px`;
  tip.style.top = `${Math.round(top)}px`;
}

function hideTip() {
  clearTimeout(tipTimer);
  clearInterval(tipCheck);
  tipTarget = null;
  tipMode = null;
  tip.hidden = true;
}

function dismissTip() {
  if (tipTarget) tipDismissed = tipTarget;
  hideTip();
}

function onPointerMove(event) {
  // mouse and pen hover; touch has its own path below
  if (event.pointerType === "touch") return;
  lastPointer.x = event.clientX;
  lastPointer.y = event.clientY;
  if (event.buttons) {
    if (tipMode === "pointer") hideTip(); // dragging or selecting: no tips
    return;
  }
  scheduleTip(tipSource(event.target), "pointer");
}
// pointermove too, so that an element that replaced the one under a still pointer gets its tip on the next move
document.addEventListener("pointerover", onPointerMove, true);
document.addEventListener("pointermove", onPointerMove, { capture: true, passive: true });
document.addEventListener("pointerout", (event) => {
  if (!event.relatedTarget && tipMode === "pointer") hideTip(); // the pointer left the window
}, true);
document.addEventListener("pointerdown", (event) => {
  lastPointer.type = event.pointerType;
  if (event.pointerType === "touch") {
    tapHadTip = tipTarget;
    hideTip();
  } else {
    dismissTip();
  }
}, true);
document.addEventListener("pointerup", (event) => {
  // a tap shows the text of a hint for a few seconds; a tap on a control just acts
  if (event.pointerType !== "touch") return;
  const target = tipSource(event.target);
  if (target && target !== tapHadTip && !target.closest("button, a, input, select, textarea, label, summary")) scheduleTip(target, "touch");
}, true);
document.addEventListener("pointercancel", hideTip, true);
document.addEventListener("focusin", (event) => {
  if (event.target instanceof Element && event.target.matches(":focus-visible")) scheduleTip(tipSource(event.target), "focus");
});
document.addEventListener("focusout", () => {
  if (tipMode === "focus") hideTip();
});
document.addEventListener("wheel", dismissTip, { capture: true, passive: true });
document.addEventListener("scroll", () => {
  // the content moved under the pointer; a keyboard tip follows its element or goes when it scrolls out of sight
  if (tipMode === "pointer") dismissTip();
  else if (tipTarget) checkTip();
}, true);
window.addEventListener("blur", hideTip);
document.addEventListener("visibilitychange", hideTip);
window.addEventListener("keydown", (event) => {
  if (event.key === "Escape") dismissTip();
}, true); // on the window, before the viewer's own Escape handler stops the event

// ---------------------------------------------------------------- map

const map = L.map("map", { zoomControl: true, minZoom: 3, maxZoom: 19, worldCopyJump: true }).setView([58.6, 25.4], 7);
for (const [name, z] of [["overviewPane", 402], ["registerPane", 404], ["scoredPane", 406], ["drawnPane", 410], ["cellsPane", 420], ["selectionPane", 430]]) {
  map.createPane(name).style.zIndex = String(z);
}

const baseMap = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 19,
  className: "tiles-muted",
  attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
}).addTo(map);
function satelliteLayer() {
  // the 10 m mosaic is sharp to about zoom 15; above that leaflet upscales the tiles
  return L.tileLayer("https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2024_3857/default/g/{z}/{y}/{x}.jpg", {
    maxNativeZoom: 15,
    maxZoom: 19,
    attribution: '<a href="https://cloudless.eox.at">EOxCloudless 2024</a> by <a href="https://eox.at">EOX IT Services GmbH</a> (contains modified Copernicus Sentinel data 2024), <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>',
  });
}
const satellite = satelliteLayer();

// the aerial photo lies on the satellite picture: outside Estonia the photo service answers blank
// tiles (transparent, or one flat colour), which are hidden so that the satellite picture shows through
const aerialTiles = L.tileLayer("https://tiles.maaamet.ee/tm/tms/1.0.0/foto@GMC/{z}/{x}/{-y}.jpg", {
  maxNativeZoom: 18,
  maxZoom: 19,
  crossOrigin: "anonymous", // the service allows it, so the page can read the tile's pixels
  attribution: "Aerial photo &copy; Estonian Land Board",
});
const tileSample = document.createElement("canvas");
tileSample.width = 8;
tileSample.height = 8;
const tileSampleContext = tileSample.getContext("2d", { willReadFrequently: true });

function isBlankTile(image) {
  // 8 x 8 samples: all transparent, all near white, or all one colour
  tileSampleContext.clearRect(0, 0, 8, 8);
  tileSampleContext.drawImage(image, 0, 0, 8, 8);
  const px = tileSampleContext.getImageData(0, 0, 8, 8).data;
  let transparent = true;
  let white = true;
  let flat = true;
  for (let i = 0; i < px.length; i += 4) {
    if (px[i + 3] > 0) transparent = false;
    if (px[i] <= 250 || px[i + 1] <= 250 || px[i + 2] <= 250) white = false;
    if (Math.abs(px[i] - px[0]) > 2 || Math.abs(px[i + 1] - px[1]) > 2 || Math.abs(px[i + 2] - px[2]) > 2) flat = false;
  }
  return transparent || white || flat;
}

aerialTiles.on("tileload", (event) => {
  if (isBlankTile(event.tile)) event.tile.style.visibility = "hidden";
});
const aerialPhoto = L.layerGroup([satelliteLayer(), aerialTiles]);

// a thin line along the map's top edge while base-map tiles load (it shows only when loading takes a moment)
const tileBar = el("div", { class: "tile-progress", "aria-hidden": "true" });
map.getContainer().append(tileBar);
const tilesLoading = new Set();
for (const layer of [baseMap, satellite, ...aerialPhoto.getLayers()]) {
  layer.on("loading", () => {
    tilesLoading.add(layer);
    tileBar.classList.add("on");
  });
  // a layer switched off while loading never says "load"
  layer.on("load remove", () => {
    tilesLoading.delete(layer);
    tileBar.classList.toggle("on", tilesLoading.size > 0);
  });
}

L.control
  .layers(
    {
      Map: baseMap,
      '<span title="Estonian Land Board aerial photo; outside Estonia the satellite picture">Aerial photo</span>': aerialPhoto,
      '<span title="Cloud-free Sentinel-2 mosaic of the whole world">Satellite</span>': satellite,
    },
    {},
    { position: "topright", collapsed: false },
  )
  .addTo(map);
map.on("baselayerchange", (event) => {
  // on a photo the outlines turn light and the fills let the forest show through
  state.photo = event.layer !== baseMap;
  const drawnColour = state.photo ? "#ffd400" : "#1d2226"; // a drawn area stays visible on photos
  map.pm.setPathOptions({ color: drawnColour, weight: 2.5, fillOpacity: 0.05 });
  if (state.drawnLayer) state.drawnLayer.setStyle({ color: drawnColour });
  if (registerLayer) registerLayer.setStyle(registerStyle);
  if (scoredLayer) scoredLayer.setStyle(scoredStyle);
});
L.control.scale({ imperial: false, position: "bottomright" }).addTo(map);

let overviewLayer = null;
let scoredLayer = null;
let scoredIds = new Set(); // the stands drawn in scoredLayer
let registerLayer = null;
let cellsLayer = null;
const selectionLayer = L.layerGroup().addTo(map);

// drawing: the drawn shape becomes the selection
map.pm.addControls({
  position: "topleft",
  drawMarker: false,
  drawCircleMarker: false,
  drawPolyline: false,
  drawRectangle: true,
  drawPolygon: true,
  drawCircle: false,
  drawText: false,
  editMode: false,
  dragMode: false,
  cutPolygon: false,
  removalMode: false,
  rotateMode: false,
});
// drawn shapes get their own pane above the stands, so that a click inside one does not select a stand under it
map.pm.setPathOptions({ color: "#1d2226", weight: 2.5, fillOpacity: 0.05 });
map.pm.setGlobalOptions({ panes: { vertexPane: "markerPane", layerPane: "drawnPane", markerPane: "markerPane" } });
map.on("pm:create", (event) => {
  state.justDrew = Date.now();
  selectDrawn(event.layer);
});

map.on("click", (event) => {
  // a click on an empty spot asks the register which stand is there
  if (map.pm.globalDrawModeEnabled() || Date.now() - state.justDrew < 500) return;
  if (map.getZoom() < ZOOM_SCORED) return;
  const { lat, lng } = event.latlng.wrap();
  if (lng < ESTONIA.west || lng > ESTONIA.east || lat < ESTONIA.south || lat > ESTONIA.north) return;
  selectAtPoint(lat, lng);
});

map.on("zoomend", () => {
  // the dark "model differs" outline is thick only where stands are big enough to keep their fill visible
  if (scoredLayer && state.view.colour === "main") scoredLayer.setStyle(scoredStyle);
});

// Leaflet's own hover tips on squares and stands: a layer's tip closes when the layer is removed, but
// not when the map moves under a still pointer, and Leaflet opens the tips of layers crossed during a
// drag once the drag ends, wherever the pointer is by then
function closeMapTips(keepUnderPointer) {
  const under = keepUnderPointer && lastPointer.type !== "touch" ? document.elementFromPoint(lastPointer.x, lastPointer.y) : null;
  map.eachLayer((layer) => {
    if (!layer.getTooltip || !layer.getTooltip() || !layer.isTooltipOpen()) return;
    if (under && layer.getElement && layer.getElement() === under) return;
    layer.closeTooltip();
  });
}

function refreshMapTips() {
  // an open tip takes the text of the new colouring
  map.eachLayer((layer) => {
    if (layer.getTooltip && layer.getTooltip() && layer.isTooltipOpen()) layer.getTooltip().update();
  });
}

map.on("zoomstart movestart", () => closeMapTips(false));
map.on("tooltipopen", (event) => {
  // a tapped stand's tip goes by itself, since no pointer leaves it
  if (lastPointer.type === "touch") setTimeout(() => event.tooltip.close(), TIP_TOUCH_MS);
});
document.addEventListener("pointerdown", (event) => {
  if (event.pointerType === "touch") closeMapTips(false);
}, true);
window.addEventListener("blur", () => closeMapTips(false));
document.addEventListener("visibilitychange", () => closeMapTips(false));

let refreshTimer = null;
map.on("moveend", () => {
  setTimeout(() => closeMapTips(true)); // after Leaflet's own moveend handlers
  clearTimeout(refreshTimer);
  refreshTimer = setTimeout(refreshLayers, 250);
});

function refreshLayers() {
  const zoom = map.getZoom();
  if (zoom < ZOOM_SCORED) {
    clearScored();
    clearRegister();
    if (state.view.squares) showOverview();
    else hideOverview();
  } else {
    hideOverview();
    loadScored();
    if (zoom >= ZOOM_REGISTER && state.view.boundaries) loadRegister();
    else clearRegister();
  }
  renderLegend();
}

const SPIN_MS = 800; // one turn of the spinner, as in style.css
function spinner() {
  // the turn follows the page's clock, not the moment the element was made: when the panel is rebuilt
  // while something still loads, the new spinner carries on at the angle of the one it replaces
  return el("span", { class: "spinner", "aria-hidden": "true", style: `animation-delay:-${Math.round(performance.now() % SPIN_MS)}ms` });
}

function setStatus(layer, text, kind = "") {
  // one line per layer in the map's status pill; kind "busy" adds a spinner, "error" makes it red.
  // the line is updated in place, so that a busy line does not blink when another line changes
  const box = document.getElementById("map-status");
  let line = [...box.children].find((node) => node.dataset.layer === layer);
  if (!text) {
    if (line) line.remove();
    return;
  }
  if (!line) {
    line = el("span", { "data-layer": layer });
    box.append(line);
  }
  line.className = `status-line ${kind}`;
  line.replaceChildren(...(kind === "busy" ? [spinner(), text] : [text]));
}

function flashStatus(layer, text, kind = "") {
  // a short note that goes by itself, unless something else took its line meanwhile
  setStatus(layer, text, kind);
  setTimeout(() => {
    const line = [...document.getElementById("map-status").children].find((node) => node.dataset.layer === layer);
    if (line && line.textContent === text) setStatus(layer, null);
  }, 2500);
}

function startRequest(layer) {
  if (state.requests[layer]) state.requests[layer].abort();
  state.requests[layer] = new AbortController();
  return state.requests[layer].signal;
}

// ---------------------------------------------------------------- 5 km squares

let overviewRequest = null; // one request for the squares, shared by the calls that wait for it

async function showOverview() {
  if (!state.overview) {
    setStatus("overview", "Loading squares…", "busy");
    let failed = false;
    try {
      overviewRequest = overviewRequest || getJSON("api/overview?set=test");
      state.overview = await overviewRequest;
    } catch (error) {
      failed = true; // the next move tries again
    }
    overviewRequest = null;
    const wanted = map.getZoom() < ZOOM_SCORED && state.view.squares;
    setStatus("overview", failed && wanted ? "The map squares could not be loaded." : null, "error");
    if (failed) return;
  }
  if (map.getZoom() >= ZOOM_SCORED || !state.view.squares || overviewLayer) return;
  overviewLayer = L.geoJSON(state.overview, {
    pane: "overviewPane",
    style: squareStyle,
    onEachFeature: (feature, layer) => {
      layer.bindTooltip(() => squareTip(feature.properties), { sticky: true, className: "map-tip" });
      layer.on("click", (event) => {
        if (map.pm.globalDrawModeEnabled()) return; // the click belongs to the drawing tool
        L.DomEvent.stopPropagation(event);
        map.fitBounds(layer.getBounds(), { maxZoom: 13, paddingTopLeft: [viewInset(), 0] });
      });
    },
  }).addTo(map);
}

// the squares follow the colour choice: average error, average confidence or the most common main species
function squareStyle(feature) {
  const p = feature.properties;
  let fillColor = errorColour(p.error_pp);
  if (state.view.colour === "confidence") {
    let k = 0;
    while (k < SQUARE_CONFIDENCE_BREAKS.length && p.expected_error_pp >= SQUARE_CONFIDENCE_BREAKS[k]) k += 1;
    fillColor = SQUARE_CONFIDENCE_COLOURS[k];
  } else if (state.view.colour === "main") {
    fillColor = MAIN_COLOURS[p.main_species] || MAIN_REST;
  }
  return { fillColor, fillOpacity: 0.78, color: "#ffffff", weight: 0.6 };
}

function squareTip(p) {
  const stands = `${count(p.stands)} test stands`;
  if (state.view.colour === "confidence") return `Average expected error ${pp(p.expected_error_pp)} on ${stands}`;
  if (state.view.colour === "main") return `Mostly ${p.main_species ? speciesName(p.main_species) : "mixed"}, ${stands}`;
  return `Average error ${pp(p.error_pp)} on ${stands}`;
}

function hideOverview() {
  if (overviewLayer) map.removeLayer(overviewLayer);
  overviewLayer = null;
  setStatus("overview", null); // a request still on its way finishes quietly and is kept
}

// ---------------------------------------------------------------- scored stands

function shownSets() {
  if (state.view.all) return scoredSets;
  return scoredSets.filter((name) => state.view[name]);
}

async function loadScored() {
  const sets = shownSets();
  if (sets.length === 0) {
    clearScored();
    return;
  }
  setStatus("scored", "Loading stands…", "busy");
  let data;
  try {
    const url = `api/scored?bbox=${bboxParam()}&sets=${sets.join(",")}&limit=${SCORED_LIMIT}`;
    data = await getJSON(url, { signal: startRequest("scored") });
  } catch (error) {
    if (error.name === "AbortError") return; // a newer request, or clearScored, owns the status line
    setStatus("scored", "The stands could not be loaded.", "error");
    return;
  }
  setStatus("scored", null);
  if (map.getZoom() < ZOOM_SCORED) return;

  // a stand in two shown sets comes twice; draw it once
  const byId = new Map();
  for (const feature of data.features) if (!byId.has(feature.properties.stand_id)) byId.set(feature.properties.stand_id, feature);
  clearScored();
  scoredIds = new Set([...byId.keys()].map(Number));
  scoredLayer = L.geoJSON({ type: "FeatureCollection", features: [...byId.values()] }, {
    pane: "scoredPane",
    style: scoredStyle,
    onEachFeature: (feature, layer) => {
      layer.bindTooltip(() => scoredTooltip(feature.properties), { sticky: true, className: "map-tip" });
      layer.on("click", (event) => {
        if (map.pm.globalDrawModeEnabled()) return; // the click belongs to the drawing tool
        L.DomEvent.stopPropagation(event);
        selectStand(feature.properties.stand_id);
      });
    },
  }).addTo(map);
  setStatus("scored", data.truncated ? "Zoom in to see all stands." : null);
}

function scoredStyle(feature) {
  const p = feature.properties;
  const fillOpacity = state.photo ? 0.6 : 0.8;
  if (state.view.colour === "none") {
    return { fillColor: "#1d2226", fillOpacity: 0.06, color: state.photo ? "#ffffff" : "#1d2226", weight: 1.4, dashArray: null };
  }
  if (state.view.colour === "main") {
    if (p.dominant_register === null) {
      // tied register shares: no main species
      return { fillColor: "#ffffff", fillOpacity, color: "#1d2226", weight: 1, dashArray: "3 2" };
    }
    const differs = p.dominant_predicted !== p.dominant_register;
    return {
      fillColor: MAIN_COLOURS[p.dominant_register] || MAIN_REST,
      fillOpacity,
      color: differs ? "#1d2226" : "#ffffff",
      weight: differs ? (map.getZoom() >= ZOOM_REGISTER ? 2.4 : 1.2) : 0.7,
      dashArray: null,
    };
  }
  if (state.view.colour === "confidence") {
    return { fillColor: CONFIDENCE_COLOURS[p.confidence], fillOpacity, color: "#ffffff", weight: 0.7, dashArray: null };
  }
  return { fillColor: errorColour(p.error_pp), fillOpacity, color: "#ffffff", weight: 0.7, dashArray: null };
}

function scoredTooltip(p) {
  let line = `Error ${pp(p.error_pp)}`;
  if (state.view.colour === "main") {
    const register = p.dominant_register ? speciesName(p.dominant_register) : "tied";
    line = `Main species ${register}, model ${speciesName(p.dominant_predicted)}`;
  } else if (state.view.colour === "confidence") {
    line = `Confidence ${CONFIDENCE_WORDS[p.confidence]}, error ${pp(p.error_pp)}`;
  }
  const title = shownSets().length > 1 ? `Stand ${p.stand_id}, ${SET_WORDS[p.set]}` : `Stand ${p.stand_id}`;
  return el("div", {}, el("b", {}, title), el("br"), line);
}

function clearScored() {
  if (state.requests.scored) state.requests.scored.abort();
  if (scoredLayer) map.removeLayer(scoredLayer);
  scoredLayer = null;
  scoredIds = new Set();
  setStatus("scored", null);
}

// ---------------------------------------------------------------- register boundaries

async function loadRegister() {
  setStatus("register", "Loading stand boundaries…", "busy");
  let data;
  try {
    data = await getJSON(`api/register?bbox=${bboxParam()}`, { signal: startRequest("register") });
  } catch (error) {
    if (error.name === "AbortError") return; // a newer request, or clearRegister, owns the status line
    setStatus("register", error.body && error.body.too_large ? null : "The forest register did not answer.", "error");
    return;
  }
  setStatus("register", null);
  if (map.getZoom() < ZOOM_REGISTER || !state.view.boundaries) return;
  if (registerLayer) map.removeLayer(registerLayer);
  registerLayer = L.geoJSON(data, {
    pane: "registerPane",
    style: registerStyle,
    onEachFeature: (feature, layer) => {
      layer.bindTooltip(`Stand ${feature.properties.id}`, { sticky: true, className: "map-tip" });
      layer.on("click", (event) => {
        if (map.pm.globalDrawModeEnabled()) return; // the click belongs to the drawing tool
        L.DomEvent.stopPropagation(event);
        selectStand(feature.properties.id);
      });
    },
  }).addTo(map);
}

function registerStyle() {
  return { color: state.photo ? "#f4f6f7" : "#5d656b", weight: 1, opacity: 0.9, fill: true, fillOpacity: 0 };
}

function clearRegister() {
  if (state.requests.register) state.requests.register.abort();
  if (registerLayer) map.removeLayer(registerLayer);
  registerLayer = null;
  setStatus("register", null);
}

// ---------------------------------------------------------------- legend

function ramp(title, titleHover) {
  const labels = ["0", ...ERROR_BREAKS.map(String)];
  return [
    el("div", { class: "legend-title", title: titleHover }, title),
    el("div", { class: "ramp", "aria-hidden": "true" }, ERROR_COLOURS.map((c) => el("span", { style: `background:${c}` }))),
    el("div", { class: "ramp-labels" }, labels.map((t) => el("span", {}, t)), el("span", {}, "pp")),
  ];
}

function renderLegend() {
  const box = document.getElementById("legend");
  const zoom = map.getZoom();
  const view = state.view;
  let body = [];
  if (zoom < ZOOM_SCORED) {
    if (view.squares && view.colour === "confidence") {
      const breaks = SQUARE_CONFIDENCE_BREAKS;
      body = [
        el("div", { class: "legend-title", title: `How sure the model is on average in each 5 km square: its own estimate of its error, from below ${breaks[0]} pp (high) to above ${breaks[breaks.length - 1]} pp (low)` }, "Average confidence"),
        el("div", { class: "ramp", "aria-hidden": "true" }, SQUARE_CONFIDENCE_COLOURS.map((c) => el("span", { style: `background:${c}` }))),
        el("div", { class: "ramp-labels" }, el("span", {}, "high"), el("span", {}, "low")),
      ];
    } else if (view.squares && view.colour === "main") {
      body = [
        el("div", { class: "legend-title", title: "The main species of most test stands in each 5 km square, by the forest register" }, "Most common main species"),
        ...["MA", "KS", "KU"].map((code) => el("div", { class: "legend-row" }, el("span", { class: "swatch", style: `background:${MAIN_COLOURS[code]}` }), speciesName(code))),
        el("div", { class: "legend-row" }, el("span", { class: "swatch", style: `background:${MAIN_REST}` }), "other"),
      ];
    } else if (view.squares) {
      body = ramp("Average error", "Average error of the test stands in each 5 km square, in percentage points");
    }
  } else if (shownSets().length && view.colour === "confidence") {
    const c = state.meta.confidence;
    const errors = Object.fromEntries(c.test.map((g) => [g.level, g.error_pp]));
    const ranges = { high: `below ${c.high_below_pp} pp`, medium: `${c.high_below_pp} to ${c.medium_below_pp} pp`, low: `above ${c.medium_below_pp} pp` };
    body = [
      el(
        "div",
        { class: "legend-title", title: `How sure the model is, from its own estimate of its error: high below ${c.high_below_pp} pp, medium ${c.high_below_pp} to ${c.medium_below_pp} pp, low above ${c.medium_below_pp} pp` },
        "Confidence",
      ),
      ...["high", "medium", "low"].map((level) =>
        el(
          "div",
          { class: "legend-row", title: `Expected error ${ranges[level]}; test stands like this were off by ${pp(errors[level])} on average` },
          el("span", { class: "swatch", style: `background:${CONFIDENCE_COLOURS[level]}` }),
          confidenceIcon(level),
          CONFIDENCE_WORDS[level],
        ),
      ),
    ];
  } else if (shownSets().length && view.colour === "error") {
    body = ramp("Error", "How much of each stand's composition the model put on the wrong species, in percentage points");
  } else if (shownSets().length && view.colour === "main") {
    body = [
      el("div", { class: "legend-title", title: "The main species in the forest register" }, "Main species"),
      ...["MA", "KS", "KU"].map((code) => el("div", { class: "legend-row" }, el("span", { class: "swatch", style: `background:${MAIN_COLOURS[code]}` }), speciesName(code))),
      el("div", { class: "legend-row" }, el("span", { class: "swatch", style: `background:${MAIN_REST}` }), "other"),
      el("div", { class: "legend-row", title: "The model's main species is a different one" }, el("span", { class: "swatch outline" }), "model differs"),
    ];
  }
  if (zoom >= ZOOM_REGISTER && view.boundaries) {
    body.push(el("div", { class: "legend-row" }, el("span", { class: "line-key" }), "stand boundary"));
  }
  const c = map.getCenter().wrap(); // no stands outside Estonia, so no legend there
  const home = c.lng > ESTONIA.west && c.lng < ESTONIA.east && c.lat > ESTONIA.south && c.lat < ESTONIA.north;
  box.hidden = !view.legend || body.length === 0 || !home;
  box.replaceChildren(...body);
}

// ---------------------------------------------------------------- header

// a button with a spinner while its request runs; the count makes only the latest request end it
const busyCounts = new Map();
function startBusy(button) {
  const n = (busyCounts.get(button) || 0) + 1;
  busyCounts.set(button, n);
  button.classList.add("busy");
  button.setAttribute("aria-busy", "true");
  return () => {
    if (busyCounts.get(button) !== n) return;
    button.classList.remove("busy");
    button.removeAttribute("aria-busy");
  };
}

document.getElementById("finder").addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = document.getElementById("find-message");
  const text = document.getElementById("find-id").value.trim();
  if (!/^\d+$/.test(text)) {
    message.textContent = "A stand id is a number.";
    return;
  }
  message.textContent = "";
  const token = ++state.pick;
  const done = startBusy(event.target.querySelector("button[type=submit]"));
  try {
    const found = await getJSON(`api/find?id=${text}`);
    if (token !== state.pick) return; // something else was picked meanwhile
    selectStand(found.stand_id, undefined, found.source === "scored"); // first, so that the panel is open when the map is fitted
    const [w, s, e, n] = found.bbox;
    map.fitBounds([[s, w], [n, e]], { maxZoom: 16, paddingTopLeft: [viewInset() + 40, 40], paddingBottomRight: [40, 40] });
  } catch (error) {
    if (token === state.pick) message.textContent = error.status === 404 ? `No stand ${text}.` : "The search did not work.";
  } finally {
    done();
  }
});

document.getElementById("find-id").addEventListener("input", () => {
  document.getElementById("find-message").textContent = "";
});

document.getElementById("random-test").addEventListener("click", async (event) => {
  const token = ++state.pick;
  document.getElementById("find-message").textContent = "";
  const done = startBusy(event.currentTarget);
  try {
    const found = await getJSON("api/scored/random?set=test&min_cells=10");
    if (token !== state.pick) return;
    selectStand(found.stand_id, undefined, true);
    const centre = map.project([found.lat, found.lon], 16).subtract([viewInset() / 2, 0]); // the stand in the free part of the map
    map.flyTo(map.unproject(centre, 16), 16, { duration: 1.2 });
  } catch (error) {
    if (token === state.pick) document.getElementById("find-message").textContent = "No random stand.";
  } finally {
    done();
  }
});

// the view options sit on the map's left edge and can be folded away
function setViewPanel(open) {
  document.body.classList.toggle("view-closed", !open);
  const button = document.getElementById("view-fold");
  button.setAttribute("aria-expanded", String(open));
  button.title = open ? "Fold away" : "Show the view options";
  localStorage.setItem(`${VIEW_KEY}.panel`, open ? "open" : "closed");
}
document.getElementById("view-fold").addEventListener("click", () => setViewPanel(document.body.classList.contains("view-closed")));
setViewPanel(localStorage.getItem(`${VIEW_KEY}.panel`) !== "closed");

function viewInset() {
  // how far the View panel reaches into the map from the left: what the map should leave free when it fits something
  return document.body.classList.contains("view-closed") ? 0 : document.getElementById("view-panel").offsetWidth + 16;
}
map.fitBounds([[57.5, 21.7], [59.8, 28.2]], { paddingTopLeft: [viewInset(), 0] }); // Estonia, right of the panel

// the About popover opens under its button
for (const [popoverId, buttonId] of [["about-popover", "about-button"]]) {
  const popover = document.getElementById(popoverId);
  popover.addEventListener("toggle", (event) => {
    if (event.newState !== "open") return;
    const rect = document.getElementById(buttonId).getBoundingClientRect();
    popover.style.top = `${rect.bottom + 6}px`;
    popover.style.right = `${Math.max(8, window.innerWidth - rect.right)}px`;
  });
}

function renderAbout() {
  const facts = state.meta.about;
  const link = (href, text) => el("a", { href, target: "_blank", rel: "noopener" }, text);
  const paragraphs = [
    el("p", {}, "A university course project (University of Tartu, Machine Learning, 2026): a neural network estimates the tree species of each forest stand from a year of Sentinel-2 images."),
    el("p", {}, `Tested on ${count(facts.test_stands)} forest stands not used in training.`),
    el(
      "p",
      {},
      `Average error ${facts.share_error_pp.toFixed(1)} percentage points: the part of a stand's composition put on the wrong species. `,
      `Main species right for ${facts.dominant_accuracy_percent.toFixed(1)} %.`,
    ),
    el(
      "p",
      { class: "muted" },
      "The reference shares are the forest register's inventory estimates (2022-2025), not field measurements, so part of the error is the register's own. Imagery: Sentinel-2, 2025.",
    ),
    STATIC_SITE ? el("p", { class: "muted" }, "Everything runs in your browser. A model run reads 200-500 MB of satellite data.") : null,
    el(
      "p",
      { class: "muted credits" },
      "Credits. Forest data: Estonian forest register (Metsaregister), Estonian Environment Agency / Ministry of Climate, ",
      link("https://creativecommons.org/licenses/by/4.0/", "CC BY 4.0"),
      "; species shares and outlines derived from it. Sentinel-2: contains modified Copernicus Sentinel data 2025, read from the Earth Search open data bucket (Element 84). ",
      "Aerial photo: Estonian Land Board. Base map: OpenStreetMap contributors. Satellite mosaic: ",
      link("https://cloudless.eox.at", "EOxCloudless 2024"),
      " by EOX IT Services GmbH (contains modified Copernicus Sentinel data 2024), ",
      link("https://creativecommons.org/licenses/by-nc-sa/4.0/", "CC BY-NC-SA 4.0"),
      ".",
      STATIC_SITE ? [" ", link("licenses.txt", "Code licences"), "."] : null,
    ),
  ];
  document.getElementById("about-popover").replaceChildren(...paragraphs.filter((part) => part));
}

function setList() {
  // "test, validation, calibration and young"
  const words = scoredSets.map((name) => SET_WORDS[name] || name);
  return words.length > 1 ? `${words.slice(0, -1).join(", ")} and ${words[words.length - 1]}` : words.join("");
}

function switchRow(key, text, title) {
  return el(
    "label",
    { class: "switch", title },
    el("input", { type: "checkbox", role: "switch", id: `view-${key}`, checked: state.view[key], onchange: (event) => setView(key, event.target.checked) }),
    el("span", {}, text),
  );
}

function renderViewOptions() {
  const colourChoice = el(
    "div",
    { class: "segmented", role: "radiogroup", "aria-label": "Colour stands by" },
    [
      ["error", "error", "How much of each stand's composition the model put on the wrong species"],
      ["main", "main species", "The main species in the forest register, outlined where the model's differs"],
      ["confidence", "confidence", "How sure the model is, from its own estimate of its error"],
      ["none", "none", "Outlines only"],
    ].map(([value, text, title]) =>
      el(
        "label",
        { title },
        el("input", { type: "radio", name: "colour", value, checked: state.view.colour === value, onchange: () => setView("colour", value) }),
        el("span", {}, text),
      ),
    ),
  );
  // with all stands shown, the single set switches have no effect and look so; a set this world lacks has none
  const single = (key, text, title) => {
    if (!scoredSets.includes(key)) return null;
    const row = switchRow(key, text, title);
    if (state.view.all) {
      row.classList.add("off");
      row.querySelector("input").disabled = true;
    }
    return row;
  };
  document.getElementById("view-options").replaceChildren(
    switchRow("boundaries", "Stand boundaries", "All forest register stands, from close zoom"),
    single("test", "Test stands", "The stands the model was tested on"),
    switchRow("all", "All stands with results", `Every stand the model has a stored result for: ${setList()} stands`),
    el(
      "details",
      { class: "more-sets" },
      el("summary", {}, "Other stands with results"),
      single("validation", "Validation", "Used to choose the model's settings"),
      single("calibration", "Calibration", "Used to fine-tune the model's output"),
      single("benchmark", "Benchmark", "The stands of an earlier master's thesis comparison"),
      single("blocks", "Comparison squares", "Stands in squares kept apart for a comparison with earlier work"),
      single("young", "Young stands", "Young stands, outside the model's training"),
    ),
    el("div", { class: "field-label" }, "Colour stands by"),
    colourChoice,
    switchRow("squares", "5 km squares", "Average error per 5 km square when zoomed out"),
    switchRow("cells", "Cells of the selected stand", "The 20 m cells the model read"),
    switchRow("legend", "Legend", "The colour key on the map"),
    el("button", { type: "button", class: "link", onclick: resetView }, "Reset"),
  );
}

function setView(key, value) {
  state.view[key] = value;
  saveView();
  applyView(key);
}

function resetView() {
  state.view = { ...VIEW_DEFAULTS };
  saveView();
  renderViewOptions();
  if (scoredLayer) scoredLayer.setStyle(scoredStyle);
  if (overviewLayer) overviewLayer.setStyle(squareStyle);
  refreshMapTips();
  refreshLayers();
  showCells();
}

function applyView(key) {
  // each switch takes effect at once
  if (key === "colour") {
    if (scoredLayer) scoredLayer.setStyle(scoredStyle);
    if (overviewLayer) overviewLayer.setStyle(squareStyle);
    refreshMapTips();
    renderLegend();
  } else if (key === "legend") {
    renderLegend();
  } else if (key === "cells") {
    showCells();
  } else {
    if (key === "all") {
      // keep the fold-out as it was while the switches are redrawn
      const open = document.querySelector(".more-sets").open;
      renderViewOptions();
      document.querySelector(".more-sets").open = open;
      document.getElementById("view-all").focus();
    }
    refreshLayers();
  }
}

// ---------------------------------------------------------------- panel open and closed

function setPanelOpen(open) {
  document.body.classList.toggle("panel-closed", !open);
  const button = document.getElementById("panel-toggle");
  const text = open ? "Hide panel" : "Show panel";
  button.title = text;
  button.querySelector(".visually-hidden").textContent = text;
  button.setAttribute("aria-expanded", String(open));
  map.invalidateSize();
}

document.getElementById("panel-toggle").addEventListener("click", () => setPanelOpen(document.body.classList.contains("panel-closed")));

// ---------------------------------------------------------------- selection

async function selectAtPoint(lat, lon) {
  const token = ++state.pick;
  const lookup = ++state.lookups; // only a newer lookup takes over the status line
  setStatus("lookup", "Looking for a stand here…", "busy");
  try {
    const record = await getJSON(`api/register/stand?lon=${lon.toFixed(6)}&lat=${lat.toFixed(6)}`);
    if (lookup === state.lookups) setStatus("lookup", null);
    if (token !== state.pick) return; // a newer click or pick came meanwhile
    selectStand(record.properties.id, record);
  } catch (error) {
    if (lookup !== state.lookups) return;
    if (token !== state.pick) setStatus("lookup", null);
    else flashStatus("lookup", error.status === 404 ? "No stand here." : "The lookup did not work.", error.status === 404 ? "" : "error");
  }
}

function selectStand(id, registerRecord, expectChart) {
  // a stand: its stored result (when scored) and its register record load side by side.
  // expectChart: the stand is known to have a stored result, so its chart's place is kept while it loads
  id = Number(id);
  state.pick += 1;
  document.getElementById("find-id").value = String(id);
  history.replaceState(null, "", `#stand=${id}`); // a link to the stand; reload opens it again
  setPanelOpen(true);
  if (state.selection && state.selection.key === `stand:${id}`) return;
  removeDrawn();
  const selection = {
    kind: "stand",
    key: `stand:${id}`,
    id,
    scored: undefined, // undefined while loading, null when not scored
    register: registerRecord, // undefined while loading, null when not in the register
    registerFailed: false,
    scoredFailed: false,
    expectChart: Boolean(expectChart) || scoredIds.has(id),
  };
  state.selection = selection;
  renderPanel();
  document.getElementById("panel").scrollTop = 0;
  drawSelection();
  showCells();

  loadScoredRecord(selection);
  if (registerRecord === undefined) loadRegisterRecord(selection);
}

function loadScoredRecord(selection) {
  selection.scored = undefined;
  selection.scoredFailed = false;
  getJSON(`api/scored/${selection.id}`)
    .then((record) => (selection.scored = record))
    .catch((error) => {
      selection.scored = null;
      selection.scoredFailed = error.status !== 404; // the server did not answer: worth a retry
    })
    .finally(() => afterLoad(selection));
}

function loadRegisterRecord(selection) {
  selection.register = undefined;
  selection.registerFailed = false;
  getJSON(`api/register/stand?id=${selection.id}`)
    .then((record) => (selection.register = record))
    .catch((error) => {
      selection.register = null;
      selection.registerFailed = error.status !== 404;
    })
    .finally(() => afterLoad(selection));
}

function afterLoad(selection) {
  if (state.selection !== selection) return;
  renderPanel();
  drawSelection();
}

function wrapLongitudes(geometry) {
  // a shape drawn on a copy of the world map gets longitudes between -180 and 180
  const wrap = (lon) => ((((lon + 180) % 360) + 360) % 360) - 180;
  return { ...geometry, coordinates: geometry.coordinates.map((ring) => ring.map(([lon, lat]) => [wrap(lon), lat])) };
}

function selectDrawn(layer) {
  removeDrawn();
  state.pick += 1;
  document.getElementById("find-id").value = "";
  history.replaceState(null, "", location.pathname + location.search);
  state.drawnLayer = layer;
  state.drawnCount += 1;
  const geometry = wrapLongitudes(layer.toGeoJSON().geometry);
  state.selection = { kind: "drawn", key: `drawn:${state.drawnCount}`, geometry, area: geodesicHectares(geometry.coordinates[0]) };
  setPanelOpen(true);
  layer.on("click", (event) => L.DomEvent.stopPropagation(event)); // no point lookup under the drawn shape
  selectionLayer.clearLayers();
  showCells();
  renderPanel();
  document.getElementById("panel").scrollTop = 0;
}

function removeDrawn() {
  if (state.drawnLayer) map.removeLayer(state.drawnLayer);
  state.drawnLayer = null;
}

function geodesicHectares(ring) {
  // area of a lon/lat ring on the sphere (the formula Leaflet.draw uses)
  const radius = 6378137;
  const rad = Math.PI / 180;
  let sum = 0;
  for (let i = 0; i < ring.length - 1; i += 1) {
    const [lon1, lat1] = ring[i];
    const [lon2, lat2] = ring[i + 1];
    sum += (lon2 - lon1) * rad * (2 + Math.sin(lat1 * rad) + Math.sin(lat2 * rad));
  }
  return Math.abs((sum * radius * radius) / 2) / 10000;
}

function drawSelection() {
  // the stand's outline: a bright line on a dark casing, visible on the map and on photos
  selectionLayer.clearLayers();
  const s = state.selection;
  if (!s || s.kind !== "stand") return;
  const geometry = (s.scored && s.scored.geometry) || (s.register && s.register.geometry);
  if (!geometry) return;
  L.geoJSON(geometry, { pane: "selectionPane", interactive: false, style: { color: "#10171c", weight: 7, opacity: 0.8, fill: false } }).addTo(selectionLayer);
  L.geoJSON(geometry, { pane: "selectionPane", interactive: false, style: { color: "#ffd400", weight: 3.5, fill: false } }).addTo(selectionLayer);
}

// ---------------------------------------------------------------- panel

function renderPanel() {
  const s = state.selection;
  const body = document.getElementById("panel-body");
  const focusedId = document.activeElement && body.contains(document.activeElement) ? document.activeElement.id : null;
  body.replaceChildren(...(s.kind === "drawn" ? drawnPanel(s) : standPanel(s)).filter((part) => part));
  if (focusedId && document.getElementById(focusedId)) document.getElementById(focusedId).focus();
}

function standPanel(s) {
  const record = s.scored;
  const register = s.register;
  const run = state.runs.get(s.key);
  const loading = record === undefined || register === undefined;
  const role = record ? record.role : register ? register.role : null;

  const head = el("div", { class: "title-line" }, el("h2", {}, `Stand ${s.id}`), role && BADGES[role] ? badge(role) : null);
  const parts = [head];

  if (!loading && !record && !register) {
    const failed = s.registerFailed || s.scoredFailed;
    const text = s.registerFailed ? "The forest register did not answer. " : s.scoredFailed ? (STATIC_SITE ? "The stored result did not load. " : "The server did not answer. ") : "No stand with this id.";
    parts.push(el("p", { class: "muted" }, text, failed ? retryButton(s) : null));
    return parts;
  }
  parts.push(standFacts(s));
  if (s.registerFailed && record) parts.push(el("p", { class: "muted" }, "The forest register did not answer. ", retryButton(s)));
  if (s.scoredFailed && register) parts.push(el("p", { class: "muted" }, "The stored result did not load. ", retryButton(s)));

  // the composition: the stored result at once, a live run replaces it
  const done = run && run.status === "done" ? run.result : null;
  let model = null;
  if (done) model = { shares: done.shares, spread: done.spread, matches: done.matches_stored === true };
  else if (record) model = { shares: record.corrected, spread: record.spread || null, matches: false };
  const label = record ? record.register_shares : done && done.label ? done.label.shares : null;
  if (model) {
    const series = [];
    if (label) series.push({ name: "Register", title: "Species shares in the forest register", colour: "var(--register)", values: label });
    series.push({ name: "Model", title: "The model's prediction from the satellite data", colour: "var(--model)", values: model.shares, spread: model.spread, matches: model.matches });
    const baselines = state.panel.xgboost && record;
    if (baselines) {
      for (const key of ["liis", "own"]) series.push({ name: BASELINES[key][0], title: BASELINES[key][1], colour: `var(--${key})`, values: record.baselines[key].corrected });
    }
    const errorPp = done ? done.error_pp : record ? record.error_pp : null;
    const expected = done ? done.expected_error_pp : record.expected_error_pp;
    const confidence = done ? done.confidence : record.confidence;
    const peers = done ? done.peers : record ? record.peers : null;
    parts.push(el("section", { class: "block" }, compositionChart(series, Boolean(record)), keyFigures(errorPp, confidence, expected, baselines ? record : null, peers)));
  } else if (record === undefined) {
    // the stored result is on its way: its place, with a spinner (a chart's height when one is known to come)
    parts.push(el("section", { class: `block waiting${s.expectChart ? " chart-size" : ""}`, "aria-busy": "true" }, spinner()));
  }

  parts.push(runBlock(s, run));
  if (done) parts.push(...afterRun(s, run));
  if (register && register.elements) parts.push(registerDetails(register));
  if (register === undefined) parts.push(el("div", { class: "block fold waiting-line", "aria-busy": "true" }, "Register details", spinner()));
  parts.push(technicalDetails(record, done));
  return parts;
}

function fold(key, summary, extraClass, ...content) {
  // a block that folds to one quiet line; open or closed is remembered for the session
  return el(
    "details",
    {
      class: `block fold ${extraClass}`,
      open: state.panel[key],
      // the event comes a moment later: a block the panel has redrawn meanwhile no longer counts
      ontoggle: (event) => event.target.isConnected && setPanelOption(key, event.target.open),
    },
    el("summary", {}, summary),
    ...content,
  );
}

function retryButton(s) {
  // loads again whatever failed: the register record, the stored result or both
  const retry = () => {
    if (s.registerFailed) loadRegisterRecord(s);
    if (s.scoredFailed) loadScoredRecord(s);
    renderPanel();
  };
  return el("button", { type: "button", class: "link", onclick: retry }, "Try again");
}

function badge(role) {
  const [text, title] = BADGES[role]; // the same words as the server's badge field
  return el("span", { class: `badge ${role === "test" ? "test" : ""}`, title, tabindex: "0" }, text);
}

function firstLayerMean(register, field) {
  // the species rows' value of the first layer, weighted by their shares; null when no row has one
  const rows = register && register.elements ? register.elements.filter((r) => r.rinne_kood === "1" && r.osakaal > 0 && r[field] !== null && r[field] !== undefined) : [];
  const total = rows.reduce((sum, r) => sum + r.osakaal, 0);
  return total ? rows.reduce((sum, r) => sum + r.osakaal * r[field], 0) / total : null;
}

function standFacts(s) {
  const record = s.scored;
  const register = s.register;
  const p = register ? register.properties : {};
  const rows = [];
  const add = (term, value) => rows.push(el("dt", {}, term), el("dd", {}, value));
  // a row whose value is still on its way keeps its place with a quiet grey bar
  const waiting = (term) => add(term, el("span", { class: "skeleton", "aria-label": "loading" }));
  const bothLoading = record === undefined && register === undefined;

  const area = record ? record.area_ha : register ? register.area_ha : null;
  if (area !== null && area !== undefined) add("Area", `${area.toFixed(2)} ha`);
  else if (bothLoading) waiting("Area");

  const stage = register && register.stage ? register.stage.code : record ? record.stage : null;
  if (stage && STAGES[stage]) {
    const [word, estonian] = STAGES[stage];
    add("Stage", hint(word, estonian ? `${stage}, ${estonian}` : stage));
  } else if (register === undefined) {
    waiting("Stage");
  }
  const age = p.keskm_vanus !== null && p.keskm_vanus !== undefined ? p.keskm_vanus : firstLayerMean(register, "vanus");
  if (age !== null) add("Age", `${Math.round(age)} years`);
  else if (register === undefined) waiting("Age");
  const height = firstLayerMean(register, "korgus");
  if (height !== null) add("Height", `${height.toFixed(1)} m`);
  else if (register === undefined) waiting("Height");

  const inventoried = record ? record.inventory_date : p.invent_kp;
  if (inventoried) add("Inventoried", hint(String(inventoried).slice(0, 4), `Inventoried ${formatDate(inventoried)}`));
  else if (bothLoading) waiting("Inventoried");

  const scope = record && record.in_scope !== undefined ? record : register;
  if (scope && scope.in_scope !== undefined) {
    const reasons = scope.scope_reasons || [];
    const title = scope.in_scope
      ? "A forest stand of the kind the model was trained on: 0.25 ha or more, pole stage or older, inventoried 2022 to 2025"
      : sentence(reasons.join("; "));
    add("In scope", hint(scope.in_scope ? "yes" : "no", title));
  } else if (bothLoading) {
    waiting("In scope");
  }
  if (record && record.county) add("County", record.county);
  else if (record === undefined && s.expectChart) waiting("County");
  return el("dl", { class: "facts" }, rows);
}

function drawnPanel(s) {
  const run = state.runs.get(s.key);
  const done = run && run.status === "done" ? run.result : null;
  const parts = [
    el("div", { class: "title-line" }, el("h2", {}, "Drawn area")),
    el("dl", { class: "facts" }, el("dt", {}, "Area"), el("dd", {}, `${s.area < 10 ? s.area.toFixed(2) : s.area.toFixed(0)} ha`)),
  ];
  if (done && done.outside_estonia) parts.push(el("p", { class: "muted" }, "Outside Estonia: the model was trained on Estonian forests."));
  if (done) {
    const series = [{ name: "Model", title: "The model's prediction from the satellite data", colour: "var(--model)", values: done.shares, spread: done.spread }];
    parts.push(el("section", { class: "block" }, compositionChart(series, false), keyFigures(null, done.confidence, done.expected_error_pp, null)));
  }
  parts.push(runBlock(s, run));
  if (done) parts.push(...afterRun(s, run));
  if (done) parts.push(technicalDetails(null, done));
  return parts;
}

// ---------------------------------------------------------------- composition chart

function chartToggle(key, text, title, icon) {
  // a small switch beside the chart legend; remembered for the session
  return el(
    "label",
    { class: "chart-toggle", title },
    el("input", {
      type: "checkbox",
      role: "switch",
      id: `chart-${key}`,
      checked: state.panel[key],
      onchange: (event) => {
        setPanelOption(key, event.target.checked);
        renderPanel();
      },
    }),
    icon,
    text,
  );
}

function compositionChart(series, hasBaselines) {
  // grouped horizontal bars: one group per species, one thin bar per series, the value at the bar end
  const hasSpread = series.some((s) => s.spread);
  const showSpread = state.panel.spread && hasSpread;
  const legend = el(
    "div",
    { class: "chart-legend" },
    series.map((s) =>
      el(
        "span",
        { class: "legend-item", title: s.title },
        el("span", { class: "swatch", style: `background:${s.colour}` }),
        s.name,
        s.matches ? el("span", { class: "check", title: "Identical to the stored test result", "aria-label": "identical to the stored test result" }, "✓") : null,
      ),
    ),
  );
  const toggles = el(
    "div",
    { class: "chart-toggles" },
    hasSpread
      ? chartToggle("spread", "model spread", "Ticks for the model's four internal estimates: far apart means the model is unsure", el("span", { class: "tick-key", "aria-hidden": "true" }))
      : null,
    hasBaselines ? chartToggle("xgboost", "XGBoost", "Bars of two simpler models, for comparison", null) : null,
  );

  const grid = el("div", { class: "chart", role: "table", "aria-label": "Species shares" });
  state.species.forEach((species, k) => {
    grid.append(el("div", { class: "species", role: "rowheader", title: `${species.name_et} (${species.code})` }, species.name_en));
    const bars = el("div", { class: "bars", role: "cell" });
    const empty = series.every((s) => s.values[k] < 0.005); // no value text in a row of zeros
    for (const s of series) {
      const value = s.values[k];
      const track = el("div", { class: "track", title: `${s.name}: ${species.name_en} ${(100 * value).toFixed(1)} %` });
      if (value >= 0.005) track.append(el("div", { class: "bar", style: `width:${(100 * value).toFixed(2)}%;background:${s.colour}` }));
      let labelAt = value; // the value text goes past the bar and past any tick
      if (showSpread && s.spread) {
        const ticks = s.spread.map((row) => row[k]);
        for (const t of ticks) if (t >= 0.005) track.append(el("span", { class: "tick", style: `left:calc(${(100 * t).toFixed(2)}% - 1px)` }));
        labelAt = Math.max(value, ...ticks);
      }
      if (!empty) track.append(el("span", { class: `value${value < 0.005 ? " zero" : ""}`, style: `left:calc(${(100 * labelAt).toFixed(2)}% + 5px)` }, `${Math.round(100 * value)}%`));
      bars.append(el("div", { class: "bar-row", "aria-label": `${s.name} ${Math.round(100 * value)} %` }, track));
    }
    grid.append(bars);
  });
  return el("div", {}, el("div", { class: "chart-head" }, legend, toggles), grid);
}

function confidenceIcon(level) {
  // a shape per level so that the word does not depend on colour: full, half, empty circle
  const nodes = [svg("circle", { cx: 6, cy: 6, r: 4.5, fill: level === "high" ? "currentColor" : "none", stroke: "currentColor", "stroke-width": 1.6 })];
  if (level === "medium") nodes.push(svg("path", { d: "M6 1.5 A4.5 4.5 0 0 1 6 10.5 Z", fill: "currentColor" }));
  return svg("svg", { class: `confidence-icon ${level}`, width: 12, height: 12, viewBox: "0 0 12 12", "aria-hidden": "true" }, nodes);
}

function confidenceTitle(level, expected) {
  const group = state.meta.confidence.test.find((g) => g.level === level);
  return `Expected error about ${pp(expected)}. Test stands with ${level} confidence were off by ${pp(group.error_pp)} on average.`;
}

function keyFigures(errorPp, confidence, expected, record, peers) {
  const items = [];
  if (errorPp !== null && errorPp !== undefined) {
    let text = `The model put ${errorPp.toFixed(1)} % of the stand's composition on the wrong species, compared with the forest register.`;
    if (peers) {
      // a stand of many species is harder than a pure one, so the comparison is with stands like it
      const kind = peers.or_more ? `${peers.species} or more species` : peers.species === 1 ? "one species" : `${peers.species} species`;
      text += ` Better than ${peers.better_than_percent} % of the ${count(peers.stands)} test stands with ${kind}.`;
    }
    items.push(el("span", {}, "Error ", hint(pp(errorPp), text, "strong")));
  }
  if (confidence) {
    items.push(
      el("span", {}, "Confidence: ", el("span", { class: "hint confidence", title: confidenceTitle(confidence, expected), tabindex: "0" }, confidenceIcon(confidence), CONFIDENCE_WORDS[confidence])),
    );
  }
  if (record) {
    for (const key of ["liis", "own"]) items.push(el("span", {}, `${BASELINES[key][0]} `, hint(pp(record.baselines[key].error_pp), `Error of ${BASELINES[key][1]}`, "strong")));
  }
  return el("div", { class: "figures" }, items);
}

// ---------------------------------------------------------------- live run

function runBlock(s, run) {
  if (run && (run.status === "starting" || run.status === "running")) {
    // the site's runs read hundreds of MB: they can be stopped (the local server has no such endpoint)
    const stop = STATIC_SITE && run.jobId ? el("button", { type: "button", class: "link", onclick: () => stopRun(s, run) }, "Stop") : null;
    return el("div", { class: "block run" }, el("div", { id: "run-progress", "aria-live": "polite" }, progressContent(run)), stop);
  }
  if (run && run.status === "done") return null;
  return el(
    "div",
    { class: "block run" },
    el("button", { type: "button", class: "primary", id: "run-button", title: STATIC_SITE ? "Reads about 200-500 MB of 2025 satellite data in your browser, then runs the model (20-50 s)" : "Read the satellite data of 2025 now and run the model", onclick: () => startRun(s) }, "Run model"),
    run && run.status === "error" ? el("p", { class: "run-error" }, sentence(`could not run the model: ${run.error}`)) : null,
  );
}

function progressNow(run) {
  // the words of the run's stage and how far it is (null: no count to show)
  const p = run.progress;
  let text = "starting";
  let fraction = null;
  if (p) {
    text = PROGRESS_WORDS[p.stage] || p.stage;
    if (p.total > 1) {
      text += ` ${p.done} / ${p.total}`;
      fraction = p.done / p.total;
    }
  }
  return { text: sentence(text).replace(/\.$/, "…"), width: fraction === null ? "" : `${(100 * fraction).toFixed(1)}%` };
}

function progressContent(run) {
  // the spinner shows activity at once, also while the bar still stands at zero
  const { text, width } = progressNow(run);
  const fill = el("span");
  fill.style.width = width;
  return [
    el("p", { class: "progress-text" }, spinner(), el("span", { class: "progress-words" }, text)),
    el("div", { class: `progress-bar${width ? "" : " indeterminate"}` }, fill),
  ];
}

function updateProgress(box, run) {
  // changes the words and the bar where they stand. new elements at every poll would start the spinner's
  // turn and the bar's slide from the beginning each time, before either gets round
  const { text, width } = progressNow(run);
  box.querySelector(".progress-words").textContent = text;
  const bar = box.querySelector(".progress-bar");
  bar.classList.toggle("indeterminate", !width);
  bar.firstElementChild.style.width = width;
}

async function startRun(s) {
  const run = { status: "starting", jobId: null, progress: null, result: null, error: null };
  state.runs.set(s.key, run);
  renderPanel();
  const body = s.kind === "drawn" ? { geometry: s.geometry } : { stand_id: s.id };
  try {
    const answer = await getJSON("api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    run.jobId = answer.job_id;
    run.status = "running";
    if (isShown(s)) renderPanel(); // now with the Stop link
    poll(s, run);
  } catch (error) {
    run.status = "error";
    run.error = error.message;
    if (isShown(s)) renderPanel();
  }
}

function stopRun(s, run) {
  // the run is dropped at once, the job stops its downloads on its own; Run model is offered again
  getJSON(`api/jobs/${run.jobId}/stop`, { method: "POST" }).catch(() => {});
  state.runs.delete(s.key);
  if (isShown(s)) renderPanel();
}

async function poll(s, run) {
  if (state.runs.get(s.key) !== run) return; // stopped
  let job;
  try {
    job = await getJSON(`api/jobs/${run.jobId}`);
  } catch (error) {
    run.status = "error";
    run.error = error.message;
    if (isShown(s)) renderPanel();
    return;
  }
  run.progress = job.progress;
  if (job.status === "running") {
    const box = isShown(s) ? document.getElementById("run-progress") : null;
    if (box) updateProgress(box, run);
    setTimeout(() => poll(s, run), POLL_MS);
    return;
  }
  if (job.status === "done") {
    run.status = "done";
    run.result = job.result;
  } else {
    run.status = "error";
    run.error = job.error;
  }
  if (isShown(s)) {
    renderPanel();
    showCells();
  }
}

function isShown(s) {
  // a run belongs to a selection key, so that it still lands when the stand was picked again meanwhile
  return state.selection && state.selection.key === s.key;
}

function afterRun(s, run) {
  const result = run.result;
  const title = s.kind === "drawn" ? "Drawn area" : `Stand ${s.id}`;
  const viewerButton = el(
    "button",
    {
      type: "button",
      id: "viewer-button",
      onclick: () => {
        if (typeof window.openSatelliteViewer !== "function") return;
        // when the pictures are gone, the run goes too and the panel offers Run model again
        window.openSatelliteViewer({
          jobId: run.jobId,
          title,
          onGone: () => {
            state.runs.delete(s.key);
            if (isShown(s)) {
              renderPanel();
              showCells();
            }
          },
        });
      },
    },
    "Satellite data",
  );
  // the passes fold away; the button stays
  return [fold("passes", passesText(result), "passes", passesStrip(result)), el("div", { class: "viewer-open" }, viewerButton)];
}

function passesText(result) {
  const dates = [...new Set(result.dates.map((d) => d.date))].sort(); // two pictures of one day are one date
  if (dates.length === 0) return "No satellite passes";
  const first = Number(dates[0].slice(5, 7)) - 1;
  const last = Number(dates[dates.length - 1].slice(5, 7)) - 1;
  const year = dates[0].slice(0, 4);
  const span = first === last ? `${MONTHS_LONG[first]} ${year}` : `${MONTHS_LONG[first]} to ${MONTHS_LONG[last]} ${year}`;
  return `${dates.length} satellite pass${dates.length === 1 ? "" : "es"}, ${span}`;
}

function passesStrip(result) {
  // one dot per date from March to November, sized by how many cells the model used (the viewer counts the same)
  const year = Number((result.dates[0] || { date: "2025" }).date.slice(0, 4));
  const start = Date.UTC(year, 2, 1);
  const end = Date.UTC(year, 11, 1);
  const at = (iso) => (100 * (Date.parse(`${iso.slice(0, 10)}T12:00:00Z`) - start)) / (end - start);
  const used = result.cells.used || 1;
  const strip = el("div", { class: "strip", role: "img", "aria-label": "Satellite passes over the season, larger dots where more of the stand was used" });
  for (let month = 2; month <= 10; month += 1) {
    const left = (100 * (Date.UTC(year, month, 1) - start)) / (end - start);
    strip.append(el("span", { class: "month", style: `left:${left.toFixed(2)}%` }, MONTHS[month]));
  }
  const byDate = new Map(); // one dot per date: the picture with the most clear cells
  for (const d of result.dates) if (!byDate.has(d.date) || d.valid_cells > byDate.get(d.date).valid_cells) byDate.set(d.date, d);
  for (const d of byDate.values()) {
    const share = Math.min(1, d.valid_cells / used);
    const size = d.valid_cells > 0 ? 3 + 6 * Math.sqrt(share) : 4;
    strip.append(
      el("span", {
        class: `dot${d.valid_cells > 0 ? "" : " cloudy"}`,
        style: `left:${at(d.date).toFixed(2)}%;width:${size.toFixed(1)}px;height:${size.toFixed(1)}px`,
        title: `${shortDate(d.date)}: ${d.valid_cells} of ${result.cells.used} cells used`,
      }),
    );
  }
  return strip;
}

function registerDetails(register) {
  const value = (v, unit) => (v === null || v === undefined ? "–" : `${v}${unit}`);
  const name = (code) => {
    const names = register.species_names[code] || {};
    return el("span", { title: `${names.et || ""} (${code})`.trim() }, names.en || names.et || code);
  };
  const rows = register.elements.filter((row) => row.rinne_kood === "1");
  return fold(
    "register",
    "Register details",
    "register-details",
    rows.length
      ? el(
          "table",
          { class: "rows" },
          el("thead", {}, el("tr", {}, el("th", {}, "Species"), el("th", {}, "Share"), el("th", {}, "Age"), el("th", { title: "Height in metres" }, "Height"), el("th", { title: "Diameter in centimetres" }, "Diam."))),
          el(
            "tbody",
            {},
            rows.map((row) =>
              el(
                "tr",
                {},
                el("td", {}, row.puuliik_kood ? name(row.puuliik_kood) : "–"),
                el("td", {}, value(row.osakaal, "%")),
                el("td", {}, value(row.vanus, "")),
                el("td", {}, value(row.korgus, " m")),
                el("td", {}, value(row.diameeter, " cm")),
              ),
            ),
          ),
        )
      : el("p", { class: "muted" }, "No species rows."),
  );
}

function technicalDetails(record, result) {
  // what is known: from the stored record before a run, from the run after it; null when nothing is
  const rows = [];
  const add = (term, value) => rows.push(el("dt", {}, term), el("dd", {}, value));
  const tile = result ? result.tile : record ? record.tile : null;
  if (tile) add("Tile", hint(tile, "The Sentinel-2 tile the data was read from"));
  if (result) {
    add("Cells used", hint(`${result.cells.used} of ${result.cells.total}`, "20 m cells the model read, of all cells touching the stand"));
    add("Files read", count(result.stats.files_read));
    if (result.stats.megabytes) add("Downloaded", `${Math.round(result.stats.megabytes)} MB`);
    add("Seconds", String(result.stats.seconds));
    add("From cache", result.stats.from_cache ? "yes" : "no");
  } else if (record) {
    add("Cells", hint(String(record.cells), "20 m cells the model read"));
  }
  const expected = result ? result.expected_error_pp : record ? record.expected_error_pp : null;
  if (expected !== null && expected !== undefined) add("Expected error", hint(pp(expected), "The model's own estimate of its error, made without the register label"));
  if (record && record.sets) add("Sets", record.sets.map((name) => SET_WORDS[name] || name).join(", "));
  if (rows.length === 0) return null;
  return fold("technical", "Technical details", "technical", el("dl", { class: "facts small" }, rows));
}

// ---------------------------------------------------------------- cells on the map

function showCells() {
  if (cellsLayer) map.removeLayer(cellsLayer);
  cellsLayer = null;
  const s = state.selection;
  const run = s ? state.runs.get(s.key) : null;
  if (!state.view.cells || !run || run.status !== "done") return;
  cellsLayer = L.geoJSON(run.result.cells.geojson, {
    pane: "cellsPane",
    interactive: false,
    style: (feature) => ({ color: "#ffffff", weight: 0.6, fillColor: "#1d2226", fillOpacity: 0.12 + 0.5 * feature.properties.coverage }),
  }).addTo(map);
}

// ---------------------------------------------------------------- start

async function start() {
  renderViewOptions();
  renderLegend();
  setStatus("meta", "Starting…", "busy");
  try {
    state.meta = await getJSON("api/meta");
  } catch (error) {
    setStatus("meta", STATIC_SITE ? "The page could not load its data. Reload the page." : "The demo server did not answer. Start it and reload the page.", "error");
    return;
  }
  setStatus("meta", null);
  state.species = state.meta.species;
  if (state.meta.sets) {
    // the static site's sets: [{name, ...}] or names
    scoredSets = state.meta.sets.map((set) => (typeof set === "string" ? set : set.name));
    renderViewOptions();
  }
  renderAbout();
  refreshLayers();
  const linked = location.hash.match(/^#stand=(\d+)$/);
  if (linked) {
    document.getElementById("find-id").value = linked[1];
    document.getElementById("finder").requestSubmit();
  }
}

start();
