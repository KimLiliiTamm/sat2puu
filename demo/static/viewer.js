// satellite data viewer: the pictures of one finished model run, drawn on canvas
// usage: window.openSatelliteViewer({ jobId, title, onGone }); onGone() is called when the run's pictures no longer exist
(function () {
  "use strict";

  // the ten bands in the payload's order: 4 at 10 m (bands10), 6 at 20 m (bands20)
  const BANDS = [
    { code: "B02", res: 10, index: 0 },
    { code: "B03", res: 10, index: 1 },
    { code: "B04", res: 10, index: 2 },
    { code: "B08", res: 10, index: 3 },
    { code: "B05", res: 20, index: 0 },
    { code: "B06", res: 20, index: 1 },
    { code: "B07", res: 20, index: 2 },
    { code: "B8A", res: 20, index: 3 },
    { code: "B11", res: 20, index: 4 },
    { code: "B12", res: 20, index: 5 },
  ];
  const DEFAULT_BAND_NAMES = ["Blue", "Green", "Red", "Near infrared", "Red edge 1", "Red edge 2",
    "Red edge 3", "Narrow NIR", "SWIR 1", "SWIR 2"];

  const COMPOSITES = [
    { id: "true", label: "True colour", hover: "Red, green and blue as the eye would see them (reflectance 0 to 0.3)" },
    { id: "false", label: "False colour", hover: "Near infrared, red and green as red, green and blue: healthy leaves look red" },
    { id: "ndvi", label: "NDVI", hover: "Vegetation index (NIR - red) / (NIR + red), 10 m" },
    { id: "ndmi", label: "Moisture", hover: "Moisture index NDMI = (narrow NIR - SWIR 1) / (narrow NIR + SWIR 1), 20 m" },
    { id: "scl", label: "Scene classification", hover: "Sentinel-2's own label for each 20 m pixel: vegetation, bare ground, cloud, shadow and so on" },
  ];

  // sequential ramps, light (low) to dark (high), monotone in lightness
  const NDVI_STOPS = ["#f4f1dc", "#dde8b4", "#b5d68c", "#86bf68", "#58a24c", "#2f8338", "#156427", "#0a4619", "#04300f"];
  const NDMI_STOPS = ["#f3f7fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0f4a96", "#0e3d7e"];
  const NDVI_RANGE = [0.2, 1], NDMI_RANGE = [-0.4, 0.6]; // forest sits at 0.7 to 0.9: the middle of the ramp

  // scene classification: the usual Sentinel-2 colours, a little muted
  const SCL_COLOURS = {
    0: "#000000", 1: "#e0201c", 2: "#3d3d3d", 3: "#7a5230", 4: "#2f9e44", 5: "#e8c547",
    6: "#2f6fd1", 7: "#9a9a9a", 8: "#c4c4c4", 9: "#f4f4f4", 10: "#8fd3f0", 11: "#e48ad8",
  };
  const CLEAR = (c) => c === 4 || c === 5;

  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const MONTHS_LONG = ["January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December"];
  const THUMB = 120; // longer side of a small picture, css px
  const GREY_TOP = 235; // single bands stop short of white, so that bright pixels stay grey
  const DIM = 0.72; // how far a cloudy pixel fades towards a light blue-grey, which no picture uses otherwise
  const FADE = 0.65; // how far a pixel the model did not read fades towards a light neutral
  const NEUTRAL = [238, 239, 235];
  // mask states per picture pixel and date
  const NOT_READ = 0, READ = 1, SKIPPED = 2;
  const STATE_TEXT = { [READ]: "read by the model", [SKIPPED]: "skipped on this date", [NOT_READ]: "not read" };
  const SELECTOR_HOVER = "The model reads all ten bands of its cells on every date they are clear. The colour pictures and indexes are ways of looking at the same numbers.";

  // ---------------------------------------------------------------- helpers

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    return node;
  }

  function svg(tag, attrs) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const k in attrs) node.setAttribute(k, attrs[k]);
    return node;
  }

  function decode(base64) {
    const text = atob(base64);
    const bytes = new Uint8Array(text.length);
    for (let i = 0; i < text.length; i++) bytes[i] = text.charCodeAt(i);
    return bytes;
  }

  function hexToRgb(hex) {
    return [parseInt(hex.slice(1, 3), 16), parseInt(hex.slice(3, 5), 16), parseInt(hex.slice(5, 7), 16)];
  }

  // 256 colours interpolated between the stops
  function rampLut(stops) {
    const rgb = stops.map(hexToRgb);
    const lut = new Uint8Array(256 * 3);
    for (let i = 0; i < 256; i++) {
      const t = (i / 255) * (rgb.length - 1);
      const k = Math.min(Math.floor(t), rgb.length - 2);
      const f = t - k;
      for (let c = 0; c < 3; c++) lut[i * 3 + c] = Math.round(rgb[k][c] + (rgb[k + 1][c] - rgb[k][c]) * f);
    }
    return lut;
  }
  const NDVI_LUT = rampLut(NDVI_STOPS), NDMI_LUT = rampLut(NDMI_STOPS);

  function parseDate(iso) {
    const [y, m, d] = iso.slice(0, 10).split("-").map(Number);
    const doy = (Date.UTC(y, m - 1, d) - Date.UTC(y, 0, 1)) / 86400000;
    return { y, m, d, doy, short: `${d} ${MONTHS[m - 1]}`, long: `${d} ${MONTHS[m - 1]}` };
  }

  // a second picture of the same day (the satellites overlap) is captioned "8 Apr (2)"
  function markRepeats(dates) {
    const seen = {};
    for (const date of dates) {
      const day = `${date.m}-${date.d}`;
      seen[day] = (seen[day] || 0) + 1;
      if (seen[day] > 1) {
        date.short += ` (${seen[day]})`;
        date.long += ` (${seen[day]})`;
        date.again = true;
      }
    }
    return dates;
  }

  function fmt(v, digits) {
    return v == null || !isFinite(v) ? "–" : v.toFixed(digits);
  }

  // resolves after the browser has painted once, so that a spinner shows before heavy work
  function nextPaint() {
    return new Promise((resolve) => requestAnimationFrame(() => setTimeout(resolve, 0)));
  }

  // a hover text for the page's tooltip. once the tooltip has moved an element's title to data-tip,
  // the new text goes there too: a fresh title under a resting pointer would bring the browser's own tooltip
  function setHover(node, text) {
    if (!node.hasAttribute("data-tip")) {
      if (text) node.title = text;
      else node.removeAttribute("title");
      return;
    }
    const slot = node.dataset.tipAria; // where the tooltip copied the text for screen readers
    if (text) {
      node.dataset.tip = text;
      if (slot && node.getAttribute("aria-label") !== text) node.setAttribute(slot, text);
    } else {
      node.removeAttribute("data-tip");
      if (slot) node.removeAttribute(slot);
    }
  }

  function spinner(text, cls) {
    const box = el("div", cls);
    box.setAttribute("role", "status");
    box.append(el("span", "sv-spinner"), el("span", null, text));
    return box;
  }

  // ---------------------------------------------------------------- data

  function readPayload(p) {
    const D = p.dates.length, R = p.rows, C = p.cols;
    const R10 = p.rows10 || 2 * R, C10 = p.cols10 || 2 * C;
    const b10 = new Uint16Array(decode(p.bands10).buffer);
    const b20 = new Uint16Array(decode(p.bands20).buffer);
    const scl = decode(p.scl);
    if (b10.length !== D * 4 * R10 * C10 || b20.length !== D * 6 * R * C || scl.length !== D * R * C) {
      throw new Error("The satellite pictures have an unexpected size.");
    }
    // the picture pixel of each cell the model read (the one holding its top-left corner when step > 1)
    const cells = (p.cells || []).map(([x, y]) => [Math.floor(x + 1e-6), Math.floor(y + 1e-6)]);
    const N = cells.length;
    const inside = ([x, y]) => x >= 0 && y >= 0 && x < C && y < R;

    // valid[d * N + k]: 1 where cell k went into the model on date d
    let valid;
    if (p.valid) {
      valid = decode(p.valid);
      if (valid.length !== D * N) throw new Error("The satellite pictures have an unexpected size.");
    } else { // a server without 'valid': clear pixels stand in for it
      valid = new Uint8Array(D * N);
      for (let d = 0; d < D; d++) cells.forEach(([x, y], k) => { if (inside([x, y])) valid[d * N + k] = CLEAR(scl[(d * R + y) * C + x]) ? 1 : 0; });
    }

    // per date and picture pixel: read, skipped or not read; a pixel shared by several cells counts as read if any was
    const mask = new Uint8Array(D * R * C);
    const usedCells = [], skipped = [];
    for (let d = 0; d < D; d++) {
      let used = 0;
      cells.forEach(([x, y], k) => {
        const ok = valid[d * N + k] === 1;
        if (ok) used++;
        if (!inside([x, y])) return;
        const i = (d * R + y) * C + x;
        if (ok) mask[i] = READ;
        else if (mask[i] !== READ) mask[i] = SKIPPED;
      });
      usedCells.push(used);
      const list = [];
      for (let i = 0; i < R * C; i++) if (mask[d * R * C + i] === SKIPPED) list.push(i);
      skipped.push(list);
    }

    const data = {
      D, R, C, R10, C10, b10, b20, scl, step: p.step || 1,
      scale: p.scale, offset: p.offset,
      dates: markRepeats(p.dates.map((d) => parseDate(typeof d === "string" ? d : d.date))),
      bandNames: p.band_names && p.band_names.length === 10 ? p.band_names : DEFAULT_BAND_NAMES,
      sclNames: p.scl_names || {},
      outline: p.outline || [],
      cells, N, inside, valid, mask, usedCells, skipped,
    };
    data.dayCount = data.dates.filter((date) => !date.again).length;
    return data;
  }

  // raw value of a band at a pixel of its own resolution (0 = no data)
  function raw(data, band, d, x, y) {
    const b = BANDS[band];
    if (b.res === 10) return data.b10[((d * 4 + b.index) * data.R10 + y) * data.C10 + x];
    return data.b20[((d * 6 + b.index) * data.R + y) * data.C + x];
  }

  function refl(data, v) {
    return v * data.scale + data.offset;
  }

  // 2nd and 98th percentile of a band's valid values on clear pixels over all dates, as raw values
  // (all valid pixels when no pixel is clear)
  function bandStretch(data, band) {
    const b = BANDS[band];
    const ten = b.res === 10;
    const src = ten ? data.b10 : data.b20, per = ten ? 4 : 6;
    const W = ten ? data.C10 : data.C, H = ten ? data.R10 : data.R;
    const hist = new Uint32Array(65536);
    let n = 0;
    for (const onlyClear of [true, false]) {
      for (let d = 0; d < data.D; d++) {
        const start = (d * per + b.index) * W * H;
        for (let y = 0; y < H; y++) {
          const y20 = ten ? Math.min(data.R - 1, y >> 1) : y;
          for (let x = 0; x < W; x++) {
            const v = src[start + y * W + x];
            if (!v) continue;
            if (onlyClear && !CLEAR(data.scl[(d * data.R + y20) * data.C + (ten ? Math.min(data.C - 1, x >> 1) : x)])) continue;
            hist[v]++;
            n++;
          }
        }
      }
      if (n) break;
    }
    if (!n) return [1, 2];
    const lo = n * 0.02, hi = n * 0.98;
    let sum = 0, p2 = 0, p98 = 65535;
    for (let v = 1; v < 65536; v++) {
      const before = sum;
      sum += hist[v];
      if (before < lo && sum >= lo) p2 = v;
      if (before < hi && sum >= hi) { p98 = v; break; }
    }
    return [p2, Math.max(p98, p2 + 1)];
  }

  // value to 0..255 lookup over the whole uint16 range
  function linearLut(data, lowRefl, highRefl, gamma, top = 255) {
    const lut = new Uint8Array(65536);
    for (let v = 1; v < 65536; v++) {
      const t = Math.min(1, Math.max(0, (refl(data, v) - lowRefl) / (highRefl - lowRefl)));
      lut[v] = Math.round(top * Math.pow(t, gamma));
    }
    return lut;
  }

  function isTenMetre(display) {
    if (display === "true" || display === "false" || display === "ndvi") return true;
    if (display.startsWith("band:")) return BANDS[+display.slice(5)].res === 10;
    return false;
  }

  // ---------------------------------------------------------------- pictures

  // one canvas per date at the picture's own resolution, for the chosen display
  function renderSources(state) {
    const data = state.data, display = state.display;
    const ten = isTenMetre(display);
    const W = ten ? data.C10 : data.C, H = ten ? data.R10 : data.R;
    const size = W * H;
    let paint; // (d, i, x, y, out, o) writes rgba into out at o; returns false for no data

    if (display === "true") {
      const lut = linearLut(data, 0, 0.3, 0.6);
      paint = (d, i, x, y, out, o) => {
        const r = data.b10[(d * 4 + 2) * size + i], g = data.b10[(d * 4 + 1) * size + i], b = data.b10[(d * 4) * size + i];
        if (!r || !g || !b) return false;
        out[o] = lut[r]; out[o + 1] = lut[g]; out[o + 2] = lut[b];
        return true;
      };
    } else if (display === "false") {
      const nirLut = linearLut(data, 0, 0.5, 0.8), visLut = linearLut(data, 0, 0.3, 0.8);
      paint = (d, i, x, y, out, o) => {
        const n = data.b10[(d * 4 + 3) * size + i], r = data.b10[(d * 4 + 2) * size + i], g = data.b10[(d * 4 + 1) * size + i];
        if (!n || !r || !g) return false;
        out[o] = nirLut[n]; out[o + 1] = visLut[r]; out[o + 2] = visLut[g];
        return true;
      };
    } else if (display === "ndvi" || display === "ndmi") {
      const [lo, hi] = display === "ndvi" ? NDVI_RANGE : NDMI_RANGE;
      const lut = display === "ndvi" ? NDVI_LUT : NDMI_LUT;
      const src = display === "ndvi" ? data.b10 : data.b20;
      const per = display === "ndvi" ? 4 : 6;
      const a = display === "ndvi" ? 3 : 3, b = display === "ndvi" ? 2 : 4; // nir, red | nir08, swir16
      paint = (d, i, x, y, out, o) => {
        const va = src[(d * per + a) * size + i], vb = src[(d * per + b) * size + i];
        if (!va || !vb) return false;
        const ra = refl(data, va), rb = refl(data, vb);
        const v = (ra - rb) / (ra + rb);
        if (!isFinite(v)) return false;
        const k = Math.round(255 * Math.min(1, Math.max(0, (v - lo) / (hi - lo)))) * 3;
        out[o] = lut[k]; out[o + 1] = lut[k + 1]; out[o + 2] = lut[k + 2];
        return true;
      };
    } else if (display === "scl") {
      const colours = {};
      for (const k in SCL_COLOURS) colours[k] = hexToRgb(SCL_COLOURS[k]);
      paint = (d, i, x, y, out, o) => {
        const c = data.scl[d * size + i];
        if (!c) return false;
        const rgb = colours[c] || colours[7];
        out[o] = rgb[0]; out[o + 1] = rgb[1]; out[o + 2] = rgb[2];
        return true;
      };
    } else {
      const band = +display.slice(5);
      const lut = linearLut(data, refl(data, state.stretch[0]), refl(data, state.stretch[1]), 1, GREY_TOP);
      const b = BANDS[band];
      const src = b.res === 10 ? data.b10 : data.b20, per = b.res === 10 ? 4 : 6;
      paint = (d, i, x, y, out, o) => {
        const v = src[(d * per + b.index) * size + i];
        if (!v) return false;
        out[o] = out[o + 1] = out[o + 2] = lut[v];
        return true;
      };
    }

    // model's view: read pixels in full colour, the rest faded; dimming then only touches the not-read area
    const dim = state.dim && display !== "scl";
    const modelView = state.modelView;
    const surface = [196, 208, 222];
    state.sources = data.dates.map((_, d) => {
      const canvas = state.sources && state.sources[d] && state.sources[d].width === W && state.sources[d].height === H
        ? state.sources[d] : Object.assign(document.createElement("canvas"), { width: W, height: H });
      const ctx = canvas.getContext("2d");
      const image = ctx.createImageData(W, H);
      const out = image.data;
      for (let y = 0; y < H; y++) {
        const y20 = ten ? Math.min(data.R - 1, y >> 1) : y;
        for (let x = 0; x < W; x++) {
          const i = y * W + x, o = i * 4;
          if (!paint(d, i, x, y, out, o)) { out[o + 3] = 0; continue; }
          out[o + 3] = 255;
          if (!dim && !modelView) continue;
          const x20 = ten ? Math.min(data.C - 1, x >> 1) : x;
          const p20 = (d * data.R + y20) * data.C + x20;
          const m = modelView ? data.mask[p20] : NOT_READ;
          if (dim && m === NOT_READ && !CLEAR(data.scl[p20])) {
            for (let c = 0; c < 3; c++) out[o + c] = out[o + c] + (surface[c] - out[o + c]) * DIM;
          }
          if (modelView && m !== READ) {
            for (let c = 0; c < 3; c++) out[o + c] = out[o + c] + (NEUTRAL[c] - out[o + c]) * FADE;
          }
        }
      }
      ctx.putImageData(image, 0, 0);
      return canvas;
    });
  }

  // draws a source picture scaled into a canvas, with the skipped cells marked (model's view) and the outline
  function drawPicture(state, canvas, d, cssW, cssH, thin) {
    const data = state.data;
    const dpr = window.devicePixelRatio || 1;
    const W = Math.round(cssW * dpr), H = Math.round(cssH * dpr);
    if (canvas.width !== W) canvas.width = W;
    if (canvas.height !== H) canvas.height = H;
    canvas.style.width = cssW + "px";
    canvas.style.height = cssH + "px";
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, W, H);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(state.sources[d], 0, 0, W, H);

    const sx = W / data.C, sy = H / data.R; // backing px per picture unit
    const skipped = data.skipped[d];
    if (state.modelView && skipped.length) {
      if (Math.min(sx, sy) >= 5) { // a small cross per skipped pixel
        ctx.strokeStyle = "rgba(52, 56, 60, 0.8)";
        ctx.lineWidth = Math.max(1, (thin ? 0.8 : 1.5) * dpr);
        ctx.lineCap = "round";
        const pad = 0.24;
        ctx.beginPath();
        for (const i of skipped) {
          const x = i % data.C, y = Math.floor(i / data.C);
          const x0 = (x + pad) * sx, x1 = (x + 1 - pad) * sx, y0 = (y + pad) * sy, y1 = (y + 1 - pad) * sy;
          ctx.moveTo(x0, y0); ctx.lineTo(x1, y1);
          ctx.moveTo(x1, y0); ctx.lineTo(x0, y1);
        }
        ctx.stroke();
      } else { // pixels too small for a cross: a grey tint
        ctx.fillStyle = "rgba(52, 56, 60, 0.35)";
        for (const i of skipped) ctx.fillRect((i % data.C) * sx, Math.floor(i / data.C) * sy, sx, sy);
      }
    }
    if (data.outline.length) {
      ctx.beginPath();
      for (const ring of data.outline) {
        ring.forEach(([x, y], k) => (k ? ctx.lineTo(x * sx, y * sy) : ctx.moveTo(x * sx, y * sy)));
        ctx.closePath();
      }
      ctx.lineJoin = "round";
      ctx.strokeStyle = "rgba(20, 24, 26, 0.6)";
      ctx.lineWidth = (thin ? 2.5 : 3.5) * dpr;
      ctx.stroke();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = (thin ? 1 : 1.5) * dpr;
      ctx.stroke();
    }
  }

  // ---------------------------------------------------------------- season values

  // mean over the cells that went into the model on each date; null when none did
  function seasonSeries(state) {
    const data = state.data, display = state.display;
    const { C10, R10 } = data;
    let kind, value; // value(d, x, y) for one cell, or null
    const pixels10 = (d, x, y, f) => {
      let sum = 0, n = 0;
      for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
        const px = 2 * x + dx, py = 2 * y + dy;
        if (px >= C10 || py >= R10) continue;
        const v = f(d, px, py);
        if (v != null) { sum += v; n++; }
      }
      return n ? sum / n : null;
    };
    const ndvi = (d, px, py) => {
      const n = raw(data, 3, d, px, py), r = raw(data, 2, d, px, py);
      if (!n || !r) return null;
      const a = refl(data, n), b = refl(data, r);
      const v = (a - b) / (a + b);
      return isFinite(v) ? v : null;
    };
    if (display === "scl") {
      kind = { label: "Cells used", unit: "%", digits: 0, fixed: [0, 100] };
    } else if (display === "ndmi") {
      kind = { label: "Moisture (NDMI)", digits: 2 };
      value = (d, x, y) => {
        const n = raw(data, 7, d, x, y), s = raw(data, 8, d, x, y);
        if (!n || !s) return null;
        const a = refl(data, n), b = refl(data, s);
        const v = (a - b) / (a + b);
        return isFinite(v) ? v : null;
      };
    } else if (display.startsWith("band:")) {
      const band = +display.slice(5);
      kind = { label: `${data.bandNames[band]} reflectance`, digits: 3 };
      value = BANDS[band].res === 10
        ? (d, x, y) => pixels10(d, x, y, (dd, px, py) => { const v = raw(data, band, dd, px, py); return v ? refl(data, v) : null; })
        : (d, x, y) => { const v = raw(data, band, d, x, y); return v ? refl(data, v) : null; };
    } else {
      kind = { label: "NDVI", digits: 2 };
      value = (d, x, y) => pixels10(d, x, y, ndvi);
    }

    const values = data.dates.map((_, d) => {
      if (!data.N) return null;
      if (display === "scl") return (100 * data.usedCells[d]) / data.N;
      let sum = 0, n = 0;
      for (let k = 0; k < data.N; k++) {
        const [x, y] = data.cells[k];
        if (!data.valid[d * data.N + k] || !data.inside([x, y])) continue;
        const v = value(d, x, y);
        if (v != null) { sum += v; n++; }
      }
      return n ? sum / n : null;
    });
    return { kind, values };
  }

  // ---------------------------------------------------------------- the viewer

  let current = null; // the open viewer: { close, opener }; one at a time

  window.openSatelliteViewer = function ({ jobId, title, onGone }) {
    let opener = document.activeElement;
    if (current) { // a second open replaces the first; focus later goes back to the first one's opener
      opener = current.opener;
      current.close(false);
    }
    let closed = false;
    const controller = new AbortController();
    const state = {
      data: null, display: "true", dim: true, modelView: true, selected: 0,
      sources: null, stretch: null, thumbs: [], chart: null, hover: null,
    };

    // ---- frame
    const overlay = el("div", "sv-overlay");
    const panel = el("div", "sv-panel");
    panel.setAttribute("role", "dialog");
    panel.setAttribute("aria-modal", "true");
    panel.setAttribute("aria-label", `Satellite data: ${title || ""}`);
    panel.tabIndex = -1;
    overlay.appendChild(panel);

    const header = el("div", "sv-header");
    const heading = el("h2", "sv-title", title || "Satellite data");
    const subtitle = el("span", "sv-subtitle");
    const closeButton = el("button", "sv-close");
    closeButton.type = "button";
    closeButton.setAttribute("aria-label", "Close");
    closeButton.title = "Close (Esc)";
    closeButton.innerHTML = '<svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="M3.5 3.5l9 9M12.5 3.5l-9 9" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>';
    header.append(heading, subtitle, closeButton);
    panel.appendChild(header);

    const status = spinner("Loading satellite data…", "sv-status");
    panel.appendChild(status);
    document.body.appendChild(overlay);
    closeButton.focus();

    // removes everything: the fetch, listeners, the pending frame and the elements (so that the page's
    // tooltip sees its target disconnected)
    function close(restoreFocus = true) {
      if (closed) return;
      closed = true;
      if (current && current.close === close) current = null;
      controller.abort();
      document.removeEventListener("keydown", onKey, true);
      window.removeEventListener("resize", onResize);
      cancelAnimationFrame(resizeFrame);
      overlay.remove();
      if (restoreFocus && opener && typeof opener.focus === "function" && opener.isConnected) opener.focus();
    }
    current = { close, opener };
    closeButton.addEventListener("click", () => close());
    overlay.addEventListener("mousedown", (e) => { if (e.target === overlay) close(); });

    function onKey(e) {
      if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); close(); return; }
      if (e.key === "Tab") { // keep focus inside the panel
        const focusable = [...panel.querySelectorAll("button, select, input")].filter((n) => !n.disabled && n.offsetParent);
        if (!focusable.length) return;
        const first = focusable[0], last = focusable[focusable.length - 1];
        if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
        else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
        return;
      }
      if (!state.data || (e.key !== "ArrowLeft" && e.key !== "ArrowRight")) return;
      if (e.target && e.target.tagName === "SELECT") return;
      e.preventDefault();
      select(state.selected + (e.key === "ArrowRight" ? 1 : -1), true);
    }
    document.addEventListener("keydown", onKey, true);

    let resizeFrame = 0;
    function onResize() {
      cancelAnimationFrame(resizeFrame);
      resizeFrame = requestAnimationFrame(() => { if (state.data) { drawLarge(); buildChart(); } });
    }
    window.addEventListener("resize", onResize);

    // ---- load: the spinner stays until the first pictures are drawn
    load();

    async function load() {
      try {
        const response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/pixels`, { signal: controller.signal });
        if (response.status === 410 || response.status === 404) {
          if (onGone) onGone();
          throw new Error("Run the model again to see its satellite data.");
        }
        if (!response.ok) throw new Error("The satellite data could not be loaded.");
        const payload = await response.json();
        if (closed) return;
        await nextPaint();
        if (closed) return;
        state.data = readPayload(payload);
        await nextPaint();
        if (closed) return;
        build();
      } catch (error) {
        if (closed) return; // closed while loading: the fetch was aborted on purpose
        status.textContent = error.message && !/JSON|fetch|abort/i.test(error.message)
          ? error.message : "The satellite data could not be loaded.";
        status.classList.add("sv-error");
        status.setAttribute("role", "alert");
      }
    }

    // ---- parts filled in by build()
    let grid, largeBox, largeCanvas, cursorCanvas, readout, chartBox, legendSlot, segButtons, bandSelect, dimSwitch, modelKey, busy;

    // builds the viewer and draws the first pictures in one go, so that the spinner gives way to the pictures
    function build() {
      const data = state.data;
      status.remove();
      const first = data.dates[0], last = data.dates[data.D - 1];
      const span = first.m === last.m ? `${MONTHS_LONG[first.m - 1]} ${last.y}` : `${MONTHS_LONG[first.m - 1]} to ${MONTHS_LONG[last.m - 1]} ${last.y}`;
      subtitle.textContent = `${data.dayCount} ${data.dayCount === 1 ? "date" : "dates"}, ${span}`;

      // toolbar: display, switches, legend
      const toolbar = el("div", "sv-toolbar");
      const seg = el("div", "sv-seg");
      seg.setAttribute("role", "group");
      seg.setAttribute("aria-label", "Display");
      segButtons = COMPOSITES.map((c) => {
        const b = el("button", "sv-seg-button", c.label);
        b.type = "button";
        b.title = c.hover;
        b.addEventListener("click", () => setDisplay(c.id));
        seg.appendChild(b);
        return b;
      });
      bandSelect = el("select", "sv-band");
      bandSelect.setAttribute("aria-label", "Single band");
      const none = el("option", null, "Single band");
      none.value = "";
      bandSelect.appendChild(none);
      BANDS.forEach((b, k) => {
        const o = el("option", null, data.bandNames[k]);
        o.value = String(k);
        o.title = `${b.code}, ${b.res} m`;
        bandSelect.appendChild(o);
      });
      bandSelect.addEventListener("change", () => { if (bandSelect.value !== "") setDisplay(`band:${bandSelect.value}`); });
      seg.appendChild(bandSelect);
      const info = el("span", "sv-info", "i");
      info.tabIndex = 0;
      info.title = SELECTOR_HOVER;
      info.setAttribute("aria-label", SELECTOR_HOVER);
      const display = el("div", "sv-display");
      display.append(seg, info);

      const switches = el("div", "sv-switches");
      const modelSwitch = makeSwitch("Model’s view", "Full colour where the model read the stand on this date, faded elsewhere", state.modelView, (v) => {
        state.modelView = v;
        modelKey.style.visibility = v ? "" : "hidden"; // keeps its line, so the pictures do not jump
        redrawSoon();
      });
      dimSwitch = makeSwitch("Dim cloudy pixels", "Fade pixels that Sentinel-2 did not class as vegetation or bare ground", state.dim, (v) => { state.dim = v; redrawSoon(); });
      modelKey = el("div", "sv-key");
      const keyItem = (cls, text) => {
        const item = el("span", "sv-key-item");
        item.append(el("span", `sv-key-swatch ${cls}`), document.createTextNode(text));
        return item;
      };
      modelKey.append(keyItem("sv-read", "read by the model"), keyItem("sv-skipped", "skipped (cloud or shadow)"), keyItem("sv-not-read", "not read"));
      switches.append(modelSwitch, dimSwitch);
      legendSlot = el("div", "sv-legend");
      toolbar.append(display, switches, modelKey);
      panel.appendChild(toolbar);

      // body: pictures left, the chosen date right
      const body = el("div", "sv-body");
      grid = el("div", "sv-grid");
      grid.setAttribute("aria-label", "Dates");
      const side = el("div", "sv-side");
      largeBox = el("div", "sv-large");
      const stack = el("div", "sv-large-stack");
      largeCanvas = el("canvas", "sv-large-canvas sv-picture");
      cursorCanvas = el("canvas", "sv-cursor");
      stack.append(largeCanvas, cursorCanvas);
      // shown over the large picture while all pictures are drawn again; it fades in only when that takes a moment
      busy = spinner("Drawing…", "sv-busy");
      busy.hidden = true;
      largeBox.append(stack, busy);
      readout = el("div", "sv-readout");
      makeReadout();
      chartBox = el("div", "sv-chart");
      side.append(largeBox, legendSlot, readout, chartBox);
      body.append(grid, side);
      panel.appendChild(body);

      // thumbnails
      const scale = THUMB / Math.max(data.R, data.C);
      const tw = Math.max(1, Math.round(data.C * scale)), th = Math.max(1, Math.round(data.R * scale));
      state.thumbs = data.dates.map((date, d) => {
        const b = el("button", "sv-thumb");
        b.type = "button";
        const n = data.N, used = data.usedCells[d];
        const caption = el("span", "sv-caption", n ? `${date.short} · ${used ? `${used} of ${n}` : "not used"}` : date.short);
        if (n) {
          caption.title = (used ? `${used} of the ${n} cells were clear on this date and went into the model`
            : `None of the ${n} cells went into the model on this date`) + (date.again ? ". Second picture of this day" : "");
        } else if (date.again) caption.title = "Second picture of this day";
        if (n && !used) b.classList.add("sv-unused");
        b.setAttribute("aria-label", caption.textContent);
        const canvas = el("canvas", "sv-picture");
        canvas.style.width = tw + "px";
        canvas.style.height = th + "px";
        const frame = el("span", "sv-thumb-frame");
        frame.appendChild(canvas);
        b.append(frame, caption);
        b.addEventListener("click", () => select(d, false));
        grid.appendChild(b);
        return { button: b, canvas, w: tw, h: th };
      });

      largeCanvas.addEventListener("mousemove", onLargeMove);
      largeCanvas.addEventListener("mouseleave", onLargeLeave);

      // start on the date with the most cells used, nearest to midsummer among equals
      const fromMidsummer = (d) => Math.abs(data.dates[d].doy - 182);
      let best = 0;
      data.usedCells.forEach((n, d) => {
        if (n > data.usedCells[best] || (n === data.usedCells[best] && fromMidsummer(d) < fromMidsummer(best))) best = d;
      });
      state.selected = best;
      showDisplay("true");
      drawAll();
      select(best, false);
      requestAnimationFrame(() => { if (!closed) scrollThumb(); });
    }

    function makeSwitch(label, hover, value, onChange) {
      const wrap = el("label", "sv-switch");
      wrap.title = hover;
      const input = el("input");
      input.type = "checkbox";
      input.checked = value;
      input.addEventListener("change", () => onChange(input.checked));
      wrap.append(input, el("span", null, label));
      return wrap;
    }

    // ---- display changes
    function setDisplay(display) {
      showDisplay(display);
      redrawSoon();
    }

    // the controls follow the choice at once; the pictures follow in redrawSoon
    function showDisplay(display) {
      state.display = display;
      segButtons.forEach((b, k) => b.setAttribute("aria-pressed", String(COMPOSITES[k].id === display)));
      const band = display.startsWith("band:") ? +display.slice(5) : null;
      bandSelect.value = band == null ? "" : String(band);
      bandSelect.classList.toggle("sv-active", band != null);
      setHover(bandSelect, band == null ? "One band in grey" : `${BANDS[band].code}, ${BANDS[band].res} m`);
      dimSwitch.querySelector("input").disabled = display === "scl"; // the classes are the cloud mask itself
      dimSwitch.classList.toggle("sv-disabled", display === "scl");
    }

    // every picture and the chart for the current display and switches; slow for large stands
    function drawAll() {
      const band = state.display.startsWith("band:") ? +state.display.slice(5) : null;
      state.stretch = band == null ? null : bandStretch(state.data, band);
      buildLegend(); // first, so the large picture is measured with the legend in place
      redraw(true);
      buildChart();
    }

    // shows the spinner, lets it paint, then draws; a newer change while waiting replaces this one
    let drawToken = 0;
    async function redrawSoon() {
      const token = ++drawToken;
      busy.hidden = false;
      await nextPaint();
      if (closed || token !== drawToken) return;
      drawAll();
      busy.hidden = true;
    }

    function redraw(sources) {
      if (sources) renderSources(state);
      state.thumbs.forEach((t, d) => drawPicture(state, t.canvas, d, t.w, t.h, true));
      drawLarge();
    }

    function select(d, fromKey) {
      const data = state.data;
      d = Math.max(0, Math.min(data.D - 1, d));
      state.selected = d;
      state.thumbs.forEach((t, k) => {
        t.button.classList.toggle("sv-selected", k === d);
        t.button.setAttribute("aria-pressed", String(k === d));
      });
      drawLarge();
      markChart();
      if (fromKey) scrollThumb();
    }

    function scrollThumb() {
      const t = state.thumbs[state.selected];
      if (t) t.button.scrollIntoView({ block: "nearest", inline: "nearest" });
    }

    // ---- the large picture
    let largeGeom = null; // css size and px per picture unit
    function drawLarge() {
      const data = state.data;
      state.thumbs.forEach((t, k) => t.button.classList.toggle("sv-selected", k === state.selected));
      const availW = largeBox.clientWidth, availH = largeBox.clientHeight;
      let unit = Math.min(availW / data.C, availH / data.R);
      if (unit >= 6) unit = Math.floor(unit); // whole pixels per cell when they are large
      const w = Math.max(1, Math.floor(data.C * unit)), h = Math.max(1, Math.floor(data.R * unit));
      largeGeom = { w, h, unit };
      drawPicture(state, largeCanvas, state.selected, w, h, false);
      state.hover = pixelAt(pointer); // the picture may have moved or changed size under the pointer
      drawCursor();
      showReadout();
    }

    // the pointer's position while it is over the large picture, else null
    let pointer = null;

    function pixelAt(at) {
      if (!at) return null;
      const data = state.data;
      const rect = largeCanvas.getBoundingClientRect();
      const ux = ((at.x - rect.left) / rect.width) * data.C, uy = ((at.y - rect.top) / rect.height) * data.R;
      if (!(ux >= 0 && uy >= 0 && ux < data.C && uy < data.R)) return null;
      const x10 = Math.min(data.C10 - 1, Math.floor(ux * 2)), y10 = Math.min(data.R10 - 1, Math.floor(uy * 2));
      return { x20: Math.floor(ux), y20: Math.floor(uy), x10, y10 };
    }

    function onLargeMove(e) {
      pointer = { x: e.clientX, y: e.clientY };
      state.hover = pixelAt(pointer);
      drawCursor();
      showReadout();
    }

    function onLargeLeave() {
      pointer = null;
      state.hover = null;
      drawCursor();
      showReadout();
    }

    // a small square around the pixel under the cursor, on its own canvas
    function drawCursor() {
      const dpr = window.devicePixelRatio || 1;
      const { w, h, unit } = largeGeom;
      cursorCanvas.width = Math.round(w * dpr);
      cursorCanvas.height = Math.round(h * dpr);
      cursorCanvas.style.width = w + "px";
      cursorCanvas.style.height = h + "px";
      const ctx = cursorCanvas.getContext("2d");
      ctx.clearRect(0, 0, cursorCanvas.width, cursorCanvas.height);
      const hv = state.hover;
      if (!hv) return;
      const ten = isTenMetre(state.display);
      const size = (ten ? unit / 2 : unit) * dpr;
      const x = (ten ? hv.x10 : hv.x20) * size, y = (ten ? hv.y10 : hv.y20) * size;
      ctx.lineWidth = 1.5 * dpr;
      ctx.strokeStyle = "rgba(20, 24, 26, 0.75)";
      ctx.strokeRect(x - 1.5 * dpr, y - 1.5 * dpr, size + 3 * dpr, size + 3 * dpr);
      ctx.strokeStyle = "#ffd43b";
      ctx.strokeRect(x, y, size, size);
    }

    // the readout's elements with hover texts are made once and only their numbers change, so that a
    // hover text shown on one of them is not left behind by an element that was replaced
    let readoutParts = null;
    function makeReadout() {
      const data = state.data;
      const top = el("div", "sv-readout-top");
      const date = el("strong", "sv-readout-date");
      const facts = el("span", "sv-readout-facts");
      const pair = (label, hover) => {
        const p = el("span", "sv-index-item");
        p.title = hover;
        const value = el("strong");
        p.append(el("span", "sv-muted", label + " "), value);
        return { node: p, value };
      };
      const ndvi = pair("NDVI", "(NIR - red) / (NIR + red), 10 m");
      const ndmi = pair("NDMI", "(narrow NIR - SWIR 1) / (narrow NIR + SWIR 1), 20 m");
      const idx = el("span", "sv-index");
      idx.append(ndvi.node, ndmi.node);
      top.append(date, facts, idx);
      const row = el("div", "sv-bands");
      const bands = BANDS.map((b, k) => {
        const item = el("span", "sv-band-value");
        item.title = `${data.bandNames[k]} (${b.code}, ${b.res} m), reflectance`;
        const number = el("span", "sv-band-number", "–");
        item.append(el("span", "sv-band-name", data.bandNames[k]), number);
        row.appendChild(item);
        return { item, number };
      });
      readout.append(top, row);
      readoutParts = { date, facts, idx, ndvi: ndvi.value, ndmi: ndmi.value, bands };
    }

    function showReadout() {
      const data = state.data, d = state.selected, hv = state.hover;
      const parts = readoutParts;
      parts.date.textContent = data.dates[d].long;
      parts.facts.textContent = "";
      parts.idx.hidden = !hv;
      parts.bands.forEach(({ item, number }, k) => {
        const b = BANDS[k];
        const v = !hv ? 0 : b.res === 10 ? raw(data, k, d, hv.x10, hv.y10) : raw(data, k, d, hv.x20, hv.y20);
        number.textContent = v ? refl(data, v).toFixed(3) : "–";
        item.classList.toggle("sv-current", state.display === `band:${k}`);
      });
      if (!hv) {
        const n = data.N, used = data.usedCells[d];
        if (n) parts.facts.appendChild(el("span", "sv-muted", used ? `${used} of ${n} cells used` : "not used"));
        parts.facts.appendChild(el("span", "sv-muted sv-hint", "Point at the picture to read a pixel"));
        return;
      }
      const cls = data.scl[(d * data.R + hv.y20) * data.C + hv.x20];
      const name = data.sclNames[cls] || data.sclNames[String(cls)] || (cls ? `class ${cls}` : "no data");
      const swatch = el("span", "sv-swatch");
      swatch.style.background = SCL_COLOURS[cls] || "transparent";
      const clsNode = el("span", "sv-class");
      clsNode.append(swatch, document.createTextNode(name));
      const m = data.mask[(d * data.R + hv.y20) * data.C + hv.x20];
      const stateNode = el("span", "sv-key-item sv-pixel-state");
      stateNode.append(el("span", `sv-key-swatch ${["sv-not-read", "sv-read", "sv-skipped"][m]}`), document.createTextNode(STATE_TEXT[m]));
      parts.facts.append(stateNode, clsNode);
      const n = raw(data, 3, d, hv.x10, hv.y10), r = raw(data, 2, d, hv.x10, hv.y10);
      const ndvi = n && r ? (refl(data, n) - refl(data, r)) / (refl(data, n) + refl(data, r)) : null;
      const n8 = raw(data, 7, d, hv.x20, hv.y20), s1 = raw(data, 8, d, hv.x20, hv.y20);
      const ndmi = n8 && s1 ? (refl(data, n8) - refl(data, s1)) / (refl(data, n8) + refl(data, s1)) : null;
      parts.ndvi.textContent = fmt(ndvi, 2);
      parts.ndmi.textContent = fmt(ndmi, 2);
    }

    // ---- legend for the chosen display
    function buildLegend() {
      const data = state.data, display = state.display;
      legendSlot.textContent = "";
      if (display === "ndvi" || display === "ndmi") {
        const [lo, hi] = display === "ndvi" ? NDVI_RANGE : NDMI_RANGE;
        const stops = display === "ndvi" ? NDVI_STOPS : NDMI_STOPS;
        const ticks = display === "ndvi" ? [0.2, 0.4, 0.6, 0.8, 1] : [-0.4, 0, 0.3, 0.6];
        legendSlot.appendChild(gradientLegend(`linear-gradient(to right, ${stops.join(", ")})`, lo, hi, ticks, 1));
        setHover(legendSlot, display === "ndvi" ? "NDVI: bare ground and cloud low, dense green leaves high" : "NDMI: dry low, moist leaves high");
      } else if (display.startsWith("band:")) {
        const [p2, p98] = state.stretch.map((v) => refl(data, v));
        legendSlot.appendChild(gradientLegend("linear-gradient(to right, #000, #ebebeb)", p2, p98, [p2, p98], 3));
        setHover(legendSlot, "Reflectance; the same stretch on every date (2nd to 98th percentile of this band)");
      } else if (display === "scl") {
        const present = new Set();
        for (let i = 0; i < data.scl.length; i++) present.add(data.scl[i]);
        const list = el("div", "sv-classes");
        [...present].sort((a, b) => a - b).forEach((c) => {
          if (c === 0 && !data.sclNames[0] && !data.sclNames["0"]) return;
          const item = el("span", "sv-class");
          const sw = el("span", "sv-swatch");
          sw.style.background = SCL_COLOURS[c] || "#9a9a9a";
          item.append(sw, document.createTextNode(data.sclNames[c] || data.sclNames[String(c)] || `class ${c}`));
          if (CLEAR(c)) item.title = "Counted as clear";
          list.appendChild(item);
        });
        legendSlot.appendChild(list);
        setHover(legendSlot, "Classes on these pictures; vegetation and bare ground count as clear");
      } else {
        setHover(legendSlot, "");
      }
    }

    function gradientLegend(background, lo, hi, ticks, digits) {
      const wrap = el("div", "sv-ramp");
      const bar = el("div", "sv-ramp-bar");
      bar.style.background = background;
      const labels = el("div", "sv-ramp-ticks");
      ticks.forEach((t) => {
        const tick = el("span", null, (t === 0 ? "0" : t.toFixed(digits)).replace("-", "\u2212"));
        tick.style.left = `${((t - lo) / (hi - lo)) * 100}%`;
        labels.appendChild(tick);
      });
      wrap.append(bar, labels);
      return wrap;
    }

    // ---- season chart
    function buildChart() {
      const data = state.data;
      const { kind, values } = seasonSeries(state);
      chartBox.textContent = "";
      const width = Math.max(240, chartBox.clientWidth), height = 156;
      const m = { left: 40, right: 12, top: 22, bottom: 22 };
      const iw = width - m.left - m.right, ih = height - m.top - m.bottom;
      const doy0 = parseDate(`${data.dates[0].y}-03-01`).doy, doy1 = parseDate(`${data.dates[0].y}-12-01`).doy;
      const X = (doy) => m.left + ((doy - doy0) / (doy1 - doy0)) * iw;

      // y range: fixed for the share, else the data's range on round numbers
      const present = values.filter((v) => v != null);
      let lo, hi;
      if (kind.fixed) [lo, hi] = kind.fixed;
      else if (present.length) {
        lo = Math.min(...present); hi = Math.max(...present);
        const pad = Math.max((hi - lo) * 0.12, kind.digits === 3 ? 0.01 : 0.05);
        lo -= pad; hi += pad;
      } else { lo = 0; hi = 1; }
      const stepY = niceStep((hi - lo) / 3);
      lo = Math.floor(lo / stepY) * stepY; hi = Math.ceil(hi / stepY) * stepY;
      const Y = (v) => m.top + (1 - (v - lo) / (hi - lo)) * ih;

      const root = svg("svg", { width, height, viewBox: `0 0 ${width} ${height}`, class: "sv-chart-svg" });
      const caption = el("div", "sv-chart-title", kind.unit === "%" ? `${kind.label}, % of the cells the model reads` : `${kind.label}, mean of the cells the model used`);
      chartBox.appendChild(caption);

      // grid and y ticks
      const tickDigits = stepY >= 1 ? 0 : stepY >= 0.1 ? 1 : stepY >= 0.01 ? 2 : 3;
      for (let v = lo; v <= hi + stepY / 2; v += stepY) {
        const y = Y(v);
        root.appendChild(svg("line", { x1: m.left, x2: width - m.right, y1: y, y2: y, class: Math.abs(v - lo) < 1e-9 ? "sv-axis" : "sv-gridline" }));
        const label = svg("text", { x: m.left - 6, y: y + 3.5, "text-anchor": "end", class: "sv-tick" });
        label.textContent = (Math.abs(v) < 1e-9 ? 0 : v).toFixed(tickDigits);
        root.appendChild(label);
      }
      // month ticks, March to November
      for (let month = 3; month <= 11; month++) {
        const start = parseDate(`${data.dates[0].y}-${String(month).padStart(2, "0")}-01`).doy;
        const next = parseDate(`${data.dates[0].y}-${String(month + 1).padStart(2, "0")}-01`).doy;
        root.appendChild(svg("line", { x1: X(start), x2: X(start), y1: m.top + ih, y2: m.top + ih + 4, class: "sv-axis" }));
        const label = svg("text", { x: (X(start) + X(next)) / 2, y: height - 6, "text-anchor": "middle", class: "sv-tick" });
        label.textContent = MONTHS[month - 1];
        root.appendChild(label);
      }

      // selected date marker (under the line)
      const marker = svg("line", { y1: m.top, y2: m.top + ih, class: "sv-selected-line" });
      root.appendChild(marker);

      // line, broken where no cell was used
      let path = "", open = false;
      values.forEach((v, d) => {
        if (v == null) { open = false; return; }
        path += `${open ? "L" : "M"}${X(data.dates[d].doy).toFixed(1)},${Y(v).toFixed(1)}`;
        open = true;
      });
      root.appendChild(svg("path", { d: path, class: "sv-line" }));

      const dots = values.map((v, d) => {
        if (v == null) {
          const gap = svg("line", { x1: X(data.dates[d].doy), x2: X(data.dates[d].doy), y1: m.top + ih - 3, y2: m.top + ih + 0.5, class: "sv-gap" });
          root.appendChild(gap);
          return null;
        }
        const dot = svg("circle", { cx: X(data.dates[d].doy), cy: Y(v), r: 4, class: "sv-dot" });
        root.appendChild(dot);
        return dot;
      });

      const crosshair = svg("line", { y1: m.top, y2: m.top + ih, class: "sv-crosshair", visibility: "hidden" });
      root.appendChild(crosshair);
      const hit = svg("rect", { x: m.left - 8, y: 0, width: iw + 16, height, fill: "transparent", class: "sv-hit" });
      root.appendChild(hit);

      const tip = el("div", "sv-tip");
      tip.hidden = true;
      chartBox.append(root, tip);

      const nearest = (clientX) => {
        const rect = root.getBoundingClientRect();
        const px = clientX - rect.left;
        let best = 0, dist = Infinity;
        data.dates.forEach((date, d) => {
          const dd = Math.abs(X(date.doy) - px) + (values[d] == null ? 0.01 : 0); // a dot wins a tie with a gap
          if (dd < dist) { dist = dd; best = d; }
        });
        return best;
      };
      hit.addEventListener("mousemove", (e) => {
        const d = nearest(e.clientX);
        const x = X(data.dates[d].doy);
        crosshair.setAttribute("x1", x); crosshair.setAttribute("x2", x);
        crosshair.setAttribute("visibility", "visible");
        dots.forEach((dot, k) => dot && dot.classList.toggle("sv-dot-hover", k === d));
        tip.textContent = "";
        const v = values[d];
        tip.append(el("strong", null, v == null ? "not used" : v.toFixed(kind.digits) + (kind.unit === "%" ? " %" : "")),
          el("span", null, data.dates[d].long));
        tip.hidden = false;
        const tipW = tip.offsetWidth;
        tip.style.left = `${Math.min(width - tipW - 2, Math.max(0, x + 10))}px`;
        tip.style.top = `${(v == null ? m.top + ih - 30 : Y(v)) - 6}px`;
        if (x + 10 + tipW > width) tip.style.left = `${Math.max(0, x - tipW - 10)}px`;
      });
      hit.addEventListener("mouseleave", () => {
        crosshair.setAttribute("visibility", "hidden");
        dots.forEach((dot) => dot && dot.classList.remove("sv-dot-hover"));
        tip.hidden = true;
      });
      hit.addEventListener("click", (e) => select(nearest(e.clientX), true));

      state.chart = { marker, dots, X };
      markChart();
    }

    function markChart() {
      if (!state.chart) return;
      const { marker, dots, X } = state.chart;
      const x = X(state.data.dates[state.selected].doy);
      marker.setAttribute("x1", x); marker.setAttribute("x2", x);
      dots.forEach((dot, d) => dot && dot.classList.toggle("sv-dot-selected", d === state.selected));
    }

    function niceStep(raw) {
      const p = Math.pow(10, Math.floor(Math.log10(raw)));
      const f = raw / p;
      return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p;
    }
  };
})();
