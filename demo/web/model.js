// the final ensemble in plain javascript: four networks (OpticalCompositionModel.forward in
// sat2puu/model.py: arm optical_mean, compact inputs, cell_inside "coverage"), their average, the
// frozen correction (sat2puu/calibration.py apply_correction) and the expected error (the
// HistGradientBoostingRegressor of confidence.joblib as plain trees), as demo/pipeline.py
// Ensemble.predict does it. no dependencies; runs in browsers and in node.

export const SPECIES = ["MA", "KS", "KU", "LV", "LM", "HB", "OTHER"];
const CHANNELS = 14;                 // the live optical values per observation
const CONFIDENCE_HIGH_BELOW = 10;    // expected error in pp, as demo/server.py
const CONFIDENCE_MEDIUM_BELOW = 20;
const CELLS_PER_BLOCK = 4;           // the observation stage works in blocks of cells
const BUSY_MS = 25;                  // and lets the page draw and answer when it has worked this long

const f32 = Math.fround;

// ---------------------------------------------------------------- loading

// baseUrl ends with a slash ("data/"); the files are <baseUrl>model/model.json, member_<k>.bin and
// expected_error.json. fetchFile is fetch (node tests pass one that reads files).
export async function loadModel(baseUrl, fetchFile = fetch) {
  async function get(name) {
    const response = await fetchFile(`${baseUrl}model/${name}`);
    if (!response.ok) throw new Error(`could not load the model file ${name} (${response.status})`);
    return response;
  }
  const description = await (await get("model.json")).json();
  const buffers = await Promise.all(description.members.map((member) => get(member.file).then((r) => r.arrayBuffer())));
  const trees = await (await get("expected_error.json")).json();
  return makeModel(description, buffers, trees);
}

// everything about the exported layout (demo/web/build_site.py) is read here.
// model.json: {species, correction: {thresholds_pp [7], power}, members: [{file, tensors: [{name,
// shape, offset}], scaler: {mean [14], scale [14], clip}}]}, offset in float32 values from the start
// of the member's file; the tensors are the whole state dict of OpticalCompositionModel by name, the
// three priors (composition_prior, dominant_prior, purity_prior) and coverage_decay included.
// expected_error.json: {baseline, trees: [{feature_idx, num_threshold, left, right,
// missing_go_to_left, is_leaf, value}]}, one array per field and tree, node 0 the root.
export function makeModel(description, buffers, trees) {
  const members = description.members.map((member, k) => readMember(member, buffers[k]));
  const correction = { thresholds_pp: description.correction.thresholds_pp, power: description.correction.power };
  const model = { species: description.species, members, correction, trees };
  model.predict = (input) => predict(model, input);
  return model;
}

function readMember(member, buffer) {
  const values = new Float32Array(buffer);
  const tensors = {};
  for (const tensor of member.tensors) {
    const size = tensor.shape.reduce((a, b) => a * b, 1);
    tensors[tensor.name] = { data: values.subarray(tensor.offset, tensor.offset + size), shape: tensor.shape };
  }
  // the linear layers of one stage (observation.0, .2, .4, ...) in order; every one is followed by a gelu
  function stage(prefix) {
    const indices = Object.keys(tensors)
      .map((name) => name.match(new RegExp(`^${prefix}\\.(\\d+)\\.weight$`)))
      .filter(Boolean).map((m) => Number(m[1])).sort((a, b) => a - b);
    return indices.map((i) => linearLayer(tensors, `${prefix}.${i}`));
  }
  return {
    observation: stage("observation"),
    cell: stage("cell"),
    stand: stage("stand"),
    compositionHead: linearLayer(tensors, "composition_head"),
    dominantHead: linearLayer(tensors, "dominant_head"),
    purityHead: linearLayer(tensors, "purity_head"),
    coverageDecay: tensors.coverage_decay.data[0],
    compositionPrior: Float64Array.from(tensors.composition_prior.data),
    dominantPrior: Float64Array.from(tensors.dominant_prior.data),
    purityPrior: tensors.purity_prior.data[0],
    scalerMean: Float32Array.from(member.scaler.mean),
    scalerScale: Float32Array.from(member.scaler.scale),
    clip: member.scaler.clip,
  };
}

function linearLayer(tensors, name) {
  const weight = tensors[`${name}.weight`];
  return { weight: weight.data, bias: tensors[`${name}.bias`].data, outDim: weight.shape[0], inDim: weight.shape[1] };
}

// ---------------------------------------------------------------- small functions

// erf to double precision: the rational approximations of fdlibm s_erf.c (sun microsystems, 1993)
const ERX = 8.45062911510467529297e-01;
const EFX = 1.28379167095512586316e-01;
const PP = [1.28379167095512558561e-01, -3.25042107247001499370e-01, -2.84817495755985104766e-02, -5.77027029648944159157e-03, -2.37630166566501626084e-05];
const QQ = [1, 3.97917223959155352819e-01, 6.50222499887672944485e-02, 5.08130628187576562776e-03, 1.32494738004321644526e-04, -3.96022827877536812320e-06];
const PA = [-2.36211856075265944077e-03, 4.14856118683748331666e-01, -3.72207876035701323847e-01, 3.18346619901161753674e-01, -1.10894694282396677476e-01, 3.54783043256182359371e-02, -2.16637559486879084300e-03];
const QA = [1, 1.06420880400844228286e-01, 5.40397917702171048937e-01, 7.18286544141962662868e-02, 1.26171219808761642112e-01, 1.36370839120290507362e-02, 1.19844998467991074170e-02];
const RA = [-9.86494403484714822705e-03, -6.93858572707181764372e-01, -1.05586262253232909814e+01, -6.23753324503260060396e+01, -1.62396669462573470355e+02, -1.84605092906711035994e+02, -8.12874355063065934246e+01, -9.81432934416914548592e+00];
const SA = [1, 1.96512716674392571292e+01, 1.37657754143519042600e+02, 4.34565877475229228821e+02, 6.45387271733267880336e+02, 4.29008140027567833386e+02, 1.08635005541779435134e+02, 6.57024977031928170135e+00, -6.04244152148580987438e-02];
const RB = [-9.86494292470009928597e-03, -7.99283237680523006574e-01, -1.77579549177547519889e+01, -1.60636384855821916062e+02, -6.37566443368389627722e+02, -1.02509513161107724954e+03, -4.83519191608651397019e+02];
const SB = [1, 3.03380607434824582924e+01, 3.25792512996573918826e+02, 1.53672958608443695994e+03, 3.19985821950859553908e+03, 2.55305040643316442583e+03, 4.74528541206955367215e+02, -2.24409524465858183362e+01];

function polynomial(c, z) {
  let sum = c[c.length - 1];
  for (let i = c.length - 2; i >= 0; i--) sum = sum * z + c[i];
  return sum;
}

export function erf(x) {
  if (Number.isNaN(x)) return NaN;
  const a = Math.abs(x);
  if (a < 0.84375) {
    if (a < 2 ** -28) return x + EFX * x;
    const z = x * x;
    return x + x * (polynomial(PP, z) / polynomial(QQ, z));
  }
  if (a < 1.25) {
    const s = a - 1;
    const e = ERX + polynomial(PA, s) / polynomial(QA, s);
    return x >= 0 ? e : -e;
  }
  if (a >= 6) return x >= 0 ? 1 : -1;
  const s = 1 / (a * a);
  const ratio = a < 1 / 0.35 ? polynomial(RA, s) / polynomial(SA, s) : polynomial(RB, s) / polynomial(SB, s);
  // fdlibm splits exp(-a*a) in two for the last bits; one exp is enough here
  const r = Math.exp(-a * a - 0.5625 + ratio) / a;
  return x >= 0 ? 1 - r : r - 1;
}

// torch.nn.GELU() (exact, with erf); on a float32 value, result rounded to float32
export function gelu(v) {
  return f32(0.5 * v * (1 + erf(v * Math.SQRT1_2)));
}

// torch softplus: x itself above 20
export function softplus(v) {
  return v > 20 ? v : Math.log1p(Math.exp(v));
}

export function sigmoid(v) {
  return 1 / (1 + Math.exp(-v));
}

export function softmax(logits) {
  let largest = -Infinity;
  for (const v of logits) largest = Math.max(largest, v);
  const out = new Float64Array(logits.length);
  let total = 0;
  for (let k = 0; k < logits.length; k++) {
    out[k] = Math.exp(logits[k] - largest);
    total += out[k];
  }
  for (let k = 0; k < logits.length; k++) out[k] = f32(out[k] / total);
  return out;
}

// out[r, o] = bias[o] + sum_i weight[o, i] * input[r, i] for every row, rounded to float32, then
// gelu when asked. four rows at a time so that each weight row is read once per four.
function linear(input, rows, layer, withGelu) {
  const { weight, bias, inDim, outDim } = layer;
  const out = new Float32Array(rows * outDim);
  let r = 0;
  for (; r + 4 <= rows; r += 4) {
    const a0 = r * inDim, a1 = a0 + inDim, a2 = a1 + inDim, a3 = a2 + inDim;
    for (let o = 0; o < outDim; o++) {
      const w = o * inDim;
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      for (let i = 0; i < inDim; i++) {
        const wi = weight[w + i];
        s0 += wi * input[a0 + i];
        s1 += wi * input[a1 + i];
        s2 += wi * input[a2 + i];
        s3 += wi * input[a3 + i];
      }
      const b = bias[o];
      out[r * outDim + o] = withGelu ? gelu(f32(s0 + b)) : s0 + b;
      out[(r + 1) * outDim + o] = withGelu ? gelu(f32(s1 + b)) : s1 + b;
      out[(r + 2) * outDim + o] = withGelu ? gelu(f32(s2 + b)) : s2 + b;
      out[(r + 3) * outDim + o] = withGelu ? gelu(f32(s3 + b)) : s3 + b;
    }
  }
  for (; r < rows; r++) {
    const a = r * inDim;
    for (let o = 0; o < outDim; o++) {
      const w = o * inDim;
      let s = 0;
      for (let i = 0; i < inDim; i++) s += weight[w + i] * input[a + i];
      out[r * outDim + o] = withGelu ? gelu(f32(s + bias[o])) : s + bias[o];
    }
  }
  return out;
}

function runStage(input, rows, layers) {
  let h = input;
  for (const layer of layers) h = linear(h, rows, layer, true);
  return h;
}

// lets the page draw and answer between blocks of work, once BUSY_MS have passed since the last time.
// a message is the pause: a browser slows timers of a hidden tab to one a second, messages it does not
let lastPause = 0;
async function pauseIfBusy() {
  if (performance.now() - lastPause < BUSY_MS) return;
  await new Promise((resolve) => {
    const channel = new MessageChannel();
    channel.port1.onmessage = () => { channel.port1.close(); resolve(); };
    channel.port2.postMessage(0);
  });
  lastPause = performance.now();
}

// ---------------------------------------------------------------- one network

// x Float32Array [cells, dates, 14] (anything where masked), mask Uint8Array [cells, dates],
// days [dates] (day of year), coverage [cells] (0-1). returns composition and dominant (Float64Array
// 7, float32 values) and purity.
async function forwardMember(net, { x, mask, days, coverage, cells, dates }) {
  const hidden = net.cell[0].outDim;

  // a date is observed when any cell has it; unobserved dates count as day 0 (they are never used)
  const observedDate = new Uint8Array(dates);
  for (let c = 0; c < cells; c++) for (let t = 0; t < dates; t++) if (mask[c * dates + t]) observedDate[t] = 1;
  const dateFeatures = new Float32Array(dates * 5);
  const step = f32(2 * Math.PI / 365.25);
  for (let t = 0; t < dates; t++) {
    const d = observedDate[t] ? f32(days[t]) : 0;
    const phase = f32(d * step);
    const twice = f32(2 * phase);
    dateFeatures.set([Math.sin(phase), Math.cos(phase), Math.sin(twice), Math.cos(twice), f32(f32(d - 182.5) / 183.5)], t * 5);
  }

  // observation stage on the valid (cell, date) pairs only: the rest is zero and adds nothing.
  // per cell the mean over its valid dates.
  const width = CHANNELS + 5;
  const cellMean = new Float32Array(cells * hidden);
  const validCount = new Int32Array(cells);
  for (let c0 = 0; c0 < cells; c0 += CELLS_PER_BLOCK) {
    const c1 = Math.min(cells, c0 + CELLS_PER_BLOCK);
    const owner = [];
    for (let c = c0; c < c1; c++) for (let t = 0; t < dates; t++) if (mask[c * dates + t]) owner.push([c, t]);
    if (owner.length === 0) continue;
    const tokens = new Float32Array(owner.length * width);
    owner.forEach(([c, t], row) => {
      const at = (c * dates + t) * CHANNELS;
      for (let j = 0; j < CHANNELS; j++) {
        // the scaler in float32, then the clip
        const scaled = f32(f32(x[at + j] - net.scalerMean[j]) / net.scalerScale[j]);
        tokens[row * width + j] = Math.min(Math.max(scaled, -net.clip), net.clip);
      }
      for (let j = 0; j < 5; j++) tokens[row * width + CHANNELS + j] = dateFeatures[t * 5 + j];
    });
    const h = runStage(tokens, owner.length, net.observation);
    const sums = new Float64Array((c1 - c0) * hidden);
    owner.forEach(([c], row) => {
      validCount[c] += 1;
      for (let k = 0; k < hidden; k++) sums[(c - c0) * hidden + k] += h[row * hidden + k];
    });
    for (let c = c0; c < c1; c++) {
      for (let k = 0; k < hidden; k++) cellMean[c * hidden + k] = sums[(c - c0) * hidden + k] / Math.max(validCount[c], 1);
    }
    await pauseIfBusy();
  }

  // cell stage on the present cells, with the cell's coverage as one more input
  const present = [];
  for (let c = 0; c < cells; c++) if (validCount[c] > 0) present.push(c);
  if (present.length === 0) {
    return { composition: Float64Array.from(net.compositionPrior), dominant: Float64Array.from(net.dominantPrior), purity: net.purityPrior };
  }
  const cellInput = new Float32Array(present.length * (hidden + 1));
  present.forEach((c, row) => {
    cellInput.set(cellMean.subarray(c * hidden, (c + 1) * hidden), row * (hidden + 1));
    cellInput[row * (hidden + 1) + hidden] = coverage[c];
  });
  const cellOut = runStage(cellInput, present.length, net.cell);

  // weighted mean and spread over the present cells: weight exp(-softplus(decay) * (1 - coverage))
  const rate = f32(softplus(net.coverageDecay));
  const weights = present.map((c) => f32(Math.exp(-f32(rate * f32(1 - coverage[c])))));
  const total = Math.max(weights.reduce((a, b) => a + b, 0), 1e-6);
  const standInput = new Float32Array(2 * hidden + 3);
  for (let k = 0; k < hidden; k++) {
    let sum = 0, squares = 0;
    present.forEach((c, row) => {
      const v = cellOut[row * hidden + k];
      sum += v * weights[row];
      squares += f32(v * v) * weights[row];
    });
    const mean = f32(sum / total);
    const variance = Math.max(f32(f32(squares / total) - f32(mean * mean)), 0);
    standInput[k] = mean;
    standInput[hidden + k] = f32(f32(Math.sqrt(f32(variance + 1e-6))) - 1e-3);
  }

  // the three summaries: log1p(present cells) / log(50), observations per (present cell x observed
  // date slot), mean coverage of the present cells
  let observations = 0;
  for (const c of present) observations += validCount[c];
  const slots = Math.max(observedDate.reduce((a, b) => a + b, 0), 1);
  const count = present.length;
  standInput[2 * hidden] = f32(f32(Math.log1p(count)) / f32(Math.log(50)));
  standInput[2 * hidden + 1] = observations / (count * slots);
  standInput[2 * hidden + 2] = present.reduce((a, c) => a + coverage[c], 0) / count;

  const pooled = runStage(standInput, 1, net.stand);
  return {
    composition: softmax(linear(pooled, 1, net.compositionHead, false)),
    dominant: softmax(linear(pooled, 1, net.dominantHead, false)),
    purity: f32(sigmoid(linear(pooled, 1, net.purityHead, false)[0])),
  };
}

// ---------------------------------------------------------------- correction and expected error

// sat2puu.calibration.apply_correction for one stand, in float64
export function applyCorrection(correction, shares) {
  const kept = new Float64Array(7);
  let total = 0;
  for (let k = 0; k < 7; k++) {
    kept[k] = Math.max(shares[k] - correction.thresholds_pp[k] / 100, 1e-6);
    total += kept[k];
  }
  let powered = 0;
  for (let k = 0; k < 7; k++) {
    kept[k] = (kept[k] / total) ** correction.power;
    powered += kept[k];
  }
  for (let k = 0; k < 7; k++) kept[k] /= powered;
  return kept;
}

function argmax(values) {
  let best = 0;
  for (let k = 1; k < values.length; k++) if (values[k] > values[best]) best = k;
  return best;
}

function entropy(values) {
  let sum = 0;
  for (const v of values) sum += v * Math.log(v + 1e-9);
  return -sum;
}

// sat2puu.calibration.confidence_features for one stand: 17 numbers
export function confidenceFeatures(composition, dominant, purity) {
  const ordered = Array.from(composition).sort((a, b) => b - a);
  const top = argmax(composition);
  return [ordered[0], ordered[1], ordered[0] - ordered[1], entropy(composition),
    composition.filter((v) => v >= 0.05).length, purity, Math.max(...dominant), entropy(dominant),
    argmax(dominant) === top ? 1 : 0, dominant[top], ...composition];
}

// the trees of HistGradientBoostingRegressor.predict: baseline plus one leaf per tree; a sample goes
// left when its value is <= the threshold (a missing value as the node says)
export function treesPredict(trees, features) {
  let total = trees.baseline;
  for (const tree of trees.trees) {
    let node = 0;
    while (!tree.is_leaf[node]) {
      const value = features[tree.feature_idx[node]];
      const left = Number.isNaN(value) ? tree.missing_go_to_left[node] === 1 : value <= tree.num_threshold[node];
      node = left ? tree.left[node] : tree.right[node];
    }
    total += tree.value[node];
  }
  return total;
}

export function confidence(expectedErrorPp) {
  if (expectedErrorPp < CONFIDENCE_HIGH_BELOW) return "high";
  if (expectedErrorPp < CONFIDENCE_MEDIUM_BELOW) return "medium";
  return "low";
}

// ---------------------------------------------------------------- the ensemble

function mean(rows) {
  const out = new Float64Array(rows[0].length);
  for (const row of rows) for (let k = 0; k < out.length; k++) out[k] += row[k];
  for (let k = 0; k < out.length; k++) out[k] /= rows.length;
  return out;
}

async function predict(model, { x, mask, days, coverage, cells, dates }) {
  if (x.length !== cells * dates * CHANNELS || mask.length !== cells * dates || days.length !== dates || coverage.length !== cells) {
    throw new Error("model inputs do not match: x [cells, dates, 14], mask [cells, dates], days [dates], coverage [cells]");
  }
  const input = { x, mask, days, coverage: Float32Array.from(coverage), cells, dates };
  const outputs = [];
  for (const net of model.members) {
    outputs.push(await forwardMember(net, input));
    await pauseIfBusy();
  }
  const members = outputs.map((o) => o.composition);
  const uncorrected = mean(members);
  const dominantHead = mean(outputs.map((o) => o.dominant));
  const purityHead = outputs.reduce((a, o) => a + o.purity, 0) / outputs.length;
  const expectedErrorPp = treesPredict(model.trees, confidenceFeatures(uncorrected, dominantHead, purityHead));
  return {
    species: model.species,
    shares: applyCorrection(model.correction, uncorrected),
    uncorrected,
    members,
    spread: members.map((m) => applyCorrection(model.correction, m)),
    dominantHead,
    purityHead,
    expectedErrorPp,
    confidence: confidence(expectedErrorPp),
  };
}
