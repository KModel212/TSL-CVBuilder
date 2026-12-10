// Keypoints -> model input, a JavaScript port of the Python the model was trained with:
//   tsl.keypoints.prepare() and resample()      (src/tsl/keypoints.py)
//   pipelines.c_light.features.to_features()     (pipelines/c_light/features.py)
// Every index and constant comes from model_config.json, which browser_demo/build.py writes
// from those Python modules. browser_demo/tests/parity.mjs checks this file against Python
// outputs; change both together, and re-run the parity test.
//
// A clip is { t, j, data }: data is a Float32Array of t * j * 4 values [x, y, z, conf].

const C = 4;

export function makeClip(t, j, data = new Float32Array(t * j * C)) {
  return { t, j, data };
}

// (T, 553, 4) raw frames (array of Float32Array(553 * 4)) -> (T, J, 4) for the joint set
function select(frames, idx) {
  const t = frames.length, j = idx.length;
  const out = new Float32Array(t * j * C);
  for (let f = 0; f < t; f++) {
    const src = frames[f];
    for (let k = 0; k < j; k++) {
      const s = idx[k] * C, d = (f * j + k) * C;
      out[d] = src[s]; out[d + 1] = src[s + 1]; out[d + 2] = src[s + 2]; out[d + 3] = src[s + 3];
    }
  }
  return makeClip(t, j, out);
}

// In place: linearly interpolate interior gaps of <= maxGap frames for one part.
function fillGaps(clip, cols, maxGap, interpConf) {
  const { t, j, data: x } = clip;
  const at = (f, c) => (f * j + c) * C;
  const hits = [];
  for (let f = 0; f < t; f++) {
    if (cols.some((c) => x[at(f, c) + 3] > 0)) hits.push(f);
  }
  for (let h = 0; h + 1 < hits.length; h++) {
    const a = hits[h], b = hits[h + 1], gap = b - a - 1;
    if (gap <= 0 || gap > maxGap) continue;
    for (const c of cols) {
      const pa = at(a, c), pb = at(b, c);
      const ok = x[pa + 3] > 0 && x[pb + 3] > 0;
      for (let g = 1; g <= gap; g++) {
        const w = g / (gap + 1), p = at(a + g, c);
        for (let ch = 0; ch < 3; ch++) x[p + ch] = ok ? x[pa + ch] * (1 - w) + x[pb + ch] * w : 0;
        x[p + 3] = ok ? interpConf : 0;
      }
    }
  }
}

// numpy.median
function median(values) {
  const v = Float64Array.from(values).sort();
  const n = v.length, m = n >> 1;
  return n % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
}

function centerScale(clip, shoulderCols, shoulderVis, width, height) {
  const { t, j, data: x } = clip;
  const [ls, rs] = shoulderCols;
  const conf = [];
  for (let f = 0; f < t; f++) conf.push(Math.min(x[(f * j + ls) * C + 3], x[(f * j + rs) * C + 3]));
  for (const good of [(c) => c >= shoulderVis, (c) => c > 0]) {
    const mx = [], my = [], dist = [];
    for (let f = 0; f < t; f++) {
      if (!good(conf[f])) continue;
      const l = (f * j + ls) * C, r = (f * j + rs) * C;
      mx.push((x[l] + x[r]) / 2);
      my.push((x[l + 1] + x[r + 1]) / 2);
      dist.push(Math.hypot(x[l] - x[r], x[l + 1] - x[r + 1]));
    }
    if (!dist.length) continue;
    const scale = median(dist);
    if (scale > 1e-6) return { center: [median(mx), median(my)], scale };
  }
  // no shoulders at all: centre of the image, the image width as scale
  return { center: [width / 2, height / 2], scale: width };
}

// tsl.keypoints.prepare(): raw frames (553 * 4 each) -> prepared (T, J, 4) clip
export function prepare(frames, width, height, cfg) {
  const p = cfg.prepare;
  const clip = select(frames, p.joint_idx);
  const x = clip.data;
  for (let i = 0; i < x.length; i += C) {
    x[i] *= width;
    x[i + 1] *= height;
    x[i + 2] *= width;
  }
  for (const cols of Object.values(p.part_cols)) fillGaps(clip, cols, p.max_gap, p.interp_conf);
  const { center, scale } = centerScale(clip, p.shoulder_cols, p.shoulder_vis, width, height);
  for (let i = 0; i < x.length; i += C) {
    if (x[i + 3] > 0) {
      x[i] = (x[i] - center[0]) / scale;
      x[i + 1] = (x[i + 1] - center[1]) / scale;
      x[i + 2] = x[i + 2] / scale;
    } else {
      x[i] = x[i + 1] = x[i + 2] = 0;
    }
  }
  return clip;
}

// tsl.keypoints.resample(): uniform linear interpolation over time to n frames
export function resample(clip, n) {
  const { t, j, data } = clip;
  const row = j * C;
  const out = new Float32Array(n * row);
  if (t === 1) {
    for (let f = 0; f < n; f++) out.set(data.subarray(0, row), f * row);
    return makeClip(n, j, out);
  }
  const step = (t - 1) / (n - 1);
  for (let f = 0; f < n; f++) {
    const pos = f === n - 1 ? t - 1 : f * step; // numpy.linspace ends exactly on the stop value
    const lo = Math.floor(pos), hi = Math.min(lo + 1, t - 1), w = pos - lo;
    for (let k = 0; k < row; k++) out[f * row + k] = data[lo * row + k] * (1 - w) + data[hi * row + k] * w;
  }
  return makeClip(n, j, out);
}

// pipelines.c_light.features.to_features(): prepared (T, J, 4) -> Float32Array (T * featureDim)
export function toFeatures(clip, cfg) {
  const fc = cfg.features;
  const { t, j } = clip;
  if (j !== cfg.prepare.joint_idx.length) throw new Error(`expected ${cfg.prepare.joint_idx.length} joints, got ${j}`);
  const x = Float32Array.from(clip.data);
  for (let i = 0; i < x.length; i += C) {
    if (x[i + 3] < fc.conf_threshold) x[i] = x[i + 1] = x[i + 2] = x[i + 3] = 0;
  }
  const coords = fc.use_z ? 3 : 2;
  const dim = j * coords * (fc.motion ? 2 : 1) + 2;
  if (dim !== cfg.in_dim) throw new Error(`feature size ${dim} != model input ${cfg.in_dim}`);
  const out = new Float32Array(t * dim);
  const at = (f, k) => (f * j + k) * C;
  for (let f = 0; f < t; f++) {
    let o = f * dim;
    for (let k = 0; k < j; k++) for (let ch = 0; ch < coords; ch++) out[o++] = x[at(f, k) + ch];
    if (fc.motion) {
      for (let k = 0; k < j; k++) {
        const both = f > 0 && x[at(f, k) + 3] > 0 && x[at(f - 1, k) + 3] > 0;
        for (let ch = 0; ch < coords; ch++) out[o++] = both ? x[at(f, k) + ch] - x[at(f - 1, k) + ch] : 0;
      }
    }
    for (const side of ["left", "right"]) {
      out[o++] = cfg.hand_cols[side].some((k) => x[at(f, k) + 3] > 0) ? 1 : 0;
    }
  }
  return out;
}

// What the server did per prediction (web/app.py build_clip + CLightPredictor.predict):
// prepare the whole buffer, resample to the model's frame count, build features.
export function framesToFeatures(frames, width, height, cfg) {
  return toFeatures(resample(prepare(frames, width, height, cfg), cfg.features.frames), cfg);
}

export function softmax(logits) {
  let max = -Infinity;
  for (const v of logits) max = Math.max(max, v);
  const e = Array.from(logits, (v) => Math.exp(v - max));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / sum);
}

export function topK(labels, probs, k) {
  return probs
    .map((prob, i) => ({ gloss: labels[i], prob }))
    .sort((a, b) => b.prob - a.prob)
    .slice(0, k);
}
