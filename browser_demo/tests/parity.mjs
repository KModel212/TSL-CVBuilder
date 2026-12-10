// Runs the JS port on fixtures written by tests/test_browser_demo.py and prints, as JSON, the
// largest difference from the Python outputs for each step. Python does the asserting.
//
//   node browser_demo/tests/parity.mjs <fixtures.json> <site dir>

import { readFileSync } from "node:fs";
import { join } from "node:path";
import * as ort from "onnxruntime-node";

import { SigningDetector } from "../src/activity.js";
import { prepare, resample, toFeatures } from "../src/pipeline.js";

const [fixturesPath, siteDir] = process.argv.slice(2);
const fixtures = JSON.parse(readFileSync(fixturesPath, "utf8"));
const cfg = JSON.parse(readFileSync(join(siteDir, "model_config.json"), "utf8"));
const session = await ort.InferenceSession.create(join(siteDir, cfg.model_file));

const maxDiff = (a, b) => {
  if (a.length !== b.length) return Infinity;
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
};

const result = { cases: [], activity: [] };
for (const c of fixtures.cases) {
  const n = cfg.prepare.joint_idx.length * 4;
  const frames = [];
  for (let f = 0; f < c.t; f++) frames.push(Float32Array.from(c.raw.slice(f * cfg.points.n * 4, (f + 1) * cfg.points.n * 4)));
  const prepared = prepare(frames, c.width, c.height, cfg);
  const resampled = resample(prepared, cfg.features.frames);
  const feats = toFeatures(resampled, cfg);
  const input = new ort.Tensor("float32", feats, [1, cfg.features.frames, cfg.in_dim]);
  const logits = (await session.run({ [cfg.input_name]: input }))[session.outputNames[0]].data;
  let argmax = 0;
  for (let i = 1; i < logits.length; i++) if (logits[i] > logits[argmax]) argmax = i;
  result.cases.push({
    name: c.name,
    prepared: prepared.data.length === c.t * n ? maxDiff(prepared.data, c.prepared) : Infinity,
    features: maxDiff(feats, c.features),
    logits: maxDiff(logits, c.logits),
    top1: argmax,
  });
}

for (const seq of fixtures.activity) {
  const det = new SigningDetector(cfg);
  const got = seq.frames.map((kp, i) => {
    const u = det.update(Float32Array.from(kp), seq.width, seq.height, seq.t[i]);
    return [u.signing, u.started, u.ended, u.body];
  });
  result.activity.push({ name: seq.name, got });
}

console.log(JSON.stringify(result));
