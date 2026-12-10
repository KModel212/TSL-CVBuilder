// The live loop of web/app.py's /ws/predict, run in the browser: one frame in, the same
// messages out ("landmarks", "activity", "prediction"), so app.js renders them as before.
// MediaPipe and the model run on this device; no frame leaves it.

import { SigningDetector } from "./activity.js";
import { createHolistic, detected, resultToArray, skeleton } from "./holistic.js";
import { framesToFeatures, softmax, topK } from "./pipeline.js";

export class Engine {
  // cfg: model_config.json; vision: the @mediapipe/tasks-vision module and the URL of its
  // wasm/ folder; ort: onnxruntime-web
  static async create(cfg, vision, wasmBase, ort, onMessage) {
    const [holistic, session] = await Promise.all([
      createHolistic(cfg, vision, wasmBase),
      ort.InferenceSession.create(cfg.model_file, { executionProviders: ["wasm"] }),
    ]);
    return new Engine(cfg, ort, holistic, session, onMessage);
  }

  constructor(cfg, ort, holistic, session, onMessage) {
    this.cfg = cfg;
    this.ort = ort;
    this.holistic = holistic;
    this.session = session;
    this.emit = onMessage;
    this.detector = new SigningDetector(cfg);
    this.gate = true;
    this.mpTimes = [];
    this.lastTs = -1;
    this.reset();
  }

  reset() {
    this.buffer = []; // [{t, kp}]
    this.sinceLast = 0;
    this.sinceStatus = 0;
    this.lastBody = null;
    this.detector.reset();
  }

  setGate(on) {
    this.gate = Boolean(on);
    this.sinceLast = 0;
  }

  mediapipeMs() {
    if (!this.mpTimes.length) return null;
    return Math.round((this.mpTimes.reduce((a, b) => a + b, 0) / this.mpTimes.length) * 10) / 10;
  }

  // One video frame (not mirrored). nowMs: performance.now().
  async processFrame(video, nowMs) {
    const s = this.cfg.stream;
    const width = video.videoWidth, height = video.videoHeight;
    const ts = Math.max(Math.round(nowMs), this.lastTs + 1); // VIDEO mode needs increasing timestamps
    this.lastTs = ts;
    const t0 = performance.now();
    const kp = resultToArray(this.holistic.detectForVideo(video, ts), this.cfg);
    this.mpTimes.push(performance.now() - t0);
    if (this.mpTimes.length > 30) this.mpTimes.shift();

    const t = nowMs / 1000;
    const buffer = this.buffer;
    buffer.push({ t, kp });
    while (buffer.length && t - buffer[0].t > s.window_s) buffer.shift();
    this.emit({ type: "landmarks", ...skeleton(kp, this.cfg) });
    this.sinceLast += 1;
    this.sinceStatus += 1;

    const act = this.detector.update(kp, width, height, t);
    const gated = this.gate;
    const span = t - buffer[0].t;
    if (act.started) this.sinceLast = 0;
    if (gated && !act.signing && !act.ended) {
      if (act.body !== this.lastBody || this.sinceStatus >= s.status_stride) {
        this.sinceStatus = 0;
        this.lastBody = act.body;
        this.emit({
          type: "activity", signing: false, body: act.body,
          detected: detected(kp, this.cfg), mediapipe_ms: this.mediapipeMs(),
        });
      }
      return;
    }
    // a sign that just ended gets one last prediction over the whole sign
    const final = gated && act.ended;
    if (span < s.min_s || (this.sinceLast < s.predict_stride && !final)) return;
    this.sinceLast = this.sinceStatus = 0;
    this.lastBody = act.body;

    const frames = buffer.map((r) => r.kp);
    let t1 = performance.now();
    const x = framesToFeatures(frames, width, height, this.cfg);
    const prepMs = performance.now() - t1;
    t1 = performance.now();
    const n = this.cfg.features.frames;
    const input = new this.ort.Tensor("float32", x, [1, n, this.cfg.in_dim]);
    const out = await this.session.run({ [this.cfg.input_name]: input });
    const logits = out[this.session.outputNames[0]].data;
    const modelMs = performance.now() - t1;
    this.emit({
      type: "prediction",
      top: topK(this.cfg.labels, softmax(logits), s.top_k),
      model_ms: modelMs,
      prep_ms: prepMs,
      mediapipe_ms: this.mediapipeMs(),
      detected: detected(kp, this.cfg),
      frames_buffered: frames.length,
      window_s: Math.round(span * 100) / 100,
      signing: act.signing || !gated,
      gated,
      final,
      body: act.body,
    });
  }

  close() {
    this.holistic?.close();
    this.session?.release?.();
  }
}
