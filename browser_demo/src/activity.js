// Is the user signing yet? A port of web/activity.py (constants from model_config.json).
// A frame is "hands up" when a hand's wrist is above a line raise_line shoulder widths below
// the shoulders. Signing starts after start_frames such frames in a row and ends once no hand
// has been up for end_seconds.

const C = 4;

export function handsUp(kp, width, height, cfg) {
  const a = cfg.activity, pts = cfg.points;
  const ls = a.l_shoulder * C, rs = a.r_shoulder * C;
  if (kp[ls + 3] < a.min_conf || kp[rs + 3] < a.min_conf) return null;
  const sw = Math.abs(kp[ls] - kp[rs]) * width;
  if (sw < 1) return null;
  const line = ((kp[ls + 1] + kp[rs + 1]) / 2) * height + a.raise_line * sw;
  for (const part of [pts.left_hand, pts.right_hand]) {
    const w = (part[0] + a.wrist) * C;
    if (kp[w + 3] > 0 && kp[w + 1] * height < line) return true;
  }
  return false;
}

export class SigningDetector {
  constructor(cfg) {
    this.cfg = cfg;
    this.reset();
  }

  reset() {
    this.signing = false;
    this.upRun = 0;
    this.lastUp = null;
  }

  // kp: Float32Array(553 * 4) for one frame; t: seconds
  update(kp, width, height, t) {
    const a = this.cfg.activity;
    const up = handsUp(kp, width, height, this.cfg);
    if (up) {
      this.upRun += 1;
      this.lastUp = t;
    } else {
      this.upRun = 0;
    }
    let started = false, ended = false;
    if (!this.signing && this.upRun >= a.start_frames) {
      this.signing = started = true;
    } else if (this.signing && (this.lastUp === null || t - this.lastUp > a.end_seconds)) {
      this.signing = false;
      ended = true;
    }
    return { signing: this.signing, started, ended, body: up !== null };
  }
}
