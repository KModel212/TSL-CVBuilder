// MediaPipe Holistic in the browser, set up like src/tsl/mediapipe_holistic.py:
// the same @mediapipe/tasks-vision version as the pinned Python mediapipe, the same .task
// model, VIDEO mode, CPU delegate, the same explicit thresholds, and the same (553, 4)
// [x, y, z, conf] layout: pose 33 -> left hand 21 -> right hand 21 -> face 478.
// conf: pose = visibility; hands and face = 1 when the part is found. Missing parts are 0.
// Frames must NOT be mirrored: left hand = the signer's own left hand, as in the dataset.

const C = 4;

export function camelOptions(options) {
  const out = {};
  for (const [k, v] of Object.entries(options)) {
    out[k.replace(/_([a-z])/g, (_, c) => c.toUpperCase())] = v;
  }
  return out;
}

// vision: the @mediapipe/tasks-vision module; wasmBase: the URL of its wasm/ folder
export async function createHolistic(cfg, vision, wasmBase) {
  const mp = cfg.mediapipe;
  const fileset = await vision.FilesetResolver.forVisionTasks(wasmBase);
  return vision.HolisticLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: mp.model_url, delegate: "CPU" },
    runningMode: "VIDEO",
    ...camelOptions(mp.options),
  });
}

function fill(out, start, n, landmarks, useVisibility) {
  if (!landmarks || !landmarks.length) return;
  if (landmarks.length !== n) throw new Error(`expected ${n} landmarks, got ${landmarks.length}`);
  for (let k = 0; k < n; k++) {
    const lm = landmarks[k], o = (start + k) * C;
    out[o] = lm.x; out[o + 1] = lm.y; out[o + 2] = lm.z;
    out[o + 3] = useVisibility ? (lm.visibility ?? 0) : 1;
  }
}

// HolisticLandmarkerResult -> Float32Array(553 * 4), like result_to_array()
export function resultToArray(result, cfg) {
  const p = cfg.points;
  const out = new Float32Array(p.n * C);
  const first = (list) => (list && list.length ? list[0] : null); // one person
  const size = (part) => part[1] - part[0];
  fill(out, p.pose[0], size(p.pose), first(result.poseLandmarks), true);
  fill(out, p.left_hand[0], size(p.left_hand), first(result.leftHandLandmarks), false);
  fill(out, p.right_hand[0], size(p.right_hand), first(result.rightHandLandmarks), false);
  fill(out, p.face[0], size(p.face), first(result.faceLandmarks), false);
  return out;
}

const N_SKELETON_POSE = 25;

// web/keypoints.py skeleton(): compact landmarks for drawing over the webcam
export function skeleton(kp, cfg, minConf = 0.5) {
  const p = cfg.points;
  const pose = [];
  for (let k = 0; k < N_SKELETON_POSE; k++) {
    const o = (p.pose[0] + k) * C;
    pose.push(kp[o + 3] >= minConf ? [kp[o], kp[o + 1]] : null);
  }
  const hand = (part) => {
    const pts = [];
    let found = false;
    for (let k = part[0]; k < part[1]; k++) {
      pts.push([kp[k * C], kp[k * C + 1]]);
      found ||= kp[k * C + 3] > 0;
    }
    return found ? pts : null;
  };
  return { pose, left: hand(p.left_hand), right: hand(p.right_hand) };
}

// web/keypoints.py detected(): which parts were found in one frame
export function detected(kp, cfg, minConf = 0.5) {
  const a = cfg.activity, p = cfg.points;
  const any = (part) => {
    for (let k = part[0]; k < part[1]; k++) if (kp[k * C + 3] > 0) return true;
    return false;
  };
  return {
    pose: kp[a.l_shoulder * C + 3] >= minConf && kp[a.r_shoulder * C + 3] >= minConf,
    left: any(p.left_hand),
    right: any(p.right_hand),
  };
}
