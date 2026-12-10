// The static, in-browser version of web/static/app.js (see browser_demo/README.md).
// The page and its rendering are the same; the server's /ws/predict loop is replaced by
// src/engine.js, which runs MediaPipe and the ONNX model on this device.
import { Engine } from "./src/engine.js";

(() => {
  "use strict";

  const CAPTURE_FPS = 15; // as the server demo, which the model was tuned on
  // pinned copies made by build.py from browser_demo/package.json: no third-party CDN
  const VENDOR = new URL("vendor/", location.href).href;

  const $ = (id) => document.getElementById(id);
  const el = {
    select: $("model-select"), start: $("start-btn"), video: $("video"), overlay: $("video-overlay"),
    canvas: $("capture"), top1Card: document.querySelector(".top1"), top1: $("top1-gloss"),
    top1Prob: $("top1-prob"), topk: $("topk"),
    conn: $("st-conn"), model: $("st-model"), fps: $("st-fps"),
    mp: $("st-mp"), lat: $("st-lat"), buf: $("st-buf"), msg: $("st-msg"),
    detPose: $("det-pose"), detLeft: $("det-left"), detRight: $("det-right"),
    signState: $("sign-state"), gate: $("gate"), top1Label: $("top1-label"),
    skel: $("skeleton"), showSkel: $("show-skel"),
  };
  const skelCtx = el.skel.getContext("2d");

  const state = {
    models: [],
    running: false,
    stream: null,
    engine: null,
    enginePromise: null,
    captureTimer: null,
    inFlight: false,
    sentThisSecond: 0,
    lang: localStorage.getItem("tsl-demo:lang") === "en" ? "en" : "th",
    thai: {},            // dataset gloss -> Thai name (display only; the model uses the gloss)
    idle: false,         // waiting for the user to sign (prediction paused)
    landmarks: null,     // last "landmarks" message: {pose, left, right}, normalised, unmirrored
    skelTimer: null,
  };

  // ---------- helpers ----------
  // Display name of a dataset gloss in the chosen language.
  const wordName = (gloss) => (state.lang === "th" && state.thai[gloss]) || gloss;
  const otherName = (gloss) => (state.lang === "th" ? gloss : state.thai[gloss] || "");
  // Text that shows a gloss: remembers the gloss so a language switch can redraw it.
  function setGlossText(node, gloss) {
    node.dataset.glossText = gloss;
    node.textContent = wordName(gloss);
  }

  function setMsg(text, kind = "") {
    el.msg.textContent = text;
    el.msg.className = "msg " + kind;
  }

  function setConn(ok, text) {
    el.conn.textContent = text;
    el.conn.className = ok ? "conn-ok" : "conn-bad";
  }

  // ---------- engine (MediaPipe + model, in this browser) ----------
  async function loadEngine() {
    setConn(false, "loading…");
    setMsg("Loading MediaPipe and the model (the first visit downloads about 40 MB)…");
    const cfg = await (await fetch("model_config.json")).json();
    state.models = [{ id: "ckd", name: "CKD (in your browser)" }];
    el.model.textContent = state.models[0].name;
    $("model-field").hidden = true; // one model: nothing to switch
    const [vision, ort] = await Promise.all([
      import(`${VENDOR}mediapipe/vision_bundle.mjs`),
      import(`${VENDOR}ort/ort.wasm.min.mjs`),
    ]);
    ort.env.wasm.wasmPaths = `${VENDOR}ort/`;
    ort.env.wasm.numThreads = 1; // the model takes ~1 ms; threads need cross-origin isolation
    state.engine = await Engine.create(cfg, vision, `${VENDOR}mediapipe/wasm`, ort, handleMessage);
    state.engine.setGate(el.gate.checked);
    setConn(true, "ready");
    setMsg("Ready. Your camera stays on this device: nothing is uploaded.");
    return state.engine;
  }

  function engineReady() {
    state.enginePromise ??= loadEngine().catch((err) => {
      state.enginePromise = null;
      setConn(false, "failed");
      setMsg("Couldn't load MediaPipe or the model: " + err.message, "err");
      throw err;
    });
    return state.enginePromise;
  }

  function handleMessage(msg) {
    switch (msg.type) {
      case "landmarks":
        state.landmarks = msg;
        drawSkeleton();
        // no fresh landmarks for a while (slow link, reconnect): don't leave old bones on screen
        clearTimeout(state.skelTimer);
        state.skelTimer = setTimeout(clearSkeleton, SKELETON_STALE_MS);
        break;
      case "activity":
        renderActivity(msg);
        break;
      case "prediction":
        renderActivity(msg);
        renderPrediction(msg);
        renderTop1State();
        break;
    }
  }

  // ---------- capture ----------
  async function start() {
    try {
      state.stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 } }, audio: false,
      });
    } catch (err) {
      el.overlay.hidden = false;
      el.overlay.textContent = "Couldn't open the camera: " + err.message;
      setMsg("Camera permission denied", "err");
      return;
    }
    el.video.srcObject = state.stream;
    el.overlay.hidden = true;
    state.running = true;
    el.start.textContent = "Stop";
    el.start.classList.add("running");
    try {
      await engineReady();
    } catch {
      stop();
      return;
    }
    if (!state.running) return; // stopped while loading
    state.engine.reset();
    state.captureTimer = setInterval(captureFrame, 1000 / CAPTURE_FPS);
  }

  function stop() {
    state.running = false;
    clearInterval(state.captureTimer);
    state.stream?.getTracks().forEach((t) => t.stop());
    state.stream = null;
    el.video.srcObject = null;
    el.overlay.hidden = false;
    el.overlay.textContent = "Press Start to open the camera";
    el.start.textContent = "Start";
    el.start.classList.remove("running");
    setSignState(null);
    el.top1Card.classList.add("stale");
    clearSkeleton();
  }

  // Whole frame, NOT mirrored (the <video> is only mirrored with CSS), so MediaPipe's left hand
  // stays the signer's left hand, as in the dataset. A slow device skips frames.
  function captureFrame() {
    const v = el.video;
    if (!state.engine || state.inFlight || !v.videoWidth || v.readyState < 2) return;
    state.inFlight = true;
    state.engine.processFrame(v, performance.now())
      .then(() => state.sentThisSecond++)
      .catch((err) => setMsg("Frame failed: " + err.message, "err"))
      .finally(() => { state.inFlight = false; });
  }

  setInterval(() => {
    el.fps.textContent = state.sentThisSecond;
    state.sentThisSecond = 0;
  }, 1000);

  // ---------- skeleton overlay ----------
  // Landmarks come from MediaPipe in this browser (the same ones the model gets). The canvas is
  // mirrored with CSS, like the <video>.
  const SKELETON_STALE_MS = 500;
  // no face (eyes, mouth): only the body; dots are drawn only for joints used here
  const POSE_EDGES = [
    [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],  // shoulders, arms
    [11, 23], [12, 24], [23, 24],                      // torso
  ];
  const HAND_EDGES = [
    [0, 1], [1, 2], [2, 3], [3, 4],        // thumb
    [0, 5], [5, 6], [6, 7], [7, 8],        // index
    [9, 10], [10, 11], [11, 12],           // middle
    [13, 14], [14, 15], [15, 16],          // ring
    [0, 17], [17, 18], [18, 19], [19, 20], // little
    [5, 9], [9, 13], [13, 17],             // palm
  ];
  const SKELETON_STYLE = {
    pose: { color: "rgba(230, 232, 238, 0.85)", line: 3, dot: 3.5 },
    left: { color: "#3ccf8e", line: 2, dot: 2.5 },   // signer's own left hand
    right: { color: "#4f8cff", line: 2, dot: 2.5 },
  };

  function clearSkeleton() {
    clearTimeout(state.skelTimer);
    state.landmarks = null;
    skelCtx.clearRect(0, 0, el.skel.width, el.skel.height);
  }

  function drawSkeleton() {
    const c = el.skel;
    const dpr = window.devicePixelRatio || 1;
    const cw = c.clientWidth, ch = c.clientHeight;
    if (c.width !== Math.round(cw * dpr) || c.height !== Math.round(ch * dpr)) {
      c.width = Math.round(cw * dpr);
      c.height = Math.round(ch * dpr);
    }
    skelCtx.setTransform(1, 0, 0, 1, 0, 0);
    skelCtx.clearRect(0, 0, c.width, c.height);
    const lm = state.landmarks;
    const vw = el.video.videoWidth, vh = el.video.videoHeight;
    if (!lm || !state.running || !el.showSkel.checked || !vw || !vh) return;

    // same mapping as the video's object-fit: cover
    const s = Math.max(cw / vw, ch / vh);
    const ox = (cw - vw * s) / 2, oy = (ch - vh * s) / 2;
    const at = (p) => [ox + p[0] * vw * s, oy + p[1] * vh * s];
    skelCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    skelCtx.lineCap = "round";

    const part = (points, edges, style) => {
      if (!points) return;
      skelCtx.strokeStyle = skelCtx.fillStyle = style.color;
      skelCtx.lineWidth = style.line;
      skelCtx.beginPath();
      for (const [a, b] of edges) {
        if (!points[a] || !points[b]) continue;
        skelCtx.moveTo(...at(points[a]));
        skelCtx.lineTo(...at(points[b]));
      }
      skelCtx.stroke();
      for (const i of new Set(edges.flat())) {
        if (!points[i]) continue;
        const [x, y] = at(points[i]);
        skelCtx.beginPath();
        skelCtx.arc(x, y, style.dot, 0, 2 * Math.PI);
        skelCtx.fill();
      }
    };
    part(lm.pose, POSE_EDGES, SKELETON_STYLE.pose);
    part(lm.left, HAND_EDGES, SKELETON_STYLE.left);
    part(lm.right, HAND_EDGES, SKELETON_STYLE.right);
  }

  // ---------- rendering ----------
  function clearPrediction() {
    delete el.top1.dataset.glossText;
    el.top1.textContent = "—";
    el.top1Prob.textContent = "";
    el.topk.innerHTML = "";
    el.buf.textContent = "—";
    el.lat.textContent = "—";
  }

  function setDet(node, on) {
    node.classList.toggle("on", on);
    node.classList.toggle("off", !on);
  }

  // ---------- signing status ----------
  const SIGN_TEXT = {
    off: "Predicting all the time",
    signing: "● Signing…",
    idle: "Raise your hands to sign",
    nobody: "Move back so your shoulders are in view",
  };

  function setSignState(kind) {
    el.signState.hidden = !kind;
    el.signState.className = `sign-state ${kind || ""}`;
    el.signState.textContent = SIGN_TEXT[kind] || "";
  }

  // Both "activity" (not signing, no prediction) and "prediction" messages carry the status.
  function renderActivity(msg) {
    if (msg.detected) {
      setDet(el.detPose, msg.detected.pose);
      setDet(el.detLeft, msg.detected.left);
      setDet(el.detRight, msg.detected.right);
    }
    if (msg.mediapipe_ms != null) el.mp.textContent = `${msg.mediapipe_ms.toFixed(0)} ms/frame`;
    if (msg.mediapipe_error) setMsg(msg.mediapipe_error, "err");

    const gated = msg.gated ?? true;
    if (!gated) setSignState("off");
    else if (msg.signing) setSignState("signing");
    else setSignState(msg.body === false ? "nobody" : "idle");

    state.idle = gated && !msg.signing;
    renderTop1State();
  }

  // between signs the last result stays on screen, dimmed
  function renderTop1State() {
    el.top1Card.classList.toggle("stale", state.idle);
    el.top1Label.textContent = state.idle && el.top1.dataset.glossText ? "Last sign" : "Prediction";
  }

  function renderPrediction(msg) {
    const [best] = msg.top;
    setGlossText(el.top1, best.gloss);
    el.top1Prob.textContent = `${(best.prob * 100).toFixed(1)}%`;

    el.topk.innerHTML = "";
    for (const { gloss, prob } of msg.top) {
      const li = document.createElement("li");
      const bar = document.createElement("div");
      bar.className = "bar";
      const fill = document.createElement("div");
      fill.className = "bar-fill";
      fill.style.width = `${(prob * 100).toFixed(1)}%`;
      const text = document.createElement("div");
      text.className = "bar-text";
      setGlossText(text, gloss);
      text.title = otherName(gloss);
      bar.append(fill, text);
      const p = document.createElement("span");
      p.className = "prob";
      p.textContent = `${(prob * 100).toFixed(1)}%`;
      li.append(bar, p);
      el.topk.appendChild(li);
    }

    el.lat.textContent = `${msg.model_ms.toFixed(0)} ms`;
    el.mp.textContent = msg.mediapipe_ms != null ? `${msg.mediapipe_ms.toFixed(0)} ms/frame` : "—";
    el.buf.textContent = `${msg.frames_buffered} frames / ${msg.window_s.toFixed(1)} s`;
  }

  // ---------- lesson: word list + reference clip ----------
  const WORD_KEY = "tsl-demo:word";
  const CAT_KEY = "tsl-demo:category";
  const MIRROR_KEY = "tsl-demo:mirror";
  const ref = {
    list: $("word-list"), search: $("word-search"), count: $("word-count"), cat: $("cat-filter"),
    word: $("ref-word"), wordAlt: $("ref-word-alt"), lang: $("lang-toggle"), video: $("ref-video"), overlay: $("ref-overlay"),
    replay: $("ref-replay"), speed: $("ref-speed"), mirror: $("ref-mirror"),
    examples: $("ref-examples"), prev: $("prev-word"), next: $("next-word"),
  };
  const lesson = {
    words: [],        // [{gloss, th, category, order, clips, total}], by category then lesson order
    categories: [],   // [{id, en, th}]
    category: localStorage.getItem(CAT_KEY) || "all",
    visible: [],      // after the category and search filters
    gloss: null,
    example: 0,
    rate: 1,
    problem: null,    // why clips can't play (no ffmpeg / no video folder)
  };

  function setRefOverlay(text) {
    ref.overlay.hidden = !text;
    ref.overlay.textContent = text || "";
  }

  async function loadVocab() {
    const res = await fetch("vocab.json");
    const data = await res.json();
    // the model knows every word; only words with an example clip are listed to practise
    lesson.words = data.words.filter((w) => w.clips.length);
    lesson.categories = data.categories;
    for (const w of data.words) state.thai[w.gloss] = w.th;
    sortWords();
    if (lesson.category !== "all" && !lesson.categories.some((c) => c.id === lesson.category)) lesson.category = "all";
    renderCategories();
    renderWordList();
    // ?word=<gloss> links straight to a word; otherwise reopen the last one
    const wanted = new URLSearchParams(location.search).get("word") ?? localStorage.getItem(WORD_KEY);
    if (wanted && lesson.words.some((w) => w.gloss === wanted && w.clips.length)) selectWord(wanted);
  }

  // by category, then the dataset's own order (numbers 0-10, consonants ก-อ, ...)
  function sortWords() {
    lesson.words.sort((a, b) => a.category.localeCompare(b.category) || a.order - b.order);
  }

  const categoryName = (id) => {
    const c = lesson.categories.find((x) => x.id === id);
    return c ? c[state.lang] : id;
  };

  function renderCategories() {
    const count = (id) => lesson.words.filter((w) => id === "all" || w.category === id).length;
    ref.cat.innerHTML = "";
    const all = document.createElement("option");
    all.value = "all";
    all.textContent = `${state.lang === "th" ? "ทุกหมวด" : "All categories"} (${count("all")})`;
    ref.cat.appendChild(all);
    for (const c of lesson.categories) {
      const opt = document.createElement("option");
      opt.value = c.id;
      opt.textContent = `${c[state.lang]} (${count(c.id)})`;
      ref.cat.appendChild(opt);
    }
    ref.cat.value = lesson.category;
  }

  function setCategory(id) {
    lesson.category = id;
    localStorage.setItem(CAT_KEY, id);
    renderWordList();
    ref.list.scrollTop = 0;
  }

  // search matches both the Thai and the English name
  function renderWordList() {
    const q = ref.search.value.trim().toLowerCase();
    lesson.visible = lesson.words.filter(
      (w) => (lesson.category === "all" || w.category === lesson.category)
        && (!q || w.gloss.toLowerCase().includes(q) || (w.th || "").toLowerCase().includes(q)),
    );
    ref.list.innerHTML = "";
    let shownCategory = null;
    for (const w of lesson.visible) {
      if (lesson.category === "all" && w.category !== shownCategory) {
        shownCategory = w.category;
        const head = document.createElement("li");
        head.className = "cat-head";
        head.textContent = categoryName(w.category);
        ref.list.appendChild(head);
      }
      const li = document.createElement("li");
      li.dataset.gloss = w.gloss;
      const name = document.createElement("span");
      name.textContent = wordName(w.gloss);
      name.title = otherName(w.gloss);
      li.appendChild(name);
      if (!w.clips.length) {
        li.classList.add("missing");
        li.title = "No example clip in this demo";
      } else {
        const n = document.createElement("small");
        n.textContent = w.clips.length;
        n.title = `${w.clips.length} example clip${w.clips.length > 1 ? "s" : ""}`;
        li.appendChild(n);
      }
      if (w.gloss === lesson.gloss) li.classList.add("active");
      ref.list.appendChild(li);
    }
    if (!lesson.visible.length) {
      const li = document.createElement("li");
      li.className = "empty";
      li.textContent = state.lang === "th" ? "ไม่พบคำที่ค้นหา" : "No matching words";
      ref.list.appendChild(li);
    }
    const inCategory = lesson.words.filter((w) => lesson.category === "all" || w.category === lesson.category).length;
    ref.count.textContent = q ? `${lesson.visible.length} / ${inCategory}` : `${inCategory}`;
  }

  function selectWord(gloss, example = 0) {
    const w = lesson.words.find((x) => x.gloss === gloss);
    if (!w || !w.clips.length) return;
    lesson.gloss = gloss;
    lesson.example = Math.min(example, w.clips.length - 1);
    localStorage.setItem(WORD_KEY, gloss);
    renderWordTitle();

    for (const li of ref.list.children) {
      const on = li.dataset.gloss === gloss;
      li.classList.toggle("active", on);
      if (on) li.scrollIntoView({ block: "nearest" });
    }

    // compact stepper: a word can have ~20 train clips (different signers)
    ref.examples.innerHTML = "";
    if (w.clips.length > 1) {
      const n = w.clips.length;
      const prev = document.createElement("button");
      prev.className = "btn small";
      prev.textContent = "‹";
      prev.title = "Previous example (another signer)";
      prev.addEventListener("click", () => selectWord(gloss, (lesson.example - 1 + n) % n));
      const label = document.createElement("span");
      label.className = "example-label";
      label.textContent = `Example ${lesson.example + 1} / ${n}`;
      const next = document.createElement("button");
      next.className = "btn small";
      next.textContent = "›";
      next.title = "Next example (another signer)";
      next.addEventListener("click", () => selectWord(gloss, (lesson.example + 1) % n));
      ref.examples.append(prev, label, next);
    }

    if (lesson.problem) return;
    setRefOverlay("Loading clip…");
    ref.video.src = `clips/${encodeURIComponent(w.clips[lesson.example])}.mp4`;
    ref.video.playbackRate = lesson.rate;
    ref.video.play().catch(() => {});
  }

  function renderWordTitle() {
    if (!lesson.gloss) return;
    ref.word.textContent = wordName(lesson.gloss);
    const w = lesson.words.find((x) => x.gloss === lesson.gloss);
    ref.wordAlt.textContent = [otherName(lesson.gloss), w && categoryName(w.category)].filter(Boolean).join(" · ");
  }

  function setLang(lang) {
    state.lang = lang === "en" ? "en" : "th";
    localStorage.setItem("tsl-demo:lang", state.lang);
    document.documentElement.lang = state.lang;
    for (const b of ref.lang.children) b.classList.toggle("active", b.dataset.lang === state.lang);
    ref.search.placeholder = state.lang === "th" ? "ค้นหาคำ  ( / )" : "Search words  ( / )";
    renderCategories();
    renderWordList();
    renderWordTitle();
    for (const n of document.querySelectorAll("[data-gloss-text]")) n.textContent = wordName(n.dataset.glossText);
    for (const n of el.topk.querySelectorAll("[data-gloss-text]")) n.title = otherName(n.dataset.glossText);
  }

  function stepWord(delta) {
    const list = lesson.visible.filter((w) => w.clips.length);
    if (!list.length) return;
    const i = list.findIndex((w) => w.gloss === lesson.gloss);
    const next = i < 0 ? (delta > 0 ? 0 : list.length - 1) : (i + delta + list.length) % list.length;
    selectWord(list[next].gloss);
  }

  function replay() {
    if (!ref.video.src) return;
    ref.video.currentTime = 0;
    ref.video.play().catch(() => {});
  }

  ref.video.addEventListener("canplay", () => {
    ref.video.playbackRate = lesson.rate;
    setRefOverlay("");
  });
  ref.video.addEventListener("error", () => {
    if (ref.video.src) setRefOverlay("Couldn't play this clip");
  });

  ref.list.addEventListener("click", (e) => {
    const li = e.target.closest("li[data-gloss]");
    if (li) selectWord(li.dataset.gloss);
  });
  ref.search.addEventListener("input", renderWordList);
  ref.cat.addEventListener("change", () => setCategory(ref.cat.value));
  ref.search.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      const first = lesson.visible.find((w) => w.clips.length);
      if (first) selectWord(first.gloss);
      ref.search.blur();
    } else if (e.key === "Escape") {
      ref.search.value = "";
      renderWordList();
      ref.search.blur();
    }
  });
  ref.lang.addEventListener("click", (e) => {
    const b = e.target.closest("button[data-lang]");
    if (b) setLang(b.dataset.lang);
  });
  setLang(state.lang);
  ref.prev.addEventListener("click", () => stepWord(-1));
  ref.next.addEventListener("click", () => stepWord(1));
  ref.replay.addEventListener("click", replay);
  ref.speed.addEventListener("click", (e) => {
    const b = e.target.closest("button[data-rate]");
    if (!b) return;
    lesson.rate = parseFloat(b.dataset.rate);
    ref.video.playbackRate = lesson.rate;
    for (const x of ref.speed.children) x.classList.toggle("active", x === b);
  });
  ref.mirror.checked = localStorage.getItem(MIRROR_KEY) !== "0";
  ref.video.classList.toggle("mirrored", ref.mirror.checked);
  ref.mirror.addEventListener("change", () => {
    ref.video.classList.toggle("mirrored", ref.mirror.checked);
    localStorage.setItem(MIRROR_KEY, ref.mirror.checked ? "1" : "0");
  });

  // ---------- events ----------
  el.start.addEventListener("click", () => (state.running ? stop() : start()));
  el.gate.checked = localStorage.getItem("tsl-demo:gate") !== "0";
  el.gate.addEventListener("change", () => {
    localStorage.setItem("tsl-demo:gate", el.gate.checked ? "1" : "0");
    state.engine?.setGate(el.gate.checked);
  });
  el.showSkel.checked = localStorage.getItem("tsl-demo:skeleton") !== "0";
  el.showSkel.addEventListener("change", () => {
    localStorage.setItem("tsl-demo:skeleton", el.showSkel.checked ? "1" : "0");
    drawSkeleton();
  });

  document.addEventListener("keydown", (e) => {
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === " ") { e.preventDefault(); el.start.click(); }
    else if (e.key === "ArrowRight" || e.key === "ArrowDown") { e.preventDefault(); stepWord(1); }
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") { e.preventDefault(); stepWord(-1); }
    else if (e.key === "r" || e.key === "R") replay();
    else if (e.key === "l" || e.key === "L") setLang(state.lang === "th" ? "en" : "th");
    else if (e.key === "/") { e.preventDefault(); ref.search.focus(); }
  });

  // start downloading MediaPipe and the model right away, so Start is quick
  engineReady().catch(() => {});
  loadVocab().catch((err) => setRefOverlay("Couldn't load the word list: " + err.message));
})();
