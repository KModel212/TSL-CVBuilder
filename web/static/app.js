(() => {
  "use strict";

  const CAPTURE_FPS = 15;
  const CAPTURE_MAX_WIDTH = 480; // whole frame, aspect kept: MediaPipe needs the full upper body
  const JPEG_QUALITY = 0.75;
  const HISTORY_MAX = 30;
  const STORAGE_KEY = "tsl-demo:model";

  const $ = (id) => document.getElementById(id);
  const el = {
    select: $("model-select"), start: $("start-btn"), video: $("video"), overlay: $("video-overlay"),
    canvas: $("capture"), top1Card: document.querySelector(".top1"), top1: $("top1-gloss"),
    top1Prob: $("top1-prob"), topk: $("topk"), history: $("history"), clear: $("clear-btn"),
    thr: $("thr"), thrOut: $("thr-out"), stable: $("stable"), stableOut: $("stable-out"),
    latBody: $("latency-body"), conn: $("st-conn"), model: $("st-model"), fps: $("st-fps"),
    mp: $("st-mp"), lat: $("st-lat"), buf: $("st-buf"), msg: $("st-msg"),
    detPose: $("det-pose"), detLeft: $("det-left"), detRight: $("det-right"),
    signState: $("sign-state"), gate: $("gate"), top1Label: $("top1-label"),
    skel: $("skeleton"), showSkel: $("show-skel"),
  };
  const ctx = el.canvas.getContext("2d");
  const skelCtx = el.skel.getContext("2d");

  const state = {
    models: [],
    modelId: null,       // model the server is currently using
    running: false,
    stream: null,
    ws: null,
    reconnectTimer: null,
    captureTimer: null,
    inFlight: false,
    sentThisSecond: 0,
    streak: { gloss: null, count: 0, committed: false },
    latency: {},         // modelId -> { model, mp, n }
    mediapipe: true,
    lang: localStorage.getItem("tsl-demo:lang") === "en" ? "en" : "th",
    thai: {},            // dataset gloss -> Thai name (display only; the model uses the gloss)
    signing: false,      // server says the user is signing (web/activity.py)
    signCommitted: false, // this sign already added a word to the history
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
  const modelName = (id) => state.models.find((m) => m.id === id)?.name ?? id ?? "—";
  const INPUT_LABEL = { keypoints: "keypoints", rgb: "RGB crop" };
  const modelInfo = (m) => `${m.name} · ${INPUT_LABEL[m.input] ?? m.input} · ${m.frames} frames`;

  function setMsg(text, kind = "") {
    el.msg.textContent = text;
    el.msg.className = "msg " + kind;
  }

  function setConn(ok, text) {
    el.conn.textContent = text;
    el.conn.className = ok ? "conn-ok" : "conn-bad";
  }

  // ---------- models ----------
  async function loadModels() {
    const res = await fetch("/api/models");
    const data = await res.json();
    state.models = data.models;
    state.mediapipe = data.mediapipe;
    el.select.innerHTML = "";
    data.models.forEach((m, i) => {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = `${i + 1}. ${m.name}`;
      opt.title = modelInfo(m);
      el.select.appendChild(opt);
    });
    if (!data.mediapipe) {
      setMsg("MediaPipe isn't installed: keypoints will be all zeros (pip install -e \".[web]\")", "warn");
    }
    const saved = localStorage.getItem(STORAGE_KEY);
    const initial = data.models.some((m) => m.id === saved) ? saved : data.default;
    el.select.value = initial;
    el.select.disabled = false;
    renderLatency();
  }

  function selectModel(id) {
    if (!state.models.some((m) => m.id === id)) return;
    el.select.value = id;
    localStorage.setItem(STORAGE_KEY, id);
    resetStreak();
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify({ type: "set_model", id }));
    }
  }

  // ---------- websocket ----------
  function connect() {
    clearTimeout(state.reconnectTimer);
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const url = `${proto}://${location.host}/ws/predict?model=${encodeURIComponent(el.select.value)}`;
    const ws = new WebSocket(url);
    ws.binaryType = "arraybuffer";
    state.ws = ws;
    setConn(false, "connecting…");

    ws.onopen = () => {
      setConn(true, "connected");
      ws.send(JSON.stringify({ type: "set_gate", on: el.gate.checked }));
    };
    ws.onmessage = (ev) => handleMessage(JSON.parse(ev.data));
    ws.onclose = () => {
      setConn(false, "disconnected");
      state.inFlight = false;
      if (state.running && state.ws === ws) {
        setMsg("Connection lost, reconnecting…", "warn");
        state.reconnectTimer = setTimeout(connect, 1500);
      }
    };
  }

  function disconnect() {
    clearTimeout(state.reconnectTimer);
    if (state.ws) {
      const ws = state.ws;
      state.ws = null;
      ws.close();
    }
    setConn(false, "disconnected");
  }

  function handleMessage(msg) {
    switch (msg.type) {
      case "loading":
        el.model.textContent = `${modelName(msg.model_id)} (loading…)`;
        setMsg(`Loading ${modelName(msg.model_id)}…`);
        break;
      case "model_changed":
        state.modelId = msg.model.id;
        el.model.textContent = msg.model.name;
        el.select.value = msg.model.id;
        setMsg(`Using ${modelInfo(msg.model)}`);
        clearPrediction();
        renderLatency();
        break;
      case "error":
        setMsg(msg.message, "err");
        if (msg.model_id) {
          el.select.value = msg.model_id;
          el.model.textContent = modelName(msg.model_id);
        }
        break;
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
        if (msg.model_id !== el.select.value) return; // ignore results that arrive after a model switch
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
    setMsg("");
    connect();
    state.captureTimer = setInterval(captureFrame, 1000 / CAPTURE_FPS);
  }

  function stop() {
    state.running = false;
    clearInterval(state.captureTimer);
    disconnect();
    state.stream?.getTracks().forEach((t) => t.stop());
    state.stream = null;
    el.video.srcObject = null;
    el.overlay.hidden = false;
    el.overlay.textContent = "Press Start to open the camera";
    el.start.textContent = "Start";
    el.start.classList.remove("running");
    setSignState(null);
    state.signing = false;
    el.top1Card.classList.add("stale");
    clearSkeleton();
  }

  function captureFrame() {
    const ws = state.ws;
    if (!ws || ws.readyState !== WebSocket.OPEN || state.inFlight) return;
    if (ws.bufferedAmount > 256 * 1024) return; // network is slow, skip this frame
    const v = el.video;
    if (!v.videoWidth) return;

    // Whole frame, NOT mirrored (the <video> is only mirrored with CSS), so MediaPipe's
    // left hand stays the signer's left hand, as in the dataset.
    const scale = Math.min(1, CAPTURE_MAX_WIDTH / v.videoWidth);
    el.canvas.width = Math.round(v.videoWidth * scale);
    el.canvas.height = Math.round(v.videoHeight * scale);
    ctx.drawImage(v, 0, 0, el.canvas.width, el.canvas.height);

    state.inFlight = true;
    el.canvas.toBlob((blob) => {
      state.inFlight = false;
      if (!blob || ws.readyState !== WebSocket.OPEN) return;
      blob.arrayBuffer().then((buf) => {
        ws.send(buf);
        state.sentThisSecond++;
      });
    }, "image/jpeg", JPEG_QUALITY);
  }

  setInterval(() => {
    el.fps.textContent = state.sentThisSecond;
    state.sentThisSecond = 0;
  }, 1000);

  // ---------- skeleton overlay ----------
  // Landmarks come from the server's MediaPipe (the same ones the models get), so they lag the
  // video by about one round trip. The canvas is mirrored with CSS, like the <video>.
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
    resetStreak();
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
    const signing = gated ? !!msg.signing : true;
    if (signing && !state.signing) { resetStreak(); state.signCommitted = false; } // a new sign
    state.signing = signing;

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
    const l = (state.latency[msg.model_id] ??= { model: 0, mp: 0, mpN: 0, n: 0 });
    l.model += msg.model_ms;
    l.n += 1;
    if (msg.mediapipe_ms != null) { l.mp += msg.mediapipe_ms; l.mpN += 1; }
    renderLatency();

    updateHistory(best, msg.model_id);
    // the last prediction of a sign sees the whole sign: use it if the streak never settled
    if (msg.final && !state.signCommitted && best.prob >= parseFloat(el.thr.value)) {
      addHistory(best.gloss, msg.model_id);
    }
  }

  function resetStreak() {
    state.streak = { gloss: null, count: 0, committed: false };
  }

  function updateHistory(best, modelId) {
    const thr = parseFloat(el.thr.value);
    const need = parseInt(el.stable.value, 10);
    const s = state.streak;
    if (best.prob < thr) { resetStreak(); return; }
    if (best.gloss === s.gloss) s.count++;
    else { s.gloss = best.gloss; s.count = 1; s.committed = false; }

    if (!s.committed && s.count >= need) {
      s.committed = true;
      addHistory(best.gloss, modelId);
    }
  }

  function addHistory(gloss, modelId) {
    state.signCommitted = true;
    const li = document.createElement("li");
    const word = document.createElement("span");
    setGlossText(word, gloss);
    li.appendChild(word);
    const tag = document.createElement("small");
    tag.textContent = modelName(modelId);
    li.appendChild(tag);
    el.history.prepend(li);
    while (el.history.children.length > HISTORY_MAX) el.history.lastChild.remove();
  }

  function renderLatency() {
    el.latBody.innerHTML = "";
    for (const m of state.models) {
      const l = state.latency[m.id];
      const tr = document.createElement("tr");
      if (m.id === state.modelId) tr.className = "active";
      const cells = [
        m.name,
        INPUT_LABEL[m.input] ?? m.input,
        l ? (l.model / l.n).toFixed(1) : "—",
        l && l.mpN ? (l.mp / l.mpN).toFixed(1) : "—",
        l ? l.n : 0,
      ];
      for (const c of cells) {
        const td = document.createElement("td");
        td.textContent = c;
        tr.appendChild(td);
      }
      el.latBody.appendChild(tr);
    }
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
    const res = await fetch("/api/vocab");
    const data = await res.json();
    lesson.words = data.words;
    lesson.categories = data.categories;
    for (const w of data.words) state.thai[w.gloss] = w.th;
    sortWords();
    if (lesson.category !== "all" && !lesson.categories.some((c) => c.id === lesson.category)) lesson.category = "all";
    renderCategories();
    if (!data.videos_dir_found) {
      lesson.problem = "Dataset videos not found: set TSL_VIDEOS_DIR in .env (or put them in ./TSL-ONE-S)";
    } else if (!data.ffmpeg) {
      lesson.problem = "ffmpeg not found: install it (brew install ffmpeg) or set TSL_FFMPEG to play the examples";
    }
    if (lesson.problem) setRefOverlay(lesson.problem);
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
        li.title = "No example video found on this machine";
      } else {
        const n = document.createElement("small");
        n.textContent = w.clips.length;
        n.title = `${w.clips.length} example clip${w.clips.length > 1 ? "s" : ""} (train split)`;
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
    ref.video.src = `/api/reference/${encodeURIComponent(w.clips[lesson.example])}`;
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
  ref.video.addEventListener("error", async () => {
    if (!ref.video.src) return;
    let detail = "Couldn't play this clip";
    try {
      const res = await fetch(ref.video.src);
      if (!res.ok) detail = (await res.json()).detail ?? detail;
    } catch { /* keep the generic message */ }
    setRefOverlay(detail);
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
  el.select.addEventListener("change", () => selectModel(el.select.value));
  el.gate.checked = localStorage.getItem("tsl-demo:gate") !== "0";
  el.gate.addEventListener("change", () => {
    localStorage.setItem("tsl-demo:gate", el.gate.checked ? "1" : "0");
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify({ type: "set_gate", on: el.gate.checked }));
    }
  });
  el.showSkel.checked = localStorage.getItem("tsl-demo:skeleton") !== "0";
  el.showSkel.addEventListener("change", () => {
    localStorage.setItem("tsl-demo:skeleton", el.showSkel.checked ? "1" : "0");
    drawSkeleton();
  });
  el.clear.addEventListener("click", () => { el.history.innerHTML = ""; resetStreak(); });
  el.thr.addEventListener("input", () => (el.thrOut.textContent = parseFloat(el.thr.value).toFixed(2)));
  el.stable.addEventListener("input", () => (el.stableOut.textContent = el.stable.value));

  document.addEventListener("keydown", (e) => {
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const n = parseInt(e.key, 10);
    if (n >= 1 && n <= state.models.length) selectModel(state.models[n - 1].id);
    else if (e.key === " ") { e.preventDefault(); el.start.click(); }
    else if (e.key === "ArrowRight" || e.key === "ArrowDown") { e.preventDefault(); stepWord(1); }
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") { e.preventDefault(); stepWord(-1); }
    else if (e.key === "r" || e.key === "R") replay();
    else if (e.key === "l" || e.key === "L") setLang(state.lang === "th" ? "en" : "th");
    else if (e.key === "/") { e.preventDefault(); ref.search.focus(); }
  });

  loadModels().catch((err) => setMsg("Couldn't load the model list: " + err.message, "err"));
  loadVocab().catch((err) => setRefOverlay("Couldn't load the word list: " + err.message));
})();
