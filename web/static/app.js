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
  };
  const ctx = el.canvas.getContext("2d");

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
  };

  // ---------- helpers ----------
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

    ws.onopen = () => setConn(true, "connected");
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
      case "prediction":
        if (msg.model_id !== el.select.value) return; // ignore results that arrive after a model switch
        renderPrediction(msg);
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
    el.top1Card.classList.add("stale");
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

  // ---------- rendering ----------
  function clearPrediction() {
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

  function renderPrediction(msg) {
    const [best] = msg.top;
    el.top1Card.classList.remove("stale");
    el.top1.textContent = best.gloss;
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
      text.textContent = gloss;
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
    setDet(el.detPose, msg.detected.pose);
    setDet(el.detLeft, msg.detected.left);
    setDet(el.detRight, msg.detected.right);
    if (msg.mediapipe_error) setMsg(msg.mediapipe_error, "err");

    const l = (state.latency[msg.model_id] ??= { model: 0, mp: 0, mpN: 0, n: 0 });
    l.model += msg.model_ms;
    l.n += 1;
    if (msg.mediapipe_ms != null) { l.mp += msg.mediapipe_ms; l.mpN += 1; }
    renderLatency();

    updateHistory(best, msg.model_id);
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
      const li = document.createElement("li");
      li.textContent = best.gloss;
      const tag = document.createElement("small");
      tag.textContent = modelName(modelId);
      li.appendChild(tag);
      el.history.prepend(li);
      while (el.history.children.length > HISTORY_MAX) el.history.lastChild.remove();
    }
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

  // ---------- events ----------
  el.start.addEventListener("click", () => (state.running ? stop() : start()));
  el.select.addEventListener("change", () => selectModel(el.select.value));
  el.clear.addEventListener("click", () => { el.history.innerHTML = ""; resetStreak(); });
  el.thr.addEventListener("input", () => (el.thrOut.textContent = parseFloat(el.thr.value).toFixed(2)));
  el.stable.addEventListener("input", () => (el.stableOut.textContent = el.stable.value));

  document.addEventListener("keydown", (e) => {
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
    const n = parseInt(e.key, 10);
    if (n >= 1 && n <= state.models.length) selectModel(state.models[n - 1].id);
    else if (e.key === " ") { e.preventDefault(); el.start.click(); }
  });

  loadModels().catch((err) => setMsg("Couldn't load the model list: " + err.message, "err"));
})();
