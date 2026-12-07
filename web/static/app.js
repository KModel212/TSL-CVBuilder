(() => {
  "use strict";

  const CAPTURE_FPS = 15;
  const CAPTURE_SIZE = 224;
  const JPEG_QUALITY = 0.7;
  const HISTORY_MAX = 30;
  const STORAGE_KEY = "tsl-demo:model";

  const $ = (id) => document.getElementById(id);
  const el = {
    select: $("model-select"), start: $("start-btn"), video: $("video"), overlay: $("video-overlay"),
    canvas: $("capture"), top1Card: document.querySelector(".top1"), top1: $("top1-gloss"),
    top1Prob: $("top1-prob"), topk: $("topk"), history: $("history"), clear: $("clear-btn"),
    thr: $("thr"), thrOut: $("thr-out"), stable: $("stable"), stableOut: $("stable-out"),
    latBody: $("latency-body"), conn: $("st-conn"), model: $("st-model"), fps: $("st-fps"),
    lat: $("st-lat"), buf: $("st-buf"), msg: $("st-msg"),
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
    latency: {},         // modelId -> { sum, n }
  };

  // ---------- helpers ----------
  const modelName = (id) => state.models.find((m) => m.id === id)?.name ?? id ?? "—";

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
    el.select.innerHTML = "";
    data.models.forEach((m, i) => {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = `${i + 1}. ${m.name}`;
      el.select.appendChild(opt);
    });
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
        state.modelId = msg.model_id;
        el.model.textContent = modelName(msg.model_id);
        el.select.value = msg.model_id;
        setMsg(`Using ${modelName(msg.model_id)} (clip ${msg.clip_len} frames)`);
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

    // centre-crop to a square, then resize to CAPTURE_SIZE
    const side = Math.min(v.videoWidth, v.videoHeight);
    const sx = (v.videoWidth - side) / 2;
    const sy = (v.videoHeight - side) / 2;
    el.canvas.width = CAPTURE_SIZE;
    el.canvas.height = CAPTURE_SIZE;
    ctx.drawImage(v, sx, sy, side, side, 0, 0, CAPTURE_SIZE, CAPTURE_SIZE);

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
    resetStreak();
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

    el.lat.textContent = `${msg.latency_ms.toFixed(0)} ms`;
    el.buf.textContent = msg.frames_buffered;

    const l = (state.latency[msg.model_id] ??= { sum: 0, n: 0 });
    l.sum += msg.latency_ms;
    l.n += 1;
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
      const cells = [m.name, l ? (l.sum / l.n).toFixed(1) : "—", l ? l.n : 0];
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
