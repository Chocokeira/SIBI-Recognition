// Live SIBI alphabet recognition in the browser.
// MediaPipe Hand Landmarker (WASM) finds the hand, preprocess.js builds the same ROI as
// the Python code, the CNN runs with TensorFlow.js. Camera frames never leave the device.
import { extractHandROI, mirrorBox, TemporalSmoother, decide } from "./preprocess.js";
import { initBackend, loadSibiModel } from "./model.js";

const MP_VERSION = "0.10.21";
const MP_BUNDLE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}/vision_bundle.mjs`;
const MP_WASM = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}/wasm`;
const PATHS = {
  config: "assets/model_config.json",
  classes: "assets/classes_letters.json",
  handTask: "assets/hand_landmarker.task",
  model: "model/model.json",
};
const COLORS = { teal: "#0F766E", amber: "#F2A541", rust: "#C2410C" };

const $ = (id) => document.getElementById(id);
const ui = {
  start: $("btnStart"), stop: $("btnStop"), video: $("video"), overlay: $("overlay"),
  stage: $("stage"), placeholder: $("placeholder"), loadState: $("loadState"), message: $("message"),
  status: $("statusBadge"), letter: $("letter"), sub: $("subtext"), conf: $("confidence"),
  bars: $("bars"), fps: $("fps"), roi: $("roiCanvas"), backend: $("backendInfo"),
  chipThreshold: $("chipThreshold"), chipClasses: $("chipClasses"),
};

const state = {
  config: null, classes: null, net: null, landmarker: null,
  stream: null, running: false, loopHandle: null, busy: false,
  smoother: null, lastTs: -1, fps: 0, lastFrameTime: 0,
  grab: document.createElement("canvas"),
};
const grabCtx = state.grab.getContext("2d", { willReadFrequently: true });

// ------------------------------------------------------------------ UI helpers
function setMessage(text, kind = "info") {
  ui.message.textContent = text || "";
  ui.message.className = `message ${text ? kind : "hidden"}`;
}
function setLoad(text, kind = "loading") {
  ui.loadState.textContent = text;
  ui.loadState.className = `pill pill-${kind}`;
}
function setStatus(text, kind) {
  ui.status.textContent = text;
  ui.status.className = `badge badge-${kind}`;
}
function showResult({ letter = "–", sub = "", confidence = null, topK = [], kind = "idle" }) {
  ui.letter.textContent = letter;
  ui.letter.className = `letter letter-${kind}`;
  ui.sub.textContent = sub;
  ui.conf.textContent = confidence === null ? "–" : `${(confidence * 100).toFixed(1)}%`;
  ui.bars.innerHTML = topK.map(([l, p], i) => `
    <div class="bar-row"><div class="bar-label">${l}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${(p * 100).toFixed(1)}%;background:${
        i === 0 ? (kind === "ok" ? COLORS.teal : COLORS.amber) : "#94A3B8"}"></div></div>
      <div class="bar-val">${(p * 100).toFixed(1)}%</div></div>`).join("");
}
function clearOverlay() {
  const ctx = ui.overlay.getContext("2d");
  ctx.clearRect(0, 0, ui.overlay.width, ui.overlay.height);
}
function drawROI(roi, size) {
  const ctx = ui.roi.getContext("2d");
  const img = ctx.createImageData(size, size);
  for (let i = 0, j = 0; i < roi.length; i += 3, j += 4) {
    img.data[j] = roi[i]; img.data[j + 1] = roi[i + 1]; img.data[j + 2] = roi[i + 2]; img.data[j + 3] = 255;
  }
  ui.roi.width = size; ui.roi.height = size;
  ctx.putImageData(img, 0, 0);
}
function drawBox(box, label, color) {
  const ctx = ui.overlay.getContext("2d");
  const W = ui.overlay.width, H = ui.overlay.height;
  clearOverlay();
  let [x1, y1, x2, y2] = state.config.camera.mirror_display ? mirrorBox(box, W) : box;
  x1 = Math.max(0, x1); y1 = Math.max(0, y1); x2 = Math.min(W - 1, x2); y2 = Math.min(H - 1, y2);
  const lw = Math.max(2, Math.round(Math.min(W, H) / 200));
  ctx.lineWidth = lw; ctx.strokeStyle = color;
  ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
  if (label) {
    const fs = Math.max(16, Math.round(Math.min(W, H) / 22));
    ctx.font = `700 ${fs}px system-ui, sans-serif`;
    const tw = ctx.measureText(label).width;
    const ty = y1 - fs - 10 > 0 ? y1 - fs - 10 : y2 + 6;
    ctx.fillStyle = color; ctx.fillRect(x1, ty, tw + 16, fs + 10);
    ctx.fillStyle = "#fff"; ctx.fillText(label, x1 + 8, ty + fs);
  }
}

// ------------------------------------------------------------------ loading
async function fetchJSON(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`Cannot load ${path} (${r.status})`);
  return r.json();
}

async function createLandmarker(vision, HandLandmarker, delegate) {
  const hd = state.config.hand_detection;
  return HandLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: new URL(PATHS.handTask, document.baseURI).href, delegate },
    runningMode: "VIDEO",
    numHands: Number(hd.num_hands),
    minHandDetectionConfidence: Number(hd.min_hand_detection_confidence),
    minHandPresenceConfidence: Number(hd.min_hand_presence_confidence),
    minTrackingConfidence: Number(hd.min_tracking_confidence),
  });
}

async function loadEverything() {
  try {
    setLoad("Loading configuration…");
    [state.config, state.classes] = await Promise.all([fetchJSON(PATHS.config), fetchJSON(PATHS.classes)]);
    if (state.classes.length !== Number(state.config.num_classes)) {
      throw new Error(`classes_letters.json has ${state.classes.length} classes, config says ${state.config.num_classes}`);
    }
    if (state.config.camera && state.config.camera.flip_model_input) {
      throw new Error("flip_model_input = true is not supported by this page");
    }
    ui.chipThreshold.textContent = Number(state.config.confidence_threshold).toFixed(2);
    ui.chipClasses.textContent = state.classes.length;
    state.smoother = new TemporalSmoother(Number(state.config.smoothing.buffer_size));

    setLoad("Loading hand detector…");
    const { FilesetResolver, HandLandmarker } = await import(MP_BUNDLE);
    const vision = await FilesetResolver.forVisionTasks(MP_WASM);
    try {
      state.landmarker = await createLandmarker(vision, HandLandmarker, "GPU");
    } catch (gpuErr) {
      console.warn("MediaPipe GPU delegate failed, falling back to CPU", gpuErr);
      state.landmarker = await createLandmarker(vision, HandLandmarker, "CPU");
    }

    setLoad("Loading CNN model…");
    const backend = await initBackend();
    state.net = await loadSibiModel(PATHS.model, Number(state.config.img_size), state.classes.length);
    ui.backend.textContent = `TF.js ${tf.version.tfjs} · ${backend} · ${state.net.format}`;

    setLoad("Ready", "ok");
    ui.start.disabled = false;
    setMessage("");
  } catch (err) {
    console.error(err);
    setLoad("Load failed", "error");
    setMessage(`Could not load the recognizer: ${err.message}`, "error");
  }
}

// ------------------------------------------------------------------ camera
function cameraErrorMessage(err) {
  switch (err && err.name) {
    case "NotAllowedError":
    case "SecurityError":
      return "Camera permission was denied. Allow camera access in the browser's site settings and press Start Camera again.";
    case "NotFoundError":
    case "OverconstrainedError":
      return "No camera was found on this device.";
    case "NotReadableError":
    case "AbortError":
      return "The camera is being used by another application (Zoom, Teams, another tab). Close it and try again.";
    default:
      return `Camera could not be started: ${err ? err.message : "unknown error"}`;
  }
}

async function startCamera() {
  if (state.running) return;
  if (!window.isSecureContext) {
    setMessage("The camera only works on HTTPS or http://localhost.", "error");
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setMessage("This browser does not support camera access.", "error");
    return;
  }
  ui.start.disabled = true;
  setMessage("Waiting for camera permission…", "info");
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    });
  } catch (err) {
    ui.start.disabled = false;
    setMessage(cameraErrorMessage(err), "error");
    return;
  }
  const track = state.stream.getVideoTracks()[0];
  track.addEventListener("ended", () => { stopCamera(); setMessage("The camera was disconnected.", "error"); });

  ui.video.srcObject = state.stream;
  await ui.video.play();
  const W = ui.video.videoWidth, H = ui.video.videoHeight;
  ui.overlay.width = W; ui.overlay.height = H;
  state.grab.width = W; state.grab.height = H;
  ui.stage.style.aspectRatio = `${W} / ${H}`;
  ui.video.classList.toggle("mirrored", Boolean(state.config.camera.mirror_display));
  ui.placeholder.hidden = true;

  state.smoother.reset();
  state.running = true;
  state.fps = 0; state.lastFrameTime = performance.now();
  ui.stop.disabled = false;
  setMessage("");
  setStatus("Starting…", "idle");
  scheduleNext();
}

function stopCamera() {
  state.running = false;
  if (state.loopHandle !== null) {
    if (ui.video.cancelVideoFrameCallback && state.useVFC) ui.video.cancelVideoFrameCallback(state.loopHandle);
    else cancelAnimationFrame(state.loopHandle);
    state.loopHandle = null;
  }
  if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
  state.stream = null;
  ui.video.pause();
  ui.video.srcObject = null;
  ui.placeholder.hidden = false;
  if (state.smoother) state.smoother.reset();
  clearOverlay();
  ui.fps.textContent = "–";
  setStatus("Camera off", "idle");
  showResult({ sub: "Press Start Camera to begin." });
  ui.stop.disabled = true;
  ui.start.disabled = !(state.net && state.landmarker);
}

function scheduleNext() {
  if (!state.running) return;
  state.useVFC = typeof ui.video.requestVideoFrameCallback === "function";
  state.loopHandle = state.useVFC
    ? ui.video.requestVideoFrameCallback(() => processFrame())
    : requestAnimationFrame(() => processFrame());
}

// ------------------------------------------------------------------ per-frame pipeline
async function processFrame() {
  if (!state.running || state.busy) return;
  state.busy = true;                                  // never let two frames overlap
  try {
    const W = state.grab.width, H = state.grab.height;
    grabCtx.drawImage(ui.video, 0, 0, W, H);           // unmirrored frame = model input
    const frame = grabCtx.getImageData(0, 0, W, H);

    let ts = Math.round(performance.now());            // strictly increasing timestamps
    if (ts <= state.lastTs) ts = state.lastTs + 1;
    state.lastTs = ts;
    const det = state.landmarker.detectForVideo(state.grab, ts);
    const hands = (det.landmarks || []).map((lm) => lm.map((p) => ({ x: p.x, y: p.y })));

    const res = extractHandROI(frame.data, W, H, hands, state.config);
    if (res.status !== "hand") {
      state.smoother.reset();                          // hand lost -> fresh buffer
      clearOverlay();
      setStatus("No Hand Detected", "bad");
      showResult({ letter: "–", sub: "No Hand Detected", kind: "idle" });
    } else {
      drawROI(res.roi, Number(state.config.img_size));
      const probs = await state.net.predict(res.roi);
      if (!state.running) return;                      // stopped while predicting
      const smoothed = state.smoother.update(probs);
      if (!state.smoother.isFull) {
        const n = state.smoother.buffer.length, max = state.smoother.size;
        drawBox(res.box, `Analyzing… ${n}/${max}`, COLORS.amber);
        setStatus("Hand Detected", "warn");
        showResult({ letter: "…", sub: `Analyzing ${n}/${max} frames`, kind: "idle" });
      } else {
        const d = decide(smoothed, state.classes, Number(state.config.confidence_threshold));
        if (d.accepted) {
          drawBox(res.box, `${d.label}  ${(d.confidence * 100).toFixed(0)}%`, COLORS.teal);
          setStatus("Hand Detected", "ok");
          showResult({ letter: d.label, sub: "Recognized", confidence: d.confidence, topK: d.topK, kind: "ok" });
        } else {
          drawBox(res.box, `Unrecognized Gesture (${(d.confidence * 100).toFixed(0)}%)`, COLORS.rust);
          setStatus("Low Confidence", "warn");
          showResult({ letter: "?", sub: `Unrecognized Gesture · best guess ${d.bestLabel}`,
                       confidence: d.confidence, topK: d.topK, kind: "low" });
        }
      }
    }
    const now = performance.now();
    state.fps = 0.9 * state.fps + 0.1 * (1000 / Math.max(now - state.lastFrameTime, 1));
    state.lastFrameTime = now;
    ui.fps.textContent = state.fps.toFixed(1);
  } catch (err) {
    console.error(err);
    setMessage(`Recognition error: ${err.message}`, "error");
    stopCamera();
    return;
  } finally {
    state.busy = false;
  }
  scheduleNext();
}

// ------------------------------------------------------------------ wiring
ui.start.addEventListener("click", startCamera);
ui.stop.addEventListener("click", stopCamera);
window.addEventListener("pagehide", stopCamera);
document.addEventListener("visibilitychange", () => { if (document.hidden && state.running) stopCamera(); });
showResult({ sub: "Press Start Camera to begin." });
loadEverything();
