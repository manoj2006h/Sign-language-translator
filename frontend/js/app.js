import {
  DEFAULT_SETTINGS,
  SIGNS,
  STORAGE_KEY,
  SMOOTHING_WINDOW,
  CLASSIFY_INTERVAL_MS,
  DETECT_INTERVAL_MS,
  HAND_CONNECTIONS,
  FINGERTIPS,
  MAX_MESSAGE_WORDS,
} from "./config.js";
import { SignClassifier } from "./classifier.js";
import { HandTracker, boundingBoxFromLandmarks } from "./hand-tracker.js";

/* ============================================================
   DOM
   ============================================================ */
const $ = (id) => document.getElementById(id);

const refs = {
  video: $("video"),
  stage: $("stage"),
  canvas: $("stageCanvas"),
  overlay: $("stageOverlay"),
  loaderDetail: $("loaderDetail"),
  loadingFill: $("loadingFill"),
  startBtn: $("startBtn"),
  uploadAltBtn: $("uploadAltBtn"),
  retryBtn: $("retryBtn"),
  errorUploadBtn: $("errorUploadBtn"),
  resumeBtn: $("resumeBtn"),
  errorTitle: $("errorTitle"),
  errorText: $("errorText"),

  statusModels: $("statusModels"),
  statusCamera: $("statusCamera"),
  statusHand: $("statusHand"),
  fpsPill: $("fpsPill"),

  cameraToggleBtn: $("cameraToggleBtn"),
  pauseBtn: $("pauseBtn"),
  mirrorBtn: $("mirrorBtn"),
  uploadBtn: $("uploadBtn"),
  fullscreenBtn: $("fullscreenBtn"),

  modeBadge: $("modeBadge"),
  modeBadgeText: $("modeBadgeText"),
  sourceLabel: $("sourceLabel"),

  predictionCard: $("predictionCard"),
  predictionEmoji: $("predictionEmoji"),
  predictionEyebrow: $("predictionEyebrow"),
  predictionLabel: $("predictionLabel"),
  predictionSub: $("predictionSub"),
  confidenceValue: $("confidenceValue"),
  ringFg: $("ringFg"),
  probList: $("probList"),
  stabilityLabel: $("stabilityLabel"),
  stabilityPct: $("stabilityPct"),
  stabilityFill: $("stabilityFill"),
  stabilityTrack: $("stabilityTrack"),
  addCurrentBtn: $("addCurrentBtn"),
  liveChip: $("liveChip"),
  liveChipText: $("liveChipText"),
  statFrames: $("statFrames"),
  statSigns: $("statSigns"),

  messageCard: $("messageCard"),
  messageBox: $("messageBox"),
  messageEmpty: $("messageEmpty"),
  messageChips: $("messageChips"),
  wordCount: $("wordCount"),
  undoBtn: $("undoBtn"),
  clearBtn: $("clearBtn"),
  copyBtn: $("copyBtn"),
  speakBtn: $("speakBtn"),
  autoAddToggle: $("autoAddToggle"),

  settingsCard: $("settingsCard"),
  cameraSelect: $("cameraSelect"),
  thresholdRange: $("thresholdRange"),
  thresholdValue: $("thresholdValue"),
  holdRange: $("holdRange"),
  holdValue: $("holdValue"),
  mirrorToggle: $("mirrorToggle"),
  landmarksToggle: $("landmarksToggle"),
  resetSettingsBtn: $("resetSettingsBtn"),

  signGrid: $("signGrid"),
  samplesUploadBtn: $("samplesUploadBtn"),

  helpBtn: $("helpBtn"),
  footerHelpBtn: $("footerHelpBtn"),
  helpDialog: $("helpDialog"),

  fileInput: $("fileInput"),
  toast: $("toast"),
};

const stageCtx = refs.canvas.getContext("2d");
const RING_CIRCUMFERENCE = 2 * Math.PI * 42;

const probRows = [];
const sampleButtons = [];

/* ============================================================
   State
   ============================================================ */
const state = {
  tracker: null,
  classifier: null,
  modelsReady: false,
  modelError: false,

  stream: null,
  cameraLive: false,
  paused: false,
  mode: "idle", // idle | camera | photo
  cameraToken: 0,
  raf: 0,
  photoTitle: "",

  settings: loadSettings(),

  rawHistory: [],
  probabilities: new Array(SIGNS.length).fill(0),
  topIndex: -1,
  topConfidence: 0,

  handVisible: false,
  handBox: null,
  lastLandmarks: null,
  lastHandSeen: 0,
  classifying: false,

  stableIndex: -1,
  stableSince: 0,
  stability: 0,
  committedForHold: false,

  lastDetectAt: 0,
  lastClassifyAt: 0,
  lastStabilityPaint: 0,
  lastStatsPaint: 0,
  lastFpsTime: 0,
  lastFpsPaint: 0,
  fps: 0,
  detectCount: 0,

  words: [],
  sessionSigns: 0,
  toastTimer: 0,
};

/* ============================================================
   Settings
   ============================================================ */
function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function loadSettings() {
  const settings = { ...DEFAULT_SETTINGS };
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
    for (const key of Object.keys(DEFAULT_SETTINGS)) {
      if (typeof saved[key] === typeof DEFAULT_SETTINGS[key]) settings[key] = saved[key];
    }
  } catch {
    /* localStorage can be unavailable in private mode */
  }
  settings.confidenceThreshold = clamp(Number(settings.confidenceThreshold) || 0.65, 0.4, 0.95);
  settings.holdMs = clamp(Number(settings.holdMs) || 700, 300, 1600);
  settings.mirror = Boolean(settings.mirror);
  settings.showLandmarks = Boolean(settings.showLandmarks);
  settings.autoAdd = Boolean(settings.autoAdd);
  settings.deviceId = typeof settings.deviceId === "string" ? settings.deviceId : "";
  return settings;
}

function saveSettings() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state.settings));
  } catch {
    /* ignore storage failures */
  }
}

/* ============================================================
   UI helpers
   ============================================================ */
function setStatus(element, stateName, text) {
  element.dataset.state = stateName;
  const label = element.querySelector(".status-text");
  if (label) label.textContent = text;
}

function setLiveChip(stateName, text) {
  refs.liveChip.dataset.state = stateName;
  refs.liveChipText.textContent = text;
}

function setOverlay(view) {
  refs.overlay.dataset.view = view;
  refs.overlay.hidden = view === "none";
  refs.overlay.querySelectorAll("[data-panel]").forEach((panel) => {
    panel.hidden = panel.dataset.panel !== view;
  });
}

function showErrorOverlay(title, text) {
  refs.errorTitle.textContent = title;
  refs.errorText.textContent = text;
  refs.retryBtn.hidden = false;
  refs.errorUploadBtn.hidden = !state.modelsReady;
  setOverlay("error");
}

function toast(message, kind = "info") {
  window.clearTimeout(state.toastTimer);
  refs.toast.textContent = message;
  refs.toast.dataset.kind = kind;
  refs.toast.classList.add("show");
  state.toastTimer = window.setTimeout(() => {
    refs.toast.classList.remove("show");
  }, 3400);
}

function updatePauseIcon(paused) {
  refs.pauseBtn.querySelector(".icon-pause").hidden = paused;
  refs.pauseBtn.querySelector(".icon-play").hidden = !paused;
  refs.pauseBtn.setAttribute("aria-label", paused ? "Resume detection" : "Pause detection");
  refs.pauseBtn.title = paused ? "Resume detection (Space)" : "Pause detection (Space)";
}

function updateCameraButtons() {
  const live = state.cameraLive && state.mode === "camera";
  refs.cameraToggleBtn.disabled = !state.modelsReady;
  refs.cameraToggleBtn.querySelector("span").textContent = live
    ? "Stop camera"
    : state.mode === "photo"
      ? "Use camera"
      : "Start camera";
  refs.pauseBtn.disabled = !live;
  refs.uploadBtn.disabled = !state.modelsReady;
  for (const button of sampleButtons) button.disabled = !state.modelsReady;
  updatePauseIcon(state.paused);
}

function syncSettingsUI() {
  refs.autoAddToggle.checked = state.settings.autoAdd;
  refs.mirrorToggle.checked = state.settings.mirror;
  refs.landmarksToggle.checked = state.settings.showLandmarks;
  refs.mirrorBtn.setAttribute("aria-pressed", String(state.settings.mirror));
  refs.thresholdRange.value = String(Math.round(state.settings.confidenceThreshold * 100));
  refs.thresholdValue.textContent = `${Math.round(state.settings.confidenceThreshold * 100)}%`;
  refs.holdRange.value = String(state.settings.holdMs);
  refs.holdValue.textContent = `${(state.settings.holdMs / 1000).toFixed(1)}s`;
  if (state.settings.deviceId) refs.cameraSelect.value = state.settings.deviceId;
}

function buildProbabilityRows() {
  const fragment = document.createDocumentFragment();
  SIGNS.forEach((sign, index) => {
    const row = document.createElement("li");
    row.className = "prob-row";
    row.dataset.index = String(index);
    row.innerHTML =
      `<span class="prob-emoji" aria-hidden="true">${sign.emoji}</span>` +
      `<span class="prob-name">${sign.label}</span>` +
      `<span class="prob-track" aria-hidden="true"><span class="prob-fill"></span></span>` +
      `<span class="prob-value">0%</span>`;
    fragment.append(row);
    probRows.push({
      row,
      fill: row.querySelector(".prob-fill"),
      value: row.querySelector(".prob-value"),
    });
  });
  refs.probList.append(fragment);
}

function buildSampleCards() {
  const fragment = document.createDocumentFragment();
  for (const sign of SIGNS) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "sign-card";
    button.dataset.sample = sign.key;
    button.disabled = true;
    button.title = `Analyze the ${sign.label} sample`;
    button.innerHTML =
      `<span class="sign-thumb"><img src="samples/${sign.key.toLowerCase()}.jpg" alt="${sign.label} hand sign sample" width="300" height="300" loading="lazy"></span>` +
      `<span class="sign-meta"><span class="sign-emoji" aria-hidden="true">${sign.emoji}</span><span class="sign-name">${sign.label}</span></span>`;
    button.addEventListener("click", () => loadSample(sign.key));
    fragment.append(button);
    sampleButtons.push(button);
  }
  refs.signGrid.append(fragment);
}

/* ============================================================
   Prediction state
   ============================================================ */
function resetSmoothing({ render = false } = {}) {
  state.rawHistory = [];
  state.probabilities = new Array(SIGNS.length).fill(0);
  state.topIndex = -1;
  state.topConfidence = 0;
  state.stableIndex = -1;
  state.stableSince = 0;
  state.stability = 0;
  state.committedForHold = false;
  if (render) renderPrediction();
}

function evaluateStability(now) {
  const threshold = state.settings.confidenceThreshold;
  const eligible =
    state.handVisible &&
    state.topIndex >= 0 &&
    state.topConfidence >= threshold &&
    state.mode !== "idle";

  if (!eligible) {
    state.stableIndex = -1;
    state.stableSince = 0;
    state.stability = 0;
    state.committedForHold = false;
    return;
  }

  if (state.stableIndex !== state.topIndex) {
    state.stableIndex = state.topIndex;
    state.stableSince = now;
    state.committedForHold = false;
  }

  const elapsed = now - state.stableSince;
  state.stability = clamp(elapsed / state.settings.holdMs, 0, 1);

  if (state.stability >= 1 && state.settings.autoAdd && !state.committedForHold) {
    addWord(state.topIndex, "auto");
    state.committedForHold = true;
  }
}

function paintStability(now) {
  if (now - state.lastStabilityPaint < 80) return;
  state.lastStabilityPaint = now;

  evaluateStability(now);

  const pct = Math.round(state.stability * 100);
  refs.stabilityFill.style.width = `${pct}%`;
  refs.stabilityPct.textContent = `${pct}%`;
  refs.stabilityTrack.setAttribute("aria-valuenow", String(pct));

  let label = "Show one hand";
  if (state.handVisible) {
    if (state.topConfidence < state.settings.confidenceThreshold) {
      label = "Confidence too low";
    } else if (state.committedForHold) {
      label = "Added to message";
    } else if (state.stability >= 1) {
      label = state.settings.autoAdd ? "Adding…" : "Ready — auto-add is off";
    } else {
      label = "Hold steady…";
    }
  }
  refs.stabilityLabel.textContent = label;
}

function renderPrediction() {
  const hand = state.handVisible;
  const sign = SIGNS[state.topIndex];
  const confidencePct = Math.round(state.topConfidence * 100);
  const low = hand && state.topConfidence < state.settings.confidenceThreshold;
  const stable =
    hand && state.committedForHold && state.topConfidence >= state.settings.confidenceThreshold;

  refs.predictionCard.dataset.state = !hand
    ? "idle"
    : stable
      ? "stable"
      : low
        ? "low"
        : "hand";

  if (!hand || !sign) {
    refs.predictionEmoji.textContent = "✋";
    refs.predictionEyebrow.textContent = state.mode === "photo" ? "No hand found" : "Waiting for a hand";
    refs.predictionLabel.textContent = "—";
    refs.predictionSub.textContent =
      state.mode === "photo"
        ? "Try a clearer photo with one hand visible."
        : "Start the camera or load a photo to begin.";
    refs.confidenceValue.textContent = "—";
    refs.ringFg.style.strokeDashoffset = String(RING_CIRCUMFERENCE);
    refs.addCurrentBtn.disabled = true;
    if (!hand) {
      refs.predictionEyebrow.textContent =
        state.mode === "photo" ? "No hand found" : "Waiting for a hand";
    }
  } else {
    refs.predictionEmoji.textContent = sign.emoji;
    refs.predictionLabel.textContent = sign.label;
    refs.confidenceValue.textContent = String(confidencePct);
    refs.ringFg.style.strokeDashoffset = String(
      RING_CIRCUMFERENCE * (1 - clamp(state.topConfidence, 0, 1)),
    );

    if (low) {
      refs.predictionEyebrow.textContent = "Low confidence";
      refs.predictionSub.textContent = `${confidencePct}% · hold the sign a little steadier`;
    } else if (stable) {
      refs.predictionEyebrow.textContent = "Sign recognized";
      refs.predictionSub.textContent = `${confidencePct}% confidence · added to your message`;
    } else if (state.stability > 0.35) {
      refs.predictionEyebrow.textContent = "Hold steady…";
      refs.predictionSub.textContent = `${confidencePct}% confidence`;
    } else {
      refs.predictionEyebrow.textContent = "Sign detected";
      refs.predictionSub.textContent = `${confidencePct}% confidence`;
    }

    refs.addCurrentBtn.disabled = low;
  }

  for (let index = 0; index < probRows.length; index += 1) {
    const value = hand ? state.probabilities[index] || 0 : 0;
    const pct = Math.round(value * 100);
    const isTop = hand && index === state.topIndex && state.topConfidence > 0;
    const item = probRows[index];
    item.fill.style.width = `${clamp(pct, 0, 100)}%`;
    item.value.textContent = `${pct}%`;
    item.row.classList.toggle("is-top", isTop);
    item.row.dataset.low = low ? "true" : "false";
    item.row.setAttribute("aria-label", `${SIGNS[index].label}: ${pct} percent`);
  }

  paintStability(performance.now());
}

function averageProbabilities(history) {
  const result = new Array(SIGNS.length).fill(0);
  if (!history.length) return result;
  for (const probabilities of history) {
    for (let index = 0; index < result.length; index += 1) {
      result[index] += probabilities[index] || 0;
    }
  }
  for (let index = 0; index < result.length; index += 1) {
    result[index] /= history.length;
  }
  return result;
}

function applyPrediction(probabilities) {
  state.rawHistory.push(probabilities);
  while (state.rawHistory.length > SMOOTHING_WINDOW) state.rawHistory.shift();

  const averaged = averageProbabilities(state.rawHistory);
  state.probabilities = averaged;

  let topIndex = 0;
  let topConfidence = averaged[0] || 0;
  for (let index = 1; index < averaged.length; index += 1) {
    if (averaged[index] > topConfidence) {
      topConfidence = averaged[index];
      topIndex = index;
    }
  }

  state.topIndex = topIndex;
  state.topConfidence = topConfidence;
  evaluateStability(performance.now());
  renderPrediction();
}

/* ============================================================
   Camera / loop
   ============================================================ */
function stopLoop() {
  if (state.raf) {
    cancelAnimationFrame(state.raf);
    state.raf = 0;
  }
}

function stopStreamTracks() {
  if (state.stream) {
    for (const track of state.stream.getTracks()) track.stop();
    state.stream = null;
  }
  if (refs.video.srcObject) refs.video.srcObject = null;
}

function drawCover(ctx, source, width, height) {
  const sourceWidth = source.videoWidth || source.naturalWidth || source.width;
  const sourceHeight = source.videoHeight || source.naturalHeight || source.height;
  if (!sourceWidth || !sourceHeight) return;
  const scale = Math.max(width / sourceWidth, height / sourceHeight);
  const drawWidth = sourceWidth * scale;
  const drawHeight = sourceHeight * scale;
  ctx.drawImage(source, (width - drawWidth) / 2, (height - drawHeight) / 2, drawWidth, drawHeight);
}

function drawCameraFrame() {
  if (!refs.video.videoWidth) return;
  const ctx = stageCtx;
  const width = refs.canvas.width;
  const height = refs.canvas.height;

  ctx.save();
  ctx.fillStyle = "#03060c";
  ctx.fillRect(0, 0, width, height);
  if (state.settings.mirror) {
    ctx.translate(width, 0);
    ctx.scale(-1, 1);
  }
  drawCover(ctx, refs.video, width, height);
  ctx.restore();
}

function updateFps(now) {
  if (state.lastFpsTime) {
    const instant = 1000 / Math.max(1, now - state.lastFpsTime);
    state.fps = state.fps ? state.fps * 0.85 + instant * 0.15 : instant;
  }
  state.lastFpsTime = now;

  if (now - state.lastFpsPaint > 400) {
    state.lastFpsPaint = now;
    refs.fpsPill.textContent = `${Math.max(1, Math.round(state.fps))} FPS`;
  }
}

function updateStats(now = performance.now()) {
  refs.statFrames.textContent = String(state.detectCount);
  refs.statSigns.textContent = String(state.sessionSigns);
  state.lastStatsPaint = now;
}

function detectFrame(now) {
  if (!state.tracker) return;
  state.detectCount += 1;
  updateFps(now);

  const landmarks = state.tracker.detect(refs.canvas, now);

  if (landmarks) {
    state.lastHandSeen = now;
    state.handVisible = true;
    state.lastLandmarks = landmarks;
    state.handBox = boundingBoxFromLandmarks(landmarks);
    setStatus(refs.statusHand, "ready", "Hand detected");

    if (!state.classifying && now - state.lastClassifyAt >= CLASSIFY_INTERVAL_MS) {
      state.lastClassifyAt = now;
      classifyHand(state.handBox);
    }
  } else {
    handleNoHand(now);
  }
}

function handleNoHand(now) {
  const absentFor = now - state.lastHandSeen;
  if (absentFor < 320) return;

  if (state.handVisible) {
    state.handVisible = false;
    state.handBox = null;
    state.lastLandmarks = null;
    setStatus(refs.statusHand, "idle", "No hand");
    resetSmoothing({ render: true });
  }

  if (absentFor > 900 && (state.rawHistory.length || state.topIndex >= 0)) {
    resetSmoothing({ render: true });
  }
}

async function classifyHand(bbox) {
  if (!state.classifier?.ready || state.classifying || !bbox) return;
  state.classifying = true;
  try {
    const result = await state.classifier.predict(refs.canvas, bbox);
    if (!result) return;
    if (!state.cameraLive || state.paused || state.mode !== "camera") return;
    applyPrediction(result.probabilities);
  } finally {
    state.classifying = false;
  }
}

function startLoop() {
  if (state.raf) return;
  const tick = (now) => {
    if (!state.cameraLive || state.paused || state.mode !== "camera") {
      state.raf = 0;
      return;
    }
    state.raf = requestAnimationFrame(tick);

    drawCameraFrame();

    if (now - state.lastDetectAt >= DETECT_INTERVAL_MS) {
      state.lastDetectAt = now;
      detectFrame(now);
    }

    if (state.handVisible && state.lastLandmarks) {
      drawOverlay(state.lastLandmarks, state.handBox);
    }

    paintStability(now);

    if (now - state.lastStatsPaint > 500) updateStats(now);
  };
  state.raf = requestAnimationFrame(tick);
}

async function waitForVideoReady() {
  if (refs.video.readyState >= 2 && refs.video.videoWidth) return;
  await new Promise((resolve) => {
    let timer = 0;
    const done = () => {
      window.clearTimeout(timer);
      refs.video.removeEventListener("loadeddata", done);
      resolve();
    };
    timer = window.setTimeout(done, 2500);
    refs.video.addEventListener("loadeddata", done, { once: true });
  });
}

function describeCameraError(error) {
  const name = error?.name || "";
  if (name === "NotAllowedError" || name === "SecurityError" || name === "PermissionDeniedError") {
    return {
      title: "Camera access blocked",
      text: "Allow camera access for this site in your browser's address-bar permissions, then try again. You can also analyze a photo.",
    };
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError" || name === "OverconstrainedError") {
    return {
      title: "No camera found",
      text: "Connect a camera or choose a different device in settings. You can also analyze a photo instead.",
    };
  }
  if (name === "NotReadableError" || name === "TrackStartError" || name === "AbortError") {
    return {
      title: "Camera is busy",
      text: "Another app may be using the camera. Close it, then try again — or analyze a photo instead.",
    };
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    return {
      title: "Camera not supported",
      text: "This browser does not support camera access. Use a recent Chrome, Edge, Firefox, or Safari — or analyze a photo.",
    };
  }
  return {
    title: "Camera unavailable",
    text: "Something went wrong while starting the camera. Try again, or analyze a photo instead.",
  };
}

async function startCamera(deviceId = state.settings.deviceId) {
  if (!state.modelsReady) return;

  const token = ++state.cameraToken;
  stopLoop();
  stopStreamTracks();
  state.cameraLive = false;
  state.paused = false;
  state.mode = "camera";
  state.handVisible = false;
  state.handBox = null;
  state.lastLandmarks = null;
  state.lastHandSeen = performance.now();
  state.lastDetectAt = 0;
  state.lastClassifyAt = 0;
  state.lastFpsTime = 0;
  state.lastFpsPaint = 0;
  state.fps = 0;
  state.detectCount = 0;
  state.classifying = false;
  resetSmoothing();
  renderPrediction();
  refs.modeBadge.hidden = true;
  refs.sourceLabel.textContent = "MediaPipe · TensorFlow.js";
  updateCameraButtons();
  updateStats();

  setOverlay("starting");
  setStatus(refs.statusCamera, "loading", "Starting camera");
  setLiveChip("idle", "Idle");

  if (!navigator.mediaDevices?.getUserMedia) {
    const info = describeCameraError();
    setStatus(refs.statusCamera, "error", "Camera error");
    showErrorOverlay(info.title, info.text);
    state.mode = "idle";
    updateCameraButtons();
    return;
  }

  try {
    const videoConstraints = {
      width: { ideal: 1280 },
      height: { ideal: 720 },
      frameRate: { ideal: 30, max: 30 },
    };
    if (deviceId) {
      videoConstraints.deviceId = { exact: deviceId };
    } else {
      videoConstraints.facingMode = "user";
    }

    const stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: videoConstraints });
    if (token !== state.cameraToken) {
      for (const track of stream.getTracks()) track.stop();
      return;
    }

    state.stream = stream;
    refs.video.srcObject = stream;
    await refs.video.play().catch(() => {});
    if (token !== state.cameraToken) {
      stopStreamTracks();
      return;
    }
    await waitForVideoReady();
    if (token !== state.cameraToken) {
      stopStreamTracks();
      return;
    }

    const track = stream.getVideoTracks()[0];
    const actualDeviceId = track?.getSettings?.().deviceId || deviceId || "";
    if (actualDeviceId) {
      state.settings.deviceId = actualDeviceId;
      saveSettings();
    }
    await refreshCameraList();

    state.cameraLive = true;
    state.paused = false;
    state.mode = "camera";
    state.lastHandSeen = performance.now();
    state.lastDetectAt = 0;
    state.lastClassifyAt = 0;
    state.lastFpsTime = 0;
    state.detectCount = 0;

    refs.modeBadge.hidden = true;
    refs.fpsPill.textContent = "-- FPS";
    setStatus(refs.statusCamera, "ready", "Camera live");
    setStatus(refs.statusHand, "idle", "No hand");
    setLiveChip("live", "Live");
    setOverlay("none");
    updateCameraButtons();
    updatePauseIcon(false);
    updateStats();
    startLoop();
  } catch (error) {
    if (token !== state.cameraToken) return;
    console.warn("Could not start camera:", error);
    state.cameraLive = false;
    state.mode = "idle";
    stopStreamTracks();
    const info = describeCameraError(error);
    setStatus(refs.statusCamera, "error", "Camera error");
    setStatus(refs.statusHand, "idle", "No hand");
    setLiveChip("idle", "Idle");
    refs.fpsPill.textContent = "-- FPS";
    showErrorOverlay(info.title, info.text);
    updateCameraButtons();
  }
}

function stopCamera({ showStart = true } = {}) {
  state.cameraToken += 1;
  stopLoop();
  stopStreamTracks();
  state.cameraLive = false;
  state.paused = false;
  state.mode = "idle";
  state.photoTitle = "";
  state.handVisible = false;
  state.handBox = null;
  state.lastLandmarks = null;
  state.lastHandSeen = 0;
  state.classifying = false;
  state.fps = 0;
  resetSmoothing();
  setStatus(refs.statusCamera, "idle", "Camera off");
  setStatus(refs.statusHand, "idle", "No hand");
  setLiveChip("idle", "Idle");
  refs.modeBadge.hidden = true;
  refs.fpsPill.textContent = "-- FPS";
  refs.sourceLabel.textContent = "MediaPipe · TensorFlow.js";
  updatePauseIcon(false);
  renderPrediction();

  if (showStart) {
    setOverlay("start");
  } else {
    refs.overlay.hidden = true;
  }
  updateCameraButtons();
}

function togglePause() {
  if (!state.cameraLive || state.mode !== "camera") return;

  state.paused = !state.paused;

  if (state.paused) {
    stopLoop();
    setOverlay("paused");
    setStatus(refs.statusCamera, "paused", "Paused");
    setLiveChip("paused", "Paused");
  } else {
    setOverlay("none");
    setStatus(refs.statusCamera, "ready", "Camera live");
    setLiveChip("live", "Live");
    resetSmoothing({ render: true });
    state.lastHandSeen = performance.now();
    state.lastDetectAt = 0;
    state.lastClassifyAt = 0;
    state.lastFpsTime = 0;
    startLoop();
  }

  updatePauseIcon(state.paused);
  updateCameraButtons();
}

async function refreshCameraList() {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cameras = devices.filter((device) => device.kind === "videoinput" && device.deviceId);
    const select = refs.cameraSelect;
    const previousValue = state.settings.deviceId;
    select.innerHTML = "";

    const defaultOption = document.createElement("option");
    defaultOption.value = "";
    defaultOption.textContent = "Default camera";
    select.append(defaultOption);

    cameras.forEach((camera, index) => {
      const option = document.createElement("option");
      option.value = camera.deviceId;
      option.textContent = camera.label || `Camera ${index + 1}`;
      select.append(option);
    });

    if (previousValue && cameras.some((camera) => camera.deviceId === previousValue)) {
      select.value = previousValue;
    } else {
      select.value = "";
    }
  } catch (error) {
    console.warn("Could not list cameras:", error);
  }
}

/* ============================================================
   Canvas overlay
   ============================================================ */
function roundedRect(ctx, x, y, width, height, radius) {
  const r = Math.min(radius, width / 2, height / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + width, y, x + width, y + height, r);
  ctx.arcTo(x + width, y + height, x, y + height, r);
  ctx.arcTo(x, y + height, x, y, r);
  ctx.arcTo(x, y, x + width, y, r);
  ctx.closePath();
}

function drawOverlay(landmarks, bbox) {
  if (!landmarks && !bbox) return;
  const ctx = stageCtx;
  const width = refs.canvas.width;
  const height = refs.canvas.height;

  if (landmarks && state.settings.showLandmarks) {
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.lineWidth = 4;
    ctx.strokeStyle = "rgba(103, 240, 212, 0.7)";
    ctx.shadowColor = "rgba(47, 227, 193, 0.55)";
    ctx.shadowBlur = 10;

    for (const [start, end] of HAND_CONNECTIONS) {
      const from = landmarks[start];
      const to = landmarks[end];
      if (!from || !to) continue;
      ctx.beginPath();
      ctx.moveTo(from.x, from.y);
      ctx.lineTo(to.x, to.y);
      ctx.stroke();
    }

    ctx.shadowBlur = 0;
    landmarks.forEach((point, index) => {
      ctx.beginPath();
      ctx.arc(point.x, point.y, FINGERTIPS.has(index) ? 5.5 : 3.6, 0, Math.PI * 2);
      ctx.fillStyle = FINGERTIPS.has(index) ? "#f2fffc" : "rgba(151, 255, 235, 0.92)";
      ctx.fill();
    });
    ctx.restore();
  }

  if (!bbox) return;

  const pad = 20;
  const x = bbox.x - pad;
  const y = bbox.y - pad;
  const boxWidth = bbox.w + pad * 2;
  const boxHeight = bbox.h + pad * 2;

  ctx.save();
  roundedRect(ctx, x, y, boxWidth, boxHeight, 18);
  ctx.strokeStyle = "rgba(103, 240, 212, 0.48)";
  ctx.lineWidth = 2.5;
  ctx.setLineDash([10, 8]);
  ctx.stroke();
  ctx.setLineDash([]);

  const corner = Math.min(32, boxWidth / 3, boxHeight / 3);
  ctx.strokeStyle = "#82ffe4";
  ctx.lineWidth = 5;
  ctx.lineCap = "round";
  const corners = [
    [x, y, 1, 1],
    [x + boxWidth, y, -1, 1],
    [x, y + boxHeight, 1, -1],
    [x + boxWidth, y + boxHeight, -1, -1],
  ];
  for (const [cx, cy, dx, dy] of corners) {
    ctx.beginPath();
    ctx.moveTo(cx + dx * corner, cy);
    ctx.lineTo(cx, cy);
    ctx.lineTo(cx, cy + dy * corner);
    ctx.stroke();
  }

  const hasPrediction = state.topIndex >= 0 && state.handVisible;
  const text = hasPrediction
    ? `${SIGNS[state.topIndex].label}  ${Math.round(state.topConfidence * 100)}%`
    : "Hand detected";
  const fontSize = Math.round(Math.max(18, width * 0.018));
  ctx.font = `600 ${fontSize}px -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif`;
  ctx.textBaseline = "middle";

  const textWidth = ctx.measureText(text).width;
  const pillHeight = fontSize + 20;
  const pillWidth = textWidth + 30;
  const pillX = clamp(x, 12, width - pillWidth - 12);
  const pillY = y - pillHeight - 12 >= 12 ? y - pillHeight - 12 : y + 14;

  roundedRect(ctx, pillX, pillY, pillWidth, pillHeight, 12);
  ctx.fillStyle = "rgba(5, 11, 20, 0.82)";
  ctx.fill();
  ctx.strokeStyle = "rgba(103, 240, 212, 0.3)";
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.fillStyle = overlayTextColor();
  ctx.fillText(text, pillX + 15, pillY + pillHeight / 2 + 1);
  ctx.restore();
}

function overlayTextColor() {
  if (state.topIndex < 0) return "#d7e3f5";
  return state.topConfidence >= state.settings.confidenceThreshold ? "#d8fff8" : "#ffe8bb";
}

/* ============================================================
   Message builder
   ============================================================ */
function addWord(index, source = "manual") {
  const sign = SIGNS[index];
  if (!sign) return;

  const id =
    typeof crypto !== "undefined" && crypto.randomUUID
      ? crypto.randomUUID()
      : `${Date.now()}-${Math.random().toString(16).slice(2)}`;

  state.words.push({ id, key: sign.key, label: sign.label, emoji: sign.emoji });
  while (state.words.length > MAX_MESSAGE_WORDS) state.words.shift();
  state.sessionSigns += 1;

  renderWords();
  flashMessageCard();
  if (source === "auto") {
    refs.messageBox.scrollTop = refs.messageBox.scrollHeight;
  }
  updateStats();
}

function renderWords() {
  refs.messageChips.innerHTML = "";

  for (const word of state.words) {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.dataset.id = word.id;
    chip.innerHTML = `<span>${word.label}</span>`;
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "chip-remove";
    remove.setAttribute("aria-label", `Remove ${word.label}`);
    remove.innerHTML = "&times;";
    chip.append(remove);
    refs.messageChips.append(chip);
  }

  const count = state.words.length;
  refs.messageEmpty.hidden = count > 0;
  refs.wordCount.textContent = `${count} ${count === 1 ? "word" : "words"}`;
  const empty = count === 0;
  refs.undoBtn.disabled = empty;
  refs.clearBtn.disabled = empty;
  refs.copyBtn.disabled = empty;
  refs.speakBtn.disabled = empty;
  refs.statSigns.textContent = String(state.sessionSigns);
  refs.messageBox.scrollTop = refs.messageBox.scrollHeight;
}

function flashMessageCard() {
  refs.messageCard.classList.remove("flash");
  // Force a layout so the animation can restart on rapid additions.
  void refs.messageCard.offsetWidth;
  refs.messageCard.classList.add("flash");
}

function undoWord() {
  state.words.pop();
  renderWords();
}

function clearMessage() {
  if (!state.words.length) return;
  state.words = [];
  renderWords();
  toast("Message cleared.");
}

async function copyMessage() {
  const text = state.words.map((word) => word.label).join(" ");
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    toast("Message copied to the clipboard.", "success");
  } catch {
    const textarea = document.createElement("textarea");
    textarea.value = text;
    textarea.style.position = "fixed";
    textarea.style.opacity = "0";
    document.body.append(textarea);
    textarea.select();
    try {
      document.execCommand("copy");
      toast("Message copied to the clipboard.", "success");
    } catch {
      toast("Could not copy automatically. Your browser blocked clipboard access.", "error");
    } finally {
      textarea.remove();
    }
  }
}

function speakMessage() {
  if (!state.words.length) return;
  if (!("speechSynthesis" in window)) {
    toast("Speech synthesis is not supported in this browser.", "error");
    return;
  }
  const text = `${state.words.map((word) => word.label).join(", ")}.`;
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.rate = 0.95;
  utterance.pitch = 1;
  window.speechSynthesis.cancel();
  window.speechSynthesis.speak(utterance);
  toast("Speaking your message…");
}

/* ============================================================
   Photos / samples
   ============================================================ */
function drawPhotoContain(image) {
  const ctx = stageCtx;
  const width = refs.canvas.width;
  const height = refs.canvas.height;
  const sourceWidth = image.naturalWidth || image.width;
  const sourceHeight = image.naturalHeight || image.height;

  ctx.save();
  ctx.fillStyle = "#04070d";
  ctx.fillRect(0, 0, width, height);
  const scale = Math.min(width / sourceWidth, height / sourceHeight);
  const drawWidth = sourceWidth * scale;
  const drawHeight = sourceHeight * scale;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(
    image,
    (width - drawWidth) / 2,
    (height - drawHeight) / 2,
    drawWidth,
    drawHeight,
  );
  ctx.restore();
}

function drawNoHandMessage() {
  const ctx = stageCtx;
  const width = refs.canvas.width;
  const height = refs.canvas.height;
  ctx.save();
  ctx.font = '600 26px -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif';
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  const text = "No hand found in this photo";
  const textWidth = ctx.measureText(text).width;
  roundedRect(ctx, width / 2 - textWidth / 2 - 20, height - 88, textWidth + 40, 48, 12);
  ctx.fillStyle = "rgba(5, 11, 20, 0.82)";
  ctx.fill();
  ctx.strokeStyle = "rgba(255, 138, 154, 0.35)";
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.fillStyle = "#ffb3be";
  ctx.fillText(text, width / 2, height - 64);
  ctx.restore();
}

async function analyzePhoto(image, title, { preprocessed = false } = {}) {
  if (!state.modelsReady || !state.tracker || !state.classifier) return;

  stopCamera({ showStart: false });
  state.mode = "photo";
  state.cameraLive = false;
  state.paused = false;
  state.photoTitle = title;
  state.detectCount = 1;
  state.lastHandSeen = performance.now();
  state.lastDetectAt = 0;

  refs.modeBadge.hidden = false;
  refs.modeBadgeText.textContent = title;
  refs.sourceLabel.textContent = "Photo mode";
  setStatus(refs.statusCamera, "photo", "Photo mode");
  setStatus(refs.statusHand, "idle", "No hand");
  setLiveChip("photo", "Photo");
  setOverlay("none");
  updateCameraButtons();
  updateStats();

  drawPhotoContain(image);

  const now = performance.now();
  const landmarks = state.tracker.detect(refs.canvas, now);

  // Built-in samples are already hand crops, so classification does not depend
  // on detecting the hand again. Detection is used for the skeleton when it
  // succeeds, but a miss must not hide an otherwise valid prediction.
  if (!landmarks && !preprocessed) {
    state.handVisible = false;
    state.lastLandmarks = null;
    state.handBox = null;
    resetSmoothing();
    renderPrediction();
    drawNoHandMessage();
    updateStats();
    toast("No hand found in that photo. Try a clearer image.", "error");
    return;
  }

  state.handVisible = true;
  state.lastLandmarks = landmarks || null;
  state.handBox = landmarks ? boundingBoxFromLandmarks(landmarks) : null;
  state.lastHandSeen = now;
  if (landmarks) {
    setStatus(refs.statusHand, "ready", "Hand detected");
    drawOverlay(landmarks, state.handBox);
  } else {
    setStatus(refs.statusHand, "ready", "Gesture crop");
  }

  const result = preprocessed
    ? await state.classifier.predictPrepared(image)
    : await state.classifier.predict(refs.canvas, state.handBox);
  if (!result) {
    toast("Could not analyze that photo.", "error");
    return;
  }
  if (state.mode !== "photo") return;

  state.rawHistory = [result.probabilities];
  state.probabilities = result.probabilities;
  state.topIndex = result.index;
  state.topConfidence = result.confidence;
  state.stableIndex = result.index;
  state.stableSince = now;
  const confident = result.confidence >= state.settings.confidenceThreshold;
  state.stability = confident ? 1 : 0;
  const autoAdded = state.settings.autoAdd && confident;
  if (autoAdded) addWord(result.index, "auto");
  state.committedForHold = autoAdded;

  renderPrediction();
  drawOverlay(landmarks, state.handBox);
  updateStats();

  if (result.confidence < state.settings.confidenceThreshold) {
    toast(
      `Best guess: ${result.label} (${Math.round(result.confidence * 100)}%). This is below your confidence threshold.`,
      "error",
    );
  }
}

async function loadSample(key) {
  if (!state.modelsReady) {
    toast("The detector is still loading. One moment…");
    return;
  }
  const sign = SIGNS.find((item) => item.key === key);
  if (!sign) return;

  const image = new Image();
  image.decoding = "async";
  image.src = `samples/${key.toLowerCase()}.jpg`;
  try {
    await image.decode();
  } catch {
    toast("Could not load that sample image.", "error");
    return;
  }
  await analyzePhoto(image, `${sign.label} sample`, { preprocessed: true });
}

async function handleFile(file) {
  if (!file) return;
  if (!state.modelsReady) {
    toast("The detector is still loading. One moment…");
    return;
  }
  if (!file.type.startsWith("image/")) {
    toast("Please choose an image file (JPG, PNG, WebP…).", "error");
    return;
  }

  const url = URL.createObjectURL(file);
  const image = new Image();
  image.src = url;
  try {
    await image.decode();
  } catch {
    toast("That image could not be opened by this browser.", "error");
    URL.revokeObjectURL(url);
    return;
  }
  URL.revokeObjectURL(url);

  const title = file.name ? file.name.replace(/\.[^.]+$/, "") : "Uploaded photo";
  await analyzePhoto(image, title.length > 42 ? `${title.slice(0, 39)}…` : title);
}

/* ============================================================
   Model loading
   ============================================================ */
async function loadModels() {
  setStatus(refs.statusModels, "loading", "Loading models");
  refs.loaderDetail.textContent = "Loading hand tracking…";
  refs.loadingFill.style.width = "12%";

  try {
    if (location.protocol === "file:") {
      throw new Error(
        "Open SignLens through a local web server instead of double-clicking index.html. See README.md for the one-line command.",
      );
    }

    const trackerPromise = HandTracker.create();
    const classifierPromise = new SignClassifier().load();
    refs.loadingFill.style.width = "35%";

    state.tracker = await trackerPromise;
    refs.loadingFill.style.width = "62%";
    refs.loaderDetail.textContent = "Loading the six-sign model…";

    state.classifier = await classifierPromise;
    refs.loadingFill.style.width = "100%";

    state.modelsReady = true;
    state.modelError = false;
    setStatus(refs.statusModels, "ready", "Models ready");
    refs.sourceLabel.textContent = "MediaPipe · TensorFlow.js";
    updateCameraButtons();
    setOverlay("start");
    setStatus(refs.statusCamera, "idle", "Camera off");
    setLiveChip("idle", "Idle");
    renderPrediction();
    refreshCameraList();
  } catch (error) {
    console.error("Model initialization failed:", error);
    state.modelsReady = false;
    state.modelError = true;
    refs.loadingFill.style.width = "100%";
    setStatus(refs.statusModels, "error", "Model error");
    refs.retryBtn.hidden = false;
    refs.errorUploadBtn.hidden = true;

    let message = "The hand tracking or sign model could not be loaded. Check your connection and reload the page.";
    if (location.protocol === "file:") {
      message =
        "Browsers block the model files when index.html is opened directly. Start the local server with “python3 serve.py” inside the frontend folder, then open the address it prints.";
    } else if (error?.message) {
      message = `${error.message} Try reloading the page.`;
    }
    showErrorOverlay("Could not load the detector", message);
    updateCameraButtons();
  }
}

/* ============================================================
   Events
   ============================================================ */
function toggleMirror() {
  state.settings.mirror = !state.settings.mirror;
  saveSettings();
  syncSettingsUI();
  resetSmoothing();
}

function toggleLandmarks() {
  state.settings.showLandmarks = !state.settings.showLandmarks;
  saveSettings();
  syncSettingsUI();
}

function bindEvents() {
  refs.startBtn.addEventListener("click", () => startCamera());
  refs.retryBtn.addEventListener("click", () => {
    if (state.modelError || !state.modelsReady) {
      window.location.reload();
    } else {
      startCamera();
    }
  });
  refs.resumeBtn.addEventListener("click", togglePause);

  refs.cameraToggleBtn.addEventListener("click", () => {
    if (state.cameraLive) {
      stopCamera();
    } else {
      startCamera();
    }
  });
  refs.pauseBtn.addEventListener("click", togglePause);
  refs.mirrorBtn.addEventListener("click", toggleMirror);
  refs.uploadBtn.addEventListener("click", () => refs.fileInput.click());
  refs.uploadAltBtn.addEventListener("click", () => refs.fileInput.click());
  refs.errorUploadBtn.addEventListener("click", () => refs.fileInput.click());
  refs.samplesUploadBtn.addEventListener("click", () => refs.fileInput.click());

  refs.fullscreenBtn.addEventListener("click", async () => {
    try {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
      } else {
        await refs.stage.requestFullscreen();
      }
    } catch {
      toast("Fullscreen is not available in this browser.", "error");
    }
  });

  refs.fileInput.addEventListener("change", async () => {
    const file = refs.fileInput.files?.[0];
    refs.fileInput.value = "";
    if (file) await handleFile(file);
  });

  refs.addCurrentBtn.addEventListener("click", () => {
    if (
      state.handVisible &&
      state.topIndex >= 0 &&
      state.topConfidence >= state.settings.confidenceThreshold
    ) {
      addWord(state.topIndex, "manual");
      state.committedForHold = true;
      state.stability = 1;
      paintStability(performance.now());
      renderPrediction();
    } else {
      toast("No confident sign to add yet. Hold a sign steady first.");
    }
  });

  refs.undoBtn.addEventListener("click", undoWord);
  refs.clearBtn.addEventListener("click", clearMessage);
  refs.copyBtn.addEventListener("click", copyMessage);
  refs.speakBtn.addEventListener("click", speakMessage);

  refs.messageChips.addEventListener("click", (event) => {
    const button = event.target.closest(".chip-remove");
    if (!button) return;
    const chip = button.closest(".chip");
    if (!chip) return;
    state.words = state.words.filter((word) => word.id !== chip.dataset.id);
    renderWords();
  });

  refs.autoAddToggle.addEventListener("change", () => {
    state.settings.autoAdd = refs.autoAddToggle.checked;
    saveSettings();
    if (!state.settings.autoAdd) state.committedForHold = false;
    paintStability(performance.now());
  });

  refs.cameraSelect.addEventListener("change", async () => {
    state.settings.deviceId = refs.cameraSelect.value;
    saveSettings();
    if (state.cameraLive || state.mode === "camera") {
      await startCamera(state.settings.deviceId);
    }
  });

  refs.thresholdRange.addEventListener("input", () => {
    state.settings.confidenceThreshold = clamp(Number(refs.thresholdRange.value) / 100, 0.4, 0.95);
    refs.thresholdValue.textContent = `${Math.round(state.settings.confidenceThreshold * 100)}%`;
    saveSettings();
    evaluateStability(performance.now());
    renderPrediction();
  });

  refs.holdRange.addEventListener("input", () => {
    state.settings.holdMs = clamp(Number(refs.holdRange.value) || 700, 300, 1600);
    refs.holdValue.textContent = `${(state.settings.holdMs / 1000).toFixed(1)}s`;
    saveSettings();
  });

  refs.mirrorToggle.addEventListener("change", () => {
    state.settings.mirror = refs.mirrorToggle.checked;
    saveSettings();
    refs.mirrorBtn.setAttribute("aria-pressed", String(state.settings.mirror));
    resetSmoothing();
  });

  refs.landmarksToggle.addEventListener("change", () => {
    state.settings.showLandmarks = refs.landmarksToggle.checked;
    saveSettings();
  });

  refs.resetSettingsBtn.addEventListener("click", () => {
    const currentDevice = state.settings.deviceId;
    state.settings = { ...DEFAULT_SETTINGS, deviceId: currentDevice };
    saveSettings();
    syncSettingsUI();
    resetSmoothing({ render: true });
    toast("Settings reset to defaults.");
  });

  refs.helpBtn.addEventListener("click", () => refs.helpDialog.showModal());
  refs.footerHelpBtn.addEventListener("click", () => refs.helpDialog.showModal());

  refs.helpDialog.addEventListener("click", (event) => {
    if (event.target !== refs.helpDialog) return;
    const rect = refs.helpDialog.getBoundingClientRect();
    const inside =
      event.clientX >= rect.left &&
      event.clientX <= rect.right &&
      event.clientY >= rect.top &&
      event.clientY <= rect.bottom;
    if (!inside) refs.helpDialog.close();
  });

  refs.stage.addEventListener("dragenter", (event) => {
    event.preventDefault();
    refs.stage.classList.add("is-dragover");
  });
  refs.stage.addEventListener("dragover", (event) => {
    event.preventDefault();
    refs.stage.classList.add("is-dragover");
  });
  refs.stage.addEventListener("dragleave", () => {
    refs.stage.classList.remove("is-dragover");
  });
  refs.stage.addEventListener("drop", async (event) => {
    event.preventDefault();
    refs.stage.classList.remove("is-dragover");
    const file = event.dataTransfer?.files?.[0];
    if (file) await handleFile(file);
  });

  navigator.mediaDevices?.addEventListener?.("devicechange", refreshCameraList);

  document.addEventListener("keydown", (event) => {
    if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey) return;
    if (refs.helpDialog.open) return;
    const tag = event.target?.tagName;
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
    if (event.target?.closest?.("button, a, summary")) return;

    switch (event.key.toLowerCase()) {
      case " ":
        if (state.cameraLive) {
          event.preventDefault();
          togglePause();
        }
        break;
      case "m":
        toggleMirror();
        break;
      case "l":
        toggleLandmarks();
        break;
      case "c":
        clearMessage();
        break;
      case "u":
        if (state.modelsReady) refs.fileInput.click();
        break;
      default:
        break;
    }
  });
}

/* ============================================================
   Boot
   ============================================================ */
async function init() {
  buildProbabilityRows();
  buildSampleCards();
  bindEvents();
  syncSettingsUI();
  refs.ringFg.style.strokeDasharray = String(RING_CIRCUMFERENCE);
  refs.ringFg.style.strokeDashoffset = String(RING_CIRCUMFERENCE);
  renderPrediction();
  renderWords();
  updateCameraButtons();
  setOverlay("loading");
  await loadModels();
}

init();
