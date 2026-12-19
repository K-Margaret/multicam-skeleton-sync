"use strict";

const canvas = document.getElementById("unifiedSpace");
const timeline = document.getElementById("timeline");
const playButton = document.getElementById("play");
const progressLabel = document.getElementById("progress");
const frameInfo = document.getElementById("frameInfo");
const showK = document.getElementById("showK");
const showJ = document.getElementById("showJ");
const speed = document.getElementById("speed");
const rotationMode = document.getElementById("rotationMode");
const translationMode = document.getElementById("translationMode");
const showCameras = document.getElementById("showCameras");
const sourceChecks = [1, 2, 3].map(i => document.getElementById(`source${i}`));
const manualIds = ["t2x", "t2y", "t2z", "t3x", "t3y", "t3z"];
const manualInputs = manualIds.map(id => document.getElementById(id));

let data = null;
let frameIndex = 0;
let playing = false;
let lastTick = 0;
let fractionalFrames = 0;
let yaw = -0.62;
let pitch = 0.26;
let zoom = 1;
let pointer = null;
let viewBounds = null;

const colors = { K: ["#d55e00", "#b88208", "#b1374b"],
                 J: ["#087fba", "#0a897c", "#7556ae"] };
const savedFitNames = new Set(["stereo_k", "procrustes_k", "procrustes_j"]);

function restrictSavedTranslations() {
  for (const option of translationMode.options) {
    if (savedFitNames.has(option.value)) {
      option.disabled = option.value !== rotationMode.value;
    }
  }
  if (savedFitNames.has(translationMode.value)
      && translationMode.value !== rotationMode.value) {
    translationMode.value = "matched";
    translationMode.dataset.previous = "matched";
  }
}

function transformSettings() {
  const rotations = data.fit_modes[rotationMode.value].R;
  if (translationMode.value === "matched") {
    return { rotations, translations: data.matched_translations[rotationMode.value] };
  }
  const shared = translationMode.value === "manual"
    ? [[0, 0, 0], manualInputs.slice(0, 3).map(input => Number(input.value) || 0),
       manualInputs.slice(3, 6).map(input => Number(input.value) || 0)]
    : data.fit_modes[translationMode.value].T;
  const translations = [shared, shared];
  return { rotations, translations };
}

function matrixVector(matrix, vector, transpose = false) {
  if (transpose) return [0, 1, 2].map(i => matrix[0][i] * vector[0]
    + matrix[1][i] * vector[1] + matrix[2][i] * vector[2]);
  return matrix.map(row => row[0] * vector[0] + row[1] * vector[1] + row[2] * vector[2]);
}

function transferPoint(point, source, target, settings, recording) {
  // Saved points use [X, Z, -Y]; R and T use native [X, Y, Z] camera axes.
  const raw = [point[0], -point[2], point[1]];
  const { rotations } = settings;
  const translations = settings.translations[recording];
  const relative = raw.map((v, i) => v - translations[source][i]);
  const inCamera1 = matrixVector(rotations[source], relative, true);
  const inTarget = matrixVector(rotations[target], inCamera1)
    .map((v, i) => v + translations[target][i]);
  return [inTarget[0], inTarget[2], -inTarget[1]];
}

function updateViewBounds() {
  if (!data) return;
  const settings = transformSettings();
  const low = [0, 0, 0], high = [0, 0, 0];
  for (let source = 0; source < 3; source++) {
    if (!sourceChecks[source].checked) continue;
    const box = data.source_bounds[source];
    for (let recording = 0; recording < 2; recording++) {
      const visibleRecording = recording === 0 ? showK.checked : showJ.checked;
      const camerasOnly = showCameras.checked && !showK.checked && !showJ.checked;
      if (!visibleRecording && !camerasOnly) continue;
      if (visibleRecording) {
        for (let bits = 0; bits < 8; bits++) {
          const raw = [0, 1, 2].map(axis => (bits & (1 << axis)) ? box.high[axis] : box.low[axis]);
          const displayed = [raw[0], raw[2], -raw[1]];
          const point = transferPoint(displayed, source, 0, settings, recording);
          for (let axis = 0; axis < 3; axis++) {
            low[axis] = Math.min(low[axis], point[axis]);
            high[axis] = Math.max(high[axis], point[axis]);
          }
        }
      }
      if (showCameras.checked) {
        const origin = transferPoint([0, 0, 0], source, 0, settings, recording);
        const forward = transferPoint([0, .35, 0], source, 0, settings, recording);
        for (const point of [origin, forward]) {
          for (let axis = 0; axis < 3; axis++) {
            low[axis] = Math.min(low[axis], point[axis]);
            high[axis] = Math.max(high[axis], point[axis]);
          }
        }
      }
    }
  }
  const padding = low.map((value, i) => Math.max(0.06 * (high[i] - value), 0.04));
  viewBounds = { low: low.map((v, i) => v - padding[i]),
                 high: high.map((v, i) => v + padding[i]) };
}

function updateTransformDisplay() {
  restrictSavedTranslations();
  document.getElementById("manualFields").hidden = translationMode.value !== "manual";
  const note = document.getElementById("transformNote");
  note.classList.remove("warning");
  if (rotationMode.value === "none" && translationMode.value === "none") {
    note.textContent = "Identity R and zero t assume C₁ = C₂ = C₃ at the same origin. The raw pose coordinates can overlap numerically, but this is not a measured camera arrangement. Choose a paired R/t to infer distinct camera origins.";
    note.classList.add("warning");
  } else if (translationMode.value === "matched") {
    const errors = data.matched_residuals_m[rotationMode.value];
    const summary = errors.map((pair, i) =>
      `${i === 0 ? "K" : "J"}: ${pair[1].toFixed(2)} / ${pair[2].toFixed(2)} m`)
      .join(" · ");
    note.textContent = `${rotationMode.value === "none" ? "Translation only (R = I)" : "Paired R and refitted t"}: K and J now have separate inferred camera origins in the same camera 1 axes, not one shared physical calibration. Median camera 1→2 / 1→3 joint distances — ${summary}.`;
  } else if (translationMode.value === "none") {
    note.textContent = "Rotation only: t = 0 puts all camera origins together while rotating their axes. The paired t is needed to separate the camera origins consistently, so skeletons may move far apart here.";
    note.classList.add("warning");
  } else if (translationMode.value === "manual") {
    note.textContent = "Manual t is the camera-pair transform parameter in Xᵢ = R₁ᵢX₁ + t₁ᵢ. It is shared by K and J, and must be chosen for the selected R.";
  } else {
    note.textContent = "One camera 1–anchored space using this saved R/t pair for both recordings. The colored camera markers are inferred camera origins. A transform fitted to K may leave J poses apart because their pose-derived coordinates differ.";
  }
  updateViewBounds();
  paint();
}

function projection(canvas) {
  const { low, high } = viewBounds;
  const center = low.map((value, i) => (value + high[i]) / 2);
  const spans = low.map((value, i) => high[i] - value);
  const longest = Math.max(...spans);
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const scale = 0.71 * Math.min(width, height) / longest * zoom;
  const distance = 3.8 * longest;
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  return point => {
    const x = point[0] - center[0];
    const depth = point[1] - center[1];
    const z = point[2] - center[2];
    const horizontal = cy * x - sy * depth;
    const rotatedDepth = sy * x + cy * depth;
    const vertical = cp * z - sp * rotatedDepth;
    const viewDepth = sp * z + cp * rotatedDepth;
    const perspective = distance / (distance - viewDepth);
    return [width / 2 + horizontal * scale * perspective,
            height / 2 - vertical * scale * perspective, viewDepth];
  };
}

function stroke3d(ctx, project, start, end, color, width) {
  const a = project(start), b = project(end);
  ctx.beginPath();
  ctx.moveTo(a[0], a[1]);
  ctx.lineTo(b[0], b[1]);
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.stroke();
}

function drawAxes(ctx, project) {
  const { low, high } = viewBounds;
  const corners = [];
  for (let x = 0; x < 2; x++) {
    for (let y = 0; y < 2; y++) {
      for (let z = 0; z < 2; z++) {
        corners.push([x ? high[0] : low[0], y ? high[1] : low[1], z ? high[2] : low[2]]);
      }
    }
  }
  ctx.setLineDash([3, 5]);
  for (let i = 0; i < corners.length; i++) {
    for (const bit of [1, 2, 4]) {
      const j = i ^ bit;
      if (i < j) stroke3d(ctx, project, corners[i], corners[j], "#b9c9d0", 1);
    }
  }
  ctx.setLineDash([]);
  const origin = [0, 0, 0];
  const step = Math.min(...high.map((value, i) => Math.max(.08, value - low[i]) * .18));
  const axes = [
    [[step, 0, 0], "X₁"],
    [[0, step, 0], "Z₁"],
    [[0, 0, step], "−Y₁"],
  ];
  ctx.font = "11px system-ui, sans-serif";
  ctx.fillStyle = "#506675";
  for (const [endpoint, label] of axes) {
    stroke3d(ctx, project, origin, endpoint, "#74909c", 1.5);
    const at = project(endpoint);
    ctx.fillText(label, at[0] + 4, at[1] - 4);
  }
}

function drawSkeleton(ctx, project, points, color, lineWidth, radius) {
  const projected = points.map(point => point ? project(point) : null);
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (const [first, second] of data.edges) {
    const a = projected[first], b = projected[second];
    if (!a || !b) continue;
    ctx.beginPath();
    ctx.moveTo(a[0], a[1]);
    ctx.lineTo(b[0], b[1]);
    ctx.stroke();
  }
  for (const point of projected) {
    if (!point) continue;
    ctx.beginPath();
    ctx.arc(point[0], point[1], radius, 0, Math.PI * 2);
    ctx.fill();
  }
}

function medianDistance(first, second) {
  const distances = [];
  for (let joint = 11; joint < Math.min(first.length, second.length); joint++) {
    if (!first[joint] || !second[joint]) continue;
    const difference = first[joint].map((value, i) => value - second[joint][i]);
    distances.push(Math.hypot(...difference));
  }
  if (!distances.length) return null;
  distances.sort((a, b) => a - b);
  const middle = Math.floor(distances.length / 2);
  return distances.length % 2 ? distances[middle]
    : (distances[middle - 1] + distances[middle]) / 2;
}

function drawCameraOrigins(ctx, project, settings) {
  if (!showCameras.checked) return;
  if (settings.translations.every(layout =>
      layout.every(vector => vector.every(value => Math.abs(value) < 1e-9)))) {
    const origin = [0, 0, 0];
    for (let source = 0; source < 3; source++) {
      if (!sourceChecks[source].checked) continue;
      const forward = transferPoint([0, .35, 0], source, 0, settings, 0);
      stroke3d(ctx, project, origin, forward, colors.K[source], 2);
    }
    const pixel = project(origin);
    ctx.fillStyle = "#fff";
    ctx.strokeStyle = "#28485b";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(pixel[0], pixel[1], 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#28485b";
    ctx.font = "bold 12px system-ui, sans-serif";
    ctx.fillText("C1 = C2 = C3 (t = 0)", pixel[0] + 9, pixel[1] - 8);
    return;
  }
  const separateLayouts = translationMode.value === "matched";
  for (let source = 0; source < 3; source++) {
    if (!sourceChecks[source].checked) continue;
    const recordings = separateLayouts && source !== 0 ? [0, 1] : [0];
    for (const recording of recordings) {
      if (separateLayouts && source !== 0 && (showK.checked || showJ.checked)
          && (recording === 0 && !showK.checked || recording === 1 && !showJ.checked)) continue;
      const origin = transferPoint([0, 0, 0], source, 0, settings, recording);
      const forward = transferPoint([0, .35, 0], source, 0, settings, recording);
      const kind = recording === 0 ? "K" : "J";
      const color = separateLayouts && source !== 0 ? colors[kind][source] : "#28485b";
      stroke3d(ctx, project, origin, forward, color, 2);
      const pixel = project(origin);
      ctx.fillStyle = "#fff";
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(pixel[0], pixel[1], 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.font = "bold 12px system-ui, sans-serif";
      ctx.fillText(separateLayouts && source !== 0 ? `${kind} C${source + 1}`
        : `C${source + 1}`, pixel[0] + 9, pixel[1] - 8);
    }
  }
}

function paint() {
  if (!data) return;
  const frame = data.frames[frameIndex];
  const settings = transformSettings();
  const ctx = canvas.getContext("2d");
  const width = canvas.clientWidth, height = canvas.clientHeight;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, width, height);
  const project = projection(canvas);
  drawAxes(ctx, project);
  const currentErrors = [[], []];
  for (let recording = 0; recording < 2; recording++) {
    if (recording === 0 && !showK.checked || recording === 1 && !showJ.checked) continue;
    for (let source = 0; source < 3; source++) {
      if (!sourceChecks[source].checked) continue;
      const points = frame[2][source][recording].map(point => point
        ? transferPoint(point, source, 0, settings, recording) : null);
      const kind = recording === 0 ? "K" : "J";
      drawSkeleton(ctx, project, points, colors[kind][source],
                   recording === 0 ? 3.2 : 2.7, recording === 0 ? 3.4 : 3);
      if (source !== 0) {
        const distance = medianDistance(points, frame[2][0][recording]);
        if (distance !== null) currentErrors[recording].push(distance);
      }
    }
  }
  drawCameraOrigins(ctx, project, settings);
  const metric = document.getElementById("metricUnified");
  metric.textContent = rotationMode.value === "none" && translationMode.value === "none"
    ? "Unregistered numeric overlay · camera origins assumed coincident"
    : currentErrors.map((errors, i) =>
      `${i === 0 ? "K" : "J"} Δ to C1 ${errors.length
        ? (errors.reduce((a, b) => a + b, 0) / errors.length).toFixed(2) + " m" : "—"}`)
      .join(" · ");
  timeline.value = String(frameIndex);
  progressLabel.textContent = `${frameIndex + 1} / ${data.frames.length}`;
  frameInfo.textContent = `K: frame ${frame[0]} (${(frame[0] / data.fps.reference).toFixed(1)} s)   ·   J: frame ${frame[1]} (${(frame[1] / data.fps.J).toFixed(1)} s)`;
}

function resize() {
  const ratio = window.devicePixelRatio || 1;
  const width = Math.round(canvas.clientWidth * ratio);
  const height = Math.round(canvas.clientHeight * ratio);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  canvas.getContext("2d").setTransform(ratio, 0, 0, ratio, 0, 0);
  paint();
}

function setPlaying(value) {
  playing = value;
  playButton.textContent = playing ? "Pause" : "Play";
  lastTick = 0;
  fractionalFrames = 0;
}

function tick(now) {
  if (playing && data) {
    if (lastTick) {
      fractionalFrames += (now - lastTick) / 1000 * data.fps.reference * Number(speed.value);
      const advance = Math.floor(fractionalFrames);
      if (advance > 0) {
        fractionalFrames -= advance;
        frameIndex = (frameIndex + advance) % data.frames.length;
        paint();
      }
    }
    lastTick = now;
  }
  requestAnimationFrame(tick);
}

canvas.addEventListener("pointerdown", event => {
  canvas.setPointerCapture(event.pointerId);
  pointer = { id: event.pointerId, x: event.clientX, y: event.clientY };
});
canvas.addEventListener("pointermove", event => {
  if (!pointer || pointer.id !== event.pointerId) return;
  yaw += (event.clientX - pointer.x) * 0.008;
  pitch = Math.max(-1.5, Math.min(1.5, pitch + (event.clientY - pointer.y) * 0.008));
  pointer.x = event.clientX;
  pointer.y = event.clientY;
  paint();
});
canvas.addEventListener("pointerup", event => {
  if (pointer && pointer.id === event.pointerId) pointer = null;
});
canvas.addEventListener("pointercancel", () => { pointer = null; });
canvas.addEventListener("wheel", event => {
  event.preventDefault();
  zoom = Math.max(0.45, Math.min(3.5, zoom * Math.exp(-event.deltaY * 0.001)));
  paint();
}, { passive: false });

document.getElementById("resetView").addEventListener("click", () => {
  yaw = -0.62; pitch = 0.26; zoom = 1; paint();
});
playButton.addEventListener("click", () => {
  if (frameIndex === data.frames.length - 1) frameIndex = 0;
  setPlaying(!playing);
  paint();
});
timeline.addEventListener("input", () => {
  frameIndex = Number(timeline.value);
  fractionalFrames = 0;
  paint();
});
showK.addEventListener("change", updateTransformDisplay);
showJ.addEventListener("change", updateTransformDisplay);
rotationMode.addEventListener("change", updateTransformDisplay);
translationMode.addEventListener("change", event => {
  if (translationMode.value === "manual") {
    const previous = event.target.dataset.previous || "matched";
    const from = previous === "matched"
      ? data.matched_translations[rotationMode.value][0]
      : data.fit_modes[previous].T;
    [...from[1], ...from[2]].forEach((value, i) => {
      manualInputs[i].value = value.toFixed(3);
    });
  }
  event.target.dataset.previous = translationMode.value;
  updateTransformDisplay();
});
showCameras.addEventListener("change", updateTransformDisplay);
document.getElementById("translationOnly").addEventListener("click", () => {
  rotationMode.value = "none";
  translationMode.value = "matched";
  translationMode.dataset.previous = "matched";
  updateTransformDisplay();
});
for (const input of [...manualInputs, ...sourceChecks]) {
  input.addEventListener("input", updateTransformDisplay);
}
window.addEventListener("keydown", event => {
  if (!data || ["INPUT", "SELECT", "BUTTON"].includes(document.activeElement.tagName)) return;
  if (event.code === "Space") { event.preventDefault(); setPlaying(!playing); }
  if (event.code === "ArrowRight" || event.code === "ArrowLeft") {
    event.preventDefault();
    frameIndex = Math.max(0, Math.min(data.frames.length - 1,
      frameIndex + (event.code === "ArrowRight" ? 1 : -1)));
    paint();
  }
});

fetch("/data")
  .then(response => { if (!response.ok) throw Error(`HTTP ${response.status}`); return response.json(); })
  .then(payload => {
    data = payload;
    timeline.max = String(data.frames.length - 1);
    playButton.disabled = false;
    translationMode.dataset.previous = translationMode.value;
    updateTransformDisplay();
    new ResizeObserver(resize).observe(document.querySelector(".panel"));
    resize();
    requestAnimationFrame(tick);
  })
  .catch(error => { progressLabel.textContent = `Could not load poses: ${error.message}`; });
