import { cropHand, landmarkBox } from './crop.js';
import { encodePNG, makeZip } from './zip.js?v=4';

const MP_VERSION = '1.4.0';
const MP_CDN = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`;
const MODEL_CDN = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task';

// Same order and wording as scripts/collect_webcam.py.
const GESTURES = [
  { id: 'fist', emoji: '', name: 'Fist', desc: 'Closed fist' },
  { id: 'palm', emoji: '', name: 'Palm', desc: 'Open palm facing the camera' },
  { id: 'peace', emoji: '', name: 'Peace', desc: 'Peace / victory sign' },
  { id: 'like', emoji: '', name: 'Like', desc: 'Thumbs up' },
  { id: 'one', emoji: '', name: 'One', desc: 'Index finger pointing up' },
  { id: 'no_gesture', emoji: '', name: 'No gesture', desc: 'Relaxed hand, no particular gesture (resting, half-open, moving)' },
];
const TIPS = {
  fist: 'Slowly turn the fist a little left and right, and move it nearer and further from the camera.',
  palm: 'Fingers spread or together, tilt the palm slightly, move around the frame.',
  peace: 'Vary the angle of the V and the distance to the camera.',
  like: 'Thumb clearly up. Rotate the hand a little and change the distance.',
  one: 'Only the index finger up. Try it upright and slightly tilted, close and far.',
  no_gesture: 'Keep the hand visible but relaxed: half-open, resting, scratching, reaching. Avoid making any of the other five gestures.',
};
const TASKS = [
  { id: 'T1', name: 'Ball on ramp', desc: 'Build mode: create a ramp, then a ball above it; the ball rolls down.' },
  { id: 'T2', name: 'Stack', desc: 'Build mode: create two blocks stacked on a platform.' },
  { id: 'T3', name: 'Move object', desc: 'Play mode: grab a ball, carry it onto the platform, release it.' },
  { id: 'T4', name: 'Hit target', desc: 'Place a block; Play mode: spawn a launcher, confirm, aim, charge and hit the block.' },
];
const HAND_CONNECTIONS = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];
const ID_RE = /^[A-Za-z0-9_-]{1,32}$/;

const $ = id => document.getElementById(id);
const state = {
  server: false, status: null, landmarker: null, stream: null, running: false,
  session: null, gi: 0, phase: 'idle', countdownEnd: 0, lastTick: 0, lastHandAt: 0,
  lastCropSmall: null, lastLum: 0, lumSamples: [], preview: null, raf: 0,
};

// ---------------------------------------------------------------- utilities
function beep(freq = 880, ms = 120) {
  try {
    const ctx = beep.ctx || (beep.ctx = new AudioContext());
    const o = ctx.createOscillator(), g = ctx.createGain();
    o.frequency.value = freq; g.gain.value = 0.08;
    o.connect(g).connect(ctx.destination); o.start(); o.stop(ctx.currentTime + ms / 1000);
  } catch { /* audio is optional */ }
}
function download(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 60000);
}
const pad3 = n => String(n).padStart(3, '0');
const gesture = id => GESTURES.find(g => g.id === id);
async function blobToBase64(blob) {
  const buf = new Uint8Array(await blob.arrayBuffer());
  let s = '';
  for (let i = 0; i < buf.length; i += 0x8000) s += String.fromCharCode(...buf.subarray(i, i + 0x8000));
  return btoa(s);
}

// ---------------------------------------------------------------- tabs
document.querySelectorAll('.tab').forEach(b => b.addEventListener('click', () => showTab(b.dataset.tab)));
function showTab(tab) {
  document.querySelectorAll('.tab').forEach(b => b.classList.toggle('active', b.dataset.tab === tab));
  let screen = tab;
  if (tab === 'collect') screen = state.session ? (state.phase === 'review' ? 'review' : 'capture') : 'setup';
  showScreen(screen);
  if (tab === 'data') renderData();
}
function showScreen(id) {
  document.querySelectorAll('.screen').forEach(s => s.classList.toggle('active', s.id === id));
  markSteps(id);
  window.scrollTo(0, 0);
}
function markSteps(id) {
  const order = ['setup', 'capture', 'review'];
  const at = order.indexOf(id);
  $('steps').classList.toggle('hidden', at < 0);
  document.querySelectorAll('#steps li').forEach((li, i) => {
    li.classList.toggle('now', i === at);
    li.classList.toggle('past', i < at);
  });
}

// ---------------------------------------------------------------- server status
async function refreshStatus() {
  try {
    const r = await fetch('/api/status', { cache: 'no-store' });
    if (!r.ok) throw new Error();
    state.status = await r.json();
    state.server = true;
    $('mode-badge').textContent = 'saving into the project';
    $('mode-badge').className = 'badge ok';
  } catch {
    state.server = false;
    enterRemoteMode();
  }
  suggestParticipant();
}
// Hosted on a static site (no serve.py): the participant runs the session alone,
// nothing is uploaded, and the result is a ZIP they send to the researcher.
function enterRemoteMode() {
  document.body.classList.add('remote');
  $('mode-badge').textContent = 'runs in your browser · nothing is uploaded';
  $('mode-badge').className = 'badge ok';
  $('btn-save').classList.add('hidden');
  $('t-save').classList.add('hidden');
  document.querySelectorAll('.tab[data-tab=tasks], .tab[data-tab=data]').forEach(b => b.classList.add('hidden'));
  $('protocol').classList.add('hidden');
  $('remote-help').classList.remove('hidden');
  $('consent-lead').textContent = 'Please read this before starting.';
  $('consent-storage').textContent = 'Nothing is uploaded. The crops stay in this browser until you download them as a ZIP file and send it to the researcher yourself. They are used only to measure how well the model works, are never used to train it, and are not published.';
  $('consent-label').textContent = 'I have read this and agree to take part.';
  $('btn-zip').classList.add('primary');
  $('hero-title').textContent = 'Help test a hand-gesture model';
  $('hero-sub').textContent = 'About ten minutes with your webcam. Everything stays in this browser until you download the ZIP and send it to the researcher.';
  document.querySelector('.consent-text li').textContent = 'Only small square crops around your hand are saved, never the full camera picture. A crop can show a bit of what is right behind your hand, so at the end you look through every crop and can delete any you do not want to share.';
  $('condition').nextElementSibling.textContent = 'Pick the label that best matches your light. If the researcher asks for a second session, choose a different one.';
}
function knownParticipants() {
  const ids = new Set();
  for (const k of Object.keys(state.status?.sessions || {})) ids.add(k.split('/')[0]);
  return ids;
}
function suggestParticipant() {
  const ids = knownParticipants();
  let n = 1;
  while (ids.has(`P${String(n).padStart(2, '0')}`)) n++;
  const next = `P${String(n).padStart(2, '0')}`;
  if (!$('participant').value) $('participant').placeholder = next;
  $('pid-hint').textContent = ids.size ? `already collected: ${[...ids].sort().join(', ')}` : '';
  validateSetup();
}

// ---------------------------------------------------------------- setup
const targetsEl = $('targets');
for (const g of GESTURES) {
  targetsEl.insertAdjacentHTML('beforeend',
    `<label>${g.emoji} ${g.id}<input type="number" min="0" max="500" value="20" data-g="${g.id}"></label>`);
}
document.querySelectorAll('#condition-chips button').forEach(b => b.addEventListener('click', () => {
  $('condition').value = b.dataset.v; validateSetup();
}));
for (const id of ['participant', 'condition', 'consent']) $(id).addEventListener('input', validateSetup);
$('participant').addEventListener('input', () => {
  const p = participantValue() || 'P01';
  $('cmd-normal').textContent = `uv run python main.py --participant ${p}`;
  $('cmd-idle').textContent = `uv run python main.py --participant ${p}-idle`;
});
function participantValue() { return $('participant').value.trim().toUpperCase(); }
function conditionValue() { return $('condition').value.trim().toLowerCase().replace(/\s+/g, '_'); }
function validateSetup() {
  const p = participantValue(), c = conditionValue();
  document.querySelectorAll('#condition-chips button').forEach(b => b.classList.toggle('on', b.dataset.v === c));
  let err = '';
  if (p && !ID_RE.test(p)) err = 'Participant ID: letters, digits, - or _ only.';
  else if (c && !ID_RE.test(c)) err = 'Condition: letters, digits, - or _ only.';
  else if (p && c && state.status?.sessions?.[`${p}/${c}`]) {
    err = `Note: ${p}/${c} already has crops. New crops are added after them.`;
  }
  $('setup-error').textContent = err;
  $('start').disabled = !($('consent').checked && p && c && ID_RE.test(p) && ID_RE.test(c));
}

async function listCameras() {
  try {
    const devs = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'videoinput');
    const sel = $('camera'), cur = sel.value;
    sel.innerHTML = '<option value="">default camera</option>' +
      devs.map((d, i) => `<option value="${d.deviceId}">${d.label || `camera ${i + 1}`}</option>`).join('');
    sel.value = cur;
  } catch { /* ignore */ }
}

// ---------------------------------------------------------------- MediaPipe
async function loadLandmarker() {
  if (state.landmarker) return state.landmarker;
  let vision, wasmBase;
  try {
    vision = await import('./vendor/vision_bundle.mjs'); wasmBase = new URL('./vendor/wasm', location.href).href;
  } catch {
    vision = await import(`${MP_CDN}/vision_bundle.mjs`); wasmBase = `${MP_CDN}/wasm`;
  }
  const fileset = await vision.FilesetResolver.forVisionTasks(wasmBase);
  let modelPath = MODEL_CDN;
  if (state.server && state.status?.model) modelPath = '/model/hand_landmarker.task';
  else {
    try {   // a hosted copy can ship the model next to the page
      const r = await fetch('./vendor/hand_landmarker.task', { method: 'HEAD' });
      if (r.ok) modelPath = new URL('./vendor/hand_landmarker.task', location.href).href;
    } catch { /* use the CDN */ }
  }
  state.landmarker = await vision.HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: modelPath, delegate: 'CPU' },
    runningMode: 'VIDEO', numHands: 1,
    minHandDetectionConfidence: 0.5, minTrackingConfidence: 0.5,
  });
  return state.landmarker;
}

async function startCamera() {
  stopCamera();
  const deviceId = $('camera').value;
  const video = { width: { ideal: 640 }, height: { ideal: 480 } };   // same as the app
  if (deviceId) video.deviceId = { exact: deviceId };
  else video.facingMode = 'user';
  state.stream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
  const v = $('video');
  v.srcObject = state.stream;
  await v.play();
  listCameras();
}
function stopCamera() {
  state.running = false;
  cancelAnimationFrame(state.raf);
  state.stream?.getTracks().forEach(t => t.stop());
  state.stream = null;
}

$('start').addEventListener('click', async () => {
  $('start').disabled = true;
  $('setup-error').textContent = '';
  try {
    $('start').textContent = 'Loading hand tracker…';
    await loadLandmarker();
    $('start').textContent = 'Opening camera…';
    await startCamera();
  } catch (e) {
    $('setup-error').textContent = e.name === 'NotAllowedError'
      ? 'Camera permission was refused. Allow the camera for this page and try again.'
      : `Could not start: ${e.message || e}`;
    $('start').textContent = 'Start camera';
    validateSetup();
    return;
  }
  $('start').textContent = 'Start camera';
  const targets = {};
  document.querySelectorAll('#targets input').forEach(i => { targets[i.dataset.g] = Math.max(0, parseInt(i.value, 10) || 0); });
  const track = state.stream.getVideoTracks()[0];
  const ts = track.getSettings();
  state.session = {
    participant: participantValue(), condition: conditionValue(),
    consent: { given: true, at: new Date().toISOString(), text_version: 'web_collect-1' },
    started_at: new Date().toISOString(),
    camera: { label: track.label, width: ts.width, height: ts.height },
    settings: {
      targets, interval_s: parseFloat($('interval').value) || 0.35,
      countdown_s: parseInt($('countdown').value, 10) || 0,
      both_hands: $('both-hands').checked, dedupe: $('dedupe').checked,
      auto_advance: $('auto-advance').checked,
    },
    items: [], missed_ticks: 0, duplicates_skipped: 0,
  };
  state.gi = GESTURES.findIndex(g => targets[g.id] > 0);
  if (state.gi < 0) state.gi = 0;
  state.phase = 'ready';
  showScreen('capture');
  state.running = true;
  loop();
  renderPrompt();
});

// ---------------------------------------------------------------- capture loop
const frameCanvas = $('frame');
const fctx = frameCanvas.getContext('2d', { willReadFrequently: true });
const view = $('view');
const vctx = view.getContext('2d');
const lumCanvas = document.createElement('canvas');
lumCanvas.width = 64; lumCanvas.height = 48;
const lctx = lumCanvas.getContext('2d', { willReadFrequently: true });
const previewCtx = $('crop-preview').getContext('2d');
let lastVideoTime = -1, lastLumAt = 0, lastPreviewAt = 0;

function loop() {
  if (!state.running) return;
  state.raf = requestAnimationFrame(loop);
  const v = $('video');
  if (v.readyState < 2 || v.currentTime === lastVideoTime) return;
  lastVideoTime = v.currentTime;
  const W = v.videoWidth, H = v.videoHeight;
  if (frameCanvas.width !== W) { frameCanvas.width = view.width = W; frameCanvas.height = view.height = H; }
  // Mirror first, as cv2.flip(frame, 1) in the Python pipeline.
  fctx.setTransform(-1, 0, 0, 1, W, 0);
  fctx.drawImage(v, 0, 0, W, H);
  fctx.setTransform(1, 0, 0, 1, 0, 0);
  const now = performance.now();
  const res = state.landmarker.detectForVideo(frameCanvas, now);
  const lms = res.landmarks?.[0];
  vctx.drawImage(frameCanvas, 0, 0);

  if (now - lastLumAt > 400) {
    lastLumAt = now;
    lctx.drawImage(frameCanvas, 0, 0, 64, 48);
    const d = lctx.getImageData(0, 0, 64, 48).data;
    let s = 0;
    for (let i = 0; i < d.length; i += 4) s += 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
    state.lastLum = s / (64 * 48);
    renderMeters();
  }

  let box = null;
  if (lms) {
    state.lastHandAt = now;
    box = landmarkBox(lms, W, H);
    drawHand(lms, box, W, H);
  }
  const det = now - state.lastHandAt < 250;
  $('det-text').textContent = det ? 'yes' : 'no hand';
  $('det-text').style.color = det ? 'var(--ok)' : 'var(--bad)';

  // Phases
  if (state.phase === 'countdown') {
    const left = Math.ceil((state.countdownEnd - now) / 1000);
    if (left <= 0) { state.phase = 'capturing'; state.lastTick = 0; beep(1200, 150); renderPrompt(); }
    else if ($('overlay').textContent !== String(left)) { $('overlay').textContent = left; beep(700, 80); }
  }
  const warn = $('warn');
  if (state.phase === 'capturing') {
    warn.classList.toggle('hidden', det);
    warn.textContent = 'No hand found: keep it in view, not too close, with enough light';
    if (now - state.lastTick >= state.session.settings.interval_s * 1000) {
      state.lastTick = now;
      captureTick(box, W, H);
    }
  } else {
    warn.classList.add('hidden');
  }
  if (box && state.phase !== 'capturing' && now - lastPreviewAt > 150) {
    lastPreviewAt = now;
    const crop = cropHand(fctx.getImageData(0, 0, W, H).data, W, H, box);
    if (crop) previewCtx.putImageData(new ImageData(crop.data, 224, 224), 0, 0);
  }
}

function drawHand(lms, box, W, H) {
  vctx.lineWidth = Math.max(2, W / 320);
  vctx.strokeStyle = 'rgba(255,255,255,.75)';
  vctx.beginPath();
  for (const [a, b] of HAND_CONNECTIONS) {
    vctx.moveTo(lms[a].x * W, lms[a].y * H); vctx.lineTo(lms[b].x * W, lms[b].y * H);
  }
  vctx.stroke();
  vctx.fillStyle = '#C8D9E6';
  for (const p of lms) { vctx.beginPath(); vctx.arc(p.x * W, p.y * H, W / 220, 0, 7); vctx.fill(); }
  vctx.strokeStyle = state.phase === 'capturing' ? '#E05A4F' : '#C8D9E6';
  vctx.lineWidth = Math.max(3, W / 200);
  const [l, t, r, b] = box;
  vctx.strokeRect(l, t, r - l, b - t);
}

function smallSignature(data) {
  // 16x16 grey thumbnail of a 224x224 RGBA crop, for near-duplicate checks
  const out = new Float32Array(256);
  for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) {
    const o = ((y * 14 + 7) * 224 + (x * 14 + 7)) * 4;
    out[y * 16 + x] = (data[o] + data[o + 1] + data[o + 2]) / 3;
  }
  return out;
}

function captureTick(box, W, H) {
  const s = state.session, g = GESTURES[state.gi];
  if (!box) { s.missed_ticks++; return; }
  const crop = cropHand(fctx.getImageData(0, 0, W, H).data, W, H, box);
  if (!crop) { s.missed_ticks++; return; }
  previewCtx.putImageData(new ImageData(crop.data, 224, 224), 0, 0);
  if (s.settings.dedupe) {
    const sig = smallSignature(crop.data);
    if (state.lastCropSmall) {
      let diff = 0;
      for (let i = 0; i < 256; i++) diff += Math.abs(sig[i] - state.lastCropSmall[i]);
      if (diff / 256 < 2.5) { s.duplicates_skipped++; return; }
    }
    state.lastCropSmall = sig;
  }
  const item = { label: g.id, time: Date.now() / 1000, lum: Math.round(state.lastLum), box: box.map(v => Math.round(v)),
                 frame: [W, H], hand: state.handHalf || 1, excluded: false, blob: null, url: null };
  s.items.push(item);
  encodePNG(crop.data, 224, 224).then(b => { item.blob = b; item.url = URL.createObjectURL(b); });
  afterCapture();
}

function countOf(id, includeExcluded = true) {
  return state.session.items.filter(i => i.label === id && (includeExcluded || !i.excluded)).length;
}

function afterCapture() {
  const s = state.session, g = GESTURES[state.gi];
  const n = countOf(g.id), target = s.settings.targets[g.id];
  if (s.settings.both_hands && state.handHalf !== 2 && n >= Math.ceil(target / 2) && n < target) {
    state.phase = 'switch'; state.handHalf = 2; beep(500, 200);
  } else if (n >= target) {
    beep(1500, 120); setTimeout(() => beep(1800, 160), 140);
    state.phase = 'done';
    if (s.settings.auto_advance) setTimeout(() => { if (state.phase === 'done') nextGesture(); }, 1200);
  }
  renderPrompt();
}

function startGesture() {
  try { beep.ctx = beep.ctx || new AudioContext(); beep.ctx.resume(); } catch { /* iOS unlocks audio on a tap */ }
  if (state.phase === 'ready' || state.phase === 'switch' || state.phase === 'done' || state.phase === 'paused') {
    const g = GESTURES[state.gi];
    if (state.phase === 'ready' || state.phase === 'done') state.handHalf = 1;
    if (state.phase === 'done') state.session.settings.targets[g.id] = countOf(g.id) + 10; // collect 10 more
    state.lastCropSmall = null;
    const cd = state.session.settings.countdown_s;
    state.phase = cd > 0 ? 'countdown' : 'capturing';
    state.countdownEnd = performance.now() + cd * 1000;
    state.lastTick = 0;
    renderPrompt();
  } else if (state.phase === 'capturing' || state.phase === 'countdown') {
    state.phase = 'paused'; renderPrompt();
  }
}
function nextGesture() {
  const t = state.session.settings.targets;
  let i = state.gi + 1;
  while (i < GESTURES.length && countOf(GESTURES[i].id) >= t[GESTURES[i].id]) i++;
  if (i >= GESTURES.length) {
    const left = GESTURES.findIndex(g => countOf(g.id) < t[g.id]);
    if (left < 0) { state.phase = 'complete'; renderPrompt(); beep(1000, 300); return; }
    i = left;
  }
  state.gi = i; state.phase = 'ready'; state.handHalf = 1; renderPrompt();
}
function selectGesture(i) {
  if (state.phase === 'capturing' || state.phase === 'countdown') return;
  state.gi = i;
  const g = GESTURES[i], t = state.session.settings.targets;
  if (countOf(g.id) >= t[g.id]) t[g.id] = countOf(g.id) + 10;
  state.phase = 'ready'; state.handHalf = 1; renderPrompt();
}
function redoGesture() {
  if (state.phase === 'capturing' || state.phase === 'countdown') return;
  const g = GESTURES[state.gi];
  const n = countOf(g.id);
  if (n && !confirmInline(`Delete the ${n} ${g.id} crops of this session and record them again?`)) return;
  state.session.items = state.session.items.filter(it => {
    if (it.label === g.id) { if (it.url) URL.revokeObjectURL(it.url); return false; }
    return true;
  });
  state.phase = 'ready'; state.handHalf = 1; renderPrompt();
}
// A two-click confirmation on the Redo button instead of a browser dialog.
let confirmArmed = 0;
function confirmInline(msg) {
  if (Date.now() - confirmArmed < 4000) { confirmArmed = 0; $('btn-redo').innerHTML = 'Redo <kbd>R</kbd>'; return true; }
  confirmArmed = Date.now();
  $('btn-redo').textContent = 'Click again to delete';
  $('btn-redo').title = msg;
  setTimeout(() => { $('btn-redo').innerHTML = 'Redo <kbd>R</kbd>'; }, 4000);
  return false;
}

function renderPrompt() {
  const s = state.session; if (!s) return;
  const g = GESTURES[state.gi], target = s.settings.targets[g.id], n = countOf(g.id);
  $('g-emoji').textContent = g.emoji;
  $('g-name').textContent = g.name;
  $('g-desc').textContent = g.desc;
  $('g-tip').textContent = TIPS[g.id];
  $('g-bar').style.width = `${Math.min(100, (100 * n) / Math.max(1, target))}%`;
  $('g-count').textContent = `${n} / ${target} crops`;
  const ov = $('overlay'), go = $('btn-go');
  ov.className = 'overlay'; ov.textContent = '';
  const goLabel = t => { go.innerHTML = `${t} <kbd>Space</kbd>`; };
  switch (state.phase) {
    case 'ready': goLabel('Start'); ov.classList.add('msg-big'); ov.textContent = `${g.emoji} ${g.name}: press Space when ready`; break;
    case 'countdown': goLabel('Pause'); break;
    case 'capturing': goLabel('Pause'); break;
    case 'paused': goLabel('Resume'); ov.classList.add('msg-big'); ov.textContent = 'Paused'; break;
    case 'switch': goLabel('Continue'); ov.classList.add('msg-big'); ov.textContent = 'Switch to your other hand, then press Space'; break;
    case 'done': goLabel('10 more'); ov.classList.add('msg-big'); ov.textContent = `${g.name} done`; break;
    case 'complete': goLabel('10 more'); ov.classList.add('msg-big'); ov.textContent = 'All gestures done. Press Finish to review.'; break;
  }
  $('btn-skip').disabled = $('btn-redo').disabled = ['capturing', 'countdown'].includes(state.phase);
  renderCounts();
  renderMeters();
}

function renderCounts() {
  const s = state.session;
  $('counts').innerHTML = GESTURES.map((g, i) => {
    const n = countOf(g.id), t = s.settings.targets[g.id];
    return `<div class="counts-row${i === state.gi ? ' current' : ''}${n >= t && t > 0 ? ' done' : ''}" data-i="${i}">
      <span>${g.emoji}</span><div><div class="small">${g.id}</div><div class="bar"><div style="width:${Math.min(100, 100 * n / Math.max(1, t))}%"></div></div></div>
      <span class="n">${n}/${t}</span></div>`;
  }).join('');
  $('counts').querySelectorAll('.counts-row').forEach(r => r.addEventListener('click', () => selectGesture(+r.dataset.i)));
}

function renderMeters() {
  const lum = state.lastLum;
  $('lum-bar').style.width = `${(100 * lum) / 255}%`;
  $('lum-bar').style.background = lum < 50 ? 'var(--warn)' : lum > 200 ? 'var(--warn)' : 'var(--teal)';
  $('lum-text').textContent = `${Math.round(lum)} / 255 · ${lum < 50 ? 'very dark' : lum < 90 ? 'dim' : lum < 170 ? 'normal' : lum < 200 ? 'bright' : 'very bright'}`;
  const s = state.session;
  if (s) {
    $('sess-text').innerHTML = `${s.participant} / ${s.condition}<br>${s.items.length} crops · ${s.missed_ticks} no-hand ticks${s.settings.dedupe ? ` · ${s.duplicates_skipped} duplicates skipped` : ''}`;
  }
}

$('btn-go').addEventListener('click', startGesture);
$('btn-skip').addEventListener('click', () => { if (!$('btn-skip').disabled) nextGesture(); });
$('btn-redo').addEventListener('click', () => { if (!$('btn-redo').disabled) redoGesture(); });
$('btn-finish').addEventListener('click', finishCapture);
document.addEventListener('keydown', e => {
  if (!$('capture').classList.contains('active') || e.target.matches('input, select, textarea')) return;
  if (e.code === 'Space') { e.preventDefault(); startGesture(); }
  else if (e.key === 's' || e.key === 'S') $('btn-skip').click();
  else if (e.key === 'r' || e.key === 'R') $('btn-redo').click();
  else if (e.key === 'Escape') finishCapture();
});

// ---------------------------------------------------------------- review & save
function finishCapture() {
  if (!state.session) return;
  stopCamera();
  state.phase = 'review';
  showScreen('review');
  $('save-msg').textContent = ''; $('save-msg').className = 'msg';
  $('after-save').classList.add('hidden');
  $('btn-save').disabled = false;
  $('zip-fallback').classList.add('hidden');
  // PNG encoding is asynchronous; wait for the last crops before drawing thumbnails
  const wait = () => state.session.items.every(i => i.blob) ? renderReview() : setTimeout(wait, 50);
  wait();
}

function renderReview() {
  const s = state.session;
  $('review-grid').innerHTML = GESTURES.map(g => {
    const items = s.items.map((it, idx) => ({ it, idx })).filter(x => x.it.label === g.id);
    if (!items.length) return `<div class="rg"><h3>${g.emoji} ${g.id} · none</h3></div>`;
    return `<div class="rg"><h3>${g.emoji} ${g.id} · <span data-c="${g.id}"></span></h3><div class="thumbs">${
      items.map(({ it, idx }) => `<img src="${it.url}" data-idx="${idx}" class="${it.excluded ? 'out' : ''}" title="${g.id} #${idx}">`).join('')
    }</div></div>`;
  }).join('');
  $('review-grid').querySelectorAll('img').forEach(img => img.addEventListener('click', () => {
    const it = s.items[+img.dataset.idx];
    it.excluded = !it.excluded;
    img.classList.toggle('out', it.excluded);
    renderReviewSummary();
  }));
  renderReviewSummary();
}
function renderReviewSummary() {
  const s = state.session;
  const kept = s.items.filter(i => !i.excluded).length;
  for (const el of document.querySelectorAll('[data-c]')) {
    const id = el.dataset.c;
    el.textContent = `${countOf(id, false)} kept of ${countOf(id)}`;
  }
  scheduleZip();
  $('review-summary').innerHTML = `<strong>${s.participant} / ${s.condition}</strong><br>${kept} kept · ${s.items.length - kept} excluded`;
}

function sessionRecord(files) {
  const s = state.session;
  const kept = s.items.filter(i => !i.excluded);
  const lum = {};
  for (const g of GESTURES) {
    const xs = kept.filter(i => i.label === g.id).map(i => i.lum);
    if (xs.length) lum[g.id] = Math.round(xs.reduce((a, b) => a + b, 0) / xs.length);
  }
  return {
    tool: 'web_collect', participant: s.participant, condition: s.condition, consent: s.consent,
    started_at: s.started_at, finished_at: new Date().toISOString(), camera: s.camera, settings: s.settings,
    missed_ticks: s.missed_ticks, duplicates_skipped: s.duplicates_skipped,
    excluded: s.items.length - kept.length, mean_brightness: lum,
    ...(files ? { items: files } : {}),
  };
}

$('btn-save').addEventListener('click', async () => {
  const s = state.session;
  const kept = s.items.filter(i => !i.excluded);
  if (!kept.length) { setMsg('save-msg', 'Nothing to save: every crop is excluded.', 'bad'); return; }
  $('btn-save').disabled = true;
  setMsg('save-msg', `Saving ${kept.length} crops…`);
  try {
    const items = [];
    for (const it of kept) items.push({ label: it.label, time: it.time, png: await blobToBase64(it.blob) });
    const r = await fetch('/api/save', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ participant: s.participant, condition: s.condition, items, session: sessionRecord() }),
    });
    const out = await r.json();
    if (!r.ok) throw new Error(out.error || r.statusText);
    state.status = out.status;
    const total = Object.values(out.saved).reduce((a, b) => a + b, 0);
    setMsg('save-msg', `Saved ${total} crops to datasets/webcam/${s.participant}/${s.condition}/ and added them to webcam_manifest.csv.`, 'ok');
    s.saved = true;
    $('after-save').classList.remove('hidden');
  } catch (e) {
    $('btn-save').disabled = false;
    setMsg('save-msg', `Save failed: ${e.message}. Use Download ZIP so nothing is lost.`, 'bad');
  }
});

// The ZIP is built ahead of time so the tap on "Download ZIP" can start the
// download synchronously: iPad/iPhone Safari ignores downloads that start
// after an await, because the tap no longer counts as a user gesture.
let zipJob = 0, zipTimer = 0;
function scheduleZip() {
  clearTimeout(zipTimer);
  zipJob++;   // a ZIP being built for the old selection is dropped
  $('btn-zip').disabled = true; $('btn-zip').textContent = 'Preparing ZIP…';
  zipTimer = setTimeout(prepareZip, 250);
}
async function prepareZip() {
  const job = ++zipJob, s = state.session;
  if (!s) return;
  const btn = $('btn-zip');
  btn.disabled = true; btn.textContent = 'Preparing ZIP…';
  const kept = s.items.filter(i => !i.excluded);
  const files = [], list = [], per = {};
  for (const it of kept) {
    per[it.label] = (per[it.label] ?? -1) + 1;
    const name = `crops/${it.label}/${pad3(per[it.label])}.png`;
    files.push({ name, data: new Uint8Array(await it.blob.arrayBuffer()) });
    list.push({ file: name, label: it.label, time: it.time });
  }
  if (job !== zipJob) return;   // the selection changed meanwhile
  files.push({ name: 'session.json', data: new TextEncoder().encode(JSON.stringify(sessionRecord(list), null, 1)) });
  if (state.zip?.url) { const old = state.zip.url; setTimeout(() => URL.revokeObjectURL(old), 60000); }
  const name = `web_session_${s.participant}_${s.condition}.zip`;
  const blob = makeZip(files);
  state.zip = { blob, name, count: kept.length, url: URL.createObjectURL(blob) };
  const link = $('zip-link');
  link.href = state.zip.url; link.download = name;
  btn.textContent = 'Download ZIP';
  btn.disabled = kept.length === 0;
}

const isIOS = () => /iPad|iPhone|iPod/.test(navigator.userAgent) ||
  (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);   // iPadOS reports a Mac

function zipDelivered(how) {
  const s = state.session, z = state.zip;
  setMsg('save-msg', state.server
    ? `${how} ${z.count} crops. Import with: uv run python web_collect/serve.py --import ${z.name}`
    : `${how} ${z.name} (${z.count} crops). Please send this file to the researcher. Thank you!`, 'ok');
  s.saved = s.saved || 'zip';
  $('after-save').classList.remove('hidden');
}

$('btn-zip').addEventListener('click', () => {
  const z = state.zip;
  if (!z || $('btn-zip').disabled) return;
  $('zip-fallback').classList.remove('hidden');
  if (isIOS() && navigator.canShare) {
    // Share sheet: "Save to Files", Mail, AirDrop… all in one step on iPad.
    const file = new File([z.blob], z.name, { type: 'application/zip' });
    if (navigator.canShare({ files: [file] })) {
      navigator.share({ files: [file], title: z.name })
        .then(() => zipDelivered('Shared'))
        .catch(e => {
          if (e.name !== 'AbortError') setMsg('save-msg', 'Sharing did not work. Tap the link below to save the ZIP instead.', 'bad');
        });
      return;
    }
  }
  $('zip-link').click();
  zipDelivered('Downloaded');
});
$('zip-link').addEventListener('click', e => {
  if (!state.zip) { e.preventDefault(); return; }
  if (e.isTrusted) zipDelivered('Saved');
});

$('btn-back').addEventListener('click', async () => {
  try { await startCamera(); } catch (e) { setMsg('save-msg', `Camera: ${e.message}`, 'bad'); return; }
  state.phase = 'ready'; showScreen('capture'); state.running = true; loop(); renderPrompt();
});
$('btn-next-cond').addEventListener('click', () => resetSession(true));
$('btn-new-part').addEventListener('click', () => resetSession(false));
function resetSession(keepParticipant) {
  state.session?.items.forEach(i => i.url && URL.revokeObjectURL(i.url));
  state.session = null; state.phase = 'idle';
  $('condition').value = '';
  if (!keepParticipant) { $('participant').value = ''; $('consent').checked = false; }
  showScreen('setup');
  refreshStatus();
}
function setMsg(id, text, kind = '') { $(id).textContent = text; $(id).className = `msg ${kind}`; }

window.addEventListener('beforeunload', e => {
  if (state.session && state.session.items.length && !state.session.saved) { e.preventDefault(); e.returnValue = ''; }
});

// ---------------------------------------------------------------- scripted tasks
const taskState = TASKS.map(() => ({ start: 0, elapsed: 0, running: false }));
$('task-rows').innerHTML = TASKS.map((t, i) => `<tr>
  <td><strong>${t.id} ${t.name}</strong><div class="task-desc">${t.desc}</div></td>
  <td><span class="timer" id="tt${i}">0.0 s</span> <button data-t="${i}" class="t-btn">Start</button></td>
  <td><input type="number" min="1" value="1" id="ta${i}"></td>
  <td><input type="number" min="0" value="0" id="tu${i}"></td>
  <td><select id="ts${i}"><option value="">not run</option><option value="1">success</option><option value="0">failed</option></select></td>
</tr>`).join('');
document.querySelectorAll('.t-btn').forEach(b => b.addEventListener('click', () => {
  const i = +b.dataset.t, ts = taskState[i];
  if (ts.running) { ts.elapsed += (performance.now() - ts.start) / 1000; ts.running = false; b.textContent = 'Resume'; }
  else { ts.start = performance.now(); ts.running = true; b.textContent = 'Stop'; }
}));
setInterval(() => taskState.forEach((ts, i) => {
  const e = ts.elapsed + (ts.running ? (performance.now() - ts.start) / 1000 : 0);
  $(`tt${i}`).textContent = `${e.toFixed(1)} s`;
}), 100);
function taskRows() {
  const p = $('t-participant').value.trim().toUpperCase();
  if (!ID_RE.test(p)) throw new Error('Enter a participant ID first.');
  return TASKS.map((t, i) => ({ t, i })).filter(({ i }) => $(`ts${i}`).value !== '').map(({ t, i }) => {
    const ts = taskState[i];
    return {
      participant: p, task: t.id, success: $(`ts${i}`).value === '1',
      time_s: +(ts.elapsed + (ts.running ? (performance.now() - ts.start) / 1000 : 0)).toFixed(1),
      attempts: Math.max(1, parseInt($(`ta${i}`).value, 10) || 1),
      unintended_actions: Math.max(0, parseInt($(`tu${i}`).value, 10) || 0),
    };
  });
}
function resetTasks() {
  TASKS.forEach((_, i) => {
    taskState[i] = { start: 0, elapsed: 0, running: false };
    $(`ta${i}`).value = 1; $(`tu${i}`).value = 0; $(`ts${i}`).value = '';
    document.querySelector(`.t-btn[data-t="${i}"]`).textContent = 'Start';
  });
}
$('t-save').addEventListener('click', async () => {
  try {
    const rows = taskRows();
    if (!rows.length) throw new Error('Set Success to "success" or "failed" for at least one task.');
    const r = await fetch('/api/tasks', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ rows }) });
    const out = await r.json();
    if (!r.ok) throw new Error(out.error);
    setMsg('t-msg', `Added ${out.saved} rows to ${out.path}.`, 'ok');
    resetTasks();
  } catch (e) { setMsg('t-msg', e.message, 'bad'); }
});
$('t-csv').addEventListener('click', () => {
  try {
    const rows = taskRows();
    const csv = 'participant,task,success,time_s,attempts,unintended_actions\n' +
      rows.map(r => [r.participant, r.task, r.success ? 1 : 0, r.time_s, r.attempts, r.unintended_actions].join(',')).join('\n') + '\n';
    download(new Blob([csv], { type: 'text/csv' }), `tasks_${rows[0]?.participant || 'P'}.csv`);
    setMsg('t-msg', 'Downloaded. Append these rows to results/system/tasks.csv.', 'ok');
  } catch (e) { setMsg('t-msg', e.message, 'bad'); }
});

// ---------------------------------------------------------------- data overview
async function renderData() {
  await refreshStatus();
  if (!state.server) { $('data-table').textContent = 'Start the page with web_collect/serve.py to see the project data.'; return; }
  const st = state.status;
  $('manifest-path').textContent = st.manifest;
  const keys = Object.keys(st.sessions).sort();
  if (!keys.length) { $('data-table').textContent = 'No webcam crops yet.'; }
  else {
    const totals = Object.fromEntries(st.classes.map(c => [c, 0]));
    const rows = keys.map(k => {
      const [p, c] = k.split('/'); const n = st.sessions[k];
      st.classes.forEach(cl => { totals[cl] += n[cl]; });
      const sum = st.classes.reduce((a, cl) => a + n[cl], 0);
      return `<tr><td>${p}</td><td>${c}</td>${st.classes.map(cl => `<td class="num">${n[cl]}</td>`).join('')}<td class="num"><strong>${sum}</strong></td></tr>`;
    }).join('');
    const all = Object.values(totals).reduce((a, b) => a + b, 0);
    const parts = new Set(keys.map(k => k.split('/')[0])).size;
    const conds = new Set(keys.map(k => k.split('/')[1]));
    $('data-table').innerHTML = `<p>${all} crops · ${parts} participants · conditions: ${[...conds].join(', ')}</p>
      <table><thead><tr><th>Participant</th><th>Condition</th>${st.classes.map(c => `<th class="num">${c}</th>`).join('')}<th class="num">Total</th></tr></thead>
      <tbody>${rows}<tr><td colspan="2"><strong>Total</strong></td>${st.classes.map(c => `<td class="num"><strong>${totals[c]}</strong></td>`).join('')}<td class="num"><strong>${all}</strong></td></tr></tbody></table>`;
  }
  $('data-tasks').innerHTML = st.tasks.length
    ? `<table><thead><tr><th>Participant</th><th>Task</th><th>Success</th><th class="num">Time (s)</th><th class="num">Attempts</th><th class="num">Unintended</th></tr></thead><tbody>${
      st.tasks.map(t => `<tr><td>${t.participant}</td><td>${t.task}</td><td>${t.success === '1' ? 'yes' : 'no'}</td><td class="num">${t.time_s}</td><td class="num">${t.attempts}</td><td class="num">${t.unintended_actions}</td></tr>`).join('')}</tbody></table>`
    : 'None yet.';
}

// ---------------------------------------------------------------- init
markSteps('setup');
{
  const q = new URLSearchParams(location.search);
  const p = (q.get('p') || location.hash.slice(1)).toUpperCase();
  if (ID_RE.test(p)) $('participant').value = p;
  const c = (q.get('c') || '').toLowerCase();
  if (ID_RE.test(c)) $('condition').value = c;
  $('participant').dispatchEvent(new Event('input'));
}
refreshStatus();
listCameras();
if (!navigator.mediaDevices?.getUserMedia) {
  $('setup-error').textContent = 'This browser cannot open the camera here. Use Chrome, Edge or Firefox on http://localhost.';
}
window.__webCollect = state;   // for automated tests
