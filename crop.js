// Hand crop that reproduces src/preprocessing.py exactly:
// landmark_box (10% expand) -> crop_hand (15% context, PIL bilinear resize,
// ImageOps.pad to 224x224 on black). The resize follows Pillow's
// Resample.c fixed-point arithmetic, so crops match the Python pipeline.

export const IMAGE_SIZE = 224;
export const CROP_PAD = 0.15;
export const LANDMARK_EXPAND = 0.10;

// Python's round(): halves go to the even neighbour.
export function pyRound(x) {
  const f = Math.floor(x);
  const d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

export function landmarkBox(landmarks, width, height, expand = LANDMARK_EXPAND) {
  const xs = landmarks.map(p => p.x * width);
  const ys = landmarks.map(p => p.y * height);
  const l = Math.min(...xs), r = Math.max(...xs), t = Math.min(...ys), b = Math.max(...ys);
  const w = r - l, h = b - t;
  return [l - expand * w, t - expand * h, r + expand * w, b + expand * h];
}

const PRECISION_BITS = 32 - 8 - 2;
const ONE = 2 ** PRECISION_BITS;

function bilinear(x) {
  if (x < 0) x = -x;
  return x < 1 ? 1 - x : 0;
}

function coeffs(inSize, outSize) {
  const scale = inSize / outSize;
  const filterscale = Math.max(scale, 1);
  const support = 1.0 * filterscale;
  const ss = 1.0 / filterscale;
  const out = [];
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
    const xmax = Math.min(Math.trunc(center + support + 0.5), inSize) - xmin;
    const k = [];
    let ww = 0;
    for (let x = 0; x < xmax; x++) {
      const w = bilinear((x + xmin - center + 0.5) * ss);
      k.push(w);
      ww += w;
    }
    const ik = k.map(v => {
      const n = ww !== 0 ? v / ww : v;
      return n < 0 ? Math.trunc(-0.5 + n * ONE) : Math.trunc(0.5 + n * ONE);
    });
    out.push({ xmin, k: ik });
  }
  return out;
}

function clip8(v) {
  if (v >= ONE * 256) return 255;
  if (v <= 0) return 0;
  return Math.floor(v / ONE);
}

function passH(src, sw, sh, dw) {
  const cx = coeffs(sw, dw);
  const out = new Uint8ClampedArray(dw * sh * 4);
  for (let y = 0; y < sh; y++) {
    for (let x = 0; x < dw; x++) {
      const { xmin, k } = cx[x];
      let r = ONE / 2, g = ONE / 2, b = ONE / 2;
      for (let i = 0; i < k.length; i++) {
        const o = (y * sw + xmin + i) * 4;
        r += src[o] * k[i]; g += src[o + 1] * k[i]; b += src[o + 2] * k[i];
      }
      const p = (y * dw + x) * 4;
      out[p] = clip8(r); out[p + 1] = clip8(g); out[p + 2] = clip8(b); out[p + 3] = 255;
    }
  }
  return out;
}

function passV(src, sw, sh, dh) {
  const cy = coeffs(sh, dh);
  const out = new Uint8ClampedArray(sw * dh * 4);
  for (let y = 0; y < dh; y++) {
    const { xmin: ymin, k } = cy[y];
    for (let x = 0; x < sw; x++) {
      let r = ONE / 2, g = ONE / 2, b = ONE / 2;
      for (let i = 0; i < k.length; i++) {
        const o = ((ymin + i) * sw + x) * 4;
        r += src[o] * k[i]; g += src[o + 1] * k[i]; b += src[o + 2] * k[i];
      }
      const p = (y * sw + x) * 4;
      out[p] = clip8(r); out[p + 1] = clip8(g); out[p + 2] = clip8(b); out[p + 3] = 255;
    }
  }
  return out;
}

// src: RGBA Uint8ClampedArray (sw x sh). Returns RGBA (dw x dh).
// Pass order follows Pillow: vertical first when the height shrinks more
// than twice as much as the width.
export function resizeBilinear(src, sw, sh, dw, dh) {
  const horizontalFirst = !((sh - dh) > 0 && (sh - dh) > (sw - dw) * 2);
  let cur = src;
  if (horizontalFirst) {
    if (dw !== sw) cur = passH(cur, sw, sh, dw);
    if (dh !== sh) cur = passV(cur, dw, sh, dh);
  } else {
    if (dh !== sh) cur = passV(cur, sw, sh, dh);
    if (dw !== sw) cur = passH(cur, sw, dh, dw);
  }
  return cur;
}

// frame: RGBA Uint8ClampedArray of the mirrored frame (W x H).
// Returns {data, size, coords} or null when the box is too small.
export function cropHand(frame, W, H, box, pad = CROP_PAD, size = IMAGE_SIZE) {
  let [l, t, r, b] = box;
  l = Math.max(0, l); t = Math.max(0, t); r = Math.min(W, r); b = Math.min(H, b);
  const cw = r - l, ch = b - t;
  if (cw < 8 || ch < 8) return null;
  const x0 = Math.max(0, Math.floor(l - pad * cw)), y0 = Math.max(0, Math.floor(t - pad * ch));
  const x1 = Math.min(W, Math.ceil(r + pad * cw)), y1 = Math.min(H, Math.ceil(b + pad * ch));
  const sw = x1 - x0, sh = y1 - y0;
  const region = new Uint8ClampedArray(sw * sh * 4);
  for (let y = 0; y < sh; y++) {
    region.set(frame.subarray(((y0 + y) * W + x0) * 4, ((y0 + y) * W + x1) * 4), y * sw * 4);
  }
  // ImageOps.contain
  let nw = size, nh = size;
  const imRatio = sw / sh;
  if (imRatio !== 1) {
    if (imRatio > 1) nh = pyRound(sh / sw * size);
    else nw = pyRound(sw / sh * size);
  }
  const out = new Uint8ClampedArray(size * size * 4);
  for (let i = 3; i < out.length; i += 4) out[i] = 255;
  if (nw === 0 || nh === 0) return { data: out, size, coords: [x0, y0, x1, y1] };
  const resized = resizeBilinear(region, sw, sh, nw, nh);
  // ImageOps.pad, centered
  const ox = nw !== size ? pyRound((size - nw) * 0.5) : 0;
  const oy = nw === size ? pyRound((size - nh) * 0.5) : 0;
  for (let y = 0; y < nh; y++) {
    out.set(resized.subarray(y * nw * 4, (y + 1) * nw * 4), ((oy + y) * size + ox) * 4);
  }
  return { data: out, size, coords: [x0, y0, x1, y1] };
}
