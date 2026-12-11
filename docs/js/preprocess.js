// Browser port of utils/preprocessing.py (ROI extraction) and utils/prediction.py
// (smoothing + threshold). Pure functions, no DOM: the same file is unit-tested in
// Node against OpenCV/Python. Keep in sync with the Python implementation.

/** Python's round(): round half to even (banker's rounding). */
export function pyRound(x) {
  if (Math.abs(x % 1) === 0.5) return 2 * Math.round(x / 2);
  return Math.round(x);
}

/**
 * Tight pixel bbox around the hand(s), like landmarks_to_bbox() in Python.
 * landmarks: array of hands, each an array of {x, y} normalised to [0, 1].
 * Python multiplies float32 landmarks by the image size in float32, so Math.fround
 * is used to reproduce the same rounding.
 */
export function landmarksToBBox(hands, width, height, multiHand = "union") {
  if (!hands || hands.length === 0) return null;
  const pts = (multiHand === "union" ? hands : hands.slice(0, 1)).flat();
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const p of pts) {
    const x = Math.fround(p.x), y = Math.fround(p.y);
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const f32 = (v, s) => Math.fround(Math.fround(v) * s);
  return [pyRound(f32(minX, width)), pyRound(f32(minY, height)),
          pyRound(f32(maxX, width)), pyRound(f32(maxY, height))];
}

/** Square box with padding around the tight box, like expand_bbox() in Python. */
export function expandBBox(box, paddingRatio = 0.25, square = true) {
  const [x1, y1, x2, y2] = box;
  const w = Math.max(x2 - x1, 1), h = Math.max(y2 - y1, 1);
  const cx = (x1 + x2) / 2.0, cy = (y1 + y2) / 2.0;
  let halfW, halfH;
  if (square) {
    const side = Math.max(w, h) * (1.0 + 2.0 * paddingRatio);
    halfW = halfH = side / 2.0;
  } else {
    halfW = w * (1.0 + 2.0 * paddingRatio) / 2.0;
    halfH = h * (1.0 + 2.0 * paddingRatio) / 2.0;
  }
  return [pyRound(cx - halfW), pyRound(cy - halfH), pyRound(cx + halfW), pyRound(cy + halfH)];
}

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const cvRound = (v) => pyRound(v); // OpenCV rounds half to even (lrint)
const sat = (v) => clamp(cvRound(v), 0, 255);

// OpenCV computeResizeAreaTab: per destination index, list of [srcIndex, weight]
function areaTab(ssize, dsize, scale) {
  const tab = [];
  for (let dx = 0; dx < dsize; dx++) {
    const fsx1 = dx * scale, fsx2 = fsx1 + scale;
    const cellWidth = Math.min(scale, ssize - fsx1);
    let sx1 = Math.ceil(fsx1), sx2 = Math.floor(fsx2);
    sx2 = Math.min(sx2, ssize - 1);
    sx1 = Math.min(sx1, sx2);
    const row = [];
    if (sx1 - fsx1 > 1e-3) row.push([sx1 - 1, (sx1 - fsx1) / cellWidth]);
    for (let sx = sx1; sx < sx2; sx++) row.push([sx, 1.0 / cellWidth]);
    if (fsx2 - sx2 > 1e-3) row.push([sx2, Math.min(Math.min(fsx2 - sx2, 1.0), cellWidth) / cellWidth]);
    tab.push(row);
  }
  return tab;
}

// OpenCV INTER_LINEAR source index/weights per destination index (border = replicate)
function linearTab(ssize, dsize, scale) {
  const tab = [];
  for (let dx = 0; dx < dsize; dx++) {
    let fx = (dx + 0.5) * scale - 0.5;
    let sx = Math.floor(fx);
    fx -= sx;
    if (sx < 0) { fx = 0; sx = 0; }
    if (sx >= ssize - 1) { fx = 0; sx = ssize - 1; }
    tab.push([sx, Math.min(sx + 1, ssize - 1), 1 - fx, fx]);
  }
  return tab;
}

/**
 * Crop `box` from an RGBA frame with replicate border (cv2.copyMakeBorder REPLICATE)
 * and resize it to size×size like resize_square(): INTER_AREA when shrinking,
 * INTER_LINEAR otherwise. Returns Uint8ClampedArray RGB (size*size*3).
 */
export function cropResizeRGB(rgba, frameW, frameH, box, size = 128) {
  const [x1, y1, x2, y2] = box;
  const cw = x2 - x1, ch = y2 - y1;
  if (cw <= 0 || ch <= 0) throw new Error(`Invalid ROI box: ${box}`);
  // pixel accessor of the (virtual) padded crop
  const px = (cx, cy, c) => {
    const sx = clamp(x1 + cx, 0, frameW - 1), sy = clamp(y1 + cy, 0, frameH - 1);
    return rgba[(sy * frameW + sx) * 4 + c];
  };
  const out = new Uint8ClampedArray(size * size * 3);
  const sxScale = cw / size, syScale = ch / size;
  const useArea = Math.max(cw, ch) > size && sxScale >= 1 && syScale >= 1;
  if (useArea) {
    const tx = areaTab(cw, size, sxScale), ty = areaTab(ch, size, syScale);
    for (let dy = 0; dy < size; dy++) {
      for (let dx = 0; dx < size; dx++) {
        let r = 0, g = 0, b = 0;
        for (const [sy, wy] of ty[dy]) {
          for (const [sx, wx] of tx[dx]) {
            const wgt = wx * wy;
            r += px(sx, sy, 0) * wgt; g += px(sx, sy, 1) * wgt; b += px(sx, sy, 2) * wgt;
          }
        }
        const o = (dy * size + dx) * 3;
        out[o] = sat(r); out[o + 1] = sat(g); out[o + 2] = sat(b);
      }
    }
  } else {
    const tx = linearTab(cw, size, sxScale), ty = linearTab(ch, size, syScale);
    for (let dy = 0; dy < size; dy++) {
      const [sy0, sy1, wy0, wy1] = ty[dy];
      for (let dx = 0; dx < size; dx++) {
        const [sx0, sx1, wx0, wx1] = tx[dx];
        const o = (dy * size + dx) * 3;
        for (let c = 0; c < 3; c++) {
          const v = (px(sx0, sy0, c) * wx0 + px(sx1, sy0, c) * wx1) * wy0 +
                    (px(sx0, sy1, c) * wx0 + px(sx1, sy1, c) * wx1) * wy1;
          out[o + c] = sat(v);
        }
      }
    }
  }
  return out;
}

/**
 * Full webcam preprocessing (extract_hand_roi with allow_fallback=False).
 * Returns {status: "hand", box, roi} or {status: "no_hand"}.
 */
export function extractHandROI(rgba, frameW, frameH, hands, config) {
  if (!hands || hands.length === 0) return { status: "no_hand" };
  const roiCfg = config.roi;
  const tight = landmarksToBBox(hands, frameW, frameH, roiCfg.multi_hand || "union");
  const box = expandBBox(tight, Number(roiCfg.padding_ratio), Boolean(roiCfg.square));
  if (!roiCfg.square) throw new Error("Only square ROIs are supported (roi.square = true)");
  if ((roiCfg.border_mode || "replicate") !== "replicate") {
    throw new Error(`Unsupported border_mode: ${roiCfg.border_mode}`);
  }
  const roi = cropResizeRGB(rgba, frameW, frameH, box, Number(config.img_size));
  return { status: "hand", box, tight, roi };
}

/** Mirror a box for a mirrored preview (sibi_camera_recognition.mirror_box). */
export function mirrorBox(box, width) {
  const [x1, y1, x2, y2] = box;
  return [width - x2, y1, width - x1, y2];
}

/** TemporalSmoother(method="probability_average") from utils/prediction.py. */
export class TemporalSmoother {
  constructor(bufferSize = 7) {
    if (bufferSize < 1) throw new Error("bufferSize must be >= 1");
    this.size = bufferSize;
    this.buffer = [];
  }
  reset() { this.buffer = []; }
  get isFull() { return this.buffer.length === this.size; }
  update(probs) {
    this.buffer.push(Float64Array.from(probs));
    if (this.buffer.length > this.size) this.buffer.shift();
    const n = this.buffer.length, k = probs.length;
    const mean = new Float64Array(k);
    for (const p of this.buffer) for (let i = 0; i < k; i++) mean[i] += p[i];
    for (let i = 0; i < k; i++) mean[i] /= n;
    return mean;
  }
}

/** decide() from utils/prediction.py: arg-max + confidence threshold + top-k. */
export function decide(probs, classNames, threshold, k = 3) {
  if (probs.length !== classNames.length) {
    throw new Error(`Probability vector has ${probs.length} entries but there are ${classNames.length} classes`);
  }
  let best = 0;
  for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
  const confidence = probs[best];
  const order = Array.from(probs.keys()).sort((a, b) => probs[b] - probs[a]).slice(0, k);
  return {
    label: confidence >= threshold ? classNames[best] : null,
    bestLabel: classNames[best],
    confidence,
    accepted: confidence >= threshold,
    topK: order.map((i) => [classNames[i], probs[i]]),
  };
}
