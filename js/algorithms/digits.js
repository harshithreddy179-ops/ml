// Reading handwriting with softmax regression: 64 pixels in, 10 scores out, 650 learned numbers.
// Trained by training/train_digits.py. Nothing here is precomputed: predictions run in the browser.

/** "07fg..." (one character per pixel, 0 to g) to 64 numbers from 0 to 1. */
export const unpack = (text) => Float32Array.from(text, (c) => parseInt(c, 17) / 16);

export const softmax = (scores) => {
  const top = Math.max(...scores);
  const e = scores.map((s) => Math.exp(s - top));
  const sum = e.reduce((a, v) => a + v, 0);
  return e.map((v) => v / sum);
};

export function predict({ weights, bias }, pixels) {
  const scores = weights.map((row, d) => row.reduce((sum, w, i) => sum + w * pixels[i], bias[d]));
  const probabilities = softmax(scores);
  const digit = probabilities.indexOf(Math.max(...probabilities));
  return { scores, probabilities, digit, confidence: probabilities[digit] };
}

/** How much each pixel pushed the model towards `a` rather than `b`. These add up (with the bias) to the score gap. */
export const votes = ({ weights }, pixels, a, b) => Array.from(pixels, (p, i) => p * (weights[a][i] - weights[b][i]));

/** One gradient descent step on a single example. Returns a new model; the old one is untouched. */
export function learn(model, pixels, truth, rate) {
  const { probabilities } = predict(model, pixels);
  return {
    weights: model.weights.map((row, d) => { const error = probabilities[d] - (d === truth ? 1 : 0); return row.map((w, i) => w - rate * error * pixels[i]); }),
    bias: model.bias.map((v, d) => v - rate * (probabilities[d] - (d === truth ? 1 : 0))),
  };
}

export const accuracy = (model, images, labels) => images.reduce((n, x, i) => n + (predict(model, x).digit === labels[i] ? 1 : 0), 0) / images.length;

/** Two measurements that separate most 3s from most 8s. An 8 closes its lower left; a 3 leaves it open. */
export function measure(pixels) {
  let lowerLeft = 0, bottom = 0, ink = 0;
  for (let i = 0; i < 64; i += 1) {
    const row = i >> 3, col = i & 7;
    ink += pixels[i];
    if (row >= 4 && row < 7 && col < 4) lowerLeft += pixels[i];
    if (row >= 6) bottom += pixels[i];
  }
  return { lowerLeft, bottom: ink ? bottom / ink : 0 };
}

/**
 * Turns pen strokes into 64 numbers the way the dataset was made: fit the drawing into a 32 by 32
 * black and white bitmap, then count the inked cells in each 4 by 4 block.
 * strokes: [[{x, y}, ...], ...] in any units. `bitmap(paths, width)` draws them and returns 1024 booleans.
 */
export function fromStrokes(strokes, bitmap) {
  const all = strokes.flat();
  if (!all.length) return null;
  const xs = all.map((p) => p.x), ys = all.map((p) => p.y);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const pen = PEN, room = 32 - pen;
  const scale = Math.min(room / Math.max(y1 - y0, 1e-6), (room - 5) / Math.max(x1 - x0, 1e-6));
  const ox = 16 - ((x0 + x1) / 2) * scale, oy = 16 - ((y0 + y1) / 2) * scale;
  const on = bitmap(strokes.map((s) => s.map((p) => ({ x: p.x * scale + ox, y: p.y * scale + oy }))), pen);
  const out = new Float32Array(64);
  for (let y = 0; y < 32; y += 1) for (let x = 0; x < 32; x += 1) if (on[y * 32 + x]) out[(y >> 2) * 8 + (x >> 2)] += 1 / 16;
  return out;
}
export const PEN = 4.6;
