// Convolution, pooling and a small convolutional network, on flat arrays of grey values from 0 to 1.

export const KERNELS = {
  upright: ['Upright edges', [-1, 0, 1, -2, 0, 2, -1, 0, 1]], level: ['Level edges', [-1, -2, -1, 0, 0, 0, 1, 2, 1]], outline: ['Outlines', [-1, -1, -1, -1, 8, -1, -1, -1, -1]],
  blur: ['Blur', [1, 1, 1, 1, 1, 1, 1, 1, 1].map((v) => v / 9)], sharpen: ['Sharpen', [0, -1, 0, -1, 5, -1, 0, -1, 0]], same: ['Copy', [0, 0, 0, 0, 1, 0, 0, 0, 0]],
};
export const outSize = (n, k, stride = 1, pad = 0) => Math.floor((n + 2 * pad - k) / stride) + 1;

/** Slides a k by k kernel over the image. Deep learning calls this convolution; the kernel is not flipped. */
export function convolve(image, w, h, kernel, { stride = 1, pad = 0, bias = 0 } = {}) {
  const k = Math.round(Math.sqrt(kernel.length)), ow = outSize(w, k, stride, pad), oh = outSize(h, k, stride, pad), map = new Float32Array(ow * oh);
  for (let y = 0; y < oh; y += 1) for (let x = 0; x < ow; x += 1) {
    let t = bias;
    for (let j = 0; j < k; j += 1) for (let i = 0; i < k; i += 1) { const px = x * stride - pad + i, py = y * stride - pad + j; if (px >= 0 && py >= 0 && px < w && py < h) t += kernel[j * k + i] * image[py * w + px]; }
    map[y * ow + x] = t;
  }
  return { map, w: ow, h: oh };
}
export function pool(map, w, h, size = 2, kind = 'max') {
  const ow = Math.floor(w / size), oh = Math.floor(h / size), out = new Float32Array(ow * oh);
  for (let y = 0; y < oh; y += 1) for (let x = 0; x < ow; x += 1) {
    let best = -Infinity, sum = 0;
    for (let j = 0; j < size; j += 1) for (let i = 0; i < size; i += 1) { const v = map[(y * size + j) * w + x * size + i]; best = Math.max(best, v); sum += v; }
    out[y * ow + x] = kind === 'max' ? best : sum / (size * size);
  }
  return { map: out, w: ow, h: oh };
}
export const relu = (map) => map.map((v) => Math.max(0, v));
/** Moves a square picture; what enters is empty. */
export function shift(image, w, dx, dy) {
  const out = new Float32Array(image.length), h = image.length / w;
  for (let y = 0; y < h; y += 1) for (let x = 0; x < w; x += 1) { const a = x - dx, b = y - dy; if (a >= 0 && b >= 0 && a < w && b < h) out[y * w + x] = image[b * w + a]; }
  return out;
}

/** Signed bytes in base64, times one step size, back to numbers. */
export function unpackBytes({ bytes, step, shape }) {
  const text = atob(bytes), out = new Float32Array(text.length);
  for (let i = 0; i < text.length; i += 1) out[i] = (text.charCodeAt(i) << 24 >> 24) * step;
  return Object.assign(out, { shape });
}
/** 28 by 28 pixels → 8 filters → pool → 16 filters → pool → 10 scores. Every intermediate picture is returned. */
export function readWithFilters([k1, b1, k2, b2, last, bias], image) {
  const first = Array.from({ length: 8 }, (_, f) => { const m = convolve(image, 28, 28, k1.subarray(f * 25, f * 25 + 25), { bias: b1[f] }); m.map = relu(m.map); return m; });
  const small = first.map((m) => pool(m.map, 24, 24));
  const second = Array.from({ length: 16 }, (_, f) => { const sum = new Float32Array(64).fill(b2[f]); small.forEach((m, c) => convolve(m.map, 12, 12, k2.subarray((f * 8 + c) * 25, (f * 8 + c) * 25 + 25)).map.forEach((v, i) => { sum[i] += v; })); return { map: relu(sum), w: 8, h: 8 }; });
  const tiny = second.map((m) => pool(m.map, 8, 8)), flat = tiny.flatMap((m) => [...m.map]);
  return { first, small, second, tiny, scores: Array.from({ length: 10 }, (_, d) => flat.reduce((t, v, i) => t + v * last[d * 256 + i], bias[d])) };
}
/** The rival: every pixel is wired to 8 neurons, and those to 10 scores. */
export function readPlainly([w1, b1, w2, b2], image) {
  const hidden = Array.from({ length: 8 }, (_, j) => { let t = b1[j]; for (let i = 0; i < 784; i += 1) t += w1[j * 784 + i] * image[i]; return Math.max(0, t); });
  return { hidden, scores: Array.from({ length: 10 }, (_, d) => hidden.reduce((t, v, i) => t + v * w2[d * 8 + i], b2[d])) };
}
