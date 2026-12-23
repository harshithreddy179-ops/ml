// Contrastive learning: matching pairs of arrows are pulled together, all others are pushed apart.
const softmax = (v) => { const m = Math.max(...v), e = v.map((x) => Math.exp(x - m)), t = e.reduce((a, b) => a + b, 0); return e.map((x) => x / t); };
export { softmax };

/** The loss of CLIP for a table of cosines (row: photograph, column: sentence; pair i belongs together). `scale` sharpens the differences. */
export function contrast(cos, scale) {
  const n = cos.length, rows = cos.map((r) => softmax(r.map((v) => scale * v))), columns = cos.map((_, j) => softmax(cos.map((r) => scale * r[j])));
  let loss = 0; for (let i = 0; i < n; i += 1) loss -= (Math.log(rows[i][i]) + Math.log(columns[i][i])) / (2 * n);
  return { rows, columns, loss };
}
/** One step of learning for arrows on a circle: `photos` and `texts` are angles. Returns the new angles and the loss before the step. */
export function learn(photos, texts, scale, rate) {
  const n = photos.length, cos = photos.map((a) => texts.map((b) => Math.cos(a - b))), { rows, columns, loss } = contrast(cos, scale), p = [...photos], t = [...texts];
  for (let i = 0; i < n; i += 1) for (let j = 0; j < n; j += 1) {
    const pull = (scale * (rows[i][j] + columns[j][i] - (i === j ? 2 : 0))) / (2 * n), turn = -Math.sin(photos[i] - texts[j]);     // how the loss changes with this cosine, and the cosine with the angle
    p[i] -= rate * pull * turn; t[j] += rate * pull * turn;
  }
  return { photos: p, texts: t, loss, cos };
}
