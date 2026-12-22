// The handwriting reader shared by the home page scenes: one model, one current digit.
// The drawing pad changes it; the scroll story and the results listen.
import { unpack, predict } from './algorithms/digits.js';

const listeners = new Set();
let loading = null;
export const reader = {
  model: null, original: null, images: [], labels: [], facts: null,
  pixels: null, strokes: null, taught: 0,
  set(patch) { Object.assign(reader, patch); listeners.forEach((fn) => fn(patch)); },
  listen(fn) { listeners.add(fn); return () => listeners.delete(fn); },
  read: () => (reader.pixels ? predict(reader.model, reader.pixels) : null),
};

export function loadReader() {
  loading ??= fetch(new URL('../assets/data/digits.json', import.meta.url)).then((r) => { if (!r.ok) throw new Error(`digits.json: ${r.status}`); return r.json(); }).then((d) => {
    reader.original = reader.model = { weights: d.weights, bias: d.bias };
    reader.images = d.test.map(unpack);
    reader.labels = [...d.labels].map(Number);
    reader.facts = { trained: d.trained_on, train: d.train_accuracy, test: d.test_accuracy };
    reader.pixels = reader.images.find((x, i) => reader.labels[i] === 3 && predict(reader.model, x).confidence > 0.97);
    return reader;
  }).catch((e) => { loading = null; throw e; });
  return loading;
}
