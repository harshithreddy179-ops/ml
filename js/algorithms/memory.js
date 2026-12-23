// Networks that read one piece after another and carry something along.

/** How much of the first input is left after each step. A plain recurrent cell multiplies again and again; an LSTM keeps a separate store with a forget gate. */
export function fading({ weight = 0.8, keep = 0.98, steps = 30 }) {
  const plain = [1], store = [1];
  for (let t = 1; t < steps; t += 1) {
    plain.push(plain[t - 1] * weight);
    store.push(store[t - 1] * keep);
  }
  return { plain, store };
}

/** An LSTM cell with a single number of memory, worked by hand: gates are 0 or 1 at every step. */
export function byHand(tape, gates) {
  let store = 0;
  return tape.map((value, t) => {
    const { keep, write, read } = gates[t];
    store = (keep ? store : 0) + (write ? value : 0);
    return { cell: store, out: read ? store : null };
  });
}

const sigmoid = (z) => 1 / (1 + Math.exp(-z));

/** One step of a GRU. The weights come as PyTorch stores them: first the reset gate, then the update gate, then the new content. */
export function gru(x, h, { ih, bih, hh, bhh }) {
  const size = h.length, next = new Float32Array(size);
  /** Weights times numbers, plus the bias, for neuron j of one of the three parts. */
  const sum = (weights, bias, from, part, j) => {
    const row = part * size + j;
    let total = bias[row];
    for (let i = 0; i < from.length; i += 1) total += weights[row * from.length + i] * from[i];
    return total;
  };
  for (let j = 0; j < size; j += 1) {
    const reset = sigmoid(sum(ih, bih, x, 0, j) + sum(hh, bhh, h, 0, j));
    const keep = sigmoid(sum(ih, bih, x, 1, j) + sum(hh, bhh, h, 1, j));
    const fresh = Math.tanh(sum(ih, bih, x, 2, j) + reset * sum(hh, bhh, h, 2, j));
    next[j] = keep * h[j] + (1 - keep) * fresh;
  }
  return next;
}
