// A small book of word vectors: 3,200 words with 64 numbers each. Nearness is measured with the cosine.
export function wordbook(file, buffer) {
  const raw = new Int8Array(buffer), size = file.size, words = file.words.split(' '), table = new Float32Array(raw.length), place = new Map(words.map((w, i) => [w, i]));
  const row = (i) => table.subarray(i * size, i * size + size);
  words.forEach((_, i) => { let long = 0; for (let d = 0; d < size; d += 1) long += raw[i * size + d] ** 2; long = Math.sqrt(long) || 1; for (let d = 0; d < size; d += 1) table[i * size + d] = raw[i * size + d] / long; });
  /** Finds a word however it was typed: Paris, paris or PARIS. */
  const find = (text) => { const t = text.trim(); for (const w of [t, t.toLowerCase(), t[0] ? t[0].toUpperCase() + t.slice(1).toLowerCase() : '']) if (place.has(w)) return place.get(w); return -1; };
  /** The words whose vectors point most nearly the same way: [[word, cosine], ...]. */
  const near = (v, { skip = [], count = 10 } = {}) => {
    let long = 0; for (const x of v) long += x * x; long = Math.sqrt(long) || 1;
    const list = words.map((w, i) => { if (skip.includes(i)) return [w, -2]; let t = 0; for (let d = 0; d < size; d += 1) t += v[d] * table[i * size + d]; return [w, t / long]; });
    return list.sort((a, b) => b[1] - a[1]).slice(0, count);
  };
  /** a is to b as c is to ...: start at c and take the step that leads from a to b. */
  const analogy = (a, b, c, count = 5) => { const [x, y, z] = [row(a), row(b), row(c)]; return near(Float32Array.from(x, (v, d) => z[d] + y[d] - v), { skip: [a, b, c], count }); };
  const alike = (i, j) => { let t = 0; const a = row(i), b = row(j); for (let d = 0; d < size; d += 1) t += a[d] * b[d]; return t; };
  return { words, size, row, find, near, analogy, alike };
}
