// How a transformer is told where a word stands.

/** Sinusoidal positions (Vaswani and others, 2017): pairs of sine and cosine, each pair slower than the one before. */
export const speed = (pair, size, base = 10000) => base ** ((-2 * pair) / size);
export const placeCode = (pos, size, base) => Array.from({ length: size }, (_, i) => { const a = pos * speed(i >> 1, size, base); return i % 2 ? Math.cos(a) : Math.sin(a); });
