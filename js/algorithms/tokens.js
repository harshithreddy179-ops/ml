// Byte pair encoding: the learning of the joins, and GPT-2's own 50,000 joins applied to any text.

/** Learns joins from a text, one at a time. Words are kept apart; a space belongs to the word that follows it. */
export function builder(text) {
  const count = new Map(); for (const w of text.toLowerCase().match(/ ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+/gu) || []) count.set(w, (count.get(w) || 0) + 1);
  const words = new Map([...count].map(([w, n]) => [w, { n, parts: [...w] }])), known = new Set([...words.values()].flatMap((w) => w.parts)), joins = [];
  /** Neighbouring pairs and how often each occurs, most frequent first. */
  function pairs() {
    const found = new Map();
    for (const { n, parts } of words.values()) for (let i = 0; i + 1 < parts.length; i += 1) { const k = `${parts[i]}\t${parts[i + 1]}`; found.set(k, (found.get(k) || 0) + n); }
    return [...found].map(([k, n]) => [...k.split('\t'), n]).sort((a, b) => b[2] - a[2] || (a[0] + a[1] < b[0] + b[1] ? -1 : 1));
  }
  function join(a, b) {
    for (const w of words.values()) w.parts = joined(w.parts, a, b);
    known.add(a + b); joins.push([a, b]);
  }
  return { words, joins, pairs, join, size: () => known.size, count: () => [...words.values()].reduce((t, w) => t + w.n * w.parts.length, 0), cut: (w) => words.get(w.toLowerCase())?.parts || [w] };
}
/** Replaces every neighbouring a, b by ab, from left to right. */
export function joined(parts, a, b) {
  const out = []; for (let i = 0; i < parts.length; i += 1) if (parts[i] === a && parts[i + 1] === b) { out.push(typeof a === 'string' ? a + b : [a, b]); i += 1; } else out.push(parts[i]);
  return out;
}

/** GPT-2 lists the 256 bytes in this order: first the printable ones, then the rest. */
const BYTES = (() => { const seen = []; const run = (a, b) => { for (let i = a; i <= b; i += 1) seen.push(i); }; run(33, 126); run(161, 172); run(174, 255); for (let i = 0; i < 256; i += 1) if (!seen.includes(i)) seen.push(i); return seen; })();
const CUT = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

/** The tokenizer of GPT-2. `buffer` holds 50,000 pairs of token numbers: join n makes token 256 + n. */
export function gpt2(buffer) {
  const pair = new Uint16Array(buffer), of = pair.length / 2, rank = new Map(), start = new Uint8Array(256), bytes = [];
  BYTES.forEach((b, i) => { start[b] = i; bytes.push([b]); });
  for (let n = 0; n < of; n += 1) { rank.set(pair[2 * n] * 65536 + pair[2 * n + 1], n); bytes.push([...bytes[pair[2 * n]], ...bytes[pair[2 * n + 1]]]); }
  const enc = new TextEncoder(), dec = new TextDecoder('utf-8', { fatal: true }), memory = new Map();
  function word(text) {
    if (memory.has(text)) return memory.get(text);
    let ids = Array.from(enc.encode(text), (b) => start[b]);
    while (ids.length > 1) {
      let best = Infinity; for (let i = 0; i + 1 < ids.length; i += 1) { const r = rank.get(ids[i] * 65536 + ids[i + 1]); if (r < best) best = r; }
      if (best === Infinity) break;
      const [a, b] = [pair[2 * best], pair[2 * best + 1]], next = []; for (let i = 0; i < ids.length; i += 1) if (ids[i] === a && ids[i + 1] === b) { next.push(256 + best); i += 1; } else next.push(ids[i]);
      ids = next;
    }
    if (memory.size < 5000) memory.set(text, ids);
    return ids;
  }
  const encode = (text) => (text.match(CUT) || []).flatMap(word);
  /** The text of a token, or null if its bytes are only a part of a character. */
  const read = (id) => { try { return dec.decode(new Uint8Array(bytes[id])); } catch { return null; } };
  return { encode, read, bytes: (id) => bytes[id], size: bytes.length };
}
