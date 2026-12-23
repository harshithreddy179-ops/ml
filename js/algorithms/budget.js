// How much memory does a language model need, and how fast can it be at best? Simple sums that hold for every machine.

/** size and active: billions of numbers in total, and used for one token. cache: bytes for each token of the conversation, at 16 bits. */
export const MODELS = [
  { id: 'gpt2', name: 'GPT-2', year: 2019, size: 0.124, active: 0.124, cache: 36 * 1024, long: 1024 },
  { id: 'smollm3', name: 'SmolLM3', year: 2025, size: 3.08, active: 3.08, cache: 72 * 1024, long: 131072 },
  { id: 'prelude', name: 'Prelude 9B', year: 2026, size: 9.1, active: 9.1, cache: 144 * 1024, long: 262144 },
  { id: 'cascade', name: 'Nemotron Cascade 3', year: 2026, size: 30, active: 3, cache: 6 * 1024, long: 1048576, mixture: true },
  { id: 'nanbeige', name: 'Nanbeige 4.3', year: 2026, size: 33, active: 33, cache: 208 * 1024, long: 524288 },
  { id: 'mimo', name: 'MiMo-V2.6-Pro', year: 2026, size: 1020, active: 42, cache: 350 * 1024, long: 1048576, mixture: true },
];
/** memory in GB, own: what the system keeps for itself, speed: GB that can be read from memory in a second. Typical values. */
export const DEVICES = [
  { name: 'Laptop, 4 GB', memory: 4, own: 2, speed: 20 }, { name: 'Phone, 8 GB', memory: 8, own: 3, speed: 60 }, { name: 'Laptop, 16 GB', memory: 16, own: 3, speed: 80 },
  { name: 'Graphics card, 24 GB', memory: 24, own: 0, speed: 1000 }, { name: 'Server card, 80 GB', memory: 80, own: 0, speed: 3350 },
];
/** Bits that one number takes on average. The small formats keep a 16-bit scale for every 32 numbers. */
export const FORMATS = { 32: 32, 16: 16, 8: 8.5, 4: 4.5 };

export function need(model, bits, tokens, people = 1) { const weights = (model.size * FORMATS[bits]) / 8, cache = (model.cache * tokens * people) / 1e9; return { weights, cache, total: weights + cache }; }
/** For every new token all active numbers and the whole cache of that conversation must be read once. That gives an upper limit. */
export const limit = (model, bits, tokens, device) => device.speed / ((model.active * FORMATS[bits]) / 8 + (model.cache * tokens) / 1e9);
