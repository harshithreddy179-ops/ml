// A thousand people take a test. Count the squares instead of memorising a formula.
import { h, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { screening } from '../algorithms/statistics.js';
import { scope, slider, readouts, segmented, layout, css, num } from './kit.js';

const SCENES = { rare: ['Rare illness', 0.01, 0.9, 0.9], common: ['Common illness', 0.3, 0.9, 0.9], spam: ['Spam filter', 0.45, 0.97, 0.995], fraud: ['Card fraud', 0.002, 0.95, 0.98] };
export default function bayes() {
  const sc = scope();
  let v = { base: 0.01, sensitivity: 0.9, specificity: 0.9 }, only = false, size = 0;
  const canvas = h('canvas', { role: 'img' }), box = h('div', { class: 'people' }, canvas);
  const reads = readouts({ given: ['If the test is positive, really ill', 'lead'], found: ['Ill and found'], missed: ['Ill but missed'], alarm: ['Healthy but flagged'], clear: ['Healthy and cleared'] });
  const say = h('p', { class: 'status', role: 'status' }), work = h('p', { class: 'work num' });
  const pct = (x) => `${num(x * 100, x < 0.1 ? 1 : 0)}%`;
  const dial = (label, key, min, max, step) => slider({ label, min, max, step, value: v[key], format: pct, oninput: (x) => { v = { ...v, [key]: x }; scenes.set(''); draw(); } });
  const dials = { base: dial('How common it is', 'base', 0.001, 0.6, 0.001), sensitivity: dial('Ill people the test finds', 'sensitivity', 0.5, 1, 0.005), specificity: dial('Healthy people it clears', 'specificity', 0.5, 1, 0.005) };
  const scenes = segmented({ label: 'Situation', value: 'rare', options: Object.entries(SCENES).map(([k, [t]]) => [k, t]), onchange: (k) => { const [, base, sensitivity, specificity] = SCENES[k]; v = { base, sensitivity, specificity }; Object.entries(v).forEach(([q, x]) => dials[q].set(x)); draw(); } });
  const view = segmented({ label: 'Show', value: 'all', options: [['all', 'Everyone'], ['positive', 'Only positive tests']], onchange: (k) => { only = k === 'positive'; draw(); } });
  function draw() {
    const r = screening(v);
    reads.set({ given: pct(r.given), found: String(r.found), missed: String(r.missed), alarm: String(r.alarm), clear: String(r.clear) });
    work.textContent = `${r.found} / (${r.found} + ${r.alarm}) positive tests are truly ill`;
    canvas.setAttribute('aria-label', `Of 1000 people, ${r.found} are ill and found, ${r.missed} ill but missed, ${r.alarm} healthy but flagged, ${r.clear} healthy and cleared.`);
    say.textContent = r.given < 0.5 ? `Most alarms are false. There are ${r.ill} ill people and ${1000 - r.ill} healthy ones, so a small error rate on the large group produces more alarms than the ill group can.` : 'Most alarms are real. The rarer the condition, the more accurate a test must be before a positive result means much.';
    if (v.base <= 0.01 && r.given >= 0.9 && labMilestone('bayes:trust')) toast('A test you can trust', 'You made a positive result believable for a rare condition.');
    if (!size) return;
    const cols = 40, cell = size / cols, dpr = Math.min(2, devicePixelRatio || 1);
    canvas.width = Math.round(size * dpr); canvas.height = Math.round(cell * 25 * dpr);
    const c = canvas.getContext('2d'); c.scale(dpr, dpr);
    const paint = { found: css(box, '--cobalt'), missed: css(box, '--cobalt'), alarm: css(box, '--amber'), clear: css(box, '--line-2') };
    let i = 0;
    for (const kind of ['found', 'missed', 'alarm', 'clear']) for (let k = 0; k < r[kind]; k += 1, i += 1) {
      const x = (i % cols) * cell + 1, y = Math.floor(i / cols) * cell + 1, q = cell - 2;
      c.globalAlpha = only && (kind === 'missed' || kind === 'clear') ? 0.12 : 1;
      if (kind === 'missed') { c.strokeStyle = paint.missed; c.lineWidth = 2; c.strokeRect(x + 1, y + 1, q - 2, q - 2); } else { c.fillStyle = paint[kind]; c.fillRect(x, y, q, q); }
    }
  }
  sc.sized(box, (w) => { size = w; draw(); }); draw();
  const key = h('p', { class: 'key people-key' }, h('span', { class: 'found' }, 'ill, found'), h('span', { class: 'missed' }, 'ill, missed'), h('span', { class: 'alarm' }, 'healthy, flagged'), h('span', { class: 'clear' }, 'healthy, cleared'));
  return { el: layout([box, key, work], reads.el, say, view.el, dials.base.el, dials.sensitivity.el, dials.specificity.el, scenes.el), destroy: sc.destroy };
}
