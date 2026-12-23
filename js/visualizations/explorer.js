// Real measurements of 344 penguins. Choose what goes where, and see the code that draws the same chart.
import { h, s, add, reachable } from '../dom.js';
import { scope, segmented, board, axes, linear, ticks, nextId } from './kit.js';

let file = null;
export const loadPenguins = () => (file ??= fetch(new URL('../../assets/data/penguins.csv', import.meta.url)).then((r) => { if (!r.ok) throw new Error('penguins.csv'); return r.text(); }).then((text) => {
  const [head, ...rows] = text.trim().split(/\r?\n/).map((l) => l.split(','));
  return rows.map((r) => Object.fromEntries(head.map((k, i) => [k, r[i] === 'NA' ? null : Number.isNaN(Number(r[i])) ? r[i] : Number(r[i])])));
}).catch((e) => { file = null; throw e; }));

const NUM = { bill_length_mm: 'Bill length (mm)', bill_depth_mm: 'Bill depth (mm)', flipper_length_mm: 'Flipper length (mm)', body_mass_g: 'Body mass (g)' };
const CAT = { none: 'Nothing', species: 'Species', sex: 'Sex', island: 'Island' };
const corr = (p) => { const n = p.length, mx = p.reduce((a, q) => a + q[0], 0) / n, my = p.reduce((a, q) => a + q[1], 0) / n; let a = 0, b = 0, c = 0; p.forEach(([x, y]) => { a += (x - mx) * (y - my); b += (x - mx) ** 2; c += (y - my) ** 2; }); return a / Math.sqrt(b * c); };

export default async function explorer({ x: x0 = 'bill_length_mm', y: y0 = 'bill_depth_mm', by: by0 = 'none', kind: k0 = 'scatter' } = {}) {
  const birds = await loadPenguins(), sc = scope();
  let kind = k0, xk = x0, yk = y0, by = by0;
  const code = reachable(h('pre')), say = h('p', { class: 'status', role: 'status' }), key = h('p', { class: 'key' });
  const select = (label, options, value, onchange) => { const id = nextId('pick'); const el = h('select', { class: 'field', id, onchange: () => { onchange(el.value); draw(); } }, Object.entries(options).map(([k, t]) => h('option', { value: k, selected: k === value }, t))); return { el: h('div', { class: 'pick' }, h('label', { for: id }, label), el) }; };
  const groupsOf = (rows) => (by === 'none' ? [['all', rows]] : [...new Set(rows.map((r) => r[by]))].filter((v) => v !== null).sort().map((g) => [g, rows.filter((r) => r[by] === g)]));
  const chart = board(sc, { label: 'Chart of penguin measurements', height: 400, role: 'img', draw(layer, w, hgt) {
    const PAD = { l: 48, r: 14, t: 26, b: 38 }, rows = birds.filter((r) => r[xk] !== null && (kind !== 'scatter' || r[yk] !== null)), groups = groupsOf(rows);
    const xs = rows.map((r) => r[xk]), lo = Math.min(...xs), hi = Math.max(...xs), room = (hi - lo) * 0.05;
    const sx = linear(lo - room, hi + room, PAD.l, w - PAD.r);
    if (kind === 'scatter') {
      const ys = rows.map((r) => r[yk]), a = Math.min(...ys), b = Math.max(...ys), sy = linear(a - (b - a) * 0.06, b + (b - a) * 0.06, hgt - PAD.b, PAD.t);
      add(layer, [axes({ x: sx, y: sy, w, hgt, pad: PAD, xTicks: ticks(lo, hi, 5), yTicks: ticks(a, b, 5), xLabel: NUM[xk], yLabel: NUM[yk] }),
        groups.map(([, list], g) => list.map((r) => { const cx = sx(r[xk]), cy = sy(r[yk]); return g === 1 ? s('path', { class: 'mark g1', d: `M${cx - 4} ${cy - 4}l8 8m0 -8l-8 8` }) : g === 2 ? s('rect', { class: 'mark g2', x: cx - 4, y: cy - 4, width: 8, height: 8 }) : s('circle', { class: 'mark g0', cx, cy, r: 4.2 }); }))]);
    } else {
      const bins = 18, size = (hi - lo) / bins, count = (list) => { const c = Array(bins).fill(0); list.forEach((r) => { c[Math.min(bins - 1, Math.floor((r[xk] - lo) / size))] += 1; }); return c; };
      const all = groups.map(([, l]) => count(l)), most = Math.max(...all.flat()), sy = linear(0, most * 1.05, hgt - PAD.b, PAD.t);
      add(layer, [axes({ x: sx, y: sy, w, hgt, pad: PAD, xTicks: ticks(lo, hi, 5), yTicks: ticks(0, most, 4).filter(Number.isInteger), xLabel: NUM[xk], yLabel: 'Penguins' }),
        all.map((c, g) => c.map((n, i) => n > 0 && s('rect', { class: `bar g${g}`, x: sx(lo + i * size) + 1, width: Math.max(1, sx(lo + size) - sx(lo) - 2), y: sy(n), height: sy(0) - sy(n) })))]);
    }
  } });
  function draw() {
    chart.redraw();
    const rows = birds.filter((r) => r[xk] !== null && r[yk] !== null), groups = groupsOf(rows);
    key.replaceChildren(); if (by !== 'none') add(key, groups.map(([g, l], i) => h('span', { class: `k${i}` }, `${['●', '✕', '■'][i]} ${g} (${l.length})`)));
    const colour = by === 'none' ? [] : [kind === 'scatter' ? `hue="${by}", style="${by}"` : `hue="${by}"`];
    const parts = kind === 'scatter' ? [`x="${xk}"`, `y="${yk}"`, ...colour] : [`x="${xk}"`, 'bins=18', ...colour];
    code.textContent = `import seaborn as sns\n\nsns.${kind === 'scatter' ? 'scatterplot' : 'histplot'}(\n    df,\n${parts.map((x) => `    ${x},`).join('\n')}\n)`;
    if (kind === 'scatter' && xk !== yk) {
      const r = corr(rows.map((q) => [q[xk], q[yk]])), each = groups.map(([g, l]) => [g, corr(l.map((q) => [q[xk], q[yk]]))]);
      const flips = by !== 'none' && each.every(([, v]) => Math.sign(v) === -Math.sign(r));
      say.textContent = by === 'none' ? `Correlation over all birds: ${r.toFixed(2)}.` : `All birds together: ${r.toFixed(2)}. ${each.map(([g, v]) => `${g}: ${v.toFixed(2)}`).join(', ')}.${flips ? ' Every group points the other way from the total. This is called Simpson’s paradox.' : ''}`;
    } else say.textContent = kind === 'scatter' ? 'A measurement against itself is always a straight line. Choose a different one.' : 'Look at the shape: one hump or several? Two humps often mean two groups are mixed. Colour by species to check.';
  }
  const el = h('div', { class: 'descent' }, h('div', { class: 'cell' }, chart.box, key, h('div', { class: 'code' }, code)),
    h('div', { class: 'side' }, segmented({ label: 'Chart', value: kind, options: [['scatter', 'Scatter plot'], ['hist', 'Histogram']], onchange: (v) => { kind = v; yPick.el.hidden = v === 'hist'; draw(); } }).el));
  const xPick = select('Across', NUM, xk, (v) => { xk = v; }), yPick = select('Up', NUM, yk, (v) => { yk = v; }), byPick = select('Colour by', CAT, by, (v) => { by = v; });
  yPick.el.hidden = kind === 'hist';
  add(el.lastChild, [xPick.el, yPick.el, byPick.el, say]);
  draw();
  return { el, destroy: sc.destroy };
}
