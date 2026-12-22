// The same 300 handwritten digits, laid flat in two ways. t-SNE really runs, step by step, while you watch.
import { h, s } from '../dom.js';
import { pca, project, tsne } from '../algorithms/components.js';
import { unpack } from '../algorithms/digits.js';
import { scope, segmented, readouts, button, board, layout, css, num, rush } from './kit.js';
import { stamp } from './boundary.js';

const N = 300;
/** Share of each point's 10 nearest neighbours in the picture that show the same digit. */
export function purity(Y, labels) { let t = 0; const n = labels.length; for (let i = 0; i < n; i += 1) { const d = Array.from({ length: n }, (_, j) => [j === i ? Infinity : (Y[2 * i] - Y[2 * j]) ** 2 + (Y[2 * i + 1] - Y[2 * j + 1]) ** 2, j]).sort((a, b) => a[0] - b[0]); for (let k = 0; k < 10; k += 1) t += labels[d[k][1]] === labels[i] ? 1 : 0; } return t / (10 * n); }
export default async function embed({ method = 'tsne' } = {}) {
  const data = await fetch(new URL('../../assets/data/digits.json', import.meta.url)).then((r) => r.json());
  const X = data.test.slice(0, N).map((t) => [...unpack(t)]), labels = [...data.labels.slice(0, N)], model = pca(X), flat = Float64Array.from(X.flatMap((x) => project(model, x, 2)));
  const sc = scope(); let how = method, perp = 20, seed = 1, run = null, Y = flat, at = [], plain = false;
  const lens = h('canvas', { class: 'lens', width: 8, height: 8, 'aria-hidden': 'true' }), tip = h('div', { class: 'probe', hidden: true }, lens, h('span'));
  const map = board(sc, { label: 'Each numeral is one handwritten image, placed near images that resemble it', height: 460, role: 'img', draw(layer, w, hgt) {
    let lo = [Infinity, Infinity], hi = [-Infinity, -Infinity]; for (let i = 0; i < 2 * N; i += 1) { lo[i % 2] = Math.min(lo[i % 2], Y[i]); hi[i % 2] = Math.max(hi[i % 2], Y[i]); }
    const k = Math.min((w - 40) / (hi[0] - lo[0] || 1), (hgt - 40) / (hi[1] - lo[1] || 1)), cx = (lo[0] + hi[0]) / 2, cy = (lo[1] + hi[1]) / 2;
    at = labels.map((_, i) => [w / 2 + (Y[2 * i] - cx) * k, hgt / 2 - (Y[2 * i + 1] - cy) * k]);
    layer.append(...labels.map((t, i) => (plain ? s('circle', { class: 'curve-dot', cx: at[i][0], cy: at[i][1], r: 3.4 }) : s('text', { class: `glyph g${t % 4}`, x: at[i][0], y: at[i][1] + 4 }, t))));
  } });
  map.box.append(tip);
  sc.on(map.box, 'pointermove', (e) => { const b = map.box.getBoundingClientRect(), x = e.clientX - b.left, y = e.clientY - b.top; let near = -1, d = 16; at.forEach((p, i) => { const q = Math.hypot(p[0] - x, p[1] - y); if (q < d) { d = q; near = i; } }); tip.hidden = near < 0; if (near >= 0) { stamp(lens, X[near], css(map.box, '--ink')); tip.lastChild.textContent = `Someone wrote a ${labels[near]}.`; tip.style.transform = `translate(${Math.min(x + 16, b.width - 220)}px, ${Math.max(0, Math.min(y - 40, b.height - 100))}px)`; } });
  sc.on(map.box, 'pointerleave', () => { tip.hidden = true; });
  const reads = readouts({ pure: ['Neighbours with the same digit', 'lead'], step: ['Steps'], loss: ['Mismatch (KL)'] }), say = h('p', { class: 'status', role: 'status' });
  function draw() { map.redraw(); reads.set({ pure: `${Math.round(100 * purity(Y, labels))}%`, step: how === 'tsne' ? String(run?.t || 0) : 'none', loss: how === 'tsne' && run?.t ? num(run.loss) : '–' }); }
  const LIMIT = 600, tick = () => { run.step(); run.step(); run.step(); Y = run.Y; const more = run.t < LIMIT; if (run.t % 6 === 0 || !more) draw(); if (!more) { go.textContent = 'Run again'; say.textContent = `Images that resemble each other ended up side by side. The algorithm never saw the labels. ${perp <= 4 ? 'With so few effective neighbours it breaks into crumbs that mean nothing.' : 'Distances between far-apart groups, and the size of a group, carry no meaning here.'}`; } return more; };
  const loop = sc.loop(map.box, tick);
  function start() { run = tsne(X, { perplexity: perp, seed }); Y = run.Y; go.textContent = 'Stop'; say.textContent = 'Every image starts in a tiny random heap. Similar ones pull together, all others push apart.'; if (rush(tick)) { draw(); return; } loop.start(); }
  const go = button('Run t-SNE', () => { if (loop.running) { loop.stop(); go.textContent = 'Run again'; } else { seed += run ? 1 : 0; start(); } }, 'primary');
  const perps = segmented({ show: true, label: 'Perplexity (effective neighbours)', value: '20', options: [['3', '3'], ['20', '20'], ['60', '60']], onchange: (v) => { perp = Number(v); loop.stop(); start(); } });
  function pick(v) { how = v; loop.stop(); const t = v === 'tsne'; perps.el.hidden = !t; go.hidden = !t; if (t) start(); else { Y = flat; say.textContent = `PCA keeps the two directions with the most spread, ${Math.round(100 * (model.share[0] + model.share[1]))}% of the total. It is quick, exact and the same every time, but many digits overlap.`; draw(); } }
  const hows = segmented({ show: true, label: 'Method', value: how, options: [['pca', 'PCA'], ['tsne', 't-SNE']], onchange: pick });
  const hide = segmented({ show: true, label: 'Show', value: 'labels', options: [['labels', 'Digits'], ['plain', 'What the algorithm knows']], onchange: (v) => { plain = v === 'plain'; draw(); } });
  pick(how);
  return { el: layout(map.box, reads.el, say, h('div', { class: 'btn-row' }, go), hows.el, perps.el, hide.el), destroy: sc.destroy };
}
