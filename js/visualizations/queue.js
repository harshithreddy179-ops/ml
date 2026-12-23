// Live answers: a line of people in front of one or more servers.
import { h, s, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { rng } from '../algorithms/random.js';
import { serve, waits, percentile } from '../algorithms/queue.js';
import { scope, slider, layout, button, readouts, board, linear, num } from './kit.js';

const sec = (v) => (v < 1 ? `${Math.round(1000 * v)} ms` : v < 100 ? `${num(v, 1)} s` : `${Math.round(v)} s`);
export default function queue() {
  const sc = scope(); let rate = 8, seconds = 0.1, servers = 1, seed = 1, log = [], sorted = [];
  const line = board(sc, { label: 'One minute of requests. The height of a bar is the time that somebody waits for the answer.', height: 220, role: 'img', draw(g, w, hgt) {
    const part = log.filter((p) => p.came < 60), top = Math.max(1, ...part.map((p) => p.end - p.came)), x = linear(0, 60, 52, w - 8), y = linear(0, top, hgt - 28, 12), base = seconds;
    g.append(s('g', { class: 'axes', 'aria-hidden': 'true' }, [0, top / 2, top].map((v) => [s('line', { x1: 52, x2: w - 8, y1: y(v), y2: y(v) }), s('text', { x: 46, y: y(v) + 4, 'text-anchor': 'end' }, sec(v))]), [0, 20, 40, 60].map((v) => s('text', { x: x(v), y: hgt - 8, 'text-anchor': v === 60 ? 'end' : v ? 'middle' : 'start' }, v === 60 ? '60 seconds' : String(v)))),
      ...part.map((p) => { const t = p.end - p.came; return s('line', { class: t > 5 * base ? 'spike far' : 'spike', x1: x(p.came), x2: x(p.came), y1: y(0), y2: y(t) }); }));
  } });
  const spread = board(sc, { label: 'How the waiting times are spread, with the median, the 95th and the 99th percentile', height: 150, role: 'img', draw(g, w, hgt) {
    const far = Math.max(percentile(sorted, 99) * 1.15, seconds * 3), bins = Array(40).fill(0), x = linear(0, far, 8, w - 8); sorted.forEach((t) => { const k = Math.floor((40 * t) / far); if (k < 40) bins[k] += 1; });
    const most = Math.max(...bins), y = linear(0, most, hgt - 24, 34), wide = (w - 16) / 40; g.append(...bins.map((b, i) => s('rect', { class: 'px-a', x: x((i * far) / 40), y: y(b), width: Math.max(1, wide - 1.5), height: hgt - 24 - y(b) })));
    [[50, 'median', 12], [95, '95%', 12], [99, '99%', 28]].forEach(([p, name, up]) => { const at = x(percentile(sorted, p)); g.append(s('line', { class: 'now', x1: at, x2: at, y1: up + 4, y2: hgt - 24 }), s('text', { x: at, y: up, 'text-anchor': at > w - 50 ? 'end' : 'middle', 'font-size': 13 }, name)); });
    g.append(s('text', { x: 8, y: hgt - 7, 'font-size': 13 }, '0'), s('text', { x: w - 8, y: hgt - 7, 'text-anchor': 'end', 'font-size': 13 }, sec(far)));
  } });
  const reads = readouts({ busy: ['Servers busy', 'lead'], mid: ['Half wait at most'], late: ['1 of 20 waits longer than'], worst: ['1 of 100 waits longer than'] }), say = h('p', { class: 'status', role: 'status' });
  function change() {
    log = serve({ rate, seconds, servers, people: 12000 }, rng(seed)); sorted = waits(log); line.redraw(); spread.redraw();
    const busy = (rate * seconds) / servers; reads.set({ busy: `${Math.round(100 * busy)}%`, mid: sec(percentile(sorted, 50)), late: sec(percentile(sorted, 95)), worst: sec(percentile(sorted, 99)) });
    say.textContent = busy >= 1 ? 'More people arrive than can be served. The line grows without end, and no clever trick helps, only more servers or a faster model.' : busy > 0.85 ? 'The servers have hardly any pause, so every small rush leaves a line behind. The mean hides it, the slowest 5% feel it.' : busy < 0.4 ? 'There is nearly always a free server. Fast for everybody, but you pay for machines that wait.' : 'A calm service with some rushes. Look at the bars that stand out.';
    if (busy < 1 && busy >= 0.75 && percentile(sorted, 95) <= 2 * seconds && labMilestone('queue:shared')) toast('One line, many servers', 'Busy for three quarters of the time, and still quick for 95 of 100 people.');
    if (busy >= 0.93 && busy < 1 && percentile(sorted, 99) > 20 * seconds && labMilestone('queue:tail')) toast('The unlucky ones', 'One person in a hundred waits more than twenty times as long as the work takes.');
  }
  const whole = (v) => `${num(v, v < 10 && v % 1 ? 1 : 0)}`;
  change();
  return { el: layout(h('div', { class: 'stack' }, h('p', { class: 'pixel-name' }, 'Every bar is one request. Height: time until the answer'), line.box, h('p', { class: 'pixel-name' }, 'All 12,000 requests'), spread.box), say, reads.el,
    slider({ label: 'Requests per second', min: 0.5, max: 40, step: 0.5, value: rate, format: whole, oninput: (v) => { rate = v; change(); } }).el, slider({ label: 'Seconds that the model needs', min: 0.02, max: 1, step: 0.02, value: seconds, format: sec, oninput: (v) => { seconds = v; change(); } }).el, slider({ label: 'Servers', min: 1, max: 12, step: 1, value: servers, format: String, oninput: (v) => { servers = v; change(); } }).el, button('Another minute', () => { seed += 1; change(); })), destroy: sc.destroy };
}
