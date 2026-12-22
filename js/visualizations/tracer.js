// Steps through a program that was recorded while it ran in real Python (training/build_traces.py).
import { h, swap, announce, reducedMotion } from '../dom.js';
import { tokens } from '../highlight.js';
import { scope, button, segmented } from './kit.js';

let file = null;
const load = () => (file ??= fetch(new URL('../../assets/data/traces.json', import.meta.url)).then((r) => { if (!r.ok) throw new Error('traces.json'); return r.json(); }).catch((e) => { file = null; throw e; }));

export default async function tracer({ name = 'names', compact = false } = {}) {
  const all = await load(), sc = scope();
  let program = all[name], at = 0, timer = 0;
  const code = h('div', { class: 'trace-code', tabindex: 0, role: 'group', 'aria-label': 'Program' }), memory = h('div', { class: 'trace-memory' }), out = h('pre', { class: 'trace-out', tabindex: 0 });
  const where = h('p', { class: 'trace-where', role: 'status' });
  const range = h('input', { type: 'range', min: 0, step: 1, 'aria-label': 'Step', oninput: () => { stop(); at = Number(range.value); draw(); } });
  const back = button('Back', () => { stop(); at = Math.max(0, at - 1); draw(); }), next = button('Next step', () => { stop(); at = Math.min(program.steps.length - 1, at + 1); draw(); }, 'primary');
  const play = button('Play', () => { if (timer) { stop(); return; } if (at >= program.steps.length - 1) at = 0; play.textContent = 'Pause'; timer = setInterval(() => { if (at >= program.steps.length - 1) { stop(); return; } at += 1; draw(); }, reducedMotion() ? 1600 : 950); draw(); }, 'quiet');
  function stop() { clearInterval(timer); timer = 0; play.textContent = 'Play'; }
  sc.add(stop);
  let rows = [];
  function choose(id) {
    stop(); program = all[id]; at = 0; range.max = program.steps.length - 1;
    rows = program.code.split('\n').map((line, i) => h('div', { class: 'row' }, h('span', { class: 'num', 'aria-hidden': 'true' }, i + 1), h('code', {}, tokens(line, 'python').map(([k, t]) => (k ? h('span', { class: k }, t) : t)))));
    swap(code, rows); draw();
  }
  const show = (v) => (typeof v === 'number' ? h('span', { class: `ref r${v % 4}` }, `→ ${v}`) : h('code', {}, v));
  function draw() {
    const step = program.steps[at], before = program.steps[at - 1];
    const old = new Map((before?.frames || []).flatMap(([fn, vars], depth) => vars.map(([k, v]) => [`${depth}${fn}.${k}`, JSON.stringify(v)])));
    const oldHeap = before?.heap || {};
    range.value = at; range.setAttribute('aria-valuetext', `Step ${at + 1} of ${program.steps.length}`);
    back.disabled = at === 0; next.disabled = at === program.steps.length - 1;
    rows.forEach((r, i) => { r.classList.toggle('on', i + 1 === step.line); r.classList.toggle('was', Boolean(before) && i + 1 === before.line && before.line !== step.line); });
    where.textContent = step.returned !== undefined ? `Line ${step.line} hands back ${step.returned}.` : step.line ? `Next to run: line ${step.line}.` : 'The program has finished.';
    swap(memory, step.frames.map(([fn, vars], depth) => h('div', { class: 'frame' }, h('p', {}, fn ? `Inside ${fn}()` : 'Names'), vars.length ? h('dl', {}, vars.map(([k, v]) => h('div', { class: before && old.get(`${depth}${fn}.${k}`) !== JSON.stringify(v) ? 'new' : null }, h('dt', {}, k), h('dd', {}, show(v))))) : h('p', { class: 'fine' }, 'nothing yet'))),
      Object.keys(step.heap).length > 0 && h('div', { class: 'frame heap' }, h('p', {}, 'Objects they point to'), Object.entries(step.heap).map(([id, [type, items]]) => {
        const prior = oldHeap[id] ? new Map(oldHeap[id][1].map(([k, v]) => [String(k), JSON.stringify(v)])) : new Map();
        return h('div', { class: 'object' }, h('span', { class: `ref r${id % 4}` }, id), h('i', {}, type), h('ul', {}, items.length ? items.map(([k, v]) => h('li', { class: before && prior.get(String(k)) !== JSON.stringify(v) ? 'new' : null }, h('small', {}, k), show(v))) : h('li', {}, 'empty')));
      })));
    out.textContent = step.out || ' ';
    if (!timer) announce(where.textContent);
  }
  const picker = segmented({ label: 'Program', value: name, options: Object.entries(all).map(([id, p]) => [id, p.title]), onchange: choose });
  const el = h('div', { class: `tracer descent${compact ? ' compact' : ''}` }, h('div', { class: 'trace' }, h('div', {}, code, h('div', { class: 'trace-bar' }, range, h('div', { class: 'btn-row' }, back, next, play)), where), h('div', {}, memory, h('div', { class: 'frame' }, h('p', {}, 'Printed so far'), out))), compact ? null : picker.el);
  choose(name);
  return { el, destroy: sc.destroy };
}
