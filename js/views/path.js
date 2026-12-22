import { h, s, $$, add } from '../dom.js';
import { LEVELS, MODULES, PHASES, LESSONS, lessonsOf, isLive, isComplete, plan, totalHours } from '../data/curriculum.js';
import * as progress from '../progress.js';
import { scope, segmented } from '../visualizations/kit.js';

const TRACK = ['Python', 'Mathematics', 'Classical ML', 'Deep learning', 'Modern AI', 'Research'];
const mastery = (m) => {
  const list = lessonsOf(m.id);
  if (!list.length) return 'planned';
  const st = progress.get();
  const done = list.filter((l) => progress.isDone(l.id)).length;
  if (done < list.length) return done ? 'started' : 'open';
  return list.every((l) => st.quizzes[l.id]?.box >= 3) ? 'solid' : 'done';
};
const LABEL = { planned: 'planned', open: 'open', started: 'in progress', done: 'open lessons done', solid: 'reviewed and solid' };

export default function path({ onDestroy }) {
  const sc = scope();
  onDestroy(sc.destroy);
  const at = progress.resume(), next = at?.lesson;
  const wires = s('svg', { class: 'wires', 'aria-hidden': 'true' });
  const detail = h('div', { class: 'tree-detail', 'aria-live': 'polite' });
  const nodes = new Map();
  let chosen = MODULES.find((m) => next && m.id === next.module) || MODULES[0];

  const tree = h('div', { class: 'tree' }, wires, LEVELS.map((level) => h('section', { class: 'tier' }, h('h3', {}, level.title),
    h('div', { class: 'tier-nodes' }, MODULES.filter((m) => m.level === level.id).map((m) => {
      const state = mastery(m);
      const node = h('button', { type: 'button', class: `node ${state}`, onclick: () => { chosen = m; show(); } }, h('span', { class: 'num' }, m.n), h('b', {}, m.title), h('small', {}, state === 'done' && isComplete(m) ? 'done' : LABEL[state]));
      nodes.set(m.n, node);
      return node;
    })))));

  const ancestors = (m, out = new Set()) => { m.needs.forEach((n) => { if (!out.has(n)) { out.add(n); ancestors(MODULES[n - 1], out); } }); return out; };

  function show() {
    const before = ancestors(chosen), after = MODULES.filter((m) => m.needs.includes(chosen.n));
    nodes.forEach((node, n) => {
      node.setAttribute('aria-pressed', String(n === chosen.n));
      node.classList.toggle('before', before.has(n));
      node.classList.toggle('after', after.some((m) => m.n === n));
    });
    const lesson = lessonsOf(chosen.id).find((l) => !progress.isDone(l.id)) || lessonsOf(chosen.id)[0];
    detail.replaceChildren(
      h('h3', {}, chosen.title), h('p', {}, chosen.why),
      h('dl', { class: 'facts' }, h('dt', {}, 'Learn first'), h('dd', {}, chosen.needs.length ? chosen.needs.map((n) => MODULES[n - 1].title).join(', ') : 'Nothing'), h('dt', {}, 'It opens'), h('dd', {}, after.length ? after.map((m) => m.title).join(', ') : 'Your own work'), h('dt', {}, 'Effort'), h('dd', {}, `About ${chosen.hours} hours`)),
      h('div', { class: 'btn-row' }, isLive(chosen) ? h('a', { class: 'btn primary', href: progress.lessonHref(lesson.id) }, 'Open the next lesson') : null, h('a', { class: 'btn', href: `#/courses/${chosen.id}` }, isLive(chosen) ? 'Module page' : `See what phase ${chosen.phase} will bring`)));
    draw();
  }
  function draw() {
    const box = tree.getBoundingClientRect();
    if (!box.width) return;
    wires.setAttribute('viewBox', `0 0 ${box.width} ${box.height}`);
    wires.replaceChildren();
    const before = ancestors(chosen);
    const place = (n) => { const r = nodes.get(n).getBoundingClientRect(); return { x: r.left - box.left + r.width / 2, top: r.top - box.top, bottom: r.bottom - box.top, left: r.left - box.left, right: r.right - box.left, y: r.top - box.top + r.height / 2 }; };
    const line = (m, n) => {
      const a = place(n), b = place(m.n);
      const hot = m.n === chosen.n || n === chosen.n || (before.has(m.n) && before.has(n));
      const same = Math.abs(a.y - b.y) < 10;
      const d = same ? `M${a.right} ${a.y}L${b.left} ${b.y}` : `M${a.x} ${a.bottom}C${a.x} ${a.bottom + 34} ${b.x} ${b.top - 34} ${b.x} ${b.top}`;
      return s('path', { d, class: hot ? 'hot' : null });
    };
    const all = MODULES.flatMap((m) => m.needs.map((n) => line(m, n)));
    add(wires, [...all.filter((p) => !p.classList.contains('hot')), ...all.filter((p) => p.classList.contains('hot'))]);
  }
  sc.sized(tree, draw);

  const el = h('div', { class: 'wrap page' },
    h('header', { class: 'page-head' }, h('h1', {}, 'Learning path'), h('p', {}, 'Press a module to see what it rests on and what it leads to. The blue lines trace everything you would want to know first.')),
    where(at),
    h('p', { class: 'track' }, TRACK.map((t, i) => [i ? h('span', { 'aria-hidden': 'true' }, '→') : null, h('b', {}, t)])),
    h('div', { class: 'tree-wrap' }, tree, detail),
    planner());
  show();
  return { el, title: 'Learning path' };
}

function where(at) {
  const { done, all } = progress.tally(LESSONS);
  if (!at) return h('div', { class: 'where' }, h('p', {}, h('b', {}, 'You have finished every open lesson. '), 'New modules open phase by phase. Until then, projects, practice problems and reviews are the best use of your time.'));
  const { lesson, started, href } = at;
  return h('div', { class: 'where' },
    h('p', {}, h('b', {}, done ? `You have finished ${done} of ${all} open lessons. ` : started ? 'You have begun. ' : 'You are at the very beginning. '), `${started && progress.get().last === lesson.id ? 'You are reading' : 'Next is'} “${lesson.title}”. ${MODULES.find((m) => m.id === lesson.module).why}`),
    h('div', { class: 'btn-row' }, h('a', { class: 'btn primary', href }, started ? 'Continue' : 'Start'), h('a', { class: 'btn quiet', href: '#/start' }, started ? 'Change your starting point' : 'Not a beginner?')));
}

const span = (weeks) => (weeks < 9 ? `${Math.max(1, Math.round(weeks))} weeks` : weeks < 100 ? `${Math.round(weeks / 4.35)} months` : `${(weeks / 52).toFixed(1)} years`);

function planner() {
  const out = h('div', { class: 'plan', 'aria-live': 'polite' });
  const draw = () => {
    const pace = progress.PACES[progress.get().pace];
    const middle = (pace.low + pace.high) / 2;
    const rows = plan(middle), total = rows[rows.length - 1].to;
    const date = (weeks) => new Date(Date.now() + weeks * 7 * 864e5).toLocaleDateString(undefined, { month: 'short', year: 'numeric' });
    out.replaceChildren(
      h('p', { class: 'plan-sum' }, h('b', {}, `${span(totalHours() / pace.high)} to ${span(totalHours() / pace.low)}`), ` for the whole path at ${pace.hours}.`),
      h('ol', { class: 'gantt' }, LEVELS.map((level) => {
        const mine = rows.filter((r) => r.mod.level === level.id), from = mine[0].from, to = mine[mine.length - 1].to;
        return h('li', {}, h('b', {}, level.title), h('span', { class: 'bar' }, h('i', { style: { left: `${(from / total) * 100}%`, width: `${((to - from) / total) * 100}%` } })), h('span', { class: 'when' }, `${date(from)} to ${date(to)}`));
      })),
      h('h3', {}, 'Your first weeks'), h('ol', { class: 'weeks' }, firstWeeks(middle)));
  };
  const pick = segmented({ label: 'Pace', value: progress.get().pace, options: Object.entries(progress.PACES).map(([id, p]) => [id, `${p.label}: ${p.hours}`]), onchange: (id) => { progress.set({ pace: id }); draw(); } });
  draw();
  return h('section', { class: 'planner' }, h('h2', {}, 'Plan your weeks'), pick.el, out,
    h('p', { class: 'fine' }, 'These are our own estimates of effort, counting from today, and modules marked as planned are not open yet. Two people who spend the same hours will not end up at the same level. What you can do without notes is the better measure.'));
}

/** Spreads the open lessons, with practice time, over the first weeks. */
function firstWeeks(hours) {
  const work = LESSONS.flatMap((l) => [[`Read “${l.title}” and use its lab`, l.minutes / 60], ['Do its exercises and quiz, then type the code yourself', 0.75], ['Review the quiz and attempt the larger challenge', 0.6]]);
  const weeks = [[]];
  let used = 0;
  for (const [text, time] of work) {
    if (used + time > hours && weeks[weeks.length - 1].length) { weeks.push([]); used = 0; }
    weeks[weeks.length - 1].push(text); used += time;
  }
  return weeks.slice(0, 5).map((items) => h('li', {}, h('ul', {}, items.map((t) => h('li', {}, t)))));
}
