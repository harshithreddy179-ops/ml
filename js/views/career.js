import { h, icon, plural, swap } from '../dom.js';
import { parse } from '../markdown.js';
import { render } from '../render.js';
import { GOALS, year } from '../data/roadmap.js';
import { lessonsOf } from '../data/curriculum.js';
import { linkList } from '../nav.js';
import * as progress from '../progress.js';
import { segmented, slider } from '../visualizations/kit.js';

const KIND = { learn: 'Learn', build: 'Build', show: 'Show' };
export default async function career({ onDestroy }) {
  const response = await fetch('content/pages/career.md');
  if (!response.ok) throw new Error('Career page missing');
  const lessons = lessonsOf('m25').map((l) => ['Lesson', l.title, l.summary, progress.lessonHref(l.id)]);
  return { title: 'Career roadmap', el: h('div', { class: 'wrap page' },
    h('header', { class: 'page-head' }, h('h1', {}, 'Career roadmap'), h('p', {}, 'What foundations get you, what they do not, and one honest year planned by the hours you really have.')),
    h('article', { class: 'prose prose-page' }, render(parse(await response.text()), { id: 'career', onDestroy })), planner(),
    h('section', { class: 'level' }, h('h2', {}, 'Lessons for this part of the way'), linkList([...lessons, ['Lab', 'Interview practice', 'Answer aloud, then check your points. Difficult cards come back sooner.', '#/playground/interview']]))) };
}

/** Twelve months, drawn to scale. Every step can be ticked; modules tick themselves when their lessons are done. */
function planner() {
  const sum = h('p', { class: 'plan-sum', role: 'status' }), chart = h('ol', { class: 'months' }), rest = h('div', { class: 'rest' });
  const own = (step) => /^m\d+$/.test(step.id) && lessonsOf(step.id).every((l) => progress.isDone(l.id));
  const done = (step) => own(step) || Boolean(progress.get().roadmap[step.id]);
  function draw() {
    const { goal, yearHours } = progress.get(), plan = year(goal, yearHours), all = plan.months.flatMap((steps, from) => steps.map((x) => ({ ...x, from })));
    const count = () => { const n = all.filter(done).length; sum.replaceChildren(h('b', {}, `${plural(all.length, 'step')} in twelve months`), ` at ${plural(yearHours, 'hour')} a week, towards: ${GOALS[goal].name}. `, n ? `${n} done.` : 'Tick a step when it is finished.'); };
    swap(chart, all.map((x) => {
      const row = h('li', { class: `${x.kind} ${done(x) ? 'done' : ''}` });
      const b = h('button', { type: 'button', class: 'tick', 'aria-pressed': String(done(x)), 'aria-label': `Done: ${x.title}`, disabled: own(x), onclick: () => { progress.toggleStep(x.id); b.setAttribute('aria-pressed', String(done(x))); row.classList.toggle('done', done(x)); count(); } }, icon('check'));
      row.append(b, h('div', {}, h('a', { href: x.href }, x.title), h('small', {}, `${KIND[x.kind]}, about ${x.hours} hours, ${x.until > x.from ? `months ${x.from + 1} to ${x.until + 1}` : `month ${x.from + 1}`}`), h('p', {}, x.why)),
        h('span', { class: 'span', 'aria-hidden': 'true' }, h('i', { style: `left:${(x.from / 12) * 100}%;width:${((x.until - x.from + 1) / 12) * 100}%` })));
      return row;
    }));
    swap(rest, plan.later.length > 0 && [h('h3', {}, 'What does not fit into this year'), h('p', {}, `The whole route takes about ${plan.hours} hours. These steps wait for the second year, and that is fine: `, plan.later.map((x, i) => [i ? ', ' : '', h('a', { href: x.href }, x.title)]), '.')],
      !plan.later.length && [h('h3', {}, 'It all fits'), h('p', {}, `The route takes about ${plan.hours} hours, and you have ${yearHours * 52}. Use the rest for a second project of your own, not for more lessons.`)]);
    count();
  }
  draw();
  return h('section', { class: 'planner year-plan', id: 'year' }, h('h2', {}, 'One honest year'), h('p', { class: 'fine' }, 'Choose where you want to go, and how many hours a week you really have. The hours for each step are our own estimates. Nobody can promise you a job at the end, but every step leaves something that you can do or show.'),
    segmented({ label: 'Where to?', show: true, value: progress.get().goal, options: Object.entries(GOALS).map(([id, g]) => [id, g.name]), onchange: (goal) => { progress.set({ goal }); draw(); } }).el,
    slider({ label: 'Hours a week', min: 1, max: 20, step: 1, value: progress.get().yearHours, format: (v) => plural(v, 'hour'), oninput: (yearHours) => { progress.set({ yearHours }); draw(); } }).el,
    sum, h('p', { class: 'kinds' }, Object.entries(KIND).map(([id, name]) => h('span', { class: id }, name))), h('div', { class: 'axis', 'aria-hidden': 'true' }, Array.from({ length: 12 }, (_, i) => h('span', {}, i + 1))), chart, rest);
}
