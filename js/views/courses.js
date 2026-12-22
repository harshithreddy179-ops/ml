import { h, plural } from '../dom.js';
import { LEVELS, MODULES, PHASES, moduleById, lessonsOf, isLive, isComplete } from '../data/curriculum.js';
import { labById } from '../data/labs.js';
import { labsOf } from '../data/lab-notes.js';
import { backLink, filterBar, linkList, pager, projectLink, projectsOf } from '../nav.js';
import * as progress from '../progress.js';
import notFound from './not-found.js';

const status = (m) => {
  if (!isLive(m)) return h('span', { class: 'tag' }, `Phase ${m.phase}`);
  const { done, all } = progress.tally(lessonsOf(m.id));
  if (done === all) return h('span', { class: 'tag done' }, isComplete(m) ? 'Done' : 'Open lessons done');
  return h('span', { class: 'tag live' }, done ? `${done} of ${all} done` : `${plural(all, 'lesson')}${isComplete(m) ? '' : ' open'}`);
};
const lessonRow = (l, here) => {
  const done = progress.isDone(l.id);
  return h('li', {}, h('a', { href: progress.lessonHref(l.id), class: done ? 'done' : here ? 'here' : null }, h('span', { class: 'mk', 'aria-hidden': 'true' }, done ? '✓' : ''), h('b', {}, l.title), h('small', {}, done ? 'Completed' : here ? 'Continue here' : `${l.minutes} minutes`)));
};

/* Modules opened by hand stay open while this tab does, so that coming back finds the page as it was. */
const opened = new Set();
let lastHere = null;

export default function courses({ args }) {
  if (args[0]) return detail(args[0]);
  const here = progress.resume()?.lesson;
  if (here && here.module !== lastHere) { opened.add(here.module); lastHere = here.module; }

  const rows = MODULES.map((m) => {
    const lessons = lessonsOf(m.id).map((l) => ({ text: `${l.title} ${l.summary}`, el: lessonRow(l, l === here) }));
    const head = [h('span', { class: 'num' }, m.n), h('b', {}, m.title), h('span', { class: 'why' }, m.why), status(m)];
    const fold = lessons.length > 0 && h('details', { class: 'module-fold', open: opened.has(m.id) },
      h('summary', { class: 'module-row', onclick: () => { if (fold.open) opened.delete(m.id); else opened.add(m.id); name(); } }, head),
      h('ol', { class: 'lesson-rows' }, lessons.map((l) => l.el)), h('a', { class: 'crumb', href: `#/courses/${m.id}` }, 'Module page: projects, laboratories and everything it covers'));
    return { m, lessons, fold, text: `${m.title} ${m.topics.join(' ')}`, el: h('li', {}, fold || h('a', { class: 'module-row', href: `#/courses/${m.id}` }, head)) };
  });
  const folds = rows.filter((r) => r.fold), allOpen = () => folds.every((r) => opened.has(r.m.id));
  const every = h('button', { type: 'button', class: 'btn quiet', onclick: () => { const on = !allOpen(); folds.forEach((r) => { r.fold.open = on; if (on) opened.add(r.m.id); else opened.delete(r.m.id); }); name(); } });
  const name = () => { every.textContent = allOpen() ? 'Close every module' : 'Open every module'; };
  name();

  const levels = LEVELS.map((level) => ({ level, el: h('section', { class: 'level' }, h('header', {}, h('h2', {}, level.title), h('p', {}, level.goal)), h('ol', {}, rows.filter((r) => r.m.level === level.id).map((r) => r.el))) }));
  const filter = filterBar('courses', { label: 'Level', groups: LEVELS.map((l) => [l.id, l.title]), hint: 'Find a lesson', one: 'module', many: 'modules', apply: (group, matches, searching) => {
    let shown = 0;
    rows.forEach(({ m, lessons, fold, text, el }) => {
      const hits = lessons.filter((l) => matches(l.text));
      el.hidden = (group !== 'all' && String(m.level) !== group) || !(hits.length || matches(text));
      if (!el.hidden) shown += 1;
      lessons.forEach((l) => { l.el.hidden = hits.length > 0 && !hits.includes(l); });
      if (fold) fold.open = searching || opened.has(m.id);
    });
    levels.forEach(({ level, el }) => { el.hidden = !rows.some((r) => r.m.level === level.id && !r.el.hidden); });
    return shown;
  } });
  return { title: 'Courses', el: h('div', { class: 'wrap page' },
    h('header', { class: 'page-head' }, h('h1', {}, 'Courses'), h('p', {}, 'Twenty-five modules in order. Open one to see its lessons. Modules marked with a phase are still being written.'),
      h('div', { class: 'btn-row' }, every, h('a', { class: 'btn quiet', href: '#/start' }, 'Find your starting point'))),
    filter, levels.map((l) => l.el)) };
}

function detail(id) {
  const m = moduleById(id);
  if (!m) return notFound();
  const list = lessonsOf(id), { done, all } = progress.tally(list), next = list.find((l) => !progress.isDone(l.id));
  const leadsTo = MODULES.filter((x) => x.needs.includes(m.n));
  const links = (mods) => mods.map((x) => h('li', {}, h('a', { href: `#/courses/${x.id}` }, x.title)));
  const extra = [...projectsOf(id).map(projectLink), ...[...new Set(list.flatMap((l) => labsOf(l.id)))].map(labById).filter((l) => l.live).map((l) => ['Laboratory', l.title, l.text, `#/playground/${l.id}`])];
  return { title: m.title, el: h('div', { class: 'wrap page' },
    h('header', { class: 'page-head' }, backLink('#/courses', 'All courses'), h('h1', {}, m.title), h('p', {}, m.why),
      all > 0 && h('div', { class: 'module-now' }, next && h('a', { class: 'btn primary', href: progress.lessonHref(next.id) }, done ? 'Continue: ' : 'Start: ', next.title),
        h('div', { class: 'share' }, h('div', { class: 'meter', 'aria-hidden': 'true' }, h('i', { style: { width: `${(done / all) * 100}%` } })), h('p', {}, `${done} of ${plural(all, 'lesson')} finished`)))),
    h('div', { class: 'module' },
      h('div', {},
        h('h2', {}, isComplete(m) ? 'Lessons' : all ? 'Open lessons' : 'No lessons yet'),
        all ? h('ol', { class: 'lesson-list' }, list.map((l) => h('li', {}, h('a', { href: progress.lessonHref(l.id) }, h('b', {}, l.title), h('span', {}, l.summary), h('small', {}, progress.isDone(l.id) ? 'Completed' : `${l.minutes} minutes`)))))
          : h('p', { class: 'planned' }, `This module is planned for phase ${m.phase}, “${PHASES[m.phase]}”. Below is what it will cover.`),
        extra.length > 0 && [h('h2', {}, 'Use what you learn'), linkList(extra)],
        h('h2', {}, isComplete(m) ? 'What it covers' : all ? 'Everything this module will cover' : 'What it will cover'),
        all && !isComplete(m) ? h('p', { class: 'planned' }, `The rest arrives in phase ${m.phase}, “${PHASES[m.phase]}”.`) : null,
        h('ul', { class: 'topics' }, m.topics.map((t) => h('li', {}, t)))),
      h('aside', {}, h('dl', { class: 'facts' }, h('dt', {}, isComplete(m) ? 'Effort' : 'Planned effort'), h('dd', {}, `About ${m.hours} hours`), h('dt', {}, 'Level'), h('dd', {}, LEVELS[m.level].title)),
        h('h3', {}, 'Learn first'), m.needs.length ? h('ul', {}, links(m.needs.map((n) => MODULES[n - 1]))) : h('p', {}, 'Nothing. You can start here.'),
        leadsTo.length > 0 && [h('h3', {}, 'It opens the way to'), h('ul', {}, links(leadsTo))])),
    pager('Previous and next module', MODULES, m, (x) => [x.title, `#/courses/${x.id}`])) };
}
