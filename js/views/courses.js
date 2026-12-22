import { h, plural } from '../dom.js';
import { LEVELS, MODULES, PHASES, moduleById, lessonsOf, isLive, isComplete } from '../data/curriculum.js';
import * as progress from '../progress.js';
import notFound from './not-found.js';

const status = (m) => {
  if (!isLive(m)) return h('span', { class: 'tag' }, `Phase ${m.phase}`);
  const list = lessonsOf(m.id), done = list.filter((l) => progress.isDone(l.id)).length;
  return done === list.length ? h('span', { class: 'tag done' }, isComplete(m) ? 'Done' : 'Open lessons done') : h('span', { class: 'tag live' }, isComplete(m) ? plural(list.length, 'lesson') : `${plural(list.length, 'lesson')} open`);
};

export default function courses({ args }) {
  if (args[0]) return detail(args[0]);
  return { title: 'Courses', el: h('div', { class: 'wrap page' },
    h('header', { class: 'page-head' }, h('h1', {}, 'Courses'), h('p', {}, 'Twenty-five modules in order. Open any of them to see what it covers. Modules marked with a phase are still being written.')),
    LEVELS.map((level) => h('section', { class: 'level' }, h('header', {}, h('h2', {}, level.title), h('p', {}, level.goal)),
      h('ol', {}, MODULES.filter((m) => m.level === level.id).map((m) => h('li', {}, h('a', { class: 'module-row', href: `#/courses/${m.id}` }, h('span', { class: 'num' }, m.n), h('b', {}, m.title), h('span', { class: 'why' }, m.why), status(m)))))))) };
}

function detail(id) {
  const m = moduleById(id);
  if (!m) return notFound();
  const list = lessonsOf(id);
  const leadsTo = MODULES.filter((x) => x.needs.includes(m.n));
  const links = (mods) => mods.map((x) => h('li', {}, h('a', { href: `#/courses/${x.id}` }, x.title)));
  return { title: m.title, el: h('div', { class: 'wrap page' },
    h('header', { class: 'page-head' }, h('a', { class: 'crumb', href: '#/courses' }, 'All courses'), h('h1', {}, m.title), h('p', {}, m.why)),
    h('div', { class: 'module' },
      h('div', {},
        h('h2', {}, isComplete(m) ? 'Lessons' : list.length ? 'Open lessons' : 'No lessons yet'),
        list.length ? h('ol', { class: 'lesson-list' }, list.map((l) => h('li', {}, h('a', { href: `#/learn/${l.id}` }, h('b', {}, l.title), h('span', {}, l.summary), h('small', {}, progress.isDone(l.id) ? 'Completed' : `${l.minutes} minutes`)))))
          : h('p', { class: 'planned' }, `This module is planned for phase ${m.phase}, “${PHASES[m.phase]}”. Below is what it will cover.`),
        h('h2', {}, isComplete(m) ? 'What it covers' : list.length ? 'Everything this module will cover' : 'What it will cover'),
        list.length && !isComplete(m) ? h('p', { class: 'planned' }, `The rest arrives in phase ${m.phase}, “${PHASES[m.phase]}”.`) : null,
        h('ul', { class: 'topics' }, m.topics.map((t) => h('li', {}, t)))),
      h('aside', {}, h('dl', { class: 'facts' }, h('dt', {}, isComplete(m) ? 'Effort' : 'Planned effort'), h('dd', {}, `About ${m.hours} hours`), h('dt', {}, 'Level'), h('dd', {}, LEVELS[m.level].title)),
        h('h3', {}, 'Learn first'), m.needs.length ? h('ul', {}, links(m.needs.map((n) => MODULES[n - 1]))) : h('p', {}, 'Nothing. You can start here.'),
        leadsTo.length > 0 && [h('h3', {}, 'It opens the way to'), h('ul', {}, links(leadsTo))]))) };
}
