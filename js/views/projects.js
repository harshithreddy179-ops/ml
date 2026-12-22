import { h } from '../dom.js';
import { PROJECTS } from '../data/projects.js';
import { moduleById } from '../data/curriculum.js';
export default () => ({ title: 'Projects', el: h('div', { class: 'wrap page' },
  h('header', { class: 'page-head' }, h('h1', {}, 'Projects'), h('p', {}, 'Twenty projects, from predicting a house price to testing an idea of your own. None is open yet. Each will arrive with a dataset, starter code, hints that open one at a time, and tests, once the modules it needs are ready.')),
  PROJECTS.map(([level, about, list]) => h('section', { class: 'level' }, h('header', {}, h('h2', {}, level), h('p', {}, about)),
    h('ol', { class: 'projects' }, list.map(([title, needs, text]) => { const m = moduleById(needs); return h('li', {}, h('b', {}, title), h('span', {}, text), h('small', {}, 'Needs ', h('a', { href: `#/courses/${m.id}` }, m.title))); }))))) });
