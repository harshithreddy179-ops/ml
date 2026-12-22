import { h, toast } from '../dom.js';
import { parse } from '../markdown.js';
import { render } from '../render.js';
import { PROJECTS, projectById, projectCount } from '../data/projects.js';
import { moduleById } from '../data/curriculum.js';
import { backLink, filterBar, pager } from '../nav.js';
import * as progress from '../progress.js';
import { colab } from './practice.js';
import notFound from './not-found.js';

/** Projects that can be started today, in the order in which the page shows them. */
const OPEN = PROJECTS.flatMap(([, , list]) => list).filter((p) => p[3]);

export default function projects({ args, onDestroy, alive }) {
  if (args[0]) return detail(args[0], onDestroy, alive);
  const row = ([title, needs, text, id]) => {
    const m = moduleById(needs);
    return { text: `${title} ${text} ${m.title}`, el: h('li', { class: id ? 'open' : null }, h('b', {}, id ? h('a', { href: `#/projects/${id}` }, title) : title), h('span', {}, text), h('small', {}, id && progress.projectDone(id) ? 'Done. ' : !id && h('span', { class: 'tag' }, `Phase ${m.phase}`), ' Needs ', h('a', { href: `#/courses/${m.id}` }, m.title))) };
  };
  const levels = PROJECTS.map(([level, about, list]) => { const rows = list.map(row); return { level, rows, el: h('section', { class: 'level' }, h('header', {}, h('h2', {}, level), h('p', {}, about)), h('ol', { class: 'projects' }, rows.map((r) => r.el))) }; });
  const filter = filterBar('projects', { label: 'Level', groups: PROJECTS.map(([level]) => [level, level]), hint: 'Find a project', one: 'project', many: 'projects', apply: (wanted, matches) => levels.reduce((sum, { level, rows, el }) => {
    rows.forEach((r) => { r.el.hidden = !matches(r.text); });
    const shown = wanted === 'all' || wanted === level ? rows.filter((r) => !r.el.hidden).length : 0;
    el.hidden = shown === 0;
    return sum + shown;
  }, 0) });
  const open = OPEN.length, all = projectCount();
  return { title: 'Projects', el: h('div', { class: 'wrap page' },
    h('header', { class: 'page-head' }, h('h1', {}, 'Projects'), h('p', {}, `${open === all ? `${all} projects` : `${open} projects are open, out of ${all} planned`}, from a guessing game to an idea of your own. Each has starter code, hints that open one at a time, and tests that tell you when it works.`)),
    filter, levels.map((l) => l.el)) };
}

async function detail(id, onDestroy, alive) {
  const p = projectById(id);
  if (!p) return notFound();
  const response = await fetch(`content/projects/${id}.md`);
  if (!response.ok) throw new Error(`Project file missing: ${id}`);
  const tree = parse(await response.text());
  if (!alive()) return { el: h('div') };
  const file = `notebooks/project-${id}.ipynb`, m = moduleById(p.needs);
  const finish = h('div', { class: 'finish' });
  const draw = () => {
    const done = progress.projectDone(id);
    finish.replaceChildren(h('h2', {}, done ? 'Project done' : 'Does it pass its tests?'),
      h('p', {}, done ? 'Now show it to someone. Explaining what you built is the second half of the work.' : 'Mark it done when the tests pass and you could explain every line.'),
      h('div', { class: 'btn-row' }, !done && h('button', { type: 'button', class: 'btn primary', onclick: () => { const xp = progress.finishProject(id); toast('Project done', `+${xp} XP`); draw(); finish.querySelector('a').focus(); } }, 'Mark project done'), h('a', { class: 'btn', href: '#/projects' }, 'All projects')));
  };
  draw();
  return { title: p.title, el: h('div', { class: 'wrap page project' },
    h('header', { class: 'page-head' }, backLink('#/projects', 'All projects'), h('h1', {}, p.title), h('p', {}, p.text), h('p', { class: 'fine' }, 'Uses ', h('a', { href: `#/courses/${m.id}` }, m.title), '.'),
      h('div', { class: 'btn-row' }, h('a', { class: 'btn primary', href: colab(file), target: '_blank', rel: 'noopener' }, 'Start in Colab'), h('a', { class: 'btn', href: file, download: '' }, 'Download the notebook'))),
    h('article', { class: 'prose' }, render(tree, { id: `project-${id}`, onDestroy })), finish,
    pager('Previous and next project', OPEN, OPEN.find((x) => x[3] === id), ([title, , , to]) => [title, `#/projects/${to}`])) };
}
