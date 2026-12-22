import { h, toast } from '../dom.js';
import { parse } from '../markdown.js';
import { render } from '../render.js';
import { PROJECTS, projectById, projectCount } from '../data/projects.js';
import { moduleById } from '../data/curriculum.js';
import * as progress from '../progress.js';
import { colab } from './practice.js';
import notFound from './not-found.js';

export default function projects({ args, onDestroy, alive }) {
  if (args[0]) return detail(args[0], onDestroy, alive);
  const open = PROJECTS.flatMap(([, , list]) => list).filter((p) => p[3]).length, all = projectCount();
  return { title: 'Projects', el: h('div', { class: 'wrap page' },
    h('header', { class: 'page-head' }, h('h1', {}, 'Projects'), h('p', {}, `${open === all ? `${all} projects` : `${open} projects are open, out of ${all} planned`}, from a guessing game to an idea of your own. Each has starter code, hints that open one at a time, and tests that tell you when it works.`)),
    PROJECTS.map(([level, about, list]) => h('section', { class: 'level' }, h('header', {}, h('h2', {}, level), h('p', {}, about)),
      h('ol', { class: 'projects' }, list.map(([title, needs, text, id]) => { const m = moduleById(needs); return h('li', { class: id ? 'open' : null }, h('b', {}, id ? h('a', { href: `#/projects/${id}` }, title) : title), h('span', {}, text), h('small', {}, id && progress.projectDone(id) ? 'Done. ' : !id && h('span', { class: 'tag' }, `Phase ${m.phase}`), ' Needs ', h('a', { href: `#/courses/${m.id}` }, m.title))); }))))) };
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
    h('header', { class: 'page-head' }, h('a', { class: 'crumb', href: '#/projects' }, 'All projects'), h('h1', {}, p.title), h('p', {}, p.text), h('p', { class: 'fine' }, 'Uses ', h('a', { href: `#/courses/${m.id}` }, m.title), '.'),
      h('div', { class: 'btn-row' }, h('a', { class: 'btn primary', href: colab(file), target: '_blank', rel: 'noopener' }, 'Start in Colab'), h('a', { class: 'btn', href: file, download: '' }, 'Download the notebook'))),
    h('article', { class: 'prose' }, render(tree, { id: `project-${id}`, onDestroy })), finish) };
}
