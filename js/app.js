import { h, swap, $, $$, icon, logo, announce } from './dom.js';
import * as router from './router.js';
import * as progress from './progress.js';
import { themePicker } from './theme.js';
import { openSearch, searchKeys } from './search-ui.js';
import { closeTerm } from './terms.js';
import { lessonById, moduleById, lessonsOf } from './data/curriculum.js';

const NAV = [
  ['Learn', [['home', 'Home'], ['path', 'Learning path'], ['courses', 'Courses']]],
  ['Practise', [['practice', 'Practice problems'], ['playground', 'Playground'], ['algorithms', 'Algorithms'], ['projects', 'Projects']]],
  ['Look further', [['glossary', 'Glossary'], ['research', 'Research'], ['career', 'Career roadmap'], ['progress', 'My progress']]],
];
const href = (name) => (name === 'home' ? '#/' : `#/${name}`);
const ROUTES = {
  home: () => import('./views/home.js'),
  path: () => import('./views/path.js'),
  courses: () => import('./views/courses.js'),
  learn: () => import('./views/lesson.js'),
  practice: () => import('./views/practice.js'),
  playground: () => import('./views/playground.js'),
  algorithms: () => import('./views/algorithms.js'),
  projects: () => import('./views/projects.js'),
  research: () => import('./views/research.js'),
  career: () => import('./views/career.js'),
  glossary: () => import('./views/glossary.js'),
  progress: () => import('./views/progress.js'),
  notFound: () => import('./views/not-found.js'),
};

const brand = () => h('a', { class: 'brand', href: '#/', 'aria-label': 'MINDCRAFT, home' }, logo(), 'MINDCRAFT');
const links = () => NAV.map(([title, items]) => h('div', { class: 'nav-group' }, h('p', {}, title), items.map(([name, label]) => h('a', { class: 'nav-link', href: href(name), 'data-nav': name }, label))));

function buildShell() {
  const mac = /Mac|iPhone|iPad/.test(navigator.userAgent);
  $('#sidebar').append(brand(), h('button', { type: 'button', class: 'search-open', onclick: openSearch }, icon('search'), 'Search', h('kbd', {}, mac ? '⌘K' : 'Ctrl K')),
    h('div', { id: 'side-links' }, links()), h('div', { id: 'side-lesson', hidden: true }), h('div', { class: 'sidebar-foot' }, themePicker()));

  const menu = h('dialog', { class: 'menu', 'aria-label': 'Menu' },
    h('div', { class: 'menu-head' }, brand(), h('button', { type: 'button', class: 'icon-btn', 'aria-label': 'Close menu', onclick: () => menu.close() }, icon('close'))),
    links(), h('div', { class: 'sidebar-foot' }, themePicker()));
  menu.addEventListener('click', (e) => { if (e.target === menu || e.target.closest('a')) menu.close(); });
  document.body.append(menu);
  const openMenu = () => menu.showModal();

  $('#topbar').append(brand(), h('div', { class: 'topbar-tools' },
    h('button', { type: 'button', class: 'icon-btn', 'aria-label': 'Search', onclick: openSearch }, icon('search')),
    h('button', { type: 'button', class: 'icon-btn', 'aria-label': 'Open menu', onclick: openMenu }, icon('menu'))));
  const tab = (name, label, pic) => h('a', { href: href(name), 'data-nav': name }, icon(pic), label);
  $('#tabbar').append(tab('home', 'Home', 'home'), tab('path', 'Path', 'path'), tab('courses', 'Courses', 'play'), tab('playground', 'Labs', 'lab'),
    h('button', { type: 'button', onclick: openMenu }, icon('menu'), 'More'));
  $('[data-skip]').addEventListener('click', (e) => { e.preventDefault(); $('#main').focus(); });
}

function markNav(name) {
  const active = name === 'learn' ? 'courses' : name;
  $$('[data-nav]').forEach((a) => (a.dataset.nav === active ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current')));
}

/** On a lesson, the sidebar becomes that lesson's contents. */
function sideForLesson(id, sections) {
  const box = $('#side-lesson'), on = Boolean(sections);
  box.hidden = !on; $('#side-links').hidden = on;
  if (!on) { box.replaceChildren(); return; }
  const lesson = lessonById(id);
  swap(box,
    h('a', { class: 'nav-link back', href: `#/courses/${lesson.module}` }, h('span', {}, icon('back'), moduleById(lesson.module).title)),
    h('ol', { class: 'toc', 'aria-label': 'Sections of this lesson' }, sections.map((x) => h('li', {}, h('a', { href: `#/learn/${id}/${x.id}`, 'data-section': x.id }, x.text)))),
    h('p', { class: 'toc-title' }, moduleById(lesson.module).title),
    lessonsOf(lesson.module).map((l) => h('a', { class: 'nav-link small', href: `#/learn/${l.id}`, 'aria-current': l.id === id ? 'page' : null }, l.title, progress.isDone(l.id) ? h('small', { 'aria-label': 'completed' }, '✓') : null)));
}

let cleanup = [];
let current = '';
async function onRoute(route, load, fresh) {
  closeTerm();
  const key = `${route.name}/${route.args[0] || ''}`;
  const main = $('#main');
  // Moving between sections of the page that is already open: just scroll.
  if (key === current && main.dataset.scrolls && route.args[1]) { jump(route.args[1]); return; }
  let view;
  try { view = await load(); } catch (error) {
    console.error(error);
    if (fresh()) main.replaceChildren(h('div', { class: 'wrap page' }, h('h1', {}, 'This page did not load'), h('p', {}, 'The connection may have dropped. '), h('button', { class: 'btn', onclick: () => location.reload() }, 'Reload')));
    return;
  }
  if (!fresh()) return;
  const undo = [];
  const context = { args: route.args, onDestroy: (fn) => undo.push(fn), sideForLesson, alive: fresh };
  let result;
  try { result = await view.default(context); } catch (error) {
    undo.forEach((fn) => fn());
    console.error(error);
    if (fresh()) main.replaceChildren(h('div', { class: 'wrap page' }, h('h1', {}, 'Something went wrong on this page'), h('p', {}, h('a', { href: '#/' }, 'Go back home'))));
    return;
  }
  if (!fresh()) { undo.forEach((fn) => fn()); return; }
  cleanup.forEach((fn) => fn());
  cleanup = undo;
  if (!result.lesson) sideForLesson();
  document.title = result.title ? `${result.title} · MINDCRAFT` : 'MINDCRAFT: machine learning you can take hold of';
  main.replaceChildren(result.el, footer());
  if (result.lesson) main.dataset.scrolls = '1'; else delete main.dataset.scrolls;
  markNav(route.name);
  const first = current === '';
  current = key;
  if (route.args[1] && result.lesson) jump(route.args[1]);
  else {
    scrollTo(0, 0);
    if (!first) { const title = $('h1', main); if (title) { title.tabIndex = -1; title.focus({ preventScroll: true }); } announce(document.title); }
  }
}
function jump(id) {
  const target = document.getElementById(`s-${id}`);
  if (target) { target.scrollIntoView(); target.focus({ preventScroll: true }); }
}

const footer = () => h('footer', { class: 'foot' }, h('div', { class: 'wrap' },
  h('p', {}, 'MINDCRAFT is free, runs entirely in your browser, and keeps your progress on this device only. Datasets are invented unless a page says otherwise.'),
  h('a', { href: 'https://github.com/harshithreddy179-ops/ml', target: '_blank', rel: 'noopener' }, 'Source code and roadmap')));

buildShell();
searchKeys();
progress.onChange(() => { if (!progress.canSave() && !onRoute.warned) { onRoute.warned = true; announce('Progress cannot be saved in this browser. Export it from My progress before you leave.'); } });
router.start(ROUTES, { onRoute });
