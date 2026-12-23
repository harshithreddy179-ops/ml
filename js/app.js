import { h, swap, $, $$, icon, logo, announce } from './dom.js';
import * as router from './router.js';
import * as progress from './progress.js';
import { arrive, settled, restore } from './places.js';
import { themePicker } from './theme.js';
import { openSearch, searchKeys } from './search-ui.js';
import { closeTerm } from './terms.js';
import { segmented } from './visualizations/kit.js';
import { sectionList, moduleList, lessonTurn, continueLink } from './nav.js';
import { lessonById, moduleById } from './data/curriculum.js';

const NAV = [
  ['Learn', [['home', 'Home'], ['path', 'Learning path'], ['courses', 'Courses']]],
  ['Practise', [['practice', 'Practice problems'], ['playground', 'Playground'], ['algorithms', 'Algorithms'], ['projects', 'Projects']]],
  ['Look further', [['glossary', 'Glossary'], ['specializations', 'Specializations'], ['research', 'Research'], ['career', 'Career roadmap'], ['progress', 'My progress']]],
];
const href = (name) => (name === 'home' ? '#/' : `#/${name}`);
const ROUTES = {
  home: () => import('./views/home.js'),
  start: () => import('./views/start.js'),
  path: () => import('./views/path.js'),
  courses: () => import('./views/courses.js'),
  learn: () => import('./views/lesson.js'),
  practice: () => import('./views/practice.js'),
  playground: () => import('./views/playground.js'),
  algorithms: () => import('./views/algorithms.js'),
  projects: () => import('./views/projects.js'),
  specializations: () => import('./views/specializations.js'),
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
    h('div', { 'data-go-on': '' }), h('div', { id: 'side-tabs', hidden: true }),
    h('div', { class: 'side-mid' }, h('div', { id: 'side-panel' }), h('div', { id: 'side-links' }, links())),
    h('div', { class: 'sidebar-foot' }, h('div', { id: 'side-turn', hidden: true }), themePicker()));

  const menu = sheet('Menu', h('div', { 'data-go-on': '' }), links(), h('div', { class: 'sidebar-foot' }, themePicker()));
  const openMenu = () => menu.showModal();

  $('#topbar').append(brand(), h('div', { class: 'topbar-tools' },
    h('button', { type: 'button', class: 'icon-btn', 'aria-label': 'Search', onclick: openSearch }, icon('search')),
    h('button', { type: 'button', class: 'icon-btn', 'aria-label': 'Open menu', onclick: openMenu }, icon('menu'))));
  const tab = (name, label, pic) => h('a', { href: href(name), 'data-nav': name }, icon(pic), label);
  $('#tabbar').append(tab('home', 'Home', 'home'), tab('path', 'Path', 'path'), tab('courses', 'Courses', 'play'), tab('playground', 'Labs', 'lab'),
    h('button', { type: 'button', onclick: openMenu }, icon('menu'), 'More'));
  $('[data-skip]').addEventListener('click', (e) => { e.preventDefault(); $('#main').focus(); });
}

/** A panel that slides in from the side. Following any link in it closes it. */
function sheet(label, ...content) {
  const box = h('dialog', { class: 'menu', 'aria-label': label },
    h('div', { class: 'menu-head' }, label === 'Menu' ? brand() : h('p', { class: 'menu-title' }, label), h('button', { type: 'button', class: 'icon-btn', 'aria-label': `Close ${label.toLowerCase()}`, onclick: () => box.close() }, icon('close'))), content);
  box.addEventListener('click', (e) => { if (e.target === box || e.target.closest('a')) box.close(); });
  document.body.append(box);
  return box;
}

function markNav(name) {
  const active = { learn: 'courses', start: 'path' }[name] || name;
  $$('[data-nav]').forEach((a) => (a.dataset.nav === active ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current')));
}

/* ---- inside a lesson, the sidebar shows the lesson, its module, or the whole site ---- */
let lesson = null, tab = 'lesson', reached = '';
const contents = {
  open(id, sections) { lesson = { id, sections }; tab = 'lesson'; reached = sections[0]?.id || ''; drawSide(); },
  close() { lesson = null; drawSide(); },
  /** Marks the section on screen, wherever the contents are shown. */
  at(section) { if (section !== reached) { reached = section; markSection(); } },
  /** The same contents as a panel, for screens without a sidebar. */
  show() {
    const { id, sections } = lesson, module = moduleById(lessonById(id).module);
    const box = sheet('Contents', h('h2', {}, lessonById(id).title), sectionList(id, sections), h('h2', {}, `Lessons in module ${module.n}`), moduleList(id));
    box.addEventListener('close', () => box.remove());
    markSection();
    box.showModal();
    $('[aria-current="true"]', box)?.focus();
  },
};
function markSection() {
  if (!lesson) return;
  const now = lesson.sections.findIndex((x) => x.id === reached);
  lesson.sections.forEach(({ id }, i) => $$(`[data-section="${id}"]`).forEach((a) => {
    a.classList.toggle('passed', i < now);
    if (i === now) a.setAttribute('aria-current', 'true'); else a.removeAttribute('aria-current');
  }));
  // Keep the marked line in view when the list is taller than the window.
  const line = $('#side-panel [aria-current="true"]'), box = $('.side-mid');
  if (!line || box.scrollHeight <= box.clientHeight) return;
  const a = line.getBoundingClientRect(), b = box.getBoundingClientRect();
  if (a.top < b.top + 30 || a.bottom > b.bottom - 30) box.scrollTop += a.top - b.top - b.height / 2;
}
function drawSide() {
  const on = Boolean(lesson);
  $('#sidebar').classList.toggle('in-lesson', on);
  $('#side-tabs').hidden = !on; $('#side-turn').hidden = !on;
  $$('[data-go-on]').forEach((x) => { x.hidden = on && x.closest('#sidebar') !== null; swap(x, continueLink()); });
  if (on) {
    swap($('#side-tabs'), segmented({ label: 'Show in this sidebar', value: tab, options: [['lesson', 'Lesson'], ['module', 'Module'], ['menu', 'Menu']], onchange: (v) => { tab = v; fillSide(); } }).el);
    swap($('#side-turn'), lessonTurn(lessonById(lesson.id)));
  }
  fillSide();
}
function fillSide() {
  const show = lesson ? tab : 'menu';
  $('#side-links').hidden = show !== 'menu';
  swap($('#side-panel'), show === 'lesson' ? sectionList(lesson.id, lesson.sections) : show === 'module' ? moduleList(lesson.id) : null);
  $('.side-mid').scrollTop = 0;
  markSection();
}

/* ---- pages ---- */
let cleanup = [];
let current = '', address = '';
async function onRoute(route, load, fresh) {
  closeTerm();
  const key = `${route.name}/${route.args[0] || ''}`;
  const main = $('#main'), place = arrive(), from = address;
  address = location.hash || '#/';
  // Moving between sections of the page that is already open: just scroll.
  if (key === current && main.dataset.scrolls) { if (place) restore(place); else jump(route.args[1]); settled(); return; }
  let view;
  try { view = await load(); } catch (error) {
    console.error(error);
    if (fresh()) main.replaceChildren(h('div', { class: 'wrap page' }, h('h1', {}, 'This page did not load'), h('p', {}, 'The connection may have dropped. '), h('button', { class: 'btn', onclick: () => location.reload() }, 'Reload')));
    return;
  }
  if (!fresh()) return;
  const undo = [];
  const context = { args: route.args, onDestroy: (fn) => undo.push(fn), contents, alive: fresh };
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
  if (!result.lesson) contents.close();
  document.title = result.title ? `${result.title} · MINDCRAFT` : 'MINDCRAFT: machine learning you can take hold of';
  main.replaceChildren(result.el, footer());
  if (result.lesson) main.dataset.scrolls = '1'; else delete main.dataset.scrolls;
  markNav(route.name);
  const first = current === '';
  current = key;
  if (place) {
    restore(place);
    // Coming back: the keyboard goes on from the link that led away.
    const link = $$('a', main).find((a) => a.getAttribute('href') === from);
    if (link && !first) link.focus({ preventScroll: true });
    if (!first) announce(document.title);
  } else if (route.args[1] && result.lesson) jump(route.args[1]);
  else { scrollTo(0, 0); if (!first) { focusTitle(); announce(document.title); } }
  settled();
}
function focusTitle() { const title = $('#main h1'); if (title) { title.tabIndex = -1; title.focus({ preventScroll: true }); } }
/** Goes to a section, or to the top of the page when there is no such section. */
function jump(id) {
  const target = id && document.getElementById(`s-${id}`);
  if (target) { target.scrollIntoView(); target.focus({ preventScroll: true }); } else { scrollTo(0, 0); focusTitle(); }
}
// A link to the address that is already open changes nothing in the browser, so it is followed here.
document.addEventListener('click', (e) => {
  const link = e.target.closest?.('a[href^="#/"]');
  if (!link || e.ctrlKey || e.metaKey || e.shiftKey || link.getAttribute('href') !== (location.hash || '#/')) return;
  e.preventDefault();
  jump($('#main').dataset.scrolls && router.parse(location.hash).args[1]);
});

const footer = () => h('footer', { class: 'foot' }, h('div', { class: 'wrap' },
  h('p', {}, 'MINDCRAFT is free, runs entirely in your browser, and keeps your progress on this device only. Datasets are invented unless a page says otherwise.'),
  h('a', { href: 'https://github.com/harshithreddy179-ops/ml', target: '_blank', rel: 'noopener' }, 'Source code and roadmap')));

buildShell();
drawSide();
searchKeys();
progress.onChange(() => {
  $$('[data-go-on]').forEach((x) => swap(x, continueLink()));
  if (lesson && tab === 'module') fillSide();
  if (!progress.canSave() && !onRoute.warned) { onRoute.warned = true; announce('Progress cannot be saved in this browser. Export it from My progress before you leave.'); }
});
router.start(ROUTES, { onRoute });
