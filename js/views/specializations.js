// Ten directions: a chooser that sorts them by what you like, and one page for each with a path to walk.
import { h, icon, plural } from '../dom.js';
import { LIKES, TRACKS, trackById } from '../data/tracks.js';
import { lessonById } from '../data/curriculum.js';
import { labById } from '../data/labs.js';
import { backLink, pager } from '../nav.js';
import * as progress from '../progress.js';
import notFound from './not-found.js';

const liked = new Set(); // stays as it is while this tab is open
const walked = (t) => { const own = [...t.more, ...t.papers, ...t.build], done = progress.get().roadmap; return { all: t.lessons.length + own.length, done: t.lessons.filter((id) => progress.isDone(id)).length + own.filter(([title]) => done[key(t, title)]).length }; };
const key = (t, title) => `t:${t.id}:${title.toLowerCase().replace(/[^a-z0-9]+/g, '-').slice(0, 40)}`;
const meter = ({ done, all }) => h('span', { class: 'walked', role: 'img', 'aria-label': `${done} of ${all} steps done` }, Array.from({ length: all }, (_, i) => h('i', { class: i < done ? 'on' : '' })));

export default function specializations({ args }) {
  if (args[0]) { const t = trackById(args[0]); return t ? detail(t) : notFound(); }
  const say = h('p', { class: 'fine', role: 'status' });
  const cards = TRACKS.map((t) => ({ t, el: h('li', {}, h('a', { class: 'track-card', href: `#/specializations/${t.id}` }, h('b', {}, t.name), h('span', {}, t.line), h('span', { class: 'fits' }), meter(walked(t)))) }));
  const list = h('ol', { class: 'tracks' }, cards.map((c) => c.el));
  function order() {
    const score = (t) => t.likes.filter((l) => liked.has(l)).length;
    const sorted = [...cards].sort((a, b) => score(b.t) - score(a.t) || TRACKS.indexOf(a.t) - TRACKS.indexOf(b.t)), top = score(sorted[0].t);
    sorted.forEach(({ t, el }) => { const n = score(t), both = LIKES.filter(([id]) => liked.has(id) && t.likes.includes(id)).map(([, name]) => name.toLowerCase()); el.classList.toggle('closest', n > 0 && n === top); el.classList.toggle('distant', liked.size > 0 && !n); el.querySelector('.fits').textContent = both.length ? `Because you like ${both.join(' and ')}` : ''; });
    list.append(...sorted.map((c) => c.el));
    say.textContent = !liked.size ? 'Choose what draws you, and the list sorts itself. It is a hint, not a test.' : top ? `Closest to you: ${sorted.filter((c) => score(c.t) === top).map((c) => c.t.name).join(', ')}.` : '';
  }
  const chips = h('div', { class: 'chips', role: 'group', 'aria-label': 'What draws you?' }, LIKES.map(([id, name]) => { const b = h('button', { type: 'button', class: 'chip', 'aria-pressed': String(liked.has(id)), onclick: () => { if (liked.has(id)) liked.delete(id); else liked.add(id); b.setAttribute('aria-pressed', String(liked.has(id))); order(); } }, name); return b; }));
  order();
  return { title: 'Specializations', el: h('div', { class: 'wrap page' },
    h('header', { class: 'page-head' }, h('h1', {}, 'Specializations'), h('p', {}, 'Ten directions to go deep in. Each one has its own path: lessons on this site, then a free book, three papers, something to build, and a test for yourself.')),
    h('section', { class: 'draws' }, h('h2', {}, 'What draws you?'), chips, say), list,
    h('p', { class: 'fine' }, 'You do not have to decide forever. Choose one for three months. What you learn about data, testing and honest comparison is the same everywhere.')) };
}

function detail(t) {
  const bar = h('div', { class: 'track-walked' });
  const drawBar = () => { const w = walked(t); bar.replaceChildren(meter(w), h('small', {}, w.done === w.all ? 'Every step done. Now build something nobody has asked for.' : `${w.done} of ${plural(w.all, 'step')} done`)); };
  const tick = (title) => { const id = key(t, title), on = () => Boolean(progress.get().roadmap[id]), b = h('button', { type: 'button', class: 'tick', 'aria-pressed': String(on()), 'aria-label': `Done: ${title}`, onclick: () => { progress.toggleStep(id); b.setAttribute('aria-pressed', String(on())); drawBar(); } }, icon('check')); return b; };
  const out = (title, note, href, why) => h('li', {}, tick(title), h('div', {}, href ? h('a', href.startsWith('#') ? { href } : { href, target: '_blank', rel: 'noopener' }, title) : h('b', {}, title), note && h('small', {}, note), h('p', {}, why)));
  const station = (n, title, text, ...body) => h('section', { class: 'station' }, h('span', { class: 'stop', 'aria-hidden': 'true' }, n), h('h2', {}, title), h('p', { class: 'note' }, text), body);
  drawBar();
  return { title: t.name, el: h('div', { class: 'wrap page direction' }, backLink('#/specializations', 'All specializations'),
    h('header', { class: 'page-head' }, h('h1', {}, t.name), h('p', {}, t.line)), bar,
    h('dl', { class: 'track-facts' }, [['A normal week', t.day], ['What is hard about it', t.hard], ['Mathematics', t.maths]].map(([k, v]) => h('div', {}, h('dt', {}, k), h('dd', {}, v)))),
    h('div', { class: 'stations' },
      station(1, 'Learn on this site', 'In this order. Each lesson says what it needs.', h('ol', { class: 'linked' }, t.lessons.map((id) => { const l = lessonById(id), done = progress.isDone(id); return h('li', {}, h('a', { href: progress.lessonHref(id), class: done ? 'done' : '' }, h('b', {}, l.title), h('small', {}, done ? '✓ Completed' : `${l.minutes} minutes`))); })),
        h('p', { class: 'fine' }, 'Laboratories to play with: ', t.labs.flatMap((id, i) => [i ? ', ' : '', h('a', { href: `#/playground/${id}` }, labById(id).title)]), '.')),
      station(2, 'Go deeper with one book or course', 'One is enough. Finish it before you begin the next.', h('ul', { class: 'ticked' }, t.more.map(([title, by, href, why]) => out(title, by, href, why)))),
      station(3, 'Read three papers', 'In three rounds, as in the lesson on reading papers. Tick a paper when you can explain it to a friend.', h('ul', { class: 'ticked' }, t.papers.map(([title, year, href, why]) => out(title, String(year), href, why)))),
      station(4, 'Build', 'First a guided project, then one of your own.', h('ul', { class: 'ticked' }, t.build.map(([title, why, href]) => out(title, '', href, why)))),
      station(5, 'Test yourself', 'You are ready to go on when you can do this without looking it up.', h('ul', { class: 'able' }, t.able.map((x) => h('li', {}, x))))),
    pager('Previous and next specialization', TRACKS, t, (x) => [x.name, `#/specializations/${x.id}`])) };
}
