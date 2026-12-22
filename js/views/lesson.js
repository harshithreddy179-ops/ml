import { h, $$, icon, toast } from '../dom.js';
import { parse } from '../markdown.js';
import { render } from '../render.js';
import { math } from '../math.js';
import { LESSONS, lessonById, lessonsOf, moduleById } from '../data/curriculum.js';
import { stepsOf } from '../steps.js';
import { lessonTurn, linkList, relatedTo } from '../nav.js';
import * as progress from '../progress.js';
import { colab } from './practice.js';
import notFound from './not-found.js';

const STAY = 3000; // milliseconds in a section before it counts as the place where you stopped

export default async function lesson({ args, onDestroy, contents, alive }) {
  const meta = lessonById(args[0]);
  if (!meta) return notFound();
  const response = await fetch(meta.file);
  if (!response.ok) throw new Error(`Lesson file missing: ${meta.file}`);
  const tree = parse(await response.text());
  if (!alive()) return { el: h('div') };
  const module = moduleById(meta.module), mates = lessonsOf(meta.module);
  const sections = tree.filter((n) => n.type === 'heading' && n.level === 2).map(({ id, text }) => ({ id, text }));
  const stopped = !args[1] && sections.find((x) => x.id === progress.get().places[meta.id]);
  contents.open(meta.id, sections);
  progress.set({ last: meta.id });

  const formulas = () => h('div', { class: 'formulas' }, meta.formulas.map(([label, tex]) => h('div', {}, label && h('p', {}, label), math(tex, true))));
  const mark = h('button', { type: 'button', class: 'btn quiet', onclick: () => { progress.toggleBookmark(meta.id); showMark(); } });
  const showMark = () => { const on = progress.get().bookmarks.includes(meta.id); mark.replaceChildren(icon('bookmark'), on ? 'Bookmarked' : 'Bookmark'); mark.setAttribute('aria-pressed', String(on)); };
  showMark();

  const full = h('input', { type: 'checkbox', checked: progress.get().explain, onchange: () => { progress.set({ explain: full.checked }); $$('.explain', body).forEach((x) => { x.open = full.checked; }); } });
  const depth = tree.some((n) => n.type === 'symbols' || n.type === 'lines') && h('label', { class: 'check depth' }, full, h('span', {}, 'Explain every symbol and every line of code'));

  const next = LESSONS[LESSONS.indexOf(meta) + 1];
  const finish = h('div', { class: 'finish' });
  const showFinish = () => {
    const done = progress.isDone(meta.id);
    finish.replaceChildren(
      h('h2', {}, done ? 'Lesson complete' : 'Finished?'),
      h('p', {}, done ? 'Reopen it whenever you like. Your quiz will come back for review on its own schedule.' : 'Mark it complete when you could explain it to a friend without looking. Nothing is locked either way.'),
      h('div', { class: 'btn-row' },
        done && (next ? h('a', { class: 'btn primary', href: `#/learn/${next.id}` }, 'Next: ', next.title) : h('a', { class: 'btn primary', href: '#/projects' }, 'Build a project')),
        done ? h('button', { type: 'button', class: 'btn quiet', onclick: () => { progress.uncompleteLesson(meta.id); showFinish(); finish.querySelector('button').focus(); } }, 'Mark as not complete')
          : h('button', { type: 'button', class: 'btn primary', onclick: () => { const xp = progress.completeLesson(meta.id); toast('Lesson complete', xp ? `+${xp} XP` : meta.title); showFinish(); finish.querySelector('a').focus(); } }, 'Mark lesson complete')));
  };
  showFinish();

  const own = `notebooks/${meta.id}.ipynb`, code = tree.some((n) => n.type === 'code' && n.lang === 'python'), related = relatedTo(meta);
  const further = (code || related.length > 0) && h('div', { class: 'further' }, h('h2', {}, 'Now with your own hands'),
    code && [h('p', {}, 'The notebook holds the code from this lesson. Change something, predict what will happen, then run it.'),
      h('div', { class: 'btn-row' }, h('a', { class: 'btn', href: colab(own), target: '_blank', rel: 'noopener' }, 'Open the notebook in Colab'), h('a', { class: 'btn quiet', href: own, download: '' }, 'Download it'))],
    linkList(related));

  const needs = meta.needs.map(lessonById);
  const body = h('article', { class: 'prose' }, render(tree, { id: meta.id, onDestroy }));
  const bar = stepBar(meta.id, sections, contents.show);
  const el = h('div', { class: 'wrap page lesson' },
    h('div', { class: 'lesson-main' },
      h('header', { class: 'lesson-head' },
        h('p', {}, h('a', { href: `#/courses/${module.id}` }, `Module ${module.n}: ${module.title}`), ` · lesson ${mates.indexOf(meta) + 1} of ${mates.length} · about ${meta.minutes} minutes`),
        h('h1', {}, meta.title), h('p', { class: 'lede' }, meta.summary),
        h('p', { class: 'builds' }, needs.length ? ['Builds on ', needs.map((l, i) => [i ? (i === needs.length - 1 ? ' and ' : ', ') : '', h('a', { href: `#/learn/${l.id}` }, l.title), progress.isDone(l.id) && [' ', h('small', { role: 'img', 'aria-label': '(completed)' }, '✓')]]), '.'] : 'Needs nothing before it. You can start here.'),
        depth, mark),
      stopped && h('p', { class: 'resume' }, h('span', {}, 'Last time you stopped at “', stopped.text, '”.'), h('a', { class: 'btn', href: `#/learn/${meta.id}/${stopped.id}` }, 'Continue there')),
      bar.el,
      meta.formulas.length > 0 && h('details', { class: 'lesson-inline-rail' }, h('summary', {}, 'Formulas to keep'), formulas()),
      body, further, finish, lessonTurn(meta)),
    h('aside', { class: 'lesson-rail', 'aria-label': 'Notes for this lesson' }, meta.formulas.length > 0 && [h('p', { class: 'rail-title' }, 'Formulas to keep'), formulas()],
      h('p', { class: 'rail-note' }, 'Words with a dotted underline open a short definition.')));

  // Keep the contents in step with the reader, and remember the section where they stop.
  const heads = $$('h2[id]', body);
  let waiting = 0, stay = 0, at = sections[0].id;
  const follow = () => {
    waiting = 0;
    const box = body.getBoundingClientRect(), line = innerHeight * 0.32;
    bar.read(-box.top / (box.height - innerHeight));
    const now = heads.findLast((x) => x.getBoundingClientRect().top < line)?.id.slice(2) || sections[0].id;
    if (now === at) return;
    at = now; contents.at(now); bar.at(now);
    clearTimeout(stay);
    if (now !== sections[0].id) stay = setTimeout(() => progress.keepPlace(meta.id, now), STAY);
  };
  const scrolled = () => { waiting ||= requestAnimationFrame(follow); };
  addEventListener('scroll', scrolled, { passive: true });
  onDestroy(() => { removeEventListener('scroll', scrolled); cancelAnimationFrame(waiting); clearTimeout(stay); });
  return { el, title: meta.title, lesson: meta.id };
}

/** For screens without a sidebar: how far you are, and every part of the lesson one press away. */
function stepBar(id, sections, open) {
  const steps = stepsOf(sections).map((step) => ({ ...step, link: h('a', { href: `#/learn/${id}/${step.sections[0].id}` }, step.name) }));
  const el = h('nav', { class: 'steps', 'aria-label': 'Parts of this lesson' }, h('button', { type: 'button', class: 'icon-btn', 'aria-label': 'All sections and lessons', onclick: open }, icon('list')), steps.map((x) => x.link));
  const at = (section) => steps.forEach(({ sections: mine, link }) => { if (mine.some((x) => x.id === section)) link.setAttribute('aria-current', 'step'); else link.removeAttribute('aria-current'); });
  at(sections[0].id);
  return { el, at, read: (share) => el.style.setProperty('--read', Math.min(1, Math.max(0, share)).toFixed(3)) };
}
