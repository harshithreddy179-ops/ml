import { h, $$, icon, toast } from '../dom.js';
import { parse } from '../markdown.js';
import { render } from '../render.js';
import { math } from '../math.js';
import { LESSONS, lessonById, moduleById } from '../data/curriculum.js';
import * as progress from '../progress.js';
import { colab } from './practice.js';
import notFound from './not-found.js';

export default async function lesson({ args, onDestroy, sideForLesson, alive }) {
  const meta = lessonById(args[0]);
  if (!meta) return notFound();
  const response = await fetch(meta.file);
  if (!response.ok) throw new Error(`Lesson file missing: ${meta.file}`);
  const tree = parse(await response.text());
  if (!alive()) return { el: h('div') };
  const module = moduleById(meta.module);
  const sections = tree.filter((n) => n.type === 'heading' && n.level === 2).map(({ id, text }) => ({ id, text }));
  sideForLesson(meta.id, sections);
  progress.set({ last: meta.id });

  const formulas = () => h('div', { class: 'formulas' }, h('p', { class: 'rail-title' }, 'Formulas to keep'), meta.formulas.map(([label, tex]) => h('div', {}, label && h('p', {}, label), math(tex, true))));
  const kept = () => meta.formulas.length > 0 && formulas();
  const mark = h('button', { type: 'button', class: 'btn quiet', onclick: () => { progress.toggleBookmark(meta.id); showMark(); } });
  const showMark = () => { const on = progress.get().bookmarks.includes(meta.id); mark.replaceChildren(icon('bookmark'), on ? 'Bookmarked' : 'Bookmark'); mark.setAttribute('aria-pressed', String(on)); };
  showMark();

  const at = LESSONS.indexOf(meta), next = LESSONS[at + 1];
  const finish = h('div', { class: 'finish' });
  const showFinish = () => {
    const done = progress.isDone(meta.id);
    finish.replaceChildren(
      h('h2', {}, done ? 'Lesson complete' : 'Finished?'),
      h('p', {}, done ? 'Reopen it whenever you like. Your quiz will come back for review on its own schedule.' : 'Mark it complete when you could explain it to a friend without looking. Nothing is locked either way.'),
      h('div', { class: 'btn-row' },
        done ? h('button', { type: 'button', class: 'btn quiet', onclick: () => { progress.uncompleteLesson(meta.id); showFinish(); } }, 'Mark as not complete')
          : h('button', { type: 'button', class: 'btn primary', onclick: () => { const xp = progress.completeLesson(meta.id); toast('Lesson complete', xp ? `+${xp} XP` : meta.title); showFinish(); finish.querySelector('a, button').focus(); } }, 'Mark lesson complete'),
        next ? h('a', { class: `btn ${done ? 'primary' : ''}`, href: `#/learn/${next.id}` }, 'Next: ', next.title) : h('a', { class: `btn ${done ? 'primary' : ''}`, href: '#/playground' }, 'Go to the laboratories')));
  };
  showFinish();

  const own = `notebooks/${meta.id}.ipynb`, code = tree.some((n) => n.type === 'code' && n.lang === 'python');
  const further = (code || meta.practice) && h('div', { class: 'further' }, h('h2', {}, 'Now with your own hands'),
    h('p', {}, code ? 'The notebook holds the code from this lesson. Change something, predict what will happen, then run it.' : 'Short problems on this topic, with an explanation for each.'),
    h('div', { class: 'btn-row' }, code && h('a', { class: 'btn', href: colab(own), target: '_blank', rel: 'noopener' }, 'Open the notebook in Colab'), code && h('a', { class: 'btn quiet', href: own, download: '' }, 'Download it'), meta.practice && h('a', { class: 'btn', href: `#/practice/${meta.practice}` }, 'Practice problems')));

  const body = h('article', { class: 'prose' }, render(tree, { id: meta.id, onDestroy }));
  const el = h('div', { class: 'wrap page lesson' },
    h('div', { class: 'lesson-main' },
      h('header', { class: 'lesson-head' },
        h('p', {}, h('a', { href: `#/courses/${module.id}` }, `Module ${module.n}: ${module.title}`), ` · about ${meta.minutes} minutes`),
        h('h1', {}, meta.title), h('p', { class: 'lede' }, meta.summary), mark),
      h('details', { class: 'lesson-inline-rail' }, h('summary', {}, meta.formulas.length ? 'Contents and formulas' : 'Contents'), h('ol', { class: 'toc' }, sections.map((x) => h('li', {}, h('a', { href: `#/learn/${meta.id}/${x.id}` }, x.text)))), kept()),
      body, further, finish),
    h('aside', { class: 'lesson-rail', 'aria-label': 'Notes for this lesson' }, kept(),
      h('p', { class: 'rail-note' }, 'Words with a dotted underline open a short definition.')));

  // Keep the contents list in step with the reader.
  const seen = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (!entry.isIntersecting) return;
      const id = entry.target.id.slice(2);
      $$('#side-lesson [data-section]').forEach((a) => (a.dataset.section === id ? a.setAttribute('aria-current', 'true') : a.removeAttribute('aria-current')));
    });
  }, { rootMargin: '0px 0px -70% 0px' });
  $$('h2[id]', body).forEach((node) => seen.observe(node));
  onDestroy(() => seen.disconnect());
  return { el, title: meta.title, lesson: meta.id };
}
