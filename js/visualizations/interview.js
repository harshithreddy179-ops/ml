// Interview practice: say it aloud, open the points, judge yourself. Cards come back after days.
import { h, swap, toast, plural } from '../dom.js';
import { labMilestone, get, rateCard, cardDue, addDays, dayKey } from '../progress.js';
import { CARDS, TOPICS } from '../data/interview.js';
import { lessonById } from '../data/curriculum.js';
import { scope, layout, button, readouts } from './kit.js';

export default function interview() {
  const sc = scope(); let topic = 'all', card = null, open = false, ticks = new Set(), began = 0, clock = 0, today = 0, last = null;
  const pool = () => CARDS.filter((c) => topic === 'all' || c.topic === topic), known = () => get().cards;
  const stage = h('div', { class: 'stack' }), say = h('p', { class: 'status', role: 'status' }), time = h('span', { class: 'num talk-time' }, '0:00'), reads = readouts({ due: ['Waiting for you', 'lead'], sure: ['Sure of (seen well at least twice)'], today: ['Practised just now'] });
  const stop = () => { clearInterval(clock); clock = 0; }; sc.add(stop);
  const shuffle = (list) => list.map((x) => [Math.random(), x]).sort((a, b) => a[0] - b[0]).map((x) => x[1]);
  const next = () => { stop(); const due = shuffle(pool().filter((c) => cardDue(c.id) && c.id !== last)); card = due.sort((a, b) => Number(Boolean(known()[b.id])) - Number(Boolean(known()[a.id])) || a.level - b.level)[0] || null; open = false; ticks = new Set(); began = 0; time.textContent = '0:00'; };
  const show = (s2) => { time.textContent = `${Math.floor(s2 / 60)}:${String(s2 % 60).padStart(2, '0')}`; };
  const speak = () => { began = Date.now(); clock = setInterval(() => show(Math.round((Date.now() - began) / 1000)), 1000); draw(); say.textContent = 'Speak aloud, as if somebody sat in front of you. One to two minutes are a good length.'; stage.querySelector('.btn.primary')?.focus({ preventScroll: true }); };
  const reveal = () => { stop(); open = true; draw(); stage.querySelector('.points input')?.focus({ preventScroll: true }); };
  function rate(good) {
    const all = ticks.size === card.points.length, was = card; const { due, box } = rateCard(card.id, good); today += 1; last = card.id; next(); draw(true);
    const days = Math.round((new Date(`${due}T12:00`) - new Date(`${dayKey()}T12:00`)) / 86400000); say.textContent = good ? `“${was.q.slice(0, 60)}${was.q.length > 60 ? '…' : ''}” comes back in ${plural(days, 'day')}.` : 'It comes back tomorrow. Read the lesson before that.';
    if (today >= 10 && labMilestone('interview:ten')) toast('Ten answers aloud', 'That is how an interview feels less like an exam.'); if (all && was.level === 3 && good && labMilestone('interview:full')) toast('Nothing forgotten', 'All points of a hard question.'); void box;
  }
  function draw(focus) {
    const list = pool(), due = list.filter((c) => cardDue(c.id)).length, sure = list.filter((c) => known()[c.id]?.box >= 2).length; reads.set({ due: `${due} of ${list.length}`, sure: String(sure), today: String(today) });
    if (!card) { const soon = list.map((c) => known()[c.id]?.due).filter((d) => d > dayKey()).sort()[0]; swap(stage, h('p', { class: 'interview-q', tabindex: -1 }, 'Nothing is waiting here.'), h('p', {}, soon === addDays(dayKey(), 1) ? 'The next cards come back tomorrow. Choose another subject, or stop for today.' : `The next cards come back on ${soon}. Choose another subject, or stop for today.`)); return; }
    const lesson = lessonById(card.more);
    swap(stage, h('p', { class: 'fine' }, `${TOPICS[card.topic]}, ${['first questions', 'solid', 'hard'][card.level - 1]}`), h('h3', { class: 'interview-q', tabindex: -1 }, card.q),
      !open && h('div', { class: 'btn-row' }, !began ? button('Start speaking', speak, 'primary') : [button('I am done, show the points', reveal, 'primary'), time], !began && button('Show the points', reveal, 'quiet')),
      open && h('div', { class: 'stack' }, h('p', { class: 'lab-name' }, 'Tick what you said'), h('ul', { class: 'points' }, card.points.map((p, i) => h('li', {}, h('label', { class: 'check' }, h('input', { type: 'checkbox', onchange: (e) => { if (e.target.checked) ticks.add(i); else ticks.delete(i); say.textContent = `${ticks.size} of ${card.points.length} points.`; } }), h('span', {}, p))))), h('p', { class: 'reply' }, h('b', {}, 'What often goes wrong: '), card.trap), lesson && h('p', { class: 'fine' }, 'Read about it: ', h('a', { href: `#/learn/${lesson.id}` }, lesson.title)), h('div', { class: 'btn-row' }, button('I said most of it', () => rate(true), 'primary'), button('Again tomorrow', () => rate(false)))));
    if (focus) stage.querySelector('.interview-q')?.focus({ preventScroll: true });
  }
  const pick = h('select', { class: 'field', onchange: (e) => { topic = e.target.value; last = null; next(); draw(); say.textContent = ''; } }, [['all', 'All subjects'], ...Object.entries(TOPICS)].map(([id, name]) => h('option', { value: id }, name)));
  next(); draw(); say.textContent = 'Read the question, then answer it aloud before you look.';
  return { el: layout(stage, h('label', { class: 'word-field' }, h('span', {}, 'Subject'), pick), say, reads.el, h('p', { class: 'fine' }, 'You are the only judge here. The cards that you know come back after 1, 3, 7, 16 and 35 days. This is kept in your browser, like the rest of your progress.')), destroy: sc.destroy };
}
