// Turns the Markdown tree into DOM nodes.
import { h, announce, reachable } from './dom.js';
import { math } from './math.js';
import { inline, statements } from './markdown.js';
import { term } from './terms.js';
import { tokens } from './highlight.js';
import { quiz, exercise } from './quiz.js';
import { labById } from './data/labs.js';
import { mountWhenNear } from './visualizations/index.js';
import { get } from './progress.js';

/** A full stop or comma behind a term or a formula never slips to the next line alone. */
const glue = (nodes, made) => made.reduce((out, el, i) => {
  const stop = ['term', 'math'].includes(nodes[i - 1]?.type) && nodes[i].type === 'text' && el.match(/^[.,;:!?)”’…]+/)?.[0];
  if (stop) out.push(h('span', { class: 'nobr' }, out.pop(), stop), el.slice(stop.length)); else out.push(el);
  return out;
}, []);

export function inlineNodes(nodes) {
  return glue(nodes, nodes.map((n) => {
    switch (n.type) {
      case 'text': return n.text;
      case 'code': return h('code', {}, n.text);
      case 'math': return math(n.text);
      case 'term': return term(n.id, n.text);
      case 'link': return n.href.startsWith('#') ? h('a', { href: n.href }, inlineNodes(n.children)) : h('a', { href: n.href, target: '_blank', rel: 'noopener' }, inlineNodes(n.children));
      default: return h(n.type, {}, inlineNodes(n.children));
    }
  }));
}

/** Coloured code, one element per line. A line that is too long goes on below, set in from where it began, so nobody has to scroll sideways. */
function codeLines(text, lang) {
  const lines = [[]], depth = text.split('\n').map((l) => l.search(/\S|$/));
  const split = (marked) => marked.split('\u0001').filter(Boolean).flatMap((x, i) => (i ? [h('wbr'), x] : [x])); // \u0001 marks the good places to break
  const pieceOf = (kind, piece, first) => {
    if (kind === 'c' && !first) return h('span', { class: 'c tail' }, piece); // a remark behind the code moves down as a whole
    const parts = kind === 's' ? (piece.includes('://') ? split(piece.replace(/\//g, '/\u0001')) : [piece]) // an address: behind every slash
      : split(piece.replace(/([([{,])(?=[^])/g, '$1\u0001').replace(/\.(?=$|[a-z_])/g, '\u0001.')); // code: behind a bracket or comma, in front of .method
    return kind ? h('span', { class: kind }, parts) : parts;
  };
  for (const [kind, part] of tokens(text, lang)) part.split('\n').forEach((piece, i) => { if (i) lines.push([]); if (piece) lines.at(-1).push(pieceOf(kind, piece, !lines.at(-1).flat().some((x) => typeof x !== 'string' || x.trim()))); });
  return lines.map((parts, i) => {
    const flat = parts.flat(), start = typeof flat[0] === 'string' ? flat[0].length - flat[0].trimStart().length : 0;
    if (start) flat.splice(0, 1, h('span', { class: 'in' }, flat[0].slice(0, start)), flat[0].slice(start)); // the space in front: a phone shows less of it
    return h('span', { class: 'ln', 'data-n': i + 1, style: { '--in': `${depth[i]}ch` } }, flat.length ? flat : h('br'));
  });
}

/** Printed lines. Sentences go on below when they are too long. Columns stay columns, and shrink a little on a phone (--cols).
 *  Columns are lines with wide gaps, where something begins or ends in the same place as in the line above or below. */
function printed(text, wrap = (x) => x) {
  const lines = text.split('\n'), cells = lines.map((l) => [...l.matchAll(/\s{2,}(\S+)/g)].filter((m) => m.index).flatMap((m) => { const end = m.index + m[0].length; return [end - m[1].length, -end]; }));
  const even = lines.map((l, i) => [i - 1, i + 1].some((j) => cells[j]?.some((c) => cells[i].includes(c))));
  return reachable(h('pre', { style: { '--cols': Math.max(1, ...lines.filter((l, i) => even[i]).map((l) => [...l].length)) } }, wrap(lines.map((l, i) => h('span', { class: even[i] ? 'even' : 'free' }, l || h('br'))))));
}

/** A table that does not fit becomes a list of cards, one per row, with the column names in front of the values. */
const stack = (box) => { box.classList.remove('stack'); box.classList.toggle('stack', box.scrollWidth > box.clientWidth + 1); };
const tableWidths = new WeakMap();
const tableWatcher = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver((entries) => entries.forEach(({ target, contentRect: { width } }) => { if (tableWidths.get(target) !== width) { tableWidths.set(target, width); stack(target); } }));
function table({ head, rows }) {
  const cell = (c, i) => h('td', {}, head[i]?.length > 0 && h('span', { class: 'head' }, inlineNodes(head[i])), h('span', {}, inlineNodes(c)));
  const box = h('div', { class: 'table' }, h('table', {}, h('thead', {}, h('tr', {}, head.map((c) => h('th', { scope: 'col' }, inlineNodes(c))))), h('tbody', {}, rows.map((r) => h('tr', {}, r.map(cell))))));
  tableWatcher?.observe(box);
  return reachable(box);
}

export function codeBlock({ lang, title, text, numbered }) {
  if (lang === 'output') return h('div', { class: 'output' }, h('p', {}, title || 'Prints'), printed(text));
  const copy = h('button', { type: 'button' }, 'Copy');
  copy.addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(text); copy.textContent = 'Copied'; announce('Code copied'); } catch { copy.textContent = 'Select and copy'; }
    setTimeout(() => { copy.textContent = 'Copy'; }, 1800);
  });
  return h('div', { class: 'code' }, h('div', { class: 'code-head' }, h('span', {}, title || { python: 'Python', starter: 'Starter code', tests: 'Tests', js: 'JavaScript', cpp: 'C++' }[lang] || 'Text'), copy),
    lang === 'text' ? printed(text, (lines) => h('code', {}, lines)) : reachable(h('pre', { class: numbered ? 'numbered' : null }, h('code', {}, codeLines(text, lang === 'starter' || lang === 'tests' ? 'python' : lang)))));
}

/** Explanations that a reader can switch off for the whole site: open for everybody until then. */
const explain = (kind, title, ...body) => h('details', { class: `explain ${kind}`, open: get().explain }, h('summary', {}, title), body);

/** What each step of a program does. Pointing at a row, or pressing its number, lights the lines it speaks about. */
function lineNotes({ title, notes }, code) {
  const lines = [...code.querySelectorAll('.ln')]; let held = null;
  const light = (note) => { code.classList.toggle('dimmed', Boolean(note)); lines.forEach((l, i) => l.classList.toggle('lit', Boolean(note) && i + 1 >= note.from && i + 1 <= note.to)); };
  const rows = notes.map((note) => {
    const one = note.from === note.to, name = one ? String(note.from) : `${note.from}–${note.to}`;
    const key = h('button', { type: 'button', 'aria-pressed': 'false', 'aria-label': one ? `Show line ${name} in the code` : `Show lines ${note.from} to ${note.to} in the code`, onclick: () => { held = held === note ? null : note; rows.forEach((r) => r.key.setAttribute('aria-pressed', String(r.note === held))); light(held); } }, name);
    return { note, key, el: h('li', { onpointerenter: (e) => { if (e.pointerType === 'mouse') light(note); }, onpointerleave: (e) => { if (e.pointerType === 'mouse') light(held); } }, key, h('p', {}, inlineNodes(note.children))) };
  });
  return explain('line-notes', title || 'The code, line by line', h('ol', {}, rows.map((r) => r.el)));
}

/** context: { id, onDestroy(fn) }. id namespaces quiz and exercise results. */
export function render(tree, context) {
  const programs = new Map();
  const one = (n) => {
    switch (n.type) {
      case 'heading': return h(`h${n.level}`, { id: `s-${n.id}`, tabindex: -1 }, inlineNodes(n.children));
      case 'paragraph': return h('p', {}, inlineNodes(n.children));
      case 'list': return h(n.ordered ? 'ol' : 'ul', {}, n.items.map((item) => h('li', {}, inlineNodes(item))));
      case 'table': return table(n);
      case 'mathblock': { const parts = statements(n.text); return parts.length > 1 ? h('div', { class: 'math-row' }, parts.map((p) => math(p, true))) : math(n.text, true); }
      case 'code': { const el = codeBlock(n); programs.set(n, el); return el; }
      case 'lines': return lineNotes(n, programs.get(n.code));
      case 'symbols': return explain('symbols', n.title || 'The formula, symbol by symbol', h('dl', {}, n.rows.map((row) => h('div', {}, h('dt', {}, inlineNodes(row[0]), row.length > 2 && h('span', {}, inlineNodes(row[1]))), h('dd', {}, inlineNodes(row.at(-1)))))));
      case 'callout': if (['hint', 'solution', 'check'].includes(n.kind)) return h('details', { class: `fold ${n.kind}` }, h('summary', {}, n.kind === 'check' && h('small', {}, 'Pause and think'), h('span', {}, inlineNodes(inline(n.title)))), n.children.map(one)); return h('aside', { class: `callout ${n.kind}` }, n.title && h('p', { class: 'callout-title' }, n.title), n.children.map(one));
      case 'lab': { const host = h('div', { class: 'viz-inline', 'data-lab': n.name }); context.onDestroy(mountWhenNear(n.name, host, { ...n.options, compact: true })); return [host, labById(n.name)?.live && h('p', { class: 'lab-link' }, h('a', { href: `#/playground/${n.name}` }, 'Open this laboratory on its own page, with things to try'))]; }
      case 'quiz': return quiz(n.questions, context);
      case 'exercise': return exercise(n, context);
      default: return null;
    }
  };
  return tree.map(one);
}
