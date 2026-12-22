// Turns the Markdown tree into DOM nodes.
import { h, announce } from './dom.js';
import { math } from './math.js';
import { statements } from './markdown.js';
import { term } from './terms.js';
import { tokens } from './highlight.js';
import { quiz, exercise } from './quiz.js';
import { labById } from './data/labs.js';
import { mountWhenNear } from './visualizations/index.js';

export function inlineNodes(nodes) {
  return nodes.map((n) => {
    switch (n.type) {
      case 'text': return n.text;
      case 'code': return h('code', {}, n.text);
      case 'math': return math(n.text);
      case 'term': return term(n.id, n.text);
      case 'link': return n.href.startsWith('#') ? h('a', { href: n.href }, inlineNodes(n.children)) : h('a', { href: n.href, target: '_blank', rel: 'noopener' }, inlineNodes(n.children));
      default: return h(n.type, {}, inlineNodes(n.children));
    }
  });
}

export function codeBlock({ lang, title, text }) {
  if (lang === 'output') return h('div', { class: 'output' }, h('p', {}, title || 'Prints'), h('pre', { tabindex: 0 }, text));
  const copy = h('button', { type: 'button' }, 'Copy');
  copy.addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(text); copy.textContent = 'Copied'; announce('Code copied'); } catch { copy.textContent = 'Select and copy'; }
    setTimeout(() => { copy.textContent = 'Copy'; }, 1800);
  });
  return h('div', { class: 'code' }, h('div', { class: 'code-head' }, h('span', {}, title || { python: 'Python', starter: 'Starter code', tests: 'Tests', js: 'JavaScript', cpp: 'C++' }[lang] || 'Text'), copy),
    h('pre', { tabindex: 0 }, h('code', {}, tokens(text, lang === 'starter' || lang === 'tests' ? 'python' : lang).map(([kind, t]) => (kind ? h('span', { class: kind }, t) : t)))));
}

/** context: { id, onDestroy(fn) }. id namespaces quiz and exercise results. */
export function render(tree, context) {
  const one = (n) => {
    switch (n.type) {
      case 'heading': return h(`h${n.level}`, { id: `s-${n.id}`, tabindex: -1 }, inlineNodes(n.children));
      case 'paragraph': return h('p', {}, inlineNodes(n.children));
      case 'list': return h(n.ordered ? 'ol' : 'ul', {}, n.items.map((item) => h('li', {}, inlineNodes(item))));
      case 'table': return h('div', { class: 'table', tabindex: 0 }, h('table', {}, h('thead', {}, h('tr', {}, n.head.map((c) => h('th', { scope: 'col' }, inlineNodes(c))))), h('tbody', {}, n.rows.map((r) => h('tr', {}, r.map((c) => h('td', {}, inlineNodes(c))))))));
      case 'mathblock': { const parts = statements(n.text); return parts.length > 1 ? h('div', { class: 'math-row' }, parts.map((p) => math(p, true))) : math(n.text, true); }
      case 'code': return codeBlock(n);
      case 'callout': if (n.kind === 'hint' || n.kind === 'solution') return h('details', { class: `fold ${n.kind}` }, h('summary', {}, n.title), n.children.map(one)); return h('aside', { class: `callout ${n.kind}` }, n.title && h('p', { class: 'callout-title' }, n.title), n.children.map(one));
      case 'lab': { const host = h('div', { class: 'viz-inline', 'data-lab': n.name }); context.onDestroy(mountWhenNear(n.name, host, { ...n.options, compact: true })); return [host, labById(n.name)?.live && h('p', { class: 'lab-link' }, h('a', { href: `#/playground/${n.name}` }, 'Open this laboratory on its own page, with things to try'))]; }
      case 'quiz': return quiz(n.questions, context);
      case 'exercise': return exercise(n, context);
      default: return null;
    }
  };
  return tree.map(one);
}
