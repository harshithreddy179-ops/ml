// Tiny DOM builders. All text goes in as text nodes, so nothing a learner types
// (or a content file contains) can ever become markup.
const SVG_NS = 'http://www.w3.org/2000/svg';

function fill(node, attrs, children) {
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else if (key === 'class') node.setAttribute('class', value);
    else if (key === 'style' && typeof value === 'object') {
      for (const [prop, v] of Object.entries(value)) node.style.setProperty(prop, v);
    } else if (key === 'value' && 'value' in node) node.value = value;
    else node.setAttribute(key, value === true ? '' : value);
  }
  add(node, children);
  return node;
}

export function add(node, children) {
  for (const child of [children].flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : String(child));
  }
  return node;
}

export const h = (tag, attrs, ...children) => fill(document.createElement(tag), attrs, children);
export const s = (tag, attrs, ...children) => fill(document.createElementNS(SVG_NS, tag), attrs, children);
/** Replaces everything inside a node. Accepts the same children as h(): nested lists, and false or null to skip. */
export const swap = (node, ...children) => { node.replaceChildren(); return add(node, children); };
export const $ = (selector, root = document) => root.querySelector(selector);
export const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

const ICONS = {
  home: 'M4 11 12 4l8 7v9h-5v-6H9v6H4z',
  path: 'M6 20a2 2 0 1 0 0-4 2 2 0 0 0 0 4ZM18 8a2 2 0 1 0 0-4 2 2 0 0 0 0 4ZM8 18h6a3 3 0 0 0 0-6h-4a3 3 0 0 1 0-6h6',
  lab: 'M9 4h6M10 4v6l-5 9h14l-5-9V4M7.6 15h8.8',
  search: 'M11 17a6 6 0 1 0 0-12 6 6 0 0 0 0 12ZM15.5 15.5 20 20',
  menu: 'M4 7h16M4 12h16M4 17h16',
  close: 'M6 6l12 12M18 6 6 18',
  bookmark: 'M7 4h10v16l-5-4-5 4z',
  arrow: 'M5 12h14M13 6l6 6-6 6',
  back: 'M19 12H5M11 6l-6 6 6 6',
  play: 'M8 5v14l11-7z',
  check: 'M5 12.5l4.5 4.5L19 7.5',
  list: 'M9 6h11M9 12h11M9 18h11M4.5 6h.01M4.5 12h.01M4.5 18h.01',
};
export const icon = (name) =>
  s('svg', { viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', 'stroke-width': 1.8, 'stroke-linejoin': 'round', 'stroke-linecap': 'round', 'aria-hidden': 'true' }, s('path', { d: ICONS[name] }));

export const logo = () =>
  s('svg', { viewBox: '0 0 32 32', 'aria-hidden': 'true' },
    s('rect', { width: 32, height: 32, fill: '#1f4bff' }),
    s('path', { d: 'M5 27 27 5', stroke: '#fff', 'stroke-width': 2.6 }),
    s('circle', { cx: 10.5, cy: 10.5, r: 4, fill: 'none', stroke: '#fff', 'stroke-width': 2.6 }),
    s('path', { d: 'm18.5 18.5 6 6m0-6-6 6', stroke: '#ffb35c', 'stroke-width': 2.6 }));

export const announce = (text) => { const live = $('#live'); if (live) live.textContent = text; };

export function toast(title, body) {
  const box = h('div', { class: 'toast' }, h('b', {}, title), body);
  $('#toasts')?.append(box);
  setTimeout(() => box.remove(), 5200);
}

export const reducedMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
export const plural = (n, one, many = one + 's') => `${n} ${n === 1 ? one : many}`;
export const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
/** Text without capitals, accents and apostrophes, for comparing what somebody types. */
export const fold = (text) => text.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/[’']/g, '');

/** A box that scrolls sideways has to be reachable with the Tab key. One that shows everything should not be a stop on the way. */
export const stopIfWide = (node) => { if (node.scrollWidth > node.clientWidth + 1) node.tabIndex = 0; else node.removeAttribute('tabindex'); };
const wide = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver((entries) => entries.forEach((e) => stopIfWide(e.target)));
if (typeof document !== 'undefined') document.fonts?.addEventListener('loadingdone', () => document.querySelectorAll('[data-wide]').forEach(stopIfWide));
export const reachable = (node) => { node.dataset.wide = ''; wide?.observe(node); return node; };
