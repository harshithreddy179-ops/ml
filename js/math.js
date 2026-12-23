// KaTeX is self-hosted and only downloaded when a page has mathematics on it.
import { stopIfWide } from './dom.js';

let ready = null;
function load() {
  ready ??= new Promise((resolve, reject) => {
    const base = new URL('./vendor/katex/', import.meta.url);
    const style = Object.assign(document.createElement('link'), { rel: 'stylesheet', href: new URL('katex.min.css', base).href });
    const script = Object.assign(document.createElement('script'), { src: new URL('katex.min.js', base).href, onload: () => resolve(window.katex), onerror: () => { ready = null; reject(new Error('KaTeX did not load')); } });
    document.head.append(style, script);
  });
  return ready;
}
/** A formula that is too wide for its place goes on below, after a sign, or is set a little smaller. Only the widest ones scroll. */
function fit(node) {
  const room = () => node.clientWidth / node.scrollWidth || 1;
  node.style.fontSize = ''; node.classList.remove('broken');
  if (room() < 0.85) node.classList.add('broken');
  if (room() < 1) node.style.fontSize = `${Math.max(0.72, room() * 0.985)}em`;
  stopIfWide(node);
}
const widths = new WeakMap();
const watcher = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver((entries) => entries.forEach(({ target, contentRect: { width } }) => { if (widths.get(target) !== width) { widths.set(target, width); fit(target); } }));
if (typeof document !== 'undefined') document.fonts?.addEventListener('loadingdone', () => document.querySelectorAll('.math-block[data-ready]').forEach(fit)); // letters change width when their font arrives
/** Roughly how many signs a formula shows: a command such as \alpha counts as one, braces and spaces do not count. */
const signs = (tex) => tex.replace(/\\(?:text|math\w+|hat|bar|operatorname)\b/g, '').replace(/\\[a-z]+/gi, 'x').replace(/[{}_^\\\s]/g, '').length;
/** A node that shows the raw formula at once, then typesets it. The raw text stays if loading fails. */
export function math(tex, display = false) {
  const node = document.createElement(display ? 'div' : 'span');
  node.className = display ? 'math math-block' : 'math';
  if (!display && signs(tex) > 16) node.classList.add('long');
  node.textContent = tex;
  load().then((katex) => { katex.render(tex, node, { displayMode: display, throwOnError: false }); node.dataset.ready = ''; if (display) watcher?.observe(node); }).catch(() => {});
  return node;
}
