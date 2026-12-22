// KaTeX is self-hosted and only downloaded when a page has mathematics on it.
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
/** A node that shows the raw formula at once, then typesets it. The raw text stays if loading fails. */
export function math(tex, display = false) {
  const node = document.createElement(display ? 'div' : 'span');
  node.className = display ? 'math math-block' : 'math';
  if (display) node.tabIndex = 0;
  node.textContent = tex;
  load().then((katex) => { katex.render(tex, node, { displayMode: display, throwOnError: false }); node.dataset.ready = ''; }).catch(() => {});
  return node;
}
