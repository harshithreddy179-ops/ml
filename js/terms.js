// Dotted-underlined words that explain themselves when pressed.
import { h } from './dom.js';
import { termById } from './data/glossary.js';
import { nextId } from './visualizations/kit.js';

let open = null;
export function closeTerm(refocus) {
  if (!open) return;
  const { pop, button } = open;
  open = null;
  pop.remove();
  button.setAttribute('aria-expanded', 'false');
  button.removeAttribute('aria-describedby');
  if (refocus) button.focus();
}

const PROPER = /^(NumPy|Matplotlib|Bayes|Jacobian|Hessian|Simpson|Adam|Gauss|Markov|PyTorch|Shapley|LoRA|Q-learning|K-means|Gini|Gaussian|Mahalanobis|F1|t-SNE|Z-score|EM |[A-Z]{2,})/;
/** How a term reads in the middle of a sentence. */
const spoken = (entry) => { const t = entry.term.replace(/ \(.*\)$/, ''); return PROPER.test(t) ? t : t[0].toLowerCase() + t.slice(1); };
export function term(id, label) {
  const entry = termById(id);
  if (!entry) return document.createTextNode(label || id);
  const button = h('button', { type: 'button', class: 'term', 'aria-expanded': 'false' }, label || spoken(entry));
  button.addEventListener('click', () => {
    const wasOpen = open?.button === button;
    closeTerm();
    if (wasOpen) return;
    const pop = h('div', { class: 'pop', id: nextId('pop'), role: 'note' }, h('b', {}, entry.term), entry.plain, h('br'), h('a', { href: `#/glossary/${entry.id}` }, 'Open in the glossary'));
    const host = button.closest('dialog') || document.body;
    host.append(pop);
    const box = button.getBoundingClientRect();
    const width = pop.offsetWidth;
    const left = Math.max(16, Math.min(innerWidth - width - 16, box.left + box.width / 2 - width / 2));
    const below = box.bottom + 10 + pop.offsetHeight < innerHeight;
    pop.style.left = `${left + scrollX}px`;
    pop.style.top = `${(below ? box.bottom + 8 : box.top - pop.offsetHeight - 8) + scrollY}px`;
    button.setAttribute('aria-expanded', 'true');
    button.setAttribute('aria-describedby', pop.id);
    open = { pop, button };
    pop.querySelector('a').addEventListener('keydown', (e) => { if (e.key === 'Tab') { e.preventDefault(); closeTerm(true); } });
    button.addEventListener('keydown', (e) => { if (e.key === 'Tab' && !e.shiftKey && open?.button === button) { e.preventDefault(); pop.querySelector('a').focus(); } }, { once: true });
  });
  return button;
}
document.addEventListener('pointerdown', (e) => { if (open && !open.pop.contains(e.target) && !open.button.contains(e.target)) closeTerm(); });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && open) { e.stopPropagation(); closeTerm(true); } }, true);
addEventListener('hashchange', () => closeTerm());
