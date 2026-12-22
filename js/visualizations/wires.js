// Wires between neurons. Amber pushes towards yes, cobalt towards no; the thickness is the size of the weight.
import { s } from '../dom.js';

export function wire(x1, y1, x2, y2, weight, scale = 2, extra = '', straight = true) {
  const mid = (x1 + x2) / 2, wide = Math.min(9, Math.max(0.6, Math.abs(weight) * scale));
  return s('path', { class: `wire ${weight > 0 ? 'pos' : weight < 0 ? 'neg' : ''} ${extra}`, 'stroke-width': wide.toFixed(2), d: straight ? `M${x1} ${y1}L${x2} ${y2}` : `M${x1} ${y1}C${mid} ${y1} ${mid} ${y2} ${x2} ${y2}` });
}
