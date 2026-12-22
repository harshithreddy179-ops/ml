// One step of gradient descent told four ways at once: in words, as a picture, as mathematics, as code.
// All four read the same state, so moving the ball rewrites every one of them.
import { h, s, add } from '../dom.js';
import { CURVES, descend } from '../algorithms/gradient-descent.js';
import { scope, button, draggable, ARROWS, linear, num } from './kit.js';

export default function fourways() {
  const sc = scope();
  const curve = CURVES.bowl, rate = 0.3;
  let x = curve.start, w = 0, hgt = 0, from = null;
  const back = s('g');
  const ball = s('g', { class: 'theta', role: 'slider', tabindex: 0, 'aria-label': 'Where you are standing', 'aria-valuemin': -4, 'aria-valuemax': 4 }, s('circle', { class: 'hit', r: 26 }), s('circle', { class: 'core', r: 11 }));
  const svg = s('svg', { class: 'plot', role: 'group', 'aria-label': 'A valley with a ball on its side' }, back, ball);
  const box = h('div', { class: 'plot-box four-box' }, svg);
  const words = h('p', { class: 'four-words' });
  const maths = h('div', { class: 'four-maths' });
  const code = h('pre', { class: 'four-code', tabindex: 0 });
  const panel = (title, ...body) => h('section', { class: 'four-panel' }, h('h3', {}, title), body);
  const stepButton = button('Take one step', () => { from = x; x = descend(curve, x, rate); draw(); }, 'primary');
  const el = h('div', { class: 'four' },
    h('div', { class: 'four-picture' }, box, h('div', { class: 'btn-row' }, stepButton, button('Climb back up', () => { from = null; x = x > 0 ? 3.4 : curve.start; draw(); }, 'quiet'))),
    panel('Say it', words), panel('Write it', maths), panel('Build it', code));

  let sx = linear(-4, 4, 0, 1), sy = linear(0, 9, 1, 0);
  draggable(sc, ball, box, { move: (px) => { from = null; x = Math.max(-4, Math.min(4, sx.invert(px))); draw(); } });
  sc.on(ball, 'keydown', (e) => { const d = ARROWS[e.key]; if (d) { e.preventDefault(); from = null; x = Math.max(-4, Math.min(4, x + (d[0] || d[1]) * 0.1)); draw(); } });

  function tell(slope) {
    const steep = Math.abs(slope);
    if (steep < 0.06) return 'The ground is level in every direction. This is the bottom. Stop here.';
    const side = slope < 0 ? 'right' : 'left';
    const how = steep > 2.2 ? 'steeply' : steep > 0.8 ? 'gently' : 'only just';
    const size = steep > 2.2 ? 'a big step' : steep > 0.8 ? 'a smaller step' : 'a tiny step';
    return `You are on a hill in fog. Under your feet the ground falls ${how} to the ${side}. So take ${size} to the ${side}, then feel again.`;
  }

  function draw() {
    const slope = curve.d(x), next = descend(curve, x, rate);
    words.textContent = tell(slope);
    maths.replaceChildren(
      h('p', { class: 'big' }, h('i', {}, 'x'), ' ← ', h('i', {}, 'x'), ' − ', h('i', {}, 'η'), ' · ', h('i', {}, 'f'), '′(', h('i', {}, 'x'), ')'),
      h('p', { class: 'num' }, `${num(x)} − 0.30 × ${slope < 0 ? `(${num(slope)})` : num(slope)} = `, h('b', {}, num(next))));
    const line = (text, note) => [text.padEnd(22), h('span', { class: 'c' }, `# ${note}`), '\n'];
    code.replaceChildren(h('code', {}, line('slope = f_prime(x)', num(slope)), line('x = x - 0.3 * slope', num(next))));
    ball.setAttribute('aria-valuenow', x.toFixed(2)); ball.setAttribute('aria-valuetext', words.textContent);
    if (!w) return;
    svg.setAttribute('viewBox', `0 0 ${w} ${hgt}`);
    sx = linear(-4.3, 4.3, 0, w); sy = linear(0, 9.6, hgt - 24, 18);
    const land = (lift) => { let d = ''; for (let i = 0; i <= 100; i += 1) { const v = -4.3 + (i / 100) * 8.6; d += `${i ? 'L' : 'M'}${sx(v).toFixed(1)} ${(sy(curve.f(v)) + lift).toFixed(1)}`; } return d; };
    const y = sy(curve.f(x)), reach = 0.9 / Math.hypot(1, slope * 0.7);
    back.replaceChildren();
    add(back, [
      [0, 1, 2, 3, 4, 5].map((i) => s('path', { class: 'strata', d: `${land(i * hgt * 0.1)}L${w} ${hgt}L0 ${hgt}Z` })),
      s('path', { class: 'curve', d: land(0) }),
      s('line', { class: 'tangent', x1: sx(x - reach), y1: sy(curve.f(x) - reach * slope), x2: sx(x + reach), y2: sy(curve.f(x) + reach * slope) }),
      from !== null && s('circle', { class: 'was', cx: sx(from), cy: sy(curve.f(from)), r: 6 }),
      Math.abs(next - x) > 0.04 && s('g', { class: 'next' }, s('path', { d: `M${sx(x)} ${y}Q${(sx(x) + sx(next)) / 2} ${Math.min(y, sy(curve.f(next))) - 46} ${sx(next)} ${sy(curve.f(next)) - 9}` }), s('circle', { cx: sx(next), cy: sy(curve.f(next)), r: 8 })),
    ]);
    ball.setAttribute('transform', `translate(${sx(x)} ${y})`);
  }
  draw();
  sc.sized(box, (a, b) => { w = a; hgt = b; draw(); });
  return { el, destroy: sc.destroy };
}
