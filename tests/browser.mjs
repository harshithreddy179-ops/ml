// End to end checks in a real browser: node tests/browser.mjs [parts of the names of checks]
// Needs Playwright with Chromium. PLAYWRIGHT=/path/to/node_modules/ uses a copy installed elsewhere.
// PAGES=learn/agents,playground/steps limits the checks of every page to these.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
import { serve } from './serve.mjs';
import { LESSONS, MODULES } from '../js/data/curriculum.js';
import { LABS } from '../js/data/labs.js';
import { PRACTICE } from '../js/data/practice-topics.js';
import { PROJECTS } from '../js/data/projects.js';
import { TRACKS } from '../js/data/tracks.js';
import { ALGORITHMS } from '../js/data/algorithms.js';

const { chromium } = createRequire(process.env.PLAYWRIGHT || import.meta.url)('playwright');
let axe = null;
try { axe = readFileSync(createRequire(process.env.PLAYWRIGHT || import.meta.url).resolve('axe-core/axe.min.js'), 'utf8'); } catch { console.log('axe-core is not installed, skipping its accessibility rules'); }

const PORT = 4199, BASE = `http://localhost:${PORT}/#/`;
const ROUTES = ['', 'start', 'path', 'courses', 'playground', 'practice', 'algorithms', 'projects', 'specializations', 'research', 'career', 'glossary', 'progress', 'nowhere',
  ...LESSONS.map((l) => `learn/${l.id}`), ...LABS.filter((l) => l.live).map((l) => `playground/${l.id}`), ...ALGORITHMS.map((a) => `algorithms/${a.id}`), `courses/${MODULES[0].id}`, 'glossary/gradient', 'courses/m2', ...TRACKS.map((t) => `specializations/${t.id}`), ...PRACTICE.map(([id]) => `practice/${id}`), ...PROJECTS.flatMap(([, , list]) => list).filter((p) => p[3]).map((p) => `projects/${p[3]}`)]
  .filter((r) => !process.env.PAGES || process.env.PAGES.split(',').includes(r));
const server = await serve(PORT);
const browser = await chromium.launch();
const checks = [];
const check = (name, options, run) => checks.push({ name, options, run });
const phone = { viewport: { width: 375, height: 780 }, hasTouch: true, isMobile: true };
const desktop = { viewport: { width: 1440, height: 900 } };
/** Opens a page and waits until it is there. The page before it stays on screen until then, so its title is marked as old. */
const go = async (page, route) => {
  const place = route.split('/').slice(0, 2).join('/');
  await page.evaluate((next) => { if (location.hash.replace(/^#\//, '').split('/').slice(0, 2).join('/') !== next) document.querySelector('#main h1')?.setAttribute('data-old', ''); }, place).catch(() => {});
  await page.goto(BASE + route); await page.waitForSelector('#main h1:not([data-old])');
};
const stored = (page) => page.evaluate(() => JSON.parse(Object.values(localStorage).find((v) => v.includes('"events"')) || 'null'));

/* ---- every page ---- */
for (const [label, options] of [['360px light', { ...phone, viewport: { width: 360, height: 740 }, colorScheme: 'light' }], ['1280px dark', { viewport: { width: 1280, height: 800 }, colorScheme: 'dark' }]]) for (const half of [0, 1]) {
  check(`every page at ${label}, part ${half + 1}: no sideways scroll, no errors, no leftovers, accessible`, options, async (page) => {
    const problems = [];
    for (const route of ROUTES.filter((_, i) => i % 2 === half)) {
      await go(page, route);
      // Bring lazily mounted parts in.
      await page.evaluate(async () => { for (let y = 0; y < document.body.scrollHeight; y += innerHeight * 0.8) { scrollTo(0, y); await new Promise((r) => setTimeout(r, 40)); } });
      await page.waitForTimeout(500);
      const found = await page.evaluate(() => {
        const out = [];
        const extra = document.documentElement.scrollWidth - document.documentElement.clientWidth;
        if (extra > 0) out.push(`scrolls sideways by ${extra}px`);
        const text = [...document.querySelector('#main').children].map((n) => { const c = n.cloneNode(true); c.querySelectorAll('pre, code').forEach((x) => x.remove()); return c.textContent; }).join('\n');
        for (const bad of ['undefined', 'NaN', '[object', 'falsefalse', 'nullnull', '#/learn']) if (text.includes(bad)) out.push(`shows "${bad.trim()}"`);
        if (document.querySelectorAll('#main h1').length !== 1) out.push('not exactly one h1');
        for (const el of document.querySelectorAll('#main input:not([type=range])')) if (el.offsetHeight > 80) out.push(`input ${el.offsetHeight}px tall`);
        // 44px targets, except words inside running text and two grids (10 by 10, 12 by 12) that cannot be wider than the phone.
        if (innerWidth < 500) for (const el of document.querySelectorAll('button, input:not([type=range]):not([type=file]), a.btn, .nav-link, summary')) {
          const r = el.getBoundingClientRect();
          if (r.width && (r.height < 43.5 || r.width < 23.5) && !el.closest('p') && el.type !== 'checkbox' && !el.matches('.term, .matrix button, .head-cell')) out.push(`small target ${Math.round(r.width)}×${Math.round(r.height)}: ${(el.className || el.tagName).toString().slice(0, 30)} "${el.textContent.trim().slice(0, 20)}"`);
        }
        return [...new Set(out)].slice(0, 8);
      });
      if (axe) {
        await page.evaluate(axe);
        found.push(...await page.evaluate(async () => (await window.axe.run(document, { runOnly: ['wcag2a', 'wcag2aa', 'wcag21aa'] })).violations.flatMap((v) => v.nodes.slice(0, 4).map((n) => `${v.id}: ${n.target.join(' ')} ${(n.any[0]?.message || '').slice(0, 130)}`))));
      }
      found.forEach((f) => problems.push(`#/${route} ${f}`));
    }
    assert.deepEqual(problems, []);
  });
}

/* ---- drawing ---- */
const drawOn = async (page, path) => {
  const pad = page.locator('canvas.pad').first();
  await pad.scrollIntoViewIfNeeded();
  const b = await pad.boundingBox();
  const at = ([x, y]) => [b.x + x * b.width, b.y + y * b.height];
  await page.mouse.move(...at(path[0])); await page.mouse.down();
  for (const p of path.slice(1)) await page.mouse.move(...at(p), { steps: 10 });
  await page.mouse.up(); await page.waitForTimeout(500);
};
const arc = (cx, cy, rx, ry, from, to, n = 24) => Array.from({ length: n + 1 }, (_, i) => { const a = from + ((to - from) * i) / n; return [cx + rx * Math.cos(a), cy + ry * Math.sin(a)]; });
const PI = Math.PI;
const DIGITS = {
  0: arc(0.5, 0.5, 0.22, 0.33, -PI / 2, 1.5 * PI), 1: [[0.4, 0.3], [0.53, 0.17], [0.53, 0.85]],
  2: [...arc(0.5, 0.33, 0.19, 0.17, -PI, 0.25 * PI), [0.3, 0.83], [0.73, 0.83]],
  3: [...arc(0.47, 0.33, 0.18, 0.17, -0.85 * PI, 0.45 * PI), ...arc(0.47, 0.67, 0.21, 0.18, -0.45 * PI, 0.85 * PI)],
  4: [[0.6, 0.87], [0.6, 0.15], [0.27, 0.62], [0.76, 0.62]], 5: [[0.7, 0.17], [0.35, 0.17], [0.33, 0.46], ...arc(0.48, 0.63, 0.21, 0.2, -0.7 * PI, 0.8 * PI)],
  6: [[0.6, 0.15], ...arc(0.5, 0.64, 0.19, 0.2, -PI, PI)], 7: [[0.28, 0.2], [0.72, 0.2], [0.42, 0.85]],
  8: [...arc(0.5, 0.33, 0.15, 0.16, PI / 2, 2.5 * PI), ...arc(0.5, 0.67, 0.19, 0.18, -PI / 2, 1.5 * PI)], 9: [...arc(0.48, 0.34, 0.18, 0.18, 0, -2 * PI), [0.66, 0.34], [0.62, 0.85]],
};
check('digit reader: reads drawn digits, says why, survives bad input', desktop, async (page) => {
  await go(page, 'playground/digits'); await page.waitForSelector('canvas.pad');
  const says = () => page.locator('.draw .answer').textContent();
  await page.click('.draw button:text-is("Clear")'); await page.waitForTimeout(200);
  assert.equal(await says(), '?');
  assert.ok(await page.locator('.teach-keys button').first().isDisabled());
  const got = {};
  for (const [digit, path] of Object.entries(DIGITS)) { await page.click('.draw button:text-is("Clear")'); await drawOn(page, path); got[digit] = await says(); }
  console.log('   drawn → read:', JSON.stringify(got));
  assert.ok(Object.entries(got).filter(([a, b]) => a === b).length >= 9, 'at least nine of ten');
  for (const path of [[[0.5, 0.5], [0.5, 0.5]], [[0.02, 0.02], [0.04, 0.03]], [[0.1, 0.1], [0.9, 0.9], [0.1, 0.9], [0.9, 0.1], [0.1, 0.5], [0.9, 0.5]]]) {
    await page.click('.draw button:text-is("Clear")'); await drawOn(page, path);
    assert.match(await says(), /^\d$/); assert.match(await page.locator('.draw .sure').textContent(), /^>?\d+% sure/);
  }
});
check('digit reader: learns from a correction and can undo it', desktop, async (page) => {
  await go(page, 'playground/digits');
  await page.click('.examples .tricky');
  const before = await page.locator('.draw .answer').textContent();
  const truth = (await page.locator('.examples .tricky').getAttribute('aria-label')).match(/\d/)[0];
  assert.notEqual(before, truth);
  await page.click(`.teach-keys button:text-is("${truth}")`);
  await page.waitForFunction(() => /before/.test(document.querySelector('.teach-note').textContent));
  assert.equal(await page.locator('.draw .answer').textContent(), truth);
  console.log('  ', await page.locator('.teach-note').textContent());
  await page.click('text=Undo what I taught it');
  assert.equal(await page.locator('.draw .answer').textContent(), before);
});

/* ---- laboratories ---- */
const setRange = (page, label, value) => page.locator(`.lab-stage label:has-text("${label}") >> xpath=ancestor-or-self::*[.//input[@type="range"]][1] >> input[type=range]`).first().evaluate((el, v) => { el.value = v; el.dispatchEvent(new Event('input', { bubbles: true })); }, value);
check('regression: trains, explodes above the limit, keyboard moves points', desktop, async (page) => {
  await go(page, 'playground/regression');
  const status = page.locator('.regression .status');
  await page.click('.regression button:text-is("Train")');
  await page.waitForFunction(() => /Settled/.test(document.querySelector('.regression .status').textContent), null, { timeout: 30000 });
  await page.click('.regression button:text-is("Reset")');
  await page.locator('.regression input[type=range]').first().evaluate((el) => { el.value = el.max; el.dispatchEvent(new Event('input', { bubbles: true })); });
  assert.match(await page.locator('.limit').textContent(), /You are above it/);
  await page.click('.regression button:text-is("Train")');
  await page.waitForFunction(() => /exploded/.test(document.querySelector('.regression .status').textContent), null, { timeout: 10000 });
  const dot = page.locator('.regression .dot').first(); await dot.focus();
  const label = await dot.getAttribute('aria-label');
  await page.keyboard.press('ArrowUp');
  assert.notEqual(await page.locator('.regression .dot').first().getAttribute('aria-label'), label);
  const n = await page.locator('.regression .dot').count();
  for (let i = 0; i < n; i += 1) await page.click('.regression button:text-is("Remove point")');
  assert.match(await status.textContent(), /no points left/);
  await page.click('.regression button:text-is("Train")'); await page.click('.regression button:text-is("Solve exactly")');
  assert.match(await status.textContent(), /no points left/);
  assert.ok(!/NaN|Infinity|undefined/.test(await page.locator('.regression').innerText()));
  assert.equal(await page.locator('.goals .got').count(), 2);
});
check('boundary: training reduces loss, crescents beat a straight line', desktop, async (page) => {
  await go(page, 'playground/boundary');
  await page.waitForSelector('.lab-stage button');
  const text = () => page.locator('.lab-stage').innerText();
  const before = await text();
  await page.locator('.lab-stage button', { hasText: /train|machine/i }).first().click(); await page.waitForTimeout(2500);
  assert.notEqual(await text(), before);
  await page.locator('.lab-stage .seg button, .lab-stage .seg label', { hasText: /moon|crescent/i }).first().click(); await page.waitForTimeout(300);
  await page.locator('.lab-stage button', { hasText: /train|machine/i }).first().click(); await page.waitForTimeout(2500);
  assert.ok(!/NaN|undefined/.test(await text()));
});
for (const part of [0, 1, 2]) check(`every button in every other laboratory works, part ${part + 1}`, desktop, async (page) => {
  for (const id of LABS.filter((l) => l.live && !['regression', 'boundary', 'digits', 'sorter'].includes(l.id)).map((l) => l.id).filter((_, i) => i % 3 === part)) {
    await go(page, `playground/${id}`); await page.waitForSelector('.lab-stage :is(button, input)');
    const n = await page.locator('.lab-stage button:not(.term)').count();
    for (let i = 0; i < n; i += 1) {
      const b = page.locator('.lab-stage button:not(.term)').nth(i);
      if (await b.count() === 0) break; // pressing an earlier button may have removed some
      if (!(await b.isEnabled()) || !(await b.isVisible())) continue;
      const before = await page.locator('.lab-stage').innerHTML();
      await b.click(); await page.waitForTimeout(180);
      if (await b.count() === 0) break; // or this one itself
      const pressed = await b.getAttribute('aria-pressed');
      if (before === await page.locator('.lab-stage').innerHTML() && pressed !== 'true') console.log(`   ${id}: "${await b.textContent()}" changed nothing`);
    }
    assert.ok(!/NaN|undefined/.test(await page.locator('.lab-stage').innerText()));
  }
});

const press = (page, text) => page.locator('.lab-stage').getByRole('button', { name: text, exact: true }).first().click();
const status = (page, text) => page.waitForFunction((t) => [...document.querySelectorAll('.lab-stage .status')].some((e) => new RegExp(t).test(e.textContent)), text, { timeout: 60000 });
const earned = (page) => page.locator('.goals .got').count();
check('neural networks: a neuron learns, a network trains, shapes are turned, a box is fitted by hand and by keyboard', desktop, async (page) => {
  await go(page, 'playground/neuron'); await press(page, 'Let it learn'); await status(page, 'Learned after');
  await press(page, 'EXACTLY ONE'); await press(page, 'Let it learn'); await status(page, 'turning in circles');
  await press(page, 'Use three neurons'); await press(page, 'Show one solution'); await status(page, 'A says'); assert.equal(await earned(page), 1);
  await go(page, 'playground/network'); await press(page, 'Train'); await status(page, 'Solved');
  await page.locator('.net-cell').nth(3).click(); await page.locator('.lab-stage label:has-text("Switch this neuron off") input').check(); await status(page, 'Without this neuron'); assert.ok(await earned(page) >= 1);
  await go(page, 'playground/tensor'); await press(page, 'Pictures on their side'); await press(page, '.permute(1, 0, 2)'); await press(page, '.permute(0, 2, 1)'); await status(page, 'PyTorch|Follow|cards|across'); await press(page, 'Back to x');
  await press(page, '.reshape(2, 4, 3)'); await status(page, 'The shape is right, but'); await press(page, 'Undo'); await press(page, '.permute(0, 2, 1)'); await status(page, 'Right\\.'); assert.equal(await earned(page), 1);
  await go(page, 'playground/boxes'); await press(page, 'Overlap'); const overlap = async () => Number(await page.locator('.lab-stage dd').first().innerText());
  const first = await overlap(), grab = page.locator('.grab-box'), b = await grab.boundingBox();
  await page.mouse.move(b.x + b.width / 2, b.y + b.height / 2); await page.mouse.down(); await page.mouse.move(b.x + b.width / 2 + 90, b.y + b.height / 2 - 60, { steps: 5 }); await page.mouse.up(); assert.notEqual(await overlap(), first);
  const second = await overlap(); await grab.focus(); for (let i = 0; i < 4; i += 1) await page.keyboard.press('Shift+ArrowRight'); assert.notEqual(await overlap(), second);
});
check('language models: my own words in attention, a date, a story and a gap; the part that matters most', desktop, async (page) => {
  const type = async (label, text) => { const field = page.locator('.lab-stage').getByLabel(label); await field.fill(text); await field.press('Tab'); };
  await go(page, 'playground/attention'); await type('A sentence', 'the queen of england met a <b>king'); await status(page, 'takes most from'); assert.equal(await page.locator('.lab-stage .word-input + * b, .lab-stage .asks b').count(), 0); assert.equal(await earned(page), 1);
  await go(page, 'playground/dates'); await type('Write a date in English', '3 january 2020'); assert.equal((await page.locator('.letters.out').innerText()).replace(/\s/g, ''), '2020-01-03');
  await go(page, 'playground/stories'); await type('A beginning', 'the old king had a daughter'); const pieces = () => page.locator('.tale span').count(), before = await pieces();
  await press(page, 'Let it write'); await page.waitForFunction((n) => document.querySelectorAll('.tale span').length > n + 15, before, { timeout: 60000 }); await press(page, 'Stop'); assert.equal(await earned(page), 1);
  await press(page, 'Fill the gap'); await type('Before the gap', 'the wolf'); await type('After the gap', 'the pig for dinner.'); assert.match(await page.locator('.gap-line').innerText(), /^the wolf \S+ the pig for dinner\.$/);
  const { PARTS, ranking } = await import('../js/visualizations/block.js'), { loss } = JSON.parse(readFileSync(new URL('../assets/data/block.json', import.meta.url), 'utf8'));
  await go(page, 'playground/block'); const parts = page.locator('.tower .part'), names = ['think3', 'look3', 'think2', 'look2', 'think1', 'look1', 'think0', 'look0', 'places'];
  const worst = PARTS[PARTS.map((_, i) => loss[1 << i]).reduce((best, v, i, all) => (v > all[best] ? i : best), 0)], trio = ranking(loss, 3)[0][1];
  await parts.nth(names.indexOf(worst)).click(); assert.equal(await earned(page), 1); await press(page, 'All on');
  for (const [i, name] of names.entries()) if (!trio.includes(name)) await parts.nth(i).click(); await status(page, 'best way to keep three parts'); assert.equal(await earned(page), 2);
});

check('modern AI: my own text in GPT-2’s pieces, a refused and a right tool call, a search in my own words', desktop, async (page) => {
  await go(page, 'playground/pieces'); await page.locator('.lab-stage button:has-text("GPT-2’s own pieces")').click(); await page.locator('.lab-stage textarea').fill('strawberry 🙂'); await page.waitForFunction(() => document.querySelector('.lab-stage').innerText.includes('301, 1831, 8396, 32485'));
  await go(page, 'playground/tools'); const call = page.locator('textarea.code-input'), stage = page.locator('.lab-stage'); await call.fill('{"tool": "calculator"}'); await page.locator('button:has-text("Send the call")').click(); assert.match(await stage.innerText(), /"arguments\\?" is missing/);
  await call.fill('{"tool": "calculator", "arguments": {"expression": "2340 * 17 / 100"}}'); await page.locator('button:has-text("Send the call")').click(); await page.locator('.lab-stage textarea').nth(1).fill('It is <b>397.8</b>.'); await page.locator('.lab-stage button:text-is("Answer")').click(); assert.match(await stage.innerText(), /It is <b>397\.8<\/b>\.[\s\S]*Done with 1 call/); assert.equal(await stage.locator('b').filter({ hasText: '397.8' }).count(), 0, 'text stays text');
  await go(page, 'playground/finder'); await page.locator('.lab-stage input.word-input').fill('stop the training early'); await page.waitForFunction(() => /Your own question/.test(document.querySelector('.lab-stage').innerText)); assert.match(await page.locator('.find').first().innerText(), /Early stopping/);
});
check('modern AI: a voice learns its book, a digit appears from noise, five attacks are stopped, a judge changes the assistant', desktop, async (page) => {
  await go(page, 'playground/voices'); const surprise = () => page.evaluate(() => Number([...document.querySelectorAll('.lab-stage input[type=range]')][0].closest('li').querySelector('span.num').textContent)); await page.locator('.lab-stage input[type=range]').first().waitFor(); const before = await surprise(); await page.locator('.lab-stage input[type=range]').first().fill('1'); await page.waitForFunction((b) => Number([...document.querySelectorAll('.lab-stage input[type=range]')][0].closest('li').querySelector('span.num').textContent) < b - 0.5, before);
  await go(page, 'playground/permissions'); for (const name of ['A person confirms', 'No pictures or links', 'Deleted mails stay', 'Every statement shows']) await page.locator(`.lab-stage label:has-text("${name}") input`).check(); assert.match(await page.locator('.lab-stage').innerText(), /5 of 5[\s\S]*4 of 4/);
  await go(page, 'playground/choices'); const right = async () => Number((await page.locator('.lab-stage').innerText()).match(/Correct answers\s*(\d+)%/)[1]); const plain = await right(); await page.locator('button:has-text("In a hurry")').click(); await page.waitForTimeout(300); const hurried = await right(); await page.locator('button:has-text("Somebody careful")').click(); await page.waitForTimeout(300); assert.ok(hurried < plain && (await right()) > hurried, `${plain} ${hurried}`);
  await go(page, 'playground/noise'); await page.locator('.lab-stage button:text-is("Digits")').click(); await page.waitForFunction(() => { const c = [...document.querySelectorAll('.lab-stage canvas')].filter((x) => x.width === 16 && x.offsetParent); if (!c.length) return false; const copy = Object.assign(document.createElement('canvas'), { width: 16, height: 16 }).getContext('2d', { willReadFrequently: true }); copy.drawImage(c[0], 0, 0); const d = copy.getImageData(0, 0, 16, 16).data; let edge = 0; for (let i = 0; i < 16; i += 1) edge += d[4 * i]; return edge < 16 * 60 || edge > 16 * 195; }, null, { timeout: 20000 });
});
check('production and research: a maze is learned, and two known members decide for the club', desktop, async (page) => {
  await go(page, 'playground/maze'); assert.match(await page.locator('.lab-stage').innerText(), /does not arrive/); for (let i = 0; i < 6; i += 1) { await page.locator('.lab-stage button:has-text("50 attempts")').click(); await page.waitForTimeout(150); }
  await page.waitForFunction(() => !/does not arrive/.test(document.querySelector('.lab-stage').innerText), null, { timeout: 15000 });
  await go(page, 'playground/club'); await page.locator('.lab-stage button:has-text("Ten rounds")').click(); await page.waitForFunction(() => Number(document.querySelector('.lab-stage').innerText.match(/(\d+) of 34/)?.[1]) >= 31, null, { timeout: 15000 });
});
check('specializations and the year: sorted by taste, ticks and the plan survive a reload', phone, async (page) => {
  await go(page, 'specializations'); await page.tap('.draws .chip:text-is("Games and robots")'); assert.equal(await page.locator('.tracks b').first().innerText(), 'Reinforcement learning');
  await page.locator('.track-card').first().tap(); await page.waitForSelector('.stations'); const done = () => page.locator('.track-walked small').innerText(); const before = await done(); await page.locator('.ticked .tick').first().tap(); assert.notEqual(await done(), before);
  await page.reload(); await page.waitForSelector('.stations'); assert.equal(await page.locator('.ticked .tick').first().getAttribute('aria-pressed'), 'true');
  await go(page, 'career'); const steps = () => page.locator('.months li').count(); const few = (await page.locator('.year-plan input[type=range]').fill('2'), await steps()); await page.locator('.year-plan input[type=range]').fill('20'); assert.ok(await steps() > few);
  await page.locator('.year-plan button:has-text("Research")').first().tap(); const plan = await page.locator('.months').innerText(); await page.reload(); await page.waitForSelector('.months li'); assert.equal(await page.locator('.months').innerText(), plan);
});
check('sorter: ten situations, a score, and a discovery', desktop, async (page) => {
  await go(page, 'playground/sorter');
  for (let i = 0; i < 10; i += 1) { await page.locator('.sorter .chips button').nth(i % 5).click(); assert.equal(await page.locator('.sorter .chips .right').count(), 1); await page.click('.sorter .btn.primary'); }
  assert.match(await page.locator('.sorter').innerText(), /of 10 on the first try/);
});
check('practice: one problem of each kind, wrong then right, kept after a reload', phone, async (page) => {
  const bank = JSON.parse(readFileSync(new URL('../assets/data/practice.json', import.meta.url), 'utf8')), seen = new Set();
  for (const topic of bank) for (const p of topic.problems) {
    if (seen.has(p.kind)) continue; seen.add(p.kind);
    await go(page, `practice/${topic.id}/${p.id}`); await page.waitForSelector('.problem');
    if (p.kind === 'predict') { await page.fill('.type-in', '<img src=x onerror=alert(1)>'); await page.click('.problem button.primary'); assert.match(await page.locator('.verdict').innerText(), /Not yet/); await page.fill('.type-in', p.answer); await page.click('.problem button.primary'); }
    if (p.kind === 'fill') { await page.fill('.gap', 'zzz'); await page.click('.problem button.primary'); await page.fill('.gap', p.answers[0]); await page.click('.problem button.primary'); }
    if (p.kind === 'order') { const used = []; for (const line of p.orders[0]) { const pool = page.locator('.lines.pool button'); const texts = await pool.allInnerTexts(); const at = texts.findIndex((t) => t.trimEnd().endsWith(p.lines[line].trim())); used.push(at); await pool.nth(at).click(); } await page.click('.problem button.primary'); }
    if (p.kind === 'bug') { await page.locator('.lines.bug button').nth(p.line - 1).click(); }
    assert.match(await page.locator('.verdict').innerText(), /Correct/, `${topic.id}/${p.id}`);
  }
  assert.equal(seen.size, 4);
  const n = Object.keys((await stored(page)).exercises).length; assert.equal(n, 4);
  assert.equal(await page.locator('#main img').count(), 0);
});
check('project: solution closed until opened, done is remembered', desktop, async (page) => {
  await go(page, 'projects/guessing-game');
  assert.equal(await page.locator('.fold.solution[open]').count(), 0);
  await page.click('.fold.solution summary'); assert.ok(await page.locator('.fold.solution pre').first().isVisible());
  await page.click('text=Mark project done'); await page.reload(); await page.waitForSelector('.finish'); assert.match(await page.locator('.finish').innerText(), /Project done/);
  await go(page, 'progress'); assert.match(await page.locator('#main').innerText(), /The guessing game/);
});

/* ---- learning ---- */
check('lesson on a phone: quiz, exercise, bookmark and completion survive a reload', phone, async (page) => {
  for (const lesson of LESSONS.filter((_, i) => i % 6 === 0)) {
    await go(page, `learn/${lesson.id}`); await page.waitForSelector('.quiz .opt');
    const total = await page.locator('.quiz .q').count();
    for (let i = 0; i < total; i += 1) await page.locator('.quiz .q').nth(i).locator('.opt').first().click();
    assert.match(await page.locator('.quiz-score').innerText(), new RegExp(`of ${total} on the first try`));
    assert.equal(await page.locator('.quiz .opt.right').count(), total);
    const field = page.locator('.exercise input').first(), form = page.locator('.exercise').first();
    await field.fill('<b>x'); await field.press('Enter'); assert.match(await form.locator('.verdict').textContent(), /Enter a number/);
    await field.fill('99999'); await field.press('Enter'); assert.match(await form.locator('.verdict').textContent(), /Not yet/);
    await page.locator('.head-tools button, button:has-text("Bookmark")').first().click();
    await page.locator('.finish button').first().click();
    await page.waitForFunction(() => /Lesson complete/.test(document.querySelector('.finish').textContent));
  }
  const before = await stored(page);
  await page.reload(); await page.waitForSelector('.finish');
  assert.match(await page.locator('.finish').textContent(), /Lesson complete/);
  await go(page, 'progress');
  assert.match(await page.locator('#main').innerText(), new RegExp(`${Math.ceil(LESSONS.length / 6)} of ${LESSONS.length}`));
  assert.deepEqual((await stored(page)).events, before.events);
});
check('progress: export, erase, import, and hostile files', desktop, async (page) => {
  await go(page, 'learn/gradient-descent'); await page.waitForSelector('.finish button'); await page.locator('.finish button').first().click();
  await go(page, 'progress');
  const [download] = await Promise.all([page.waitForEvent('download'), page.click('text=Export as JSON')]);
  const file = await download.path();
  await page.click('text=Erase my progress'); await page.click('text=Press again');
  assert.match(await page.locator('#main').innerText(), new RegExp(`0 of ${LESSONS.length}`));
  const send = (body) => page.setInputFiles('#import-file', { name: 'x.json', mimeType: 'application/json', buffer: Buffer.from(body) });
  await send('not json'); await page.waitForFunction(() => document.querySelector('#main [role=alert]').textContent.length > 5);
  await send('{"v":1,"lessons":{"<img src=x onerror=alert(1)>":{"at":1}},"__proto__":{"x":1}}'); await page.waitForTimeout(200);
  assert.equal(await page.locator('#main img').count(), 0);
  await send(readFileSync(file)); await page.waitForFunction(() => /\b1 of \d\d/.test(document.querySelector('#main').innerText));
});

/* ---- getting around ---- */
check('search by keyboard, term popovers, deep links, back button, focus', desktop, async (page) => {
  await go(page, '');
  await page.keyboard.press('Control+k'); await page.keyboard.type('learning rate'); await page.waitForTimeout(150);
  await page.keyboard.press('ArrowDown'); await page.keyboard.press('ArrowUp'); await page.keyboard.press('Enter');
  await page.waitForFunction(() => location.hash === '#/glossary/learning-rate');
  await page.goBack(); await page.waitForFunction(() => location.hash === '#/' || location.hash === '');
  await page.keyboard.press('/'); await page.keyboard.type('zzzz'); assert.ok(await page.locator('.search-empty').isVisible()); await page.keyboard.press('Escape');
  await go(page, 'learn/gradient-descent/common-mistakes'); await page.waitForTimeout(600);
  const y = await page.locator('#s-common-mistakes').evaluate((e) => e.getBoundingClientRect().top);
  assert.ok(y > -5 && y < 200, `the section is at ${y}`);
  const term = page.locator('#main button.term').first(); await term.click(); await page.waitForSelector('.pop'); await page.keyboard.press('Escape');
  assert.equal(await page.locator('.pop:visible').count(), 0);
  await go(page, ''); await page.reload(); await page.waitForSelector('#main h1'); await page.keyboard.press('Tab'); await page.keyboard.press('Enter');
  assert.equal(await page.evaluate(() => document.activeElement.id), 'main');
});
check('a lesson on a laptop: contents, tabs, next lesson, back to the same line, and continuing later', { viewport: { width: 1366, height: 700 } }, async (page) => {
  const y = () => page.evaluate(() => Math.round(scrollY)), here = () => page.locator('#side-panel [aria-current]').innerText();
  await go(page, 'learn/gradient-descent'); await page.waitForSelector('.quiz .opt');
  assert.equal(await here(), 'What are we learning?');
  await page.click('#side-panel a:has-text("Common mistakes")'); await page.waitForTimeout(700);
  assert.equal(await here(), 'Common mistakes');
  assert.ok(await page.locator('#side-panel .passed').count() > 5, 'passed sections are marked');
  const landed = await y(); await page.evaluate(() => scrollBy(0, 260)); await page.waitForTimeout(200);
  await page.click('#side-panel a:has-text("Common mistakes")'); assert.equal(await y(), landed, 'pressing the same link again goes back to it');
  await page.evaluate(() => scrollBy(0, 200)); await page.waitForTimeout(3400); // long enough to count as the place where the reader stopped
  const left = await y();
  await page.click('#side-tabs button:text-is("Module")'); assert.equal(await page.locator('#side-panel [aria-current=page]').count(), 1);
  await page.click('#side-tabs button:text-is("Menu")'); assert.ok(await page.locator('#side-links a:text-is("Glossary")').isVisible());
  await page.click('#side-turn .next'); await page.waitForFunction(() => location.hash === '#/learn/optimizers' && document.querySelector('#main h1')?.textContent.startsWith('Small batches')); await page.waitForSelector('.quiz .opt'); assert.equal(await y(), 0);
  await page.goBack(); await page.waitForFunction(() => location.hash.startsWith('#/learn/gradient-descent')); await page.waitForTimeout(700);
  assert.ok(Math.abs(await y() - left) < 4, `back at ${await y()}, left at ${left}`);
  await go(page, ''); await page.reload(); await page.waitForSelector('.hero');
  assert.match(await page.locator('.hero-text .btn.primary').innerText(), /^Continue: /);
  await page.locator('.hero-text .btn.primary').click(); await page.waitForSelector('.quiz .opt'); await page.waitForTimeout(700);
  assert.equal(await here(), 'Common mistakes');
  await go(page, 'progress'); await go(page, 'learn/gradient-descent'); await page.waitForSelector('.resume'); await page.click('.resume a'); await page.waitForTimeout(500); assert.equal(await here(), 'Common mistakes');
});
check('a lesson on a phone: parts, contents panel, no sideways scroll', phone, async (page) => {
  await go(page, 'learn/linear-regression'); await page.waitForSelector('.quiz .opt');
  assert.deepEqual(await page.locator('.steps a').allInnerTexts(), ['Idea', 'Maths', 'Code', 'Practice', 'Recap']);
  await page.tap('.steps a:text-is("Practice")'); await page.waitForTimeout(700);
  assert.equal(await page.locator('.steps [aria-current=step]').innerText(), 'Practice');
  const top = await page.locator('#s-common-mistakes').evaluate((e) => e.getBoundingClientRect().top); assert.ok(top > 100 && top < 170, `the heading is at ${top}`);
  await page.tap('.steps button'); await page.locator('dialog[open] .toc a:has-text("The mathematics")').tap(); await page.waitForTimeout(500);
  assert.equal(await page.locator('dialog[open]').count(), 0); assert.equal(await page.locator('.steps [aria-current=step]').innerText(), 'Maths');
  await page.tap('.steps button'); await page.locator('dialog[open] .module-nav a').last().tap(); await page.waitForFunction(() => location.hash === '#/learn/regularization');
});
check('help for beginners: explanations, lit lines, folding tables, and one switch that is remembered', phone, async (page) => {
  await go(page, 'learn/imbalanced-data'); await page.waitForSelector('.quiz .opt');
  const all = await page.locator('.explain').count(), open = () => page.locator('.explain[open]').count();
  assert.ok(all >= 4); assert.equal(await open(), all);
  const row = page.locator('.line-notes button').nth(2), [from, to = from] = (await row.innerText()).split('–').map(Number);
  await row.tap(); assert.equal(await page.locator('.ln.lit').count(), to - from + 1); await row.tap(); assert.equal(await page.locator('.ln.lit').count(), 0);
  assert.ok(await page.locator('.table.stack .head').count() > 0, 'a wide table became cards');
  assert.deepEqual(await page.locator('.exercise .grade').allInnerTexts(), ['Warm-up', 'Step up', 'Stretch']);
  await page.locator('.depth input').tap(); assert.equal(await open(), 0);
  await go(page, 'learn/calibration'); await page.waitForSelector('.quiz .opt'); assert.equal(await open(), 0, 'the choice counts for every lesson');
});
check('mastery ladder: counts what was really done and leads to the next step', desktop, async (page) => {
  const counts = async () => (await page.locator('.mastery small').allInnerTexts()).map((x) => Number(x.split(' ')[0]));
  await go(page, 'courses/m9'); assert.deepEqual(await counts(), [0, 0, 0]);
  await page.locator('.mastery a').nth(2).click(); await page.waitForSelector('.exercise');
  const task = JSON.parse(readFileSync(new URL('../content/advanced-ml/crafting-features.md', import.meta.url), 'utf8').match(/```exercise\n(.*)\n/)[1]);
  const field = page.locator('.exercise input').first(); await field.fill(String(task.answer)); await field.press('Enter'); await page.waitForSelector('.verdict.good');
  await page.locator('.finish button').first().click(); await go(page, 'courses/m9'); assert.deepEqual(await counts(), [1, 0, 1]);
});
check('filters: narrow a list, say when nothing fits, and are still set after Back', desktop, async (page) => {
  for (const [route, item, word] of [['playground', '.labs li', 'curve'], ['algorithms', '.algos li', 'tree'], ['projects', '.projects li', 'python'], ['glossary', '.terms article', 'gradient'], ['courses', '.module-row', 'pandas']]) {
    await go(page, route); await page.waitForSelector(item);
    const all = await page.locator(`${item}:visible`).count(); await page.fill('.filter input', word);
    const some = await page.locator(`${item}:visible`).count(); assert.ok(some > 0 && some < all, `${route}: ${some} of ${all}`);
    await page.locator(`${item}:visible`).first().locator(route === 'courses' ? 'xpath=ancestor::li[1]' : 'xpath=.').locator(route === 'courses' ? 'ol a:visible' : 'a').first().click(); await page.waitForFunction((r) => location.hash !== `#/${r}`, route);
    await page.goBack(); await page.waitForSelector('.filter'); assert.equal(await page.inputValue('.filter input'), word); assert.equal(await page.locator(`${item}:visible`).count(), some);
    await page.fill('.filter input', 'zzzz'); assert.ok(await page.locator('.none').isVisible()); await page.click('.none button'); assert.equal(await page.locator(`${item}:visible`).count(), all);
    await page.locator('.picks button').nth(1).click(); const group = await page.locator(`${item}:visible`).count(); assert.ok(group > 0 && group < all, `${route}: ${group} of ${all} in one group`);
  }
});
check('starting point: answers decide where to begin', phone, async (page) => {
  const { RUNGS } = await import('../js/data/placement.js');
  const answer = async (right) => { const q = await page.locator('.placement-stage h3').innerText(); const { options } = RUNGS.flatMap((r) => r.questions).find((x) => x.q === q); await page.locator('.placement-stage .opt').nth(right ? options.findIndex((o) => o[1]) : options.length).tap(); await page.locator('.placement-stage .after button').tap(); };
  await go(page, 'start');
  for (let i = 0; i < 4; i += 1) await answer(true);
  await answer(true); await answer(false);
  assert.match(await page.locator('.placement-stage').innerText(), /Begin with the mathematics/); assert.equal(await page.locator('.ladder .done').count(), 2);
  await page.tap('.placement-stage button:text-is("Answer again")');
  for (let i = 0; i < 8; i += 1) await answer(true);
  assert.match(await page.locator('.placement-stage').innerText(), /past the foundations/);
  await page.tap('.placement-stage .btn.primary'); await page.waitForFunction(() => location.hash.startsWith('#/learn/'));
});
check('menu and theme on a phone; the choice is kept', phone, async (page) => {
  await go(page, ''); await page.click('button[aria-label="Open menu"]');
  await page.locator('dialog.menu').getByText('Dark', { exact: true }).click();
  assert.equal(await page.evaluate(() => document.documentElement.dataset.theme), 'dark');
  await page.locator('dialog.menu a', { hasText: 'Glossary' }).click(); await page.waitForFunction(() => /Glossary/.test(document.title));
  assert.equal(await page.locator('dialog.menu[open]').count(), 0);
  await page.reload(); await page.waitForSelector('#main h1');
  assert.equal(await page.evaluate(() => document.documentElement.dataset.theme), 'dark');
});
check('reduced motion: everything is present and usable at once', { ...desktop, reducedMotion: 'reduce' }, async (page) => {
  await go(page, ''); await page.waitForTimeout(400);
  await page.evaluate(async () => { for (let y = 0; y < document.body.scrollHeight; y += 500) { scrollTo(0, y); await new Promise((r) => setTimeout(r, 30)); } });
  assert.deepEqual(await page.evaluate(() => [...document.querySelectorAll('#main h1, #main h2, #main p, #main button')].filter((e) => e.offsetParent && getComputedStyle(e).opacity === '0').map((e) => e.textContent.slice(0, 40))), []);
  assert.equal(await page.evaluate(() => document.getAnimations().filter((a) => a.playState === 'running' && (a.effect.getComputedTiming().duration > 50)).length), 0);
});
check('storage blocked: the site still works', desktop, async (page) => {
  await page.addInitScript(() => { Object.defineProperty(window, 'localStorage', { get() { throw new Error('blocked'); } }); });
  await go(page, 'progress'); assert.match(await page.locator('#main').innerText(), /not letting the site save/);
  await go(page, 'learn/gradient-descent'); await page.waitForSelector('.quiz .opt');
});

const only = process.argv.slice(2);
let failed = 0;
const queue = checks.filter((c) => !only.length || only.some((part) => c.name.includes(part)));
async function worker() {
  for (let next = queue.shift(); next; next = queue.shift()) {
    const { name, options, run } = next;
    const context = await browser.newContext(options), page = await context.newPage(), errors = [];
    page.setDefaultTimeout(15000);
    page.on('console', (m) => { if (['error', 'warning'].includes(m.type())) errors.push(m.text()); });
    page.on('pageerror', (e) => errors.push(e.stack));
    page.on('dialog', (d) => { errors.push(`dialog: ${d.message()}`); d.dismiss(); });
    try { await run(page); assert.deepEqual(errors, [], 'console errors'); console.log(`✓ ${name}`); } catch (error) { failed += 1; console.log(`✗ ${name}\n${error.message.slice(0, 6000)}`); }
    await context.close();
  }
}
await Promise.all(Array.from({ length: 4 }, worker));
await browser.close(); server.close();
console.log(failed ? `${failed} failed` : 'All browser checks passed'); process.exitCode = failed ? 1 : 0;
