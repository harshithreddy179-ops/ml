// A small Markdown dialect for lessons. parse() is pure and returns a tree of plain objects;
// render.js turns that tree into DOM nodes. No HTML strings are ever produced.
//
// Extras beyond ordinary Markdown:
//   $x^2$ and $$ blocks         mathematics
//   [[gradient]] [[gradient|slopes]]   glossary terms
//   ::: idea Title ... :::      callouts (idea, analogy, mistake, note), and folds (check, hint, solution)
//   ::: symbols ... :::         one row per symbol of the formula above: $w$ | said as | what it means
//   ::: lines ... :::           one row per step of the Python above: text in the first line … text in the last line | explanation
//   @lab regression {"dataset":"trend"}  a live laboratory
//   ```quiz / ```exercise       JSON blocks

export const slug = (text) => text.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');

const INLINE = [
  ['code', /^`([^`]+)`/],
  ['math', /^\$([^$\n]+)\$/],
  ['term', /^\[\[([a-z0-9-]+)(?:\|([^\]]+))?\]\]/],
  ['link', /^\[([^\]]+)\]\(([^)\s]+)\)/],
  ['strong', /^\*\*(.+?)\*\*/],
  ['em', /^\*([^*\n]+)\*/],
];
export const safeUrl = (url) => /^(https:\/\/|#\/)/.test(url);

export function inline(text) {
  const out = [];
  let plain = '';
  const flush = () => { if (plain) { out.push({ type: 'text', text: plain }); plain = ''; } };
  let i = 0;
  outer: while (i < text.length) {
    if (text[i] === '\\' && /[$*`[\]\\]/.test(text[i + 1] || '')) { plain += text[i + 1]; i += 2; continue; }
    if ('`$[*'.includes(text[i])) {
      const rest = text.slice(i);
      for (const [type, pattern] of INLINE) {
        const hit = pattern.exec(rest);
        if (!hit) continue;
        flush();
        if (type === 'code' || type === 'math') out.push({ type, text: hit[1] });
        else if (type === 'term') out.push({ type, id: hit[1], text: hit[2] || null });
        else if (type === 'link') out.push(safeUrl(hit[2]) ? { type, href: hit[2], children: inline(hit[1]) } : { type: 'text', text: hit[1] });
        else out.push({ type, children: inline(hit[1]) });
        i += hit[0].length;
        continue outer;
      }
    }
    plain += text[i]; i += 1;
  }
  flush();
  return out;
}

/** The cells of one table row. A bar inside [[term|text]] or behind a backslash belongs to its cell. */
const cells = (row) => row.trim().replace(/^\||\|$/g, '').replace(/\[\[[^\]]*\]\]|\\\|/g, (part) => part.replace(/\\?\|/, '\u0001')).split('|').map((c) => inline(c.trim().replace(/\u0001/g, '|')));
/** Finds the lines of code that each explanation speaks about. Rows quote the code, so an edited program cannot drift away from its notes. */
export function lineNotes(code, rows) {
  const all = code.split('\n'); let from = 0;
  const find = (part, start) => { const near = all.findIndex((l, i) => i >= start && l.includes(part)), at = near < 0 ? all.findIndex((l) => l.includes(part)) : near; if (at < 0) throw new Error(`No line of the code contains “${part}”`); return at; };
  return rows.map((row) => {
    const cut = row.indexOf(' | '); if (cut < 0) throw new Error(`No explanation in “${row}”`);
    const [first, last] = row.slice(0, cut).split(' … ').map((q) => q.trim()), a = find(first, from), b = last ? find(last, a) : a;
    if (b < a) throw new Error(`“${last}” comes before “${first}”`);
    from = b + 1; return { from: a + 1, to: b + 1, children: inline(row.slice(cut + 3).trim()) };
  });
}
const json = (text, what) => { try { return JSON.parse(text); } catch (e) { throw new Error(`Bad ${what} block: ${e.message}`); } };

export function parse(source) {
  const lines = source.replace(/\r\n?/g, '\n').split('\n');
  let i = 0;
  const block = (stop) => {
    const out = [];
    while (i < lines.length) {
      const line = lines[i];
      if (stop && stop.test(line)) { i += 1; return out; }
      let hit;
      if (!line.trim()) { i += 1; } else if ((hit = /^```(\w+)?\s*(.*)$/.exec(line))) {
        const body = [];
        for (i += 1; i < lines.length && !/^```\s*$/.test(lines[i]); i += 1) body.push(lines[i]);
        i += 1;
        const text = body.join('\n'), lang = hit[1] || 'text';
        if (lang === 'quiz') out.push({ type: 'quiz', questions: json(text, 'quiz') });
        else if (lang === 'exercise') out.push({ type: 'exercise', ...json(text, 'exercise') });
        else out.push({ type: 'code', lang, title: hit[2].trim(), text });
      } else if (/^\$\$/.test(line)) {
        const body = [];
        if (line.trim().length > 4 && line.trim().endsWith('$$')) { body.push(line.trim().slice(2, -2)); i += 1; } else {
          for (i += 1; i < lines.length && !/^\$\$\s*$/.test(lines[i]); i += 1) body.push(lines[i]);
          i += 1;
        }
        out.push({ type: 'mathblock', text: body.join('\n').trim() });
      } else if ((hit = /^:::\s*(symbols|lines)\b\s*(.*)$/.exec(line))) {
        const rows = [];
        for (i += 1; i < lines.length && !/^:::\s*$/.test(lines[i]); i += 1) if (lines[i].trim()) rows.push(lines[i].trim());
        if (i === lines.length) throw new Error(`A ::: ${hit[1]} block was never closed`);
        i += 1;
        if (hit[1] === 'symbols') { out.push({ type: 'symbols', title: hit[2].trim(), rows: rows.map(cells) }); continue; }
        const code = out.findLast((n) => n.type === 'code' && n.lang === 'python');
        if (!code) throw new Error('A ::: lines block needs Python above it');
        code.numbered = true;
        out.push({ type: 'lines', title: hit[2].trim(), code, notes: lineNotes(code.text, rows) });
      } else if ((hit = /^:::\s*(\w+)\s*(.*)$/.exec(line))) {
        i += 1;
        out.push({ type: 'callout', kind: hit[1], title: hit[2].trim(), children: block(/^:::\s*$/) });
      } else if ((hit = /^@lab\s+(\w+)\s*(\{.*\})?\s*$/.exec(line))) {
        out.push({ type: 'lab', name: hit[1], options: hit[2] ? json(hit[2], 'lab') : {} }); i += 1;
      } else if ((hit = /^(#{2,4})\s+(.*)$/.exec(line))) {
        out.push({ type: 'heading', level: hit[1].length, id: slug(hit[2]), children: inline(hit[2]), text: hit[2] }); i += 1;
      } else if (/^\s*([-*]|\d+\.)\s+/.test(line)) {
        const ordered = /^\s*\d/.test(line), items = [];
        while (i < lines.length && lines[i].trim()) {
          const item = /^\s*(?:[-*]|\d+\.)\s+(.*)$/.exec(lines[i]);
          if (item) items.push(item[1]); else if (items.length) items[items.length - 1] += ` ${lines[i].trim()}`;
          i += 1;
        }
        out.push({ type: 'list', ordered, items: items.map(inline) });
      } else if (/^\|/.test(line) && /^\|?[\s:|-]+$/.test(lines[i + 1] || '')) {
        const head = cells(line), rows = [];
        for (i += 2; i < lines.length && /^\|/.test(lines[i]); i += 1) rows.push(cells(lines[i]));
        out.push({ type: 'table', head, rows });
      } else {
        const body = [];
        while (i < lines.length && lines[i].trim() && !/^(```|\$\$|:::|@lab\s|#{2,4}\s|\|)/.test(lines[i])) { body.push(lines[i].trim()); i += 1; }
        if (!body.length) { body.push(line); i += 1; }
        out.push({ type: 'paragraph', children: inline(body.join(' ')) });
      }
    }
    if (stop) throw new Error('A ::: callout was never closed');
    return out;
  };
  return block(null);
}

/** Visits every node, including inline ones. */
export function walk(nodes, visit) {
  for (const node of nodes) {
    if (Array.isArray(node)) { walk(node, visit); continue; }
    visit(node);
    for (const key of ['children', 'items', 'head', 'rows', 'notes']) if (node[key]) walk(node[key], visit);
  }
}

/** Splits a displayed formula at its outermost wide gaps, so that a phone can put the parts under each other. */
export function statements(tex) {
  if (tex.includes('\\begin')) return [tex];
  const parts = ['']; let depth = 0;
  for (let i = 0; i < tex.length; i += 1) {
    if (depth === 0 && tex.startsWith('\\qquad', i)) { parts.push(''); i += 5; continue; }
    if (tex.startsWith('\\left', i) && !/[a-z]/i.test(tex[i + 5])) depth += 1;
    if (tex.startsWith('\\right', i) && !/[a-z]/i.test(tex[i + 6])) depth -= 1;
    if (tex[i] === '\\') { parts[parts.length - 1] += tex.slice(i, i + 2); i += 1; continue; }
    if (tex[i] === '{') depth += 1; if (tex[i] === '}') depth -= 1;
    parts[parts.length - 1] += tex[i];
  }
  return parts.map((p) => p.trim().replace(/,$/, '')).filter(Boolean);
}
