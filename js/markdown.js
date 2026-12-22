// A small Markdown dialect for lessons. parse() is pure and returns a tree of plain objects;
// render.js turns that tree into DOM nodes. No HTML strings are ever produced.
//
// Extras beyond ordinary Markdown:
//   $x^2$ and $$ blocks         mathematics
//   [[gradient]] [[gradient|slopes]]   glossary terms
//   ::: idea Title ... :::      callouts (idea, analogy, mistake, note)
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

const cells = (row) => row.trim().replace(/^\||\|$/g, '').split(/(?<!\\)\|/).map((c) => inline(c.trim().replace(/\\\|/g, '|')));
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
    for (const key of ['children', 'items', 'head', 'rows']) if (node[key]) walk(node[key], visit);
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
