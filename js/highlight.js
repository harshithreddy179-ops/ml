// Just enough syntax colouring for Python, JavaScript and C++.
const WORDS = {
  python: 'and as assert break class continue def del elif else except False finally for from global if import in is lambda None not or pass raise return True try while with yield',
  js: 'const let var function return if else for while of in new class export import from default null true false await async throw',
  cpp: 'int double float void return if else for while const auto class struct include using namespace std vector size_t true false',
};
export function tokens(code, lang) {
  const words = new Set((WORDS[lang] || '').split(' '));
  if (!words.has('return')) return [['', code]];
  const comment = lang === 'python' ? '#[^\\n]*' : '\\/\\/[^\\n]*|\\/\\*[\\s\\S]*?\\*\\/';
  const pattern = new RegExp(`(${comment})|([fr]?"""[\\s\\S]*?"""|[fr]?"(?:\\\\.|[^"\\\\\\n])*"|[fr]?'(?:\\\\.|[^'\\\\\\n])*'|\`(?:\\\\.|[^\`\\\\])*\`)|(\\b\\d[\\w.]*)|([A-Za-z_]\\w*)(?=(\\s*\\()?)`, 'g');
  const out = [];
  let last = 0;
  for (const hit of code.matchAll(pattern)) {
    if (hit.index > last) out.push(['', code.slice(last, hit.index)]);
    const kind = hit[1] ? 'c' : hit[2] ? 's' : hit[3] ? 'n' : words.has(hit[4]) ? 'k' : hit[5] ? 'f' : '';
    out.push([kind, hit[0]]);
    last = hit.index + hit[0].length;
  }
  if (last < code.length) out.push(['', code.slice(last)]);
  return out;
}
