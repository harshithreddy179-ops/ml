// What does the same text cost in different languages? For the laboratory about tokens.
//
//     npm install js-tiktoken        (in any folder outside this one)
//     node training/record_tokens.mjs <folder with js-tiktoken> <folder with the texts>
//
// The texts: the thirty articles of the Universal Declaration of Human Rights (United Nations, 1948), one file per language,
// from "UDHR in Unicode" as packed by NLTK (https://www.nltk.org/nltk_data/, "udhr2"). The tokenizers: three vocabularies that
// OpenAI has published, in the js-tiktoken package (MIT licence). Writes assets/data/languages.json, with the opening sentence of each language.
import { readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';

const [box, folder] = process.argv.slice(2);
const load = createRequire(resolve(box, 'index.js')), { Tiktoken } = load('js-tiktoken/lite');
const TOOLS = [['GPT-2', 2019, 'gpt2'], ['cl100k', 2023, 'cl100k_base'], ['o200k', 2024, 'o200k_base']].map(([name, year, file]) => ({ name, year, ranks: load(`js-tiktoken/ranks/${file}`) }));
const LANGUAGES = { eng: 'English', spa: 'Spanish', fra: 'French', deu: 'German', swh: 'Swahili', tur: 'Turkish', vie: 'Vietnamese', rus: 'Russian', arb: 'Arabic', urd: 'Urdu', hin: 'Hindi', mar: 'Marathi', ben: 'Bengali', guj: 'Gujarati', pan: 'Punjabi', tam: 'Tamil', kan: 'Kannada', mal: 'Malayalam', cmn_hans: 'Chinese', jpn: 'Japanese', kor: 'Korean' };

/** The thirty articles without their headings, with every accent in its usual, joined form (NFC). The heading of the last one tells how the headings look. */
function articles(text) {
  const lines = text.normalize('NFC').split('\n').map((l) => l.trim()).filter(Boolean), short = lines.filter((l) => l.length < 32), head = short.at(-1).slice(0, 1 + short.at(-1).slice(1).search(/[\s\d三]/u));
  const heading = (l) => l.length < 32 && l.startsWith(head), from = lines.findIndex(heading), body = lines.slice(from).filter((l) => !heading(l));
  return { body: body.join('\n'), first: body[0], headings: lines.slice(from).length - body.length };
}

const out = Object.entries(LANGUAGES).map(([code, name]) => {
  const { body, first, headings } = articles(readFileSync(`${folder}/${code}.txt`, 'utf8'));
  if (headings < 29 || headings > 30) throw new Error(`${name}: ${headings} headings instead of 30`); // one Swahili heading is misspelt
  return { name, first: first.match(/^.*?[.。।।۔]/u)?.[0] ?? first, characters: [...body].length, tokens: [], body };
});
for (const [k, tool] of TOOLS.entries()) { const t = new Tiktoken(tool.ranks); for (const row of out) row.tokens[k] = t.encode(row.body).length; }
for (const row of out) { delete row.body; console.log(row.name.padEnd(11), row.characters, row.tokens.join(' '), row.tokens.map((n, k) => (n / out[0].tokens[k]).toFixed(2)).join(' '), row.first); }
writeFileSync(new URL('../assets/data/languages.json', import.meta.url), `${JSON.stringify({ tools: TOOLS.map(({ name, year }) => [name, year]), languages: out })}\n`);
