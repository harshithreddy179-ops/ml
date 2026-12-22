// A static file server for local work: node tests/serve.mjs [port]
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml', '.json': 'application/json', '.md': 'text/markdown', '.woff2': 'font/woff2' };
const config = JSON.parse(await readFile(join(ROOT, 'vercel.json'), 'utf8'));
const headers = Object.fromEntries(config.headers[0].headers.map((x) => [x.key, x.value])); // same security policy as production

export const serve = (port = 4173) => new Promise((resolve) => {
  const server = createServer(async (request, response) => {
    const path = normalize(decodeURIComponent(new URL(request.url, 'http://x').pathname)).replace(/^(\.\.[/\\])+/, '');
    try {
      const body = await readFile(join(ROOT, path === '/' ? 'index.html' : path));
      response.writeHead(200, { ...headers, 'content-type': `${TYPES[extname(path)] || (path === '/' ? 'text/html' : 'application/octet-stream')}; charset=utf-8` }).end(body);
    } catch { response.writeHead(404, headers).end('Not found'); }
  }).listen(port, () => resolve(server));
});
if (process.argv[1] === fileURLToPath(import.meta.url)) { const port = Number(process.argv[2]) || 4173; await serve(port); console.log(`MINDCRAFT on http://localhost:${port}`); }
