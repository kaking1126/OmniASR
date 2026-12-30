import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DIST_DIR = path.resolve(__dirname, '../dist');

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.wasm': 'application/wasm',
  '.md': 'text/markdown; charset=utf-8',
};

function startStaticServer() {
  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      const urlPath = (req.url || '/').split('?')[0];
      let filePath = path.join(DIST_DIR, urlPath === '/' ? 'index.html' : urlPath);
      if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
        filePath = path.join(DIST_DIR, 'index.html');
      }
      const ext = path.extname(filePath).toLowerCase();
      res.writeHead(200, {
        'Content-Type': MIME_TYPES[ext] || 'application/octet-stream',
        'Cross-Origin-Opener-Policy': 'same-origin',
        'Cross-Origin-Embedder-Policy': 'credentialless',
      });
      fs.createReadStream(filePath).pipe(res);
    });
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({ server, url: `http://127.0.0.1:${addr.port}` });
    });
  });
}

async function run() {
  if (!fs.existsSync(path.join(DIST_DIR, 'index.html'))) {
    console.error('dist/index.html missing — run npm run build first');
    process.exit(1);
  }

  let server;
  let browser;
  try {
    const started = await startStaticServer();
    server = started.server;

    const indexResp = await fetch(started.url);
    const coop = indexResp.headers.get('cross-origin-opener-policy');
    const coep = indexResp.headers.get('cross-origin-embedder-policy');
    if (indexResp.status !== 200 || coop !== 'same-origin' || coep !== 'credentialless') {
      throw new Error(`Unexpected response/headers: status=${indexResp.status} coop=${coop} coep=${coep}`);
    }

    const workletResp = await fetch(`${started.url}/pcm-worklet.js`);
    if (workletResp.status !== 200) {
      throw new Error(`/pcm-worklet.js returned ${workletResp.status}`);
    }

    const workerResp = await fetch(`${started.url}/tinyasr/worker.js`);
    if (workerResp.status !== 200) {
      throw new Error(`/tinyasr/worker.js returned ${workerResp.status}`);
    }

    let playwright;
    try {
      playwright = await import('playwright');
    } catch {
      console.log('Static HTTP smoke check passed (COOP/COEP, /pcm-worklet.js, /tinyasr/worker.js). Playwright not installed; skipping screenshot.');
      process.exit(0);
    }

    const screenshotOut = process.env.SMOKE_SCREENSHOT_PATH || '';
    browser = await playwright.chromium.launch();
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
    page.setDefaultTimeout(15000);
    const errors = [];
    page.on('pageerror', (err) => errors.push(err.message));
    page.on('console', (msg) => {
      if (msg.type() === 'error') errors.push(msg.text());
    });

    await page.goto(started.url, { waitUntil: 'load', timeout: 15000 });
    await page.getByRole('heading', { name: 'OmniASR Demo' }).waitFor({ timeout: 15000 });
    if (screenshotOut) {
      await page.screenshot({ path: screenshotOut, fullPage: true });
      console.log(`Screenshot: ${screenshotOut} | OmniASR Demo built SPA initial view`);
    }
    if (errors.length > 0) {
      throw new Error(`Console/page errors: ${errors.join('; ')}`);
    }
    console.log('Playwright smoke check passed with 0 console/page errors.');
    process.exit(0);
  } catch (err) {
    console.error(err);
    process.exit(1);
  } finally {
    if (browser) await browser.close().catch(() => {});
    if (server) server.close();
  }
}

run();
