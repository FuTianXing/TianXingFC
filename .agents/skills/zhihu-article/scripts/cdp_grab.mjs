// cdp_grab.mjs —— 通过 Chrome 调试端口（9222）抓取知乎文章正文
// 用法: node cdp_grab.mjs <pageUrlFragment> <outDir>
// 例:   node cdp_grab.mjs "p/2101271041213460877" ./_raw
// 输出: <outDir>/article.html（article.outerHTML）、article.txt、meta.json
import { writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

const frag = process.argv[2];
const outDir = process.argv[3];
if (!frag || !outDir) {
  console.error('usage: node cdp_grab.mjs <pageUrlFragment> <outDir>');
  process.exit(2);
}
mkdirSync(outDir, { recursive: true });

const list = await (await fetch('http://127.0.0.1:9222/json/list')).json();
const page = list.find((t) => (t.url || '').includes(frag) && !t.url.startsWith('chrome://'));
if (!page) {
  console.error('未找到目标标签页，当前标签：');
  for (const t of list) console.error('  ' + (t.url || '').slice(0, 100));
  process.exit(1);
}
console.log('target:', page.title, '|', page.url);

const ws = new WebSocket(page.webSocketDebuggerUrl);
const pending = new Map();
let nextId = 1;

function send(method, params) {
  return new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    ws.send(JSON.stringify({ id, method, params }));
  });
}

ws.onmessage = (ev) => {
  const msg = JSON.parse(ev.data);
  if (msg.id && pending.has(msg.id)) {
    const { resolve, reject } = pending.get(msg.id);
    pending.delete(msg.id);
    if (msg.error) reject(new Error(JSON.stringify(msg.error)));
    else resolve(msg.result);
  }
};

await new Promise((r) => (ws.onopen = r));

async function evaluate(expression) {
  const res = await send('Runtime.evaluate', {
    expression,
    returnByValue: true,
    awaitPromise: true,
  });
  if (res.exceptionDetails) {
    throw new Error('evaluate 失败: ' + JSON.stringify(res.exceptionDetails));
  }
  return res.result.value;
}

const html = await evaluate(
  "(document.querySelector('article')||document.querySelector('.Post-RichTextContainer')||document.body).outerHTML"
);
const text = await evaluate(
  "(document.querySelector('article')||document.body).innerText"
);
const meta = await evaluate(
  `JSON.stringify({
    title: (document.querySelector('h1.Post-Title')||{innerText:document.title}).innerText.trim(),
    author: (document.querySelector('.AuthorInfo-name')||{innerText:''}).innerText.trim(),
    time: (document.querySelector('.ContentItem-time')||{innerText:''}).innerText.trim(),
    url: location.href,
    canonical: (document.querySelector('link[rel=canonical]')||{href:''}).href,
    mathCount: document.querySelectorAll('.ztext-math').length,
    imgCount: document.querySelectorAll('article img').length
  }, null, 2)`
);

writeFileSync(join(outDir, 'article.html'), html, 'utf8');
writeFileSync(join(outDir, 'article.txt'), text, 'utf8');
writeFileSync(join(outDir, 'meta.json'), meta, 'utf8');
console.log(`html ${html.length} 字符 | text ${text.length} 字符`);
console.log(meta);
ws.close();
