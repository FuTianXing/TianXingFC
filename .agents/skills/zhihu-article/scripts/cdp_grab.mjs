// cdp_grab.mjs —— 通过 Chrome 调试端口（9222）抓取知乎正文 HTML
// 用法: node cdp_grab.mjs <pageUrlFragment> <outDir>
//   专栏: p/<文章id>       例: p/2101271041213460877
//   回答: answer/<回答id>  例: answer/2107030484568098605
// 自动识别页面类型：
//   专栏 —— 正文在 article（article div.RichText），元信息取 h1.Post-Title / .AuthorInfo-name / .ContentItem-time
//   回答 —— 无 article，正文在 .AnswerCard .RichText，元信息取 .AnswerItem[data-zop] 的 title/authorName
// 输出: <outDir>/article.html（正文容器 outerHTML）、article.txt、meta.json
// meta.json 统一字段: type/title/author/time/location/url/canonical/mathCount/imgCount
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

// 回答页无 article，优先 .AnswerCard .RichText；专栏页用 article
const BODY = "(document.querySelector('.AnswerCard .RichText') || document.querySelector('article') || document.querySelector('.Post-RichTextContainer') || document.body)";

// 等正文容器渲染完成（SPA 首屏可能尚未加载），最多 15 秒，避免抓到加载中页面
for (let i = 0; i < 30; i++) {
  const ready = await evaluate(
    "!!(document.querySelector('.AnswerCard .RichText') || document.querySelector('article div.RichText') || document.querySelector('article'))"
  );
  if (ready) break;
  await new Promise((r) => setTimeout(r, 500));
}

const html = await evaluate(`(${BODY}).outerHTML`);
const text = await evaluate(`(${BODY}).innerText`);
const meta = await evaluate(
  `JSON.stringify((() => {
    const item = document.querySelector('.AnswerItem');
    const t = document.querySelector('.ContentItem-time');
    const raw = t ? (t.textContent || '').trim() : '';
    const loc = (raw.split('・')[1] || '').trim();
    const m = raw.match(/(\\d{4}-\\d{2}-\\d{2}\\s+\\d{2}:\\d{2})/);
    // 回答页的 .ContentItem-time 常未渲染，回退到卡片内 dateCreated（ISO UTC → 北京时间）
    const isoEl = document.querySelector('.AnswerCard meta[itemprop=dateCreated]');
    const fmt = (s) => {
      if (!s) return '';
      const d = new Date(s);
      if (isNaN(d.getTime())) return '';
      const x = new Date(d.getTime() + 8 * 3600 * 1000);
      const p = (n) => String(n).padStart(2, '0');
      return x.getUTCFullYear() + '-' + p(x.getUTCMonth() + 1) + '-' + p(x.getUTCDate()) + ' ' + p(x.getUTCHours()) + ':' + p(x.getUTCMinutes());
    };
    const cleanTime = m ? m[1] : (fmt(isoEl ? isoEl.content : '') || raw.replace(/^发布于\\s*/, '').trim());
    const canon = (document.querySelector('link[rel=canonical]') || {href:''}).href;
    const bodyEl = ${BODY};
    const counts = {
      mathCount: bodyEl.querySelectorAll('.ztext-math').length,
      imgCount: bodyEl.querySelectorAll('img').length
    };
    if (item) {
      let zop = {};
      try { zop = JSON.parse(item.getAttribute('data-zop')) || {}; } catch (e) {}
      return Object.assign({
        type: 'answer',
        title: zop.title || document.title.replace(/\\s*-\\s*知乎$/, ''),
        author: zop.authorName || '',
        time: cleanTime,
        location: loc,
        url: location.href,
        canonical: canon
      }, counts);
    }
    const titleEl = document.querySelector('h1.Post-Title');
    const authorEl = document.querySelector('.AuthorInfo-name');
    return Object.assign({
      type: 'column',
      title: titleEl ? titleEl.innerText.trim() : document.title.replace(/\\s*-\\s*知乎$/, ''),
      author: authorEl ? authorEl.innerText.trim() : '',
      time: raw,
      location: '',
      url: canon || location.href,
      canonical: canon
    }, counts);
  })(), null, 2)`
);

writeFileSync(join(outDir, 'article.html'), html, 'utf8');
writeFileSync(join(outDir, 'article.txt'), text, 'utf8');
writeFileSync(join(outDir, 'meta.json'), meta, 'utf8');
console.log(`html ${html.length} 字符 | text ${text.length} 字符`);
console.log(meta);
ws.close();
