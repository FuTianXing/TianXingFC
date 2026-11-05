---
name: zhihu-article
description: 抓取知乎专栏文章并转成带 LaTeX 公式的 Markdown，落在 外部理论参考/。含通道选择（opencli / agent-browser 扫码 / Chrome 调试端口）、40362 风控判别、公式按 data-tex 还原、逐条校验、标题层级重排与收尾恢复 Chrome。Use whenever the user mentions 抓知乎、知乎文章转 md、知乎专栏转载、把这篇知乎存下来、知乎抓不到全文、40362、带公式的知乎文章 — even if they only paste a zhihu link.
---

# zhihu-article 知乎文章转 Markdown（含公式）

把一篇知乎专栏（`zhuanlan.zhihu.com/p/<id>`）完整转成本地 Markdown，数学公式还原成 LaTeX 定界符，正文、表格、列表保持原序。产出默认落在 `外部理论参考/<标题>.md`，按本工作区写作铁律落地（行内 `$...$`、独立 `$$...$$`）。

## 0. 触发与产出约定

触发词：抓知乎、知乎文章转 md、知乎专栏转载、把这篇知乎存下来、知乎抓不到全文、40362、带公式的知乎文章。用户只给一个知乎链接、或只说「这篇转成 md」时也用本技能。

产出三件：Markdown 正文（含 YAML 头：标题、作者、发布时间、发布地、原文、来源、抓取日期）、校验报告（公式条数与对齐结果）、提交记录。文件名取文章标题，剔除 `\ / : * ? " < > |` 与首尾空格；标题过长时截到 60 字以内，保留副标题前的部分。

## 1. 通道选择（按成功率排序）

知乎对未登录与自动化环境拦截极严，2026-11 实测：`curl` 换任意 UA、`WebFetch`、`r.jina.ai`、anysearch 的 `extract` 全部失败；官方 `zhihu` 技能只返回搜索结果与本人创作的标题摘要，不返回他人文章全文。可用通道只有三条，都依赖浏览器登录态。

| 通道 | 前提 | 优点 | 代价 |
| --- | --- | --- | --- |
| `opencli zhihu download` | Chrome 已装 opencli Browser Bridge 扩展且扩展已连接 | 一条命令出 md | 扩展常未连接，报「Daemon is running but the Browser Extension is not connected」 |
| `agent-browser` | 无，扫码登录一次后 profile 持久 | 不干扰用户正在用的 Chrome | 独立 Chromium 指纹（`navigator.webdriver=true`）易被单篇拦 |
| Chrome 调试端口 | 可重启用户 Chrome | 复用真实登录态，成功率最高 | 要关一次 Chrome，抓完要恢复 |

先试 `opencli zhihu download --url <链接> --output <目录> -f json`，报扩展未连接就直接跳到通道三。`agent-browser` 适合用户不愿关浏览器时，但同一账号下它对某些文章仍可能被拦（见下节判别）。

## 2. 先判别 403 的性质，再换通道

知乎风控响应体是 `{"error":{"message":"您当前请求存在异常，暂时限制本次访问...","code":40362}}`。看到 40362 不要立刻断定「没登录」，按下面两步分：

1. 同一环境打开**另一篇**专栏文章。能正常渲染正文，说明登录态与网络都没问题，是本篇对当前环境受限（作者设了可见范围，或该篇被单独风控）；一切换通道都白费，直接请作者另存网页（`Ctrl+S`，选「网页，全部」）给你，走第 6 节解析。
2. 另一篇也 40362，说明是整个环境的指纹或 IP 被拦，换通道三（真实 Chrome 登录态）通常能过。

辅助判据：`https://www.zhihu.com/p/<id>` 返回「404 - 知乎 你似乎来到了没有知识存在的荒原」说明该 URL 形式下资源不存在；站内与搜索引擎搜不到该 id 是常态（专栏页 `robots` 限制），不能据此判定文章已删。

## 3. 通道三：Chrome 调试端口（主推）

Chrome 136 起，`--remote-debugging-port` 配默认 `user-data-dir` 会被忽略，必须指定自定义目录。自定义目录里再放一份最小 profile 副本，登录 cookie 即可复用（同机同 Windows 用户，DPAPI 可解密）。

```bash
S="C:/Users/Administrator/AppData/Local/Google/Chrome/User Data"
D="C:/Users/Administrator/AppData/Local/Google/Chrome/UserData-Debug"
taskkill //IM chrome.exe        # Git Bash 里 /IM 会被转成路径，必须写 //IM
sleep 5
taskkill //IM chrome.exe //F    # 仍有残留进程时补一刀，Chrome 自己会留收尾进程
rm -rf "$D"; mkdir -p "$D/Default/Network"
cp "$S/Local State" "$D/Local State"
cp "$S/Default/Network/Cookies" "$D/Default/Network/Cookies"
cp "$S/Default/Preferences" "$D/Default/Preferences"
cp "$S/Default/Secure Preferences" "$D/Default/Secure Preferences" 2>/dev/null
nohup "C:/Program Files/Google/Chrome/Application/chrome.exe" \
  --remote-debugging-port=9222 --user-data-dir="$D" \
  --no-first-run --no-default-browser-check "<文章链接>" >/dev/null 2>&1 &
sleep 8
curl -s http://127.0.0.1:9222/json/version   # 有返回即调试通道就绪
```

要点三条。Cookies 文件被运行中的 Chrome 独占（`Device or resource busy`），必须先关进程再复制。`Preferences` 与 `Secure Preferences` 决定扩展、语言与站点设置，缺了会掉登录态之外的上下文。启动后 `curl http://127.0.0.1:9222/json/list` 能看到标签页标题，就已经证明 cookie 解密成功。

## 4. 抓取正文 HTML

```bash
node <技能目录>/scripts/cdp_grab.mjs "p/<文章id>" "<输出目录>"
```

脚本连 9222，按 URL 片段选中目标标签页，`Runtime.evaluate` 取 `article` 的 `outerHTML`、`innerText` 与元信息，写 `article.html`、`article.txt`、`meta.json` 三件。取 HTML 而不是 `innerText`，是因为公式的 LaTeX 源码只存在于属性与 `script` 标签里，纯文本会把公式变成渲染后的图片说明或空串。

没有调试端口时用 agent-browser 的等价做法：`AGENT_BROWSER_SESSION=zhihu agent-browser --headed --profile "<持久目录>" open <链接>`，再 `agent-browser eval "document.querySelector('article').outerHTML"` 把结果落盘。扫码登录一次后 profile 目录会记住，下次不必再扫。

## 5. HTML → Markdown

```bash
python <技能目录>/scripts/zhihu2md.py <article.html> <输出.md> [--images]
```

转换规则与知乎 DOM 的对应关系如下，脚本已按此实现，改脚本时不要破坏这几条。

- 正文容器是 `article div.RichText`（`Post-RichTextContainer` 的外壳含作者与推荐位，越界会把文末推荐卡片并进来）。
- 标题取 `h1.Post-Title`，作者取 `.AuthorInfo-name`，时间取 `.ContentItem-time`（形如「发布于 2026-11-04 11:30・湖北」，`・` 后是发布地，拆成两个字段）。
- 公式在 `span.ztext-math[data-tex]`，LaTeX 与 `script[type="math/tex;mode=display"]` 的文本一致。块级与行内用 `script` 的 `type` 判定：含 `display` 的是独立公式，输出 `$$...$$`；其余输出 `$...$`。`data-tex` 里的 `&amp;` 是 HTML 转义，要还原成 `&`。
- 遍历时跳过 `script` 标签本身，否则公式源码会在正文里重复一遍。
- 表格转 Markdown 表，单元格内的 `|` 换成 `\vert`（与工作区铁律一致）。
- 文本里的零宽字符（U+200B/200C/200D/FEFF）与 `\xa0` 一律清掉，否则会污染后续检索与内链检查。
- 图片 `article img` 里的头像与徽章要排除：作者头像在 `a.UserLink-link` 内，徽章是 18px 小图，文末广告卡头像带 `alt="用户头像"`。加 `--images` 时只下载正文流中的图，存到与 md 同级的 `<标题>.assets/`，md 用相对路径引用；此分支尚未在真实带图文章上实测，首次用要人工核对防盗链（下载请求带 `Referer: https://www.zhihu.com/`）。

## 6. 校验（不可跳过）

```bash
python <技能目录>/scripts/verify_zhihu_md.py <article.html> <输出.md>
```

四项断言，任一不过就回到第 5 节改脚本重跑，不要手工补正文。

- 公式逐条对齐：HTML 里每个非空 `data-tex` 归一化空白后必须能在 md 全文里找到，条数相等。2026-11-05 实测样本 59 条，对齐 59/59。
- `$` 计数为偶数：防止定界符被拆开。
- 残留扫描：`<标签>`、`&实体;`、零宽字符、连续三个以上换行，计数必须为零。
- 段落数对照：md 中非空段落数应接近 HTML 中非空 `<p>` 数（允许因列表、表格、公式块合并而略少，差额较大时逐段核对）。

## 7. 标题层级与站内链接清理

知乎作者常把所有小节都写成 `h3`，于是「一、」与「1.」同层，Obsidian 大纲会糊成一片。统一把「一、二、三……」这类章节行从 `###` 提到 `##`，编号子节保持 `###`，无编号小节（如「李群为什么如此重要？」）按上下文归入 `###`。这类批量替换走 `.githooks/safe_patch.py` 的 JSON 指令，不要用内联命令改（含中文与标点的锚点经命令通道易变形）。

知乎会给正文里的术语自动挂 `https://zhida.zhihu.com/search?...` 站内搜索链接。这类链接对读者无价值，一律还原成纯文本：`[术语](https://zhida.zhihu.com/...)` → `术语`。外链（`zhuanlan.zhihu.com`、`zh.wikipedia.org` 等）保留。

## 8. 收尾与提交

抓完必须把用户环境复原，顺序不能颠倒。

```bash
taskkill //IM chrome.exe //F
rm -rf "C:/Users/Administrator/AppData/Local/Google/Chrome/UserData-Debug"
nohup "C:/Program Files/Google/Chrome/Application/chrome.exe" >/dev/null 2>&1 &
```

删除本次在 `_tools/` 下建的临时脚本与指令 JSON，除非要留作复用（留则说明留哪几个）。提交走两步安全流程：`python .githooks/safe_commit.py check -- <md 路径>` 审读 diff，再 `commit -m '...' -- <md 路径>`。提交信息写实际内容，例如「外部理论参考新增知乎转载《标题》，N 条公式按 data-tex 还原为 LaTeX，标题层级按章节重排」。

报告给用户时交代三件事：产出路径与体量、公式对齐结果、Chrome 是否已恢复。若曾用 `taskkill //F` 强杀过 Chrome，要如实说明未保存的表单内容可能丢失、标签页需用「恢复」找回。

## 9. 已知边界

付费与盐选内容、仅关注者可见的文章，即使拿到登录态也只会返回正文首段或风控页，不要试图绕过，直接请作者提供网页存档。含视频、交互组件的文章，视频帧与组件状态无法转成 md，报告中注明缺失部分。代码块与引用块脚本已支持，但样本文章未覆盖，首次遇到要人工核对缩进与语言标注。

## 10. 踩坑记录

| 现象 | 原因 | 处置 |
| --- | --- | --- |
| `taskkill /IM` 报 Invalid argument | Git Bash 把 `/IM` 当路径转换 | 写 `//IM` |
| `cp Cookies` 报 Device or resource busy | Chrome 独占 cookie 库 | 先关 Chrome |
| 调试端口起来了但 `/json/version` 无响应 | Chrome 136+ 拦截默认 user-data-dir | 必须给 `--user-data-dir` |
| 页面返回 40362 但另一篇正常 | 单篇受限，非环境问题 | 停手，要网页存档 |
| `www.zhihu.com/p/<id>` 返回 404 页 | SPA 外壳，内容靠接口签名加载 | 只用 `zhuanlan` 域判别 |
| 公式在 md 里重复两遍 | 遍历 `script` 标签的文本 | 跳过 `script` |
| md 中出现 TAB 或公式残缺 | 命令通道吃掉反斜杠 | 一律用 Write/Edit 或 safe_patch 落盘 |
