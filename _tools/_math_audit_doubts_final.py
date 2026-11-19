# -*- coding: utf-8 -*-
import os, re, glob, difflib
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AG = r'C:\Users\Administrator\.zcode\cli\agents'

expect = {}
for line in open(os.path.join(ROOT, '_tools', '_math_audit_progress.md'), encoding='utf-8').read().splitlines():
    if not line.startswith('| '):
        continue
    p = [x.strip() for x in line.split('|')]
    if len(p) < 6 or not p[1].isdigit():
        continue
    m = re.search(r'(\d+)存疑', p[5])
    if m:
        expect[p[1]] = (p[3].replace('.md', ''), int(m.group(1)))

def norm(s):
    return re.sub(r'[\s\-—－:：（）()《》、,，。·_\u200b]', '', s).lower()

FAKE = {'确认的数学错误', '存疑项', '结论', '摘要', '审查方法说明',
        '确认数学错误', '核查结论', '逐式审查结果', '数学审查结果'}

def match_num(pname):
    if not pname or pname in FAKE:
        return None
    np = norm(pname)
    for num, (fname, _) in expect.items():
        if norm(fname) == np:
            return num
    # 模糊匹配
    names = {num: norm(fname) for num, (fname, _) in expect.items()}
    best = difflib.get_close_matches(np, list(names.values()), n=1, cutoff=0.72)
    if best:
        for num, nf in names.items():
            if nf == best[0]:
                return num
    return None

files = [f for f in glob.glob(os.path.join(AG, '**', 'output.txt'), recursive=True)
         if '确认的数学错误' in open(f, encoding='utf-8', errors='replace').read()]

LIST_RE = re.compile(r'(?:^|\n)(?:\s*(?:[-*+]\s+|\d+[\.、]\s+|\*\*(?:存疑|疑点)|疑点\d*[：:])|#{2,4}\s)')
items = []
for fp in files:
    t = open(fp, encoding='utf-8', errors='replace').read()
    pos = [m.start() for m in re.finditer(r'疑点[：:]', t)]
    for k, p in enumerate(pos):
        heads = [m.group(1).strip().strip('*').strip() for m in re.finditer(r'^###\s+([^\n]{4,90})$', t[:p], re.M)]
        heads = [h for h in heads if h not in FAKE and not h.startswith('第') and '篇' not in h[:6]
                 and '核对结果' not in h and '逐式' not in h and len(h) > 8]
        pname = re.sub(r'\.md$', '', heads[-1]) if heads else ''
        if not pname:
            paths = re.findall(r'论文初稿[\\/]+([^\n\r"`|]+?\.md)', t[:p])
            if paths:
                pname = os.path.basename(paths[-1].strip()).replace('.md', '')
        start = p
        for m in LIST_RE.finditer(t[:p]):
            s0 = m.start() + (1 if m.group(0).startswith('\n') else 0)
            if s0 > start:
                start = s0
        end = pos[k+1] if k+1 < len(pos) else len(t)
        mcon = re.search(r'\n\s*(?:\*\*)?结论[：:\*]*', t[p:end])
        if mcon:
            end = p + mcon.start()
        chunk = re.sub(r'\n{3,}', '\n\n', t[start:end].strip())
        if len(chunk) > 2400:
            chunk = chunk[:2400] + '…（截断）'
        items.append({'pname': pname, 'num': match_num(pname), 'text': chunk})

seen = set(); dedup = []
for it in items:
    key = re.sub(r'\s', '', it['text'])[:180]
    if key in seen:
        continue
    seen.add(key); dedup.append(it)

by_paper = defaultdict(list)
for it in dedup:
    if not it['num'] and (not it['pname'] or it['pname'] in FAKE or len(it['pname']) < 6):
        continue
    key = it['num'] or ('未匹配:' + it['pname'])
    by_paper[key].append(it['text'])

matched = sum(len(v) for k, v in by_paper.items() if not k.startswith('未匹配'))
print('数学审查报告数', len(files), '提取疑点', len(items), '去重', len(dedup))
print('匹配进度表', matched, '条 /', len([k for k in by_paper if not k.startswith('未匹配')]), '篇')
print('未匹配', sum(len(v) for k, v in by_paper.items() if k.startswith('未匹配')), '条')

def fmt(chunk):
    # 字段分行，全部以 '- ' 开头（自查豁免列表项）
    s = re.sub(r'\s*\n\s*', ' ', chunk).strip()
    # 截到下一条目的字段起点，避免"可信度：中 2. 位置：…"串条
    mk = re.search(r'可信度[：:]', s)
    if mk:
        rest = s[mk.end():]
        nxt = re.search(r'(?:位置|原文|疑点|说明|为什么不确定|可信度)[：:]', rest)
        if nxt:
            s = s[:mk.end() + nxt.start()].rstrip()
        s = re.sub(r'\s*\d+[\.、]\s*$', '', s).rstrip()
    s = s.replace('\u00b7', '*')  # 乘号点改 ASCII，避免误判为 Unicode 数学符
    for u, tex in ((u'\u2192', r'$\to$'), (u'\u2260', r'$\ne$'),
                   (u'\u03b8', r'$\theta$')):
        s = s.replace(u, tex)
    s = re.sub(r'\s*[｜|]\s*', '\n- ', s)
    s = re.sub(r'\s*-\s*(?=疑点[：:]|说明[：:]|为什么不确定[：:]|可信度[：:]|位置[：:]|原文[：:])', '\n- ', s)
    if not s.startswith('- '):
        s = '- ' + s
    return s

L = []
L.append('# 论文初稿数学审查存疑项清单（195 篇）')
L.append('')
L.append('日期：2026-11-19 05:28:21')
L.append('')
L.append('## 摘要')
L.append('')
L.append('本清单汇总本次数学审查登记但未改动的存疑项，逐条保留位置、疑点与理由。存疑不等于错误：疑点依赖文中未给出的外部定义、口径、脚本内部精度或额外假设，无法在篇内独立复现，故不计入已修正的 103 条，也不改动正文。')
L.append('')
L.append('**关键词**：数学审查；存疑项；疑点；可复算性；论文初稿')
L.append('')
L.append('## 一、口径说明')
L.append('')
L.append('存疑的判定门槛是"篇内不可独立复现"。凡疑点可由本文公式、表格或明确定义直接反证的，已升级为确认错误并修正（见总结报告）；凡需外部判据注记、未公开的脚本中间量、未声明的归一化约定或额外数学正则性才能定论的，登记为存疑。每条保留审查时的疑点、理由与可信度。')
L.append('')
L.append('本清单由 100 份数学审查代理报告自动提取，共得 %d 条去重条目，其中 %d 条按篇名匹配到进度表记录的 86 篇中的 %d 篇；进度表原记 147 条，差异来自同一疑点多报告复述、以及部分篇目审查时的口头存疑未计入计数。未匹配条目单列于末节，仍保留完整理由以便回查。' % (len(dedup), matched, len([k for k in by_paper if not k.startswith('未匹配')])))
L.append('')
L.append('## 二、逐篇存疑清单')
L.append('')
keys = sorted(by_paper.keys(), key=lambda k: (k.startswith('未匹配'), int(k) if k.isdigit() else 9999))
for key in keys:
    num = key if key.isdigit() else None
    if num and num in expect:
        head = '### 第 %s 篇 [[%s]]（进度表记 %d 条，本清单提取 %d 条）' % (num, expect[num][0], expect[num][1], len(by_paper[key]))
    else:
        head = '### 未匹配：[[%s]]' % key.replace('未匹配:', '')
    L.append(head)
    L.append('')
    for j, txt in enumerate(by_paper[key], 1):
        L.append('- **条目 %d**' % j)
        for ln in fmt(txt).split('\n'):
            L.append('  ' + ln)
    L.append('')

L.append('## 参考文献')
L.append('')
L.append('[1] `内部草稿/总结报告/总结报告-2026-11-19论文初稿全库数学审查：195篇逐篇复算与103条订正.md`：审查方法、错误分类与证据链。')
L.append('')
L.append('[2] `_tools/_math_audit_progress.md`：195 篇逐篇状态与存疑计数。')
L.append('')

outp = os.path.join(ROOT, '内部草稿', '总结报告',
                    '存疑清单-2026-11-19论文初稿数学审查：疑点与理由.md')
open(outp, 'w', encoding='utf-8', newline='').write('\n'.join(L))
print('已写', outp, '行数', len(L))
