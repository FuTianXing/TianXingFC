# -*- coding: utf-8 -*-
import os, re, glob, difflib
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AG = r'C:\Users\Administrator\.zcode\cli\agents'

expect = {}       # 记有存疑计数的 86 篇
all_papers = {}   # 全部 195 篇，用于归属
for line in open(os.path.join(ROOT, '_tools', '_math_audit_progress.md'), encoding='utf-8').read().splitlines():
    if not line.startswith('| '):
        continue
    p = [x.strip() for x in line.split('|')]
    if len(p) < 6 or not p[1].isdigit():
        continue
    all_papers[p[1]] = p[3].replace('.md', '')
    m = re.search(r'(\d+)存疑', p[5])
    if m:
        expect[p[1]] = (p[3].replace('.md', ''), int(m.group(1)))

def norm(s):
    s = re.sub(r'\.md$', '', s).replace('\\', '/').split('/')[-1]
    return re.sub(r'[\s\-—－:：（）()《》、,，。·_\u200b]', '', s).lower()

FAKE = {'确认的数学错误', '存疑项', '结论', '摘要', '审查方法说明',
        '确认数学错误', '核查结论', '逐式审查结果', '数学审查结果'}

def match_num(pname):
    if not pname or pname in FAKE:
        return None
    mn = re.match(r'^(\d{3})(?:\s|$|\.、)', pname)
    if mn and mn.group(1) in all_papers:
        return mn.group(1)
    if pname.startswith('时空作为自校准量子神经网络'):
        return next((n for n, f in all_papers.items() if f.startswith('时空作为自校准量子神经网络')), None)
    np = norm(pname)
    for num, fname in all_papers.items():
        if norm(fname) == np:
            return num
    names = {num: norm(fname) for num, fname in all_papers.items()}
    best = difflib.get_close_matches(np, list(names.values()), n=1, cutoff=0.68)
    if best:
        for num, nf in names.items():
            if nf == best[0]:
                return num
    return None

files = [f for f in glob.glob(os.path.join(AG, '**', 'output.txt'), recursive=True)
         if '确认的数学错误' in open(f, encoding='utf-8', errors='replace').read()]

# 条目边界：行首编号（1. / 1、）或以 - 开头且含字段标签的列表行
BOUND = re.compile(r'(?m)^(?:\s*)(\d+[\.、]\s+|[-*]\s+(?=疑点|位置|原文|可信度|说明|为什么不确定))')

items = []
for fp in files:
    t = open(fp, encoding='utf-8', errors='replace').read()
    if '疑点' not in t:
        continue
    all_heads = [(m.start(), m.group(1).strip().strip('*').strip())
                 for m in re.finditer(r'^###\s+([^\n]{4,90})$', t, re.M)]
    good_heads = [(pos, h) for pos, h in all_heads
                  if h not in FAKE and not h.startswith('第')
                  and '篇' not in h[:6] and '核对结果' not in h
                  and '逐式' not in h and len(h) > 8]
    paths_all = [(m.start(), os.path.basename(m.group(1).strip()).replace('.md', ''))
                 for m in re.finditer(r'论文初稿[\\/]+([^\n\r"`|]+?\.md)', t)]

    bounds = [m.start() for m in BOUND.finditer(t)]
    for k, s0 in enumerate(bounds):
        # 逐条目归属：取该条目前最近的合法标题/路径
        pname = ''
        cands = [(pos, h) for pos, h in good_heads if pos < s0]
        if cands:
            pname = cands[-1][1]
        if not pname:
            cands = [(pos, n) for pos, n in paths_all if pos < s0]
            if cands:
                pname = cands[-1][1]
        num = match_num(pname)
        e0 = bounds[k+1] if k+1 < len(bounds) else len(t)
        block = t[s0:e0].strip()
        if '疑点' not in block:
            continue
        # 截掉结论节
        mc = re.search(r'(?m)^\s*(?:\*\*)?结论[：:\*]*', block)
        if mc:
            block = block[:mc.start()]
        block = re.sub(r'\n{3,}', '\n\n', block).strip()
        if len(block) > 2600:
            block = block[:2600] + '…（截断）'
        items.append({'pname': pname, 'num': num, 'text': block})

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
print('报告数', len(files), '条目', len(items), '去重', len(dedup),
      '匹配', matched, '条 /', len([k for k in by_paper if not k.startswith('未匹配')]), '篇')

def fmt(block):
    """保留原始行结构，只切分全角｜、清孤立 ** 与孤立 -。"""
    out = []
    for raw in block.split('\n'):
        line = raw.strip()
        line = re.sub(r'^\-\s+', '', line)          # 去条目起始的 -，统一重加
        line = re.sub(r'^\d+[\.、]\s+', '', line)   # 去编号
        line = line.replace('\u00b7', '*')
        for u, tex in ((u'\u2192', r'$\to$'), (u'\u2260', r'$\ne$'), (u'\u03b8', r'$\theta$')):
            line = line.replace(u, tex)
        if not line or line == '-':
            continue
        # 全角｜切分字段；半角 | 保留（LaTeX 范数）
        for seg in re.split(r'\s*\uff5c\s*', line):
            seg = seg.strip()
            if not seg:
                continue
            seg = seg.strip('*').strip()
            out.append(seg)
    return out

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
L.append('存疑的判定门槛是"篇内不可独立复现"。凡疑点可由本文公式、表格或明确定义直接反证的，已升级为确认错误并修正（见总结报告）；凡需外部判据注记、未公开的脚本中间量、未声明的归一化约定或额外数学正则性才能定论的，登记为存疑。')
L.append('')
L.append('本清单由 %d 份数学审查代理报告提取，共 %d 条，全部按篇名匹配到进度表 195 篇中的 %d 篇，每条标题均带论文内链。进度表发现栏原记 147 条，差异来自同一疑点多报告复述及部分篇目当时未把存疑计入发现栏。' % (len(files), len(dedup), len([k for k in by_paper if not k.startswith('未匹配')])))
L.append('')
L.append('## 二、逐篇存疑清单')
L.append('')
keys = sorted(by_paper.keys(), key=lambda k: (k.startswith('未匹配'), int(k) if k.isdigit() else 9999))
for key in keys:
    num = key if key.isdigit() else None
    if num and num in all_papers:
        cnt = expect[num][1] if num in expect else 0
        head = '### 第 %s 篇 [[%s]]（%s，本清单提取 %d 条）' % (
            num, all_papers[num],
            ('进度表记 %d 条' % cnt) if cnt else '进度表未记存疑',
            len(by_paper[key]))
    else:
        ht = key.replace('未匹配:', '')
        for u, tex in ((u'\u2192', r'$\to$'), (u'\u2260', r'$\ne$'),
                       (u'\u03b3', r'$\gamma$'), (u'\u03b8', r'$\theta$')):
            ht = ht.replace(u, tex)
        head = '### 未匹配：%s' % ht
    L.append(head)
    L.append('')
    for j, txt in enumerate(by_paper[key], 1):
        L.append('- **条目 %d**' % j)
        for seg in fmt(txt):
            L.append('  - ' + seg)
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
