# -*- coding: utf-8 -*-
"""核实台账中 49 条"错"的 old/anchor 是否在对应正文逐字存在。
输出核对清单供主代理逐条确认，不直接改文件。"""
import os, json, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = chr(10)
ledger = json.load(open(os.path.join(ROOT, '_tools', '_doubt_ledger.json'), encoding='utf-8'))
V = json.load(open(os.path.join(ROOT, '_tools', '_doubt_verdicts.json'), encoding='utf-8'))
by_key = {(it['paper'], it['item']): it for it in ledger}

def norm(s):
    return s.replace('\\\\', '\\').replace('\\"', '"')

rows = []
for k, v in V.items():
    p, i = map(int, k.strip('()').split(','))
    if v['verdict'] != '错':
        continue
    it = by_key.get((p, i))
    if not it:
        rows.append((p, i, 'NO_LEDGER', '', '', '')); continue
    m = re.search(r'\[\[([^\]]+)\]\]', it['ptitle'])
    fname = m.group(1) if m else it['ptitle']
    fp = os.path.join(ROOT, '论文初稿', fname + '.md')
    if not os.path.exists(fp):
        rows.append((p, i, 'NO_FILE', fname, '', '')); continue
    body = open(fp, encoding='utf-8', newline='').read()
    old = norm(v['old']); anchor = norm(v['anchor'])
    old_hit = old[:40] in body if old else None
    anc_hit = anchor in body if anchor else None
    status = 'OK' if (old_hit and anc_hit) else ('OLD_MISS' if not old_hit else 'ANCHOR_MISS')
    rows.append((p, i, status, fname[:26], 'Y' if old_hit else 'N', 'Y' if anc_hit else 'N'))

from collections import Counter
c = Counter(r[2] for r in rows)
print('错类条目', len(rows), dict(c))
for r in rows:
    if r[2] != 'OK':
        print('  ', r)
