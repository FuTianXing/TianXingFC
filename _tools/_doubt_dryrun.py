# -*- coding: utf-8 -*-
"""dry-run：检查台账48条错的完整 old 串是否都在正文逐字存在。不改文件。"""
import os, json, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ledger = json.load(open(os.path.join(ROOT, '_tools', '_doubt_ledger.json'), encoding='utf-8'))
V = json.load(open(os.path.join(ROOT, '_tools', '_doubt_verdicts.json'), encoding='utf-8'))
by_key = {(it['paper'], it['item']): it for it in ledger}

miss = []
ok = 0
for k, v in V.items():
    if v['verdict'] != '错': continue
    p, i = map(int, k.strip('()').split(','))
    it = by_key[(p, i)]
    m = re.search(r'\[\[([^\]]+)\]\]', it['ptitle'])
    fname = m.group(1) if m else it['ptitle']
    fp = os.path.join(ROOT, '论文初稿', fname + '.md')
    body = open(fp, encoding='utf-8', newline='').read()
    old = v['old']
    # 去掉可能的首尾空白
    if old in body:
        ok += 1
    else:
        miss.append((p, i, old[:60]))

print('完整 old 命中', ok, '缺失', len(miss))
for p, i, o in miss:
    print('  %d-%d  %s' % (p, i, o))
