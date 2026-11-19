# -*- coding: utf-8 -*-
"""从存疑清单解析结构化处置台账，并清洗三处已知瑕疵。
台账字段：paper/ item/ line/ fields/ category(待定)/ status(待处置)/ verdict(待定)
"""
import os, re, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = chr(10)
SRC = os.path.join(ROOT, '内部草稿', '总结报告',
                   '存疑清单-2026-11-19论文初稿数学审查：疑点与理由.md')
OUT = os.path.join(ROOT, '_tools', '_doubt_ledger.json')

lines = open(SRC, encoding='utf-8', newline='').read().split(N)
ledger = []
cur_paper = None
cur_item = None
for i, line in enumerate(lines):
    m = re.match(r'### 第 (\d+) 篇 (.+)$', line)
    if m:
        cur_paper = (int(m.group(1)), m.group(2))
        cur_item = None
        continue
    m = re.match(r'- \*\*条目 (\d+)\*\*', line)
    if m and cur_paper:
        cur_item = {
            'paper': cur_paper[0], 'ptitle': cur_paper[1],
            'item': int(m.group(1)), 'line': i + 1,
            'fields': [], 'category': '', 'status': '待处置',
            'verdict': '', 'basis': '', 'file': '',
        }
        ledger.append(cur_item)
        continue
    if cur_item is not None and line.startswith('  - '):
        cur_item['fields'].append(line[4:].strip())

# 清洗三处瑕疵：按篇号+条号定位，须字段缺失或内容误留
DROP = {(40, 2): '空壳（仅可信度）',
        (127, 6): '空壳（仅可信度）',
        (174, 1): '实为已确认错误误留（数值0.618已修正）'}
kept = []
dropped = []
for it in ledger:
    key = (it['paper'], it['item'])
    if key in DROP:
        alltext = ' '.join(it['fields'])
        # 双重确认：确实是空壳或误留
        if key in {(40, 2), (127, 6)} and len(alltext) < 20:
            dropped.append((key, DROP[key], alltext)); continue
        if key == (174, 1) and ('存疑项' in alltext or '0.618' in alltext):
            dropped.append((key, DROP[key], alltext[:80])); continue
    kept.append(it)

json.dump(kept, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('解析条目', len(ledger), '清洗删除', len(dropped), '保留', len(kept))
for k, why, txt in dropped:
    print('  删除 篇%d 条%d：%s | %s' % (k[0], k[1], why, txt[:60]))
from collections import Counter
c = Counter(it['paper'] for it in kept)
print('覆盖篇数', len(c))
print('按篇条目数分布（前12）', c.most_common(12))
