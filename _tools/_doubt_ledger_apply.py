# -*- coding: utf-8 -*-
"""前置落盘（稳健版）：修正题头计数、删除三处瑕疵、每条加处置状态字段。幂等。"""
import os, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = chr(10)
SRC = os.path.join(ROOT, '内部草稿', '总结报告',
                   '存疑清单-2026-11-19论文初稿数学审查：疑点与理由.md')
s = open(SRC, encoding='utf-8', newline='').read()
lines = s.split(N)

# 幂等：先移除所有已插入的状态字段行
lines = [l for l in lines if l.strip() != '- 处置状态：待处置']

# 1) 题头计数（兼容两种）
s = N.join(lines)
s = s.replace('共 230 条，全部按篇名匹配到进度表 195 篇中的 117 篇',
              '共 217 条，全部按篇名匹配到进度表 195 篇中的 117 篇')
lines = s.split(N)

# 2) 识别条目块
ITEM_RE = re.compile(r'^- \*\*条目 (\d+)\*\*')
blocks = []
cur_paper = None; cur_start = None; cur_item = None
for i, line in enumerate(lines):
    m = re.match(r'### 第 (\d+) 篇', line)
    if m:
        if cur_start is not None: blocks.append((cur_start, i, cur_paper, cur_item))
        cur_paper = int(m.group(1)); cur_start = None; cur_item = None; continue
    if line.startswith('## ') or line.startswith('# '):
        if cur_start is not None: blocks.append((cur_start, i, cur_paper, cur_item))
        cur_start = None; cur_item = None; continue
    m = ITEM_RE.match(line)
    if m:
        if cur_start is not None: blocks.append((cur_start, i, cur_paper, cur_item))
        cur_start = i; cur_item = int(m.group(1))
if cur_start is not None: blocks.append((cur_start, len(lines), cur_paper, cur_item))

DROP = {(40, 2), (127, 6), (174, 1)}
present_drop = {(p, it) for (_, _, p, it) in blocks if (p, it) in DROP}
drop_idx = set()
insert_after = {}
for st, en, p, it in blocks:
    if (p, it) in present_drop:
        for k in range(st, en): drop_idx.add(k)
        continue
    field_idxs = [k for k in range(st, en) if lines[k].startswith('  - ')]
    if field_idxs:
        insert_after[max(field_idxs)] = (p, it)

final = []
for i, line in enumerate(lines):
    if i in drop_idx: continue
    final.append(line)
    if i in insert_after:
        final.append('  - 处置状态：待处置')

open(SRC, 'w', encoding='utf-8', newline='').write(N.join(final))
n_status = sum(1 for l in final if l.strip() == '- 处置状态：待处置')
print('条目块', len(blocks), '本轮删除', len(present_drop), '状态字段', n_status, '最终行数', len(final))
assert n_status == len(blocks) - len(present_drop), '状态字段数应为条目数减本轮删除数'
print('OK: 状态字段数与有效条目数一致')
