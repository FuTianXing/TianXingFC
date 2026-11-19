# -*- coding: utf-8 -*-
"""存疑清单：67条裁决项状态由'已给推荐'改为'已修正'（推荐已落地）。幂等。"""
import os, json, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = chr(10)
SRC = os.path.join(ROOT, '内部草稿', '总结报告',
                   '存疑清单-2026-11-19论文初稿数学审查：疑点与理由.md')
lines = open(SRC, encoding='utf-8', newline='').read().split(N)
out = []
changed = 0
for l in lines:
    if '处置状态：已给推荐' in l:
        indent = '  ' if l.startswith('  ') else ''
        out.append(indent + '- 处置状态：已修正')
        changed += 1
        continue
    if '处置结论：' in l and '涉及口径/框架前提，已给最优推荐' in l:
        # 更新结论为已采纳
        l = l.replace('已给最优推荐（见裁决推荐文档），未改正文',
                      '最优推荐已采纳落地（正文零留痕，依据外置修订记录，见裁决推荐优化版）')
    out.append(l)
open(SRC, 'w', encoding='utf-8', newline='').write(N.join(out))
s = N.join(out)
print('状态更新', changed)
for st in ['已修正', '已注销', '待外部判据', '已给推荐', '待处置']:
    print(st, s.count('处置状态：' + st))
