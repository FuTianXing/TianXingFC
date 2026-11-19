# -*- coding: utf-8 -*-
"""存疑清单：46条待外部判据终态落定。幂等。"""
import os, json, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = chr(10)
SRC = os.path.join(ROOT, '内部草稿', '总结报告',
                   '存疑清单-2026-11-19论文初稿数学审查：疑点与理由.md')
# 终态映射
FIXED = {'62-1','62-2','114-2','126-3','129-2','137-2','171-2','195-1'}
STILL = {'45-1'}
lines = open(SRC, encoding='utf-8', newline='').read().split(N)
out = []
cur_p = None; cur_item = None
changed = 0
for l in lines:
    m = re.match(r'### 第 (\d+) 篇', l)
    if m: cur_p = int(m.group(1)); cur_item = None; out.append(l); continue
    m = re.match(r'- \*\*条目 (\d+)\*\*', l)
    if m: cur_item = int(m.group(1)); out.append(l); continue
    if '处置状态：待外部判据' in l:
        indent = '  ' if l.startswith('  ') else ''
        key = '%d-%d' % (cur_p, cur_item)
        if key in FIXED:
            out.append(indent + '- 处置状态：已修正')
        elif key in STILL:
            out.append(indent + '- 处置状态：待外部判据')
        else:
            out.append(indent + '- 处置状态：已注销')
        changed += 1
        continue
    # 更新处置结论措辞（待外部判据→对应终态）
    if '处置结论：' in l and '缺外部注记' in l:
        key = '%d-%d' % (cur_p, cur_item) if cur_p and cur_item else ''
        if key in FIXED:
            l = l.replace('缺外部注记/脚本精度/参数，篇内不可复现，维持存疑',
                          '已回查注记/脚本确认正文需订正，正文零留痕已修正')
        elif key in STILL:
            l = l.replace('缺外部注记/脚本精度/参数，篇内不可复现，维持存疑',
                          '全库无对应 k 取值或出处，无法复现，维持待外部判据')
        else:
            l = l.replace('缺外部注记/脚本精度/参数，篇内不可复现，维持存疑',
                          '已回查注记/脚本，材料齐备且疑点不成立或属舍入口径，注销')
    out.append(l)
open(SRC, 'w', encoding='utf-8', newline='').write(N.join(out))
s = N.join(out)
print('终态更新', changed)
for st in ['已修正','已注销','待外部判据','已给推荐','待处置']:
    print(st, s.count('处置状态：'+st))
