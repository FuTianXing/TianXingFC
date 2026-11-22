# -*- coding: utf-8 -*-
"""第 1952 号：壁张力偏差口径归属核对。

P1 小刚度三档（K = 0.001、0.005、0.02）连续式对一维精确极小的偏差为
   +0.055%、+0.279%、+1.235%（容差 0.02 个百分点）。
P2 偏差全为正且随 K 单调增；K = 0.02 档的 1.235% 是「一维连续式」读数，
   与第 286 条二维五档实测的 1.22% 分属不同对象。
P3 正稿同时保留两组读数并分注对象（二维五档 ≤1.22%、一维 0.055% 至 1.24%）。
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from largeK_wall_closed_form import sigma_1d, sigma_cont

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

KS = (0.001, 0.005, 0.02)
rows = []
for K in KS:
    s1 = sigma_1d(K)[0]
    sc = sigma_cont(K)
    rows.append((K, 100.0 * (sc - s1) / s1))

P1 = (abs(rows[0][1] - 0.055) < 0.02 and abs(rows[1][1] - 0.279) < 0.02
      and abs(rows[2][1] - 1.235) < 0.02)
P2 = all(d > 0 for _, d in rows) and rows[0][1] < rows[1][1] < rows[2][1]

txt_path = os.path.join(HERE, '..', '论文初稿',
                        '台阶面的拓扑：三维元相子缺陷的结构、保护与写入节拍.md')
txt = open(txt_path, encoding='utf-8').read()
P3 = ('二维五档偏差' in txt and '1.22' in txt and '0.055' in txt and '1.24' in txt)

print('K      dev_cont(%%)')
for K, d in rows:
    print('%.3f  %+.4f' % (K, d))
print('P1', P1, 'P2', P2, 'text-check', P3)
print('一维 K=0.02 读数 %.4f%%；二维五档 1.22%%；两值差 %.3f 个百分点'
      % (rows[2][1], rows[2][1] - 1.22))

fig, ax = plt.subplots(figsize=(6.2, 4.2))
ax.semilogx([r[0] for r in rows], [r[1] for r in rows], 'o-', color='#1f4e79',
            label='连续式对一维精确（本判据）')
ax.axhline(1.22, color='#c00000', ls='--', lw=1.2, label='二维五档实测 1.22%')
ax.axhline(1.235, color='#7f7f7f', ls=':', lw=1.0, label='一维 K=0.02 1.235%')
ax.set_xlabel('K')
ax.set_ylabel('偏差 / %')
ax.set_title('壁张力偏差口径归属：一维连续式与二维五档')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
out = os.path.join(HERE, '..', 'images', 'p1952_wall_dev_attribution.png')
fig.savefig(out, dpi=160)
print('fig', os.path.normpath(out))
