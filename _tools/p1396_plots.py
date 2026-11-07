#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1396 号出图：解析第六轮运行日志，出两图落 验证脚本/。"""
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
LOG = os.path.join(HERE, '_p1396_run6.log')
DST = os.path.join(ROOT, '验证脚本')

blocks = {}
cur = None
with open(LOG, encoding='utf-8', errors='replace') as f:
    for line in f:
        mh = re.search(r'mu=([\d.]+) a=([\d.]+) Np=\d+ (\w+): M=([\d.e+-]+)', line)
        if mh:
            key = (mh.group(3), float(mh.group(1)), float(mh.group(2)))
            cur = {'M': float(mh.group(4)), 'rows': []}
            blocks[key] = cur
            continue
        if cur is None:
            continue
        mr = re.search(r'v0=([\d.]+) vk=([\d.]+) .*?E=([\d.e+-]+) P=([-\d.]+) d=([+\-.e\d]+)', line)
        if mr:
            cur['rows'].append({'v0': float(mr.group(1)), 'E': float(mr.group(3)),
                                'P': float(mr.group(4)), 'd': float(mr.group(5))})
            continue
        ma = re.search(r'alpha=([+\-.e\d]+) beta=([+\-.e\d]+) c0=([+\-.e\d]+)', line)
        if ma:
            cur['alpha'] = float(ma.group(1))
            cur['beta'] = float(ma.group(2))
            cur['c0'] = float(ma.group(3))

AS = (0.1, 0.05, 0.025, 0.0125)
COLORS = {0.1: '#1f77b4', 0.05: '#ff7f0e', 0.025: '#2ca02c', 0.0125: '#d62728'}
V_FIT = (0.1, 0.22, 0.36, 0.5, 0.62)

# ---- 图 1：d(P) 的 a 标度与塌缩（mu=1）----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
for a in AS:
    b = blocks[('I2', 1.0, a)]
    lab = None
    for row in b['rows']:
        fitted = row['v0'] in V_FIT
        ax1.loglog(max(row['P'] ** 2, 1e-2), max(row['d'], 1e-7),
                   'o' if fitted else 'x', color=COLORS[a], ms=5,
                   label=('a=%.4g' % a) if lab is None else None)
        lab = a
    a2 = [row['P'] ** 2 for row in b['rows'] if row['v0'] in V_FIT]
    da2 = [row['d'] / a ** 2 for row in b['rows'] if row['v0'] in V_FIT]
    ax2.loglog(a2, da2, 'o-', color=COLORS[a], ms=4, label='a=%.4g' % a)
ax1.set_xlabel('$P^2$（质量平方单位）')
ax1.set_ylabel('$d = E^2-P^2-M^2$')
ax1.set_title('色散残差 $d$ 随 $a$ 逐档下降（$\\mu=1$，圈=拟合集，叉=阈上诊断点）')
ax1.legend(fontsize=8)
ax1.grid(alpha=0.3, which='both')
ax2.set_xlabel('$P^2$（质量平方单位）')
ax2.set_ylabel('$d/a^2$')
ax2.set_title('$d/a^2$ 塌缩：$O(a^2)$ 标度直接验证')
ax2.legend(fontsize=8)
ax2.grid(alpha=0.3, which='both')
fig.tight_layout()
fig.savefig(os.path.join(DST, '图-p1396-色散残差a标度.png'), dpi=150)
plt.close(fig)

# ---- 图 2：系数外推 + 阈伪影 ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
x2 = [a ** 2 for a in AS]
for mu, mk in ((1.0, 'o'), (4.0, 's')):
    al = [blocks[('I2', mu, a)]['alpha'] for a in AS]
    be = [blocks[('I2', mu, a)]['beta'] for a in AS]
    ax1.loglog(x2, [max(abs(v), 1e-8) for v in al], mk + '-', color='#1f77b4',
               ms=5, label='$\\alpha$（$\\mu=%.0f$）' % mu)
    ax1.loglog(x2, [max(abs(v), 1e-8) for v in be], mk + '--', color='#ff7f0e',
               ms=5, label='$\\beta$（$\\mu=%.0f$）' % mu)
ax1.set_xlabel('$a^2$')
ax1.set_ylabel('$|\\alpha|,\\ |\\beta|$')
ax1.set_title('$\\alpha,\\ \\beta$ 随 $a^2$ 线性下降（斜率 4）：外推截距与零相容')
ax1.legend(fontsize=8)
ax1.grid(alpha=0.3, which='both')
for a in AS:
    b = blocks[('I2', 1.0, a)]
    v = [row['v0'] for row in b['rows']]
    d = [row['d'] for row in b['rows']]
    ax2.semilogy(v, [max(y, 1e-7) for y in d], 'o-', color=COLORS[a], ms=4,
                 label='a=%.4g' % a)
ax2.axvline(0.6366, color='gray', ls=':', lw=1)
ax2.text(0.645, 2e-5, '$2/\\pi$', fontsize=9, color='gray')
ax2.set_xlabel('$v_0$')
ax2.set_ylabel('$d$')
ax2.set_title('阈上超额（$v_0\\gtrsim0.65$）在细档显形，拟合集取阈下五点')
ax2.legend(fontsize=8)
ax2.grid(alpha=0.3, which='both')
fig.tight_layout()
fig.savefig(os.path.join(DST, '图-p1396-系数外推与阈伪影.png'), dpi=150)
plt.close(fig)
print('两图已出：%s；解析到 %d 个数据块' % (DST, len(blocks)))
