# -*- coding: utf-8 -*-
"""wiki 数学审查第2组：sine-Gordon 词条 kink 质量幂次订正。正文零留痕。"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = chr(10)

def rep(rel, old, new):
    p = os.path.join(ROOT, rel)
    s = open(p, encoding='utf-8', newline='').read()
    if old not in s:
        if new in s:
            print('SKIP', rel, repr(old[:30])); return
        raise AssertionError((rel, 'not found', old[:60]))
    assert s.count(old) == 1, (rel, 'count', s.count(old))
    open(p, 'w', encoding='utf-8', newline='').write(s.replace(old, new))
    print('OK', rel, repr(old[:30]))

def newfile(rel, content):
    p = os.path.join(ROOT, rel)
    if os.path.exists(p):
        print('SKIP exists', rel); return
    open(p, 'w', encoding='utf-8', newline='').write(content)
    print('NEW', rel)

W = r'wiki/sine-Gordon方程.md'
# 正文公式：8m^3/λ → 8m（数值积分复算：m=0.5→4、m=2→16，均 8m）
rep(W,
    r'kink 的静止能量为 $M_K=8m^3/\lambda$，取 $m=\lambda=1$ 时正是 8。',
    r'kink 的静止能量为 $M_K=8m$（自然单位 $\hbar=c=1$，恢复量纲 $M_K=8\hbar\omega_0/c^2$），取 $m=1$ 时为 8。')

# 元数据表修订记录活字段：更新口径句（wiki 无指针行）
rep(W,
    r'| 修订记录 | 方程、解族与可积性为数学标准结果；体系侧连续极限属主张级（洞见第 12 条），格点实现与解复现判据级（第 951、964、1011 号） |',
    r'| 修订记录 | 2026-11-19 数学审查订正：kink 静止能量 $M_K=8m^3/\lambda$ 改为 $8m$（数值积分与第 1040 号注记双证，原幂次错；$m=1$ 恰为 8 掩盖了错误）；方程、解族与可积性为数学标准结果；体系侧连续极限属主张级（洞见第 12 条），格点实现与解复现判据级（第 951、964、1011 号） |')

# 修订记录档案（wiki 无指针行）
newfile(r'修订记录/sine-Gordon方程-修订记录.md', N.join([
    r'# sine-Gordon 方程 修订记录',
    r'',
    r'> 来源：[[sine-Gordon方程]]',
    r'',
    r'- **2026-11-19 数学审查订正：kink 静止能量幂次**（触发：wiki 全库数学审查，数值积分复算）',
    r'    - 原写 $M_K=8m^3/\lambda$：对 $M_K=\int[\tfrac12\varphi_x^2+m^2(1-\cos\varphi)]dx$ 取 kink $\varphi_K=4\arctan e^{mx}$ 数值积分，$m=0.5$ 给 $4.0=8m$（$8m^3=1$ 错）、$m=2$ 给 $16.0=8m$（$8m^3=64$ 错）；第 1040 号注记亦记 $M_K=8m$；$m=\lambda=1$ 时各写法都给 8 恰掩盖幂次错误。wiki 抄错非源错，已改为 $8m$ 并注明恢复量纲式。',
    r'',
]))
print('==== DONE ====')
