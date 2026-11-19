# -*- coding: utf-8 -*-
"""wiki 数学审查第7-10组：元相方程/元相海/关系层载体订正。正文零留痕。"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = chr(10)

def rep(rel, old, new):
    p = os.path.join(ROOT, rel)
    s = open(p, encoding='utf-8', newline='').read()
    if old not in s:
        if new in s: print('SKIP', rel, repr(old[:30])); return
        raise AssertionError((rel, 'not found', old[:60]))
    assert s.count(old) == 1, (rel, 'count', s.count(old))
    open(p,'w',encoding='utf-8',newline='').write(s.replace(old,new))
    print('OK', rel, repr(old[:30]))

def ensure_rec(fn, entries):
    p = os.path.join(ROOT, '修订记录', fn + '-修订记录.md')
    src = fn  # wiki 实名=文件名去.md
    if not os.path.exists(p):
        open(p,'w',encoding='utf-8',newline='').write(N.join([
            '# ' + fn + ' 修订记录', '', '> 来源：[[%s]]' % src, '', N.join(entries), '']))
        print('NEW rec', fn)
    else:
        s = open(p,encoding='utf-8',newline='').read()
        m = __import__('re').search(r'^> 来源：\[\[[^\]]+\]\]$', s, __import__('re').M)
        if not m: raise AssertionError(('no source', fn))
        for e in entries:
            if __import__('re').sub(r'\s','',e) in __import__('re').sub(r'\s','',s): continue
            s = s[:m.end()] + N + N + e + s[m.end():].lstrip(N)
        open(p,'w',encoding='utf-8',newline='').write(s)
        print('REC', fn)

# 1) 元相方程：符号约定自洽（基准理论总纲同错，属禁区不擅改；wiki 侧改为与自身解一致）
rep(r'wiki/元相方程.md',
    r'取 $\psi(t) = e^{i\theta(t)}$、$\dot\theta = \omega_P$，求导即得 $d\psi/dt = i\omega_P\psi$。',
    r'取 $\psi(t) = e^{i\theta(t)}$、$\dot\theta = -\omega_P$（顺时针旋转），求导即得 $d\psi/dt = -i\omega_P\psi$（与上文解 $\psi(t)=e^{-i\omega_P t}$ 一致）。')
ensure_rec('元相方程', [
 r'- **2026-11-19 数学审查订正：相位旋转符号自洽**（触发：wiki 全库数学审查，与本篇解对照）',
 r'    - 原写 $\psi=e^{i\theta}$、$\dot\theta=+\omega_P$ 给 $d\psi/dt=+i\omega_P\psi$，与本篇解 $\psi(t)=e^{-i\omega_Pt}$ 及方程 (I) 冲突；改为 $\dot\theta=-\omega_P$、$d\psi/dt=-i\omega_P\psi$。注：理论总纲基准 `理论总纲/元相方程.md` 第 25 行同错（写 $\dot\theta=+\omega_P$ 却给解 $e^{-i\omega_Pt}$），基准属禁区未擅改，需作者裁决后回源订正。',
])

# 2) 元相海：可数/不可数混用
rep(r'wiki/元相海.md',
    r'不可数指标集的无穷张量积为其数学理想化，公理体系有明文',
    r'可数无穷张量积（$k=1,2,\ldots$）为其数学理想化，公理体系有明文')
ensure_rec('元相海', [
 r'- **2026-11-19 数学审查订正：张量积指标集基数**（触发：wiki 全库数学审查，与公式对照）',
 r'    - 原写「不可数指标集的无穷张量积」与紧邻公式 $\bigotimes_{k=1}^{\infty}\mathcal H_k$（指标可数）及公理体系明文（第 42—45 行，可数）冲突；改为「可数无穷张量积」。',
])

# 3) 关系层载体：Z^{L-1} 符号定义
rep(r'wiki/关系层载体.md',
    r'离散化后分支的复维数为 $Z^{L-1}$，$Z$ 为环上格点数，$L$ 为环数。',
    r'离散化后分支的复维数为 $Z^{L-1}$，$Z$ 为每棱取值档数，$L$ 为棱数（源论文第 84 行：$L$ 条棱、棱差在 $Z$ 档取值，$L=4,Z=4$ 时每分支 $4^3=64$）。')
ensure_rec('关系层载体', [
 r'- **2026-11-19 数学审查订正：$Z^{L-1}$ 符号定义**（触发：wiki 全库数学审查，溯源源论文）',
 r'    - 原写「$Z$ 为环上格点数、$L$ 为环数」与公式读数及源论文（第 84 行 $L$ 条棱、$Z$ 档取值，$L=4,Z=4$ 给 $4^3=64$）冲突；改为「$Z$ 每棱取值档数、$L$ 棱数」。',
])
print('==== DONE ====')
