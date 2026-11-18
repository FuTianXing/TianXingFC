# -*- coding: utf-8 -*-
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = chr(10)

def rep(rel, old, new):
    p = os.path.join(ROOT, rel)
    s = open(p, encoding='utf-8', newline='').read()
    if old not in s:
        if new in s:
            print('SKIP(already)', rel.split('/')[-1][:20], repr(old[:26])); return
        raise AssertionError((rel, 'old not found', old[:60]))
    n = s.count(old)
    if n != 1:
        print('WARN count=%d' % n, rel.split('/')[-1][:20], repr(old[:26]))
    s = s.replace(old, new)
    open(p, 'w', encoding='utf-8', newline='').write(s)
    print('OK', rel.split('/')[-1][:20], repr(old[:26]))

def append_rec(rel, srcs, entry):
    p = os.path.join(ROOT, rel)
    s = open(p, encoding='utf-8', newline='').read()
    for src in srcs:
        anchor = r'> 来源：[[' + src + r']]' + N + N
        if anchor in s:
            if entry.split(N)[0] in s:
                print('SKIP(rec already)', rel.split('/')[-1][:20]); return
            s = s.replace(anchor, anchor + entry, 1)
            open(p, 'w', encoding='utf-8', newline='').write(s)
            print('REC', rel.split('/')[-1][:20]); return
    raise AssertionError(('anchor missing', rel))

def newfile(rel, content):
    p = os.path.join(ROOT, rel)
    if os.path.exists(p):
        if open(p, encoding='utf-8', newline='').read() == content:
            print('SKIP(exists)', rel.split('/')[-1][:20]); return
        raise AssertionError(('content differs', rel))
    open(p, 'w', encoding='utf-8', newline='').write(content)
    print('NEW', rel.split('/')[-1][:20])

def add_pointer(rel, recname):
    p = os.path.join(ROOT, rel)
    s = open(p, encoding='utf-8', newline='').read()
    line = '> 修订记录：[[%s]]' % recname
    if line in s:
        print('SKIP(pointer)', rel.split('/')[-1][:20]); return
    lines = s.split(N)
    for i, l in enumerate(lines):
        if l.startswith('# '):
            lines[i+1:i+1] = ['', line]; break
    else:
        raise AssertionError(('no title', rel))
    open(p, 'w', encoding='utf-8', newline='').write(N.join(lines))
    print('PTR', rel.split('/')[-1][:20])

S31 = r'论文初稿/光响应侧前提的定理化与刚体旋转写入方案：从载体正交到零泄漏的完整闭环.md'
S36 = r'论文初稿/入口份额的机制链：Kibble 四环、三判句与超校准输运缺口.md'
S37 = r'论文初稿/关于天行力学的一份理论纲领.md'

# ==================== 正文 ====================
rep(S31, r'\tfrac12(\Omega_j\times\Omega_i)_z', r'-\tfrac12(\Omega_j\times\Omega_i)_z')

rep(S36,
    r'$M_{\rm vis}/(m_p/2)$ 与 $M_{\rm nuc}/m_p$ 偏差均 $0.18\%$',
    r'$M_{\rm vis}/(m_p/2)$ 偏差约 $0.18\%$、$M_{\rm nuc}/m_p$ 偏差约 $0.003\%$（两比值相差约 $0.18\%$）')

rep(S37,
    r'当净值累积跨过约±1.39的临界阈值（tanh函数饱和区间的自然拐点，由tanh本身的数学性质所内禀规定）时，系统命运发生不可逆的结构性跃迁：+1为兴，-1为衰，0为混沌未决。',
    r'tanh函数的唯一拐点在净值$=0$处（$f\'\'(0)=0$）；$±1.39$并非其内禀拐点，只是人为选取的饱和阈值（$\tanh 1.39\approx0.883$，无特殊数学意义）。当净值累积跨过这一人为阈值时，系统命运发生不可逆的结构性跃迁：+1为兴，-1为衰，0为混沌未决。')
print('---- 正文完成 ----')

# ==================== 修订记录 ====================
append_rec(r'修订记录/光响应侧前提的定理化与刚体旋转写入方案：从载体正交到零泄漏的完整闭环-修订记录.md',
    [r'光响应侧前提的定理化与刚体旋转写入方案：从载体正交到零泄漏的完整闭环', r'论文初稿/光响应侧前提的定理化与刚体旋转写入方案：从载体正交到零泄漏的完整闭环'],
    N.join([
    r'  - **2026-11-19 数学审查订正：BCH 交叉项符号**（触发：全库逐篇数学审查，按 $A_{ij}=\omega_z(R_jR_i^{-1})$ 展开 BCH）',
    r'    - §4.1 原写二阶 BCH 交叉 $+\tfrac12(\Omega_j\times\Omega_i)_z$，符号反了：取 $X=[\Omega_j]_\times,\ Y=-[\Omega_i]_\times$，BCH 给 $\frac12[X,Y]=-\frac12[\Omega_j\times\Omega_i]_\times$，故交叉项为 $-\tfrac12(\Omega_j\times\Omega_i)_z$。数值复核（$\Omega_i=(0.10,0.07,0),\ \Omega_j=(-0.05,0.13,0)$）：矩阵对数 $w_z=+0.008247$，对应负号式 $+0.008250$，原式 $-0.008250$ 反号',
    r'    - 就地更正符号；$O(\theta^2)$ 非差分残留与二阶 Berry 相位结论不变',
    r'']))

append_rec(r'修订记录/入口份额的机制链：Kibble 四环、三判句与超校准输运缺口-修订记录.md',
    [r'入口份额的机制链：Kibble 四环、三判句与超校准输运缺口', r'论文初稿/入口份额的机制链：Kibble 四环、三判句与超校准输运缺口'],
    N.join([
    r'  - **2026-11-19 数学审查订正：核子档偏差口径**（触发：全库逐篇数学审查，按 $fM=$ 常数与登记值复算）',
    r'    - 第 52 行原写「$M_{\rm vis}/(m_p/2)$ 与 $M_{\rm nuc}/m_p$ 偏差均 $0.18\%$」，按 $M_i/m_e=f_e/f_i$ 复算得 $M_{\rm vis}/(m_p/2)=1.001765$（偏差 $+0.18\%$，原对）、$M_{\rm nuc}/m_p=0.999972$（偏差仅 $-0.003\%$）；$0.18\%$ 实为两比值彼此之差，非各自偏差。就地分开写明各自偏差与差值',
    r'']))

newfile(r'修订记录/关于天行力学的一份理论纲领-修订记录.md',
    N.join([
    r'# 关于天行力学的一份理论纲领 修订记录',
    r'',
    r'> 来源：[[关于天行力学的一份理论纲领]]',
    r'',
    r'- **2026-11-19 数学审查订正：tanh 拐点误判**（触发：全库逐篇数学审查，求 $f\prime\prime(x)$ 零点）',
    r'    - 第 45 行原写「±1.39 是 tanh 饱和区间的自然拐点、由 tanh 本身数学性质内禀规定」，与函数性质不符：$f\prime(x)=\mathrm{sech}^2x$，$f\prime\prime(x)=-2\mathrm{sech}^2x\tanh x$，唯一零点在 $x=0$，且 $\tanh 1.39\approx0.883$ 无特殊数学意义；±1.39 只能是人为选取的饱和阈值（如 $\tanh x\ge0.88$ 给 $x\approx1.38$），无唯一性',
    r'    - 就地改写为「tanh 唯一拐点在净值 0；±1.39 为人为饱和阈值」，保留跃迁机制叙述与全部后续推演',
    r'']))

add_pointer(S37, '关于天行力学的一份理论纲领-修订记录')
print('==== ALL DONE ====')
