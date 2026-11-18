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

S129 = r'论文初稿/环上的两通道：恒定力写不下标量账、Bloch振荡与路径有序只住相位.md'
S130 = r'论文初稿/电磁场总论：元相子几何视角的完整图景.md'
S131 = r'论文初稿/电磁场的元相子几何：麦克斯韦方程组的双重几何来源.md'

# ==================== 正文 ====================
rep(S129,
    r'未饱和档 $0.389$ 对 $4J/F=0.391$（$J=0.5$、$F=0.02$，差 $0.4\%$）',
    r'未饱和档 $0.389$ 对 $4J/F=100$（折合 $100/N=0.391$ 圈，$N=256$；$J=0.5$、$F=0.02$，差 $0.4\%$）')

rep(S130,
    r'm\ddot x_\nu = 2\pi w\, F_{\mu\nu}\dot x^\mu',
    r'm\ddot x_\nu = 2\pi w\, F_{\nu\mu}\dot x^\mu')

rep(S131,
    r'm\ddot x_\nu = 2\pi w\,F_{\mu\nu}\dot x^\mu,',
    r'm\ddot x_\nu = 2\pi w\,F_{\nu\mu}\dot x^\mu,')

rep(S131,
    r'一般规范下电场还包含 $-\nabla A_0$ 项',
    r'一般规范下电场还包含 $+\nabla A_0$ 项')
print('---- 正文完成 ----')

# ==================== 修订记录 ====================
append_rec(r'修订记录/环上的两通道：恒定力写不下标量账、Bloch振荡与路径有序只住相位-修订记录.md',
    [r'环上的两通道：恒定力写不下标量账、Bloch振荡与路径有序只住相位', r'论文初稿/环上的两通道：恒定力写不下标量账、Bloch振荡与路径有序只住相位'],
    N.join([
    r'- **2026-11-19 数学审查订正：Bloch 幅度单位错置**（触发：全库逐篇数学审查，按 $J=0.5,F=0.02$ 复算）',
    r'    - §4.3 判据 T7 原写「未饱和档 $0.389$ 对 $4J/F=0.391$」：代入 $J=0.5,F=0.02$ 得 $4J/F=100$，而 $0.391=100/N$ 是以绕环圈数计的值（$N=256$，脚本 pred 除以 $N$）。原文把圈数读数标成格点单位符号 $4J/F$，与 §4.1 同量 $4J/F=20$（格点单位，不除 $N$）口径冲突。就地更正为 $4J/F=100$ 并注明折合 $0.391$ 圈',
    r'']))

append_rec(r'修订记录/电磁场总论：元相子几何视角的完整图景-修订记录.md',
    [r'电磁场总论：元相子几何视角的完整图景', r'论文初稿/电磁场总论：元相子几何视角的完整图景'],
    N.join([
    r'- **2026-11-19 数学审查订正：洛伦兹力方程指标顺序**（触发：全库逐篇数学审查，按本文第 98/104 行 $F_{a0}=\partial_aA_0-\partial_0A_a$ 约定从作用量变分）',
    r'    - §8.1 第三步原写 $m\ddot x_\nu=2\pi w F_{\mu\nu}\dot x^\mu$，自由指标落在 $F$ 的第二指标；按本文约定 $F_{i0}=E_i,\ F_{ij}=\epsilon_{ijk}B_k$，从 $L=\frac m2\dot x^2+qA_\mu\dot x^\mu$ 变分得 $m\ddot x_i=q[F_{i0}+F_{ij}v^j]=q[E+(\mathbf v\times\mathbf B)]_i$，即自由指标须在第一位。原式给 $-q[E+\mathbf v\times\mathbf B]$，与同段「磁场分量就是 $q\mathbf v\times\mathbf B$」反号。就地改为 $F_{\nu\mu}$',
    r'']))

append_rec(r'修订记录/电磁场的元相子几何：麦克斯韦方程组的双重几何来源-修订记录.md',
    [r'电磁场的元相子几何：麦克斯韦方程组的双重几何来源', r'论文初稿/电磁场的元相子几何：麦克斯韦方程组的双重几何来源'],
    N.join([
    r'- **2026-11-19 数学审查订正：洛伦兹力指标顺序与电场 $A_0$ 项符号**（触发：全库逐篇数学审查，按本文第 42 行 $E_a=F_{a0}$ 约定复算）',
    r'    - §7 第三步原写 $m\ddot x_\nu=2\pi w F_{\mu\nu}\dot x^\mu$，自由指标落在第二指标致整体反号（给 $-q[E+\mathbf v\times\mathbf B]$），与同段「就是 $q\mathbf v\times\mathbf B$」矛盾；按本文 $F_{i0}=E_i$ 约定应为 $F_{\nu\mu}$。就地更正',
    r'    - §3 原写「一般规范下电场还包含 $-\nabla A_0$ 项」，与第 42 行 $E_a=\partial_aA_0-\partial_0A_a$ 即 $\mathbf E=+\nabla A_0-\partial_t\mathbf A$ 冲突：一般规范额外项为 $+\nabla A_0$（负号来自 $A_0=-\varphi$ 的代入，非 $A_0$ 本身）。就地更正符号',
    r'']))

print('==== ALL DONE ====')
