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

S167 = r'论文初稿/论粒子运动速度的几何机制：群速度、相位梯度与色散关系的元相子阐述.md'
S168 = r'论文初稿/论规范场论中非交换规范群SU(2)和SU(3)的几何根源-旧版.md'
S169 = r'论文初稿/论量子引力对立的消解.md'
S171 = r'论文初稿/识别式的弱场线性层机制来源：自旋 2 的自动投影与均匀标度的自动成立.md'

# ==================== 167：群速度系数 + 地球质量 ====================
rep(S167,
    r'$$v = \frac{dE}{dp} = \frac{1}{\hbar}\frac{d\omega}{dk}$$',
    r'$$v = \frac{dE}{dp} = \frac{d\omega}{dk}$$')

rep(S167,
    r'地球质量约 $10^{27}$ kg，对应核子数约 $10^{51}$ 量级',
    r'地球质量约 $6\times10^{24}$ kg，对应核子数约 $10^{51}$ 量级（$6\times10^{24}/1.67\times10^{-27}\approx3.6\times10^{51}$，2026-11-19 订正）')

# ==================== 168：无穷小联络变换非齐次项符号 ====================
rep(S168,
    r"A'_\mu(x) \approx A_\mu(x) + i\epsilon^a(x)[T^a, A_\mu(x)] - \partial_\mu\epsilon^a(x)T^a",
    r"A'_\mu(x) \approx A_\mu(x) + i\epsilon^a(x)[T^a, A_\mu(x)] + \partial_\mu\epsilon^a(x)T^a")

# ==================== 169：引力子自能表观发散度幂次 ====================
rep(S169,
    r'其表观发散度正比于截断标度的平方，且随着圈数增加发散幂次不断升高',
    r'其表观发散度正比于截断标度的四次方（按上式 $D=4-\frac32E_f-E_b+\sum(d_i-4)n_i$，自能图 $E_b=2$、纯引力三顶点 $d_i-4=1$、一圈两顶点给 $D=4$，即 $\Lambda^4$，2026-11-19 数学审查订正），且随着圈数增加发散幂次不断升高')

# ==================== 171：软引力子 Ward 条件张量秩 ====================
rep(S171,
    r'等价于要求 $\sum_i \eta_i\,p_i^\mu p_i^\nu = 0$，即各粒子的耦合强度相等',
    r'等价于要求 $\sum_i \eta_i\,p_i^\mu = 0$，即各粒子的耦合强度相等。原文 $p_i^\mu p_i^\nu$ 为秩 2，属自旋 3 条件；软引力子规范条件为秩 1 的四矢量条件（2026-11-19 数学审查订正）')
print('---- 正文完成 ----')

# ==================== 修订记录 ====================
append_rec(r'修订记录/论粒子运动速度的几何机制：群速度、相位梯度与色散关系的元相子阐述-修订记录.md',
    [r'论粒子运动速度的几何机制：群速度、相位梯度与色散关系的元相子阐述', r'论文初稿/论粒子运动速度的几何机制：群速度、相位梯度与色散关系的元相子阐述'],
    N.join([
    r'- **2026-11-19 数学审查订正：群速度系数与地球质量数量级**（触发：全库逐篇数学审查，量纲与核子数复算）',
    r'    - §三群速度式原写 $v=\frac{dE}{dp}=\frac{1}{\hbar}\frac{d\omega}{dk}$：由 $E=\hbar\omega$、$p=\hbar k$ 得 $\frac{dE}{dp}=\frac{d\omega}{dk}$，两个 $\hbar$ 相消；原式 $\frac{1}{\hbar}\frac{d\omega}{dk}$ 量纲为 $M^{-1}L^{-1}$ 非速度，且与本文 §七 $v(k)=d\omega/dk$ 冲突。就地删去 $1/\hbar$',
    r'    - §九原写地球质量 $10^{27}$ kg、核子数 $10^{51}$：$M_\oplus\approx6\times10^{24}$ kg，$N=M/m_N\approx3.6\times10^{51}$，与核子数声明相符；原式高估约 167 倍且同句自相矛盾。就地更正为 $6\times10^{24}$ kg',
    r'']))

newfile(r'修订记录/论规范场论中非交换规范群SU(2)和SU(3)的几何根源-旧版-修订记录.md',
    N.join([
    r'# 论规范场论中非交换规范群SU(2)和SU(3)的几何根源-旧版 修订记录',
    r'',
    r'> 来源：[[论规范场论中非交换规范群SU(2)和SU(3)的几何根源-旧版]]',
    r'',
    r'- **2026-11-19 数学审查订正：无穷小联络变换非齐次项符号**（触发：全库逐篇数学审查，按本文有限变换式展开复算）',
    r"    - §2.3 式 (74) 原写 $A\'_\mu\approx A_\mu+i\epsilon^a[T^a,A_\mu]-\partial_\mu\epsilon^aT^a$：由本文 §2.2 有限式 $A\'_\mu=gA_\mu g^{-1}+ig\partial_\mu g^{-1}$ 与 $g\approx1+i\epsilon^aT^a$ 展开，$ig\partial_\mu g^{-1}=+\partial_\mu\epsilon^aT^a$；Abelian 极限亦给 $A\'_\mu=A_\mu+\partial_\mu\alpha$。就地改负号为正号，有限式与协变导数自洽性不变",
    r'']))

add_pointer(S168, '论规范场论中非交换规范群SU(2)和SU(3)的几何根源-旧版-修订记录')

append_rec(r'修订记录/论量子引力对立的消解-修订记录.md',
    [r'论量子引力对立的消解', r'论文初稿/论量子引力对立的消解'],
    N.join([
    r'- **2026-11-19 数学审查订正：引力子自能表观发散度幂次**（触发：全库逐篇数学审查，按本文发散度公式复算）',
    r'    - §7 原写引力子自能图发散「正比于截断标度的平方」：按本文公式 $D=4-\frac32E_f-E_b+\sum(d_i-4)n_i$，自能 $E_b=2,E_f=0$，纯引力三顶点 $\kappa h(\partial h)^2$ 量纲 5 给 $d_i-4=1$，一圈两顶点 $n_i=2$，故 $D=4-2+2=4$，发散 $\propto\Lambda^4$；动量计数 $\int d^4k\,\frac{(\kappa k^2)^2}{(k^2)^2}\sim\Lambda^4$ 独立印证。就地改为四次方；不可重整化结论不变',
    r'']))

append_rec(r'修订记录/识别式的弱场线性层机制来源：自旋 2 的自动投影与均匀标度的自动成立-修订记录.md',
    [r'识别式的弱场线性层机制来源：自旋 2 的自动投影与均匀标度的自动成立', r'论文初稿/识别式的弱场线性层机制来源：自旋 2 的自动投影与均匀标度的自动成立'],
    N.join([
    r'- **2026-11-19 数学审查订正：软引力子 Ward 条件张量秩**（触发：全库逐篇数学审查，标准软定理复算）',
    r'    - §6.2 引 Weinberg 软引力子定理原写规范条件 $\sum_i\eta_i p_i^\mu p_i^\nu=0$：由 $\epsilon_{\mu\nu}\to\epsilon_{\mu\nu}+k_\mu\xi_\nu+k_\nu\xi_\mu$ 代入软振幅并取 $k\to0$，得 $\delta\mathcal M_{\rm soft}\propto2\xi_\nu\sum_i\eta_i p_i^\nu$，故规范不变性要求秩 1 条件 $\sum_i\eta_i p_i^\mu=0$；秩 2 是自旋 3 的形态，且耦合普适时一般不为零（非零角弹性散射反例）。就地改为秩 1；「耦合强度相等」结论不受影响',
    r'']))

print('==== ALL DONE ====')
