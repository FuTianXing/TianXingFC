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

S22 = r'论文初稿/元相子几何动力学——束缚振荡修订整合版.md'
S29 = r'论文初稿/元相子螺旋阶梯几何体的数学特性与物理对应.md'
S30 = r'论文初稿/元相方程：从欧拉公式到连续与离散统一的螺旋动力学.md'

# ==================== 正文 ====================
rep(S22,
    r'\mathbf{v}_g = \nabla_\mathbf{k}\omega = \frac{l_P^2}{t_P^2}\frac{(\sin k_x l_P,\ \sin k_y l_P,\ \sin k_z l_P)}{\omega}',
    r'\mathbf{v}_g = \nabla_\mathbf{k}\omega = \frac{l_P}{t_P^2\,\omega}\big(\sin k_x l_P,\ \sin k_y l_P,\ \sin k_z l_P\big)')

rep(S22, r'能隙 $\sim\sqrt{\kappa_\phi}$', r'能隙 $\sim\sqrt{3\omega_P\kappa_\phi}$')

rep(S29, r'（八个特性定理）', r'（十一个特性定理）')

rep(S30,
    r'其中 $\theta(t)$ 是相位角，满足 $\dot{\theta}(t) = \omega_P$。',
    r'其中 $\theta(t)$ 是相位角，满足 $\dot{\theta}(t) = -\omega_P$（顺时针旋转，与 §3.2 解 $e^{-i\omega_P t}$ 一致；§3.3 满周积分中的 $\omega_P$ 取速率大小 $\lvert\dot\theta\rvert$）。')

rep(S30,
    r'\frac{d\psi}{dt} = i\omega_P \psi',
    r'\frac{d\psi}{dt} = -i\omega_P \psi')
print('---- 正文完成 ----')

# ==================== 修订记录 ====================
append_rec(r'修订记录/元相子几何动力学——束缚振荡修订整合版-修订记录.md',
    [r'元相子几何动力学——束缚振荡修订整合版', r'论文初稿/元相子几何动力学——束缚振荡修订整合版'],
    N.join([
    r'  - **2026-11-19 数学审查订正：群速度幂次与能隙量纲**（触发：全库逐篇数学审查，由色散关系求导与量纲核算）',
    r'    - 补充注释 05 第 4 点群速度式原写分子 $l_P^2/t_P^2$，由 $\omega^2=\frac{4}{t_P^2}\sum\sin^2(k_al_P/2)$ 求导应为 $\frac{l_P}{t_P^2\omega}\sin(k_al_P)$：原式量纲 $L^2/T$，且低能极限给 $|v_g|\to cl_P\ne c$，与同句「大小 $c$」矛盾；就地更正分子为 $l_P/(t_P^2\omega)$',
    r'    - 公理 4 与推论 3 共三处原写相位差能隙 $\sim\sqrt{\kappa_\phi}$，量纲 $T^{-1/2}$ 非频率；按本文哈密顿量二次化 $\omega_0^2=3\omega_P\kappa_\phi$，正确能隙为 $\sqrt{3\omega_P\kappa_\phi}$。就地更正三处（与介质中光传播论文口径一致）',
    r'']))

append_rec(r'修订记录/元相子螺旋阶梯几何体的数学特性与物理对应-修订记录.md',
    [r'元相子螺旋阶梯几何体的数学特性与物理对应', r'论文初稿/元相子螺旋阶梯几何体的数学特性与物理对应'],
    N.join([
    r'- **2026-11-19 数学审查订正：特性定理计数陈旧**（触发：全库逐篇数学审查，核对全文计数口径）',
    r'    - §1 引言原写「八个特性定理」，与摘要、§3 标题、§6.1 结论的「十一个特性定理」不符，修订记录第 13 行亦明载「十个改十一个」；就地更正为「十一个特性定理」，映射项数不变',
    r'']))

newfile(r'修订记录/元相方程：从欧拉公式到连续与离散统一的螺旋动力学-修订记录.md',
    N.join([
    r'# 元相方程：从欧拉公式到连续与离散统一的螺旋动力学 修订记录',
    r'',
    r'> 来源：[[元相方程：从欧拉公式到连续与离散统一的螺旋动力学]]',
    r'',
    r'- **2026-11-19 数学审查订正：旋转方向符号与方程 (I) 不相容**（触发：全库逐篇数学审查，由 $\psi=e^{i\theta}$、$\dot\theta=+\omega_P$ 逐式代入）',
    r'    - §3.1 原写 $\dot\theta=+\omega_P$、$\frac{d\psi}{dt}=+i\omega_P\psi$，与方程 (I) $i\hbar\dot\psi=E_P\psi$ 及解 $e^{-i\omega_P t}$、§3.2 $\theta=-\omega_P t$ 互斥：由原式代入 $\omega_P=E_P/\hbar$ 严格推出 $i\hbar\dot\psi=-E_P\psi$，差一个负号',
    r'    - 就地改为 $\dot\theta=-\omega_P$、$\frac{d\psi}{dt}=-i\omega_P\psi$（顺时针旋转），使方程 (I) 与全部负指数解自洽；§3.3 满周积分中的 $\omega_P$ 声明取速率大小 $\lvert\dot\theta\rvert$，积分数值不变',
    r'']))

add_pointer(S30, '元相方程：从欧拉公式到连续与离散统一的螺旋动力学-修订记录')
print('==== ALL DONE ====')
