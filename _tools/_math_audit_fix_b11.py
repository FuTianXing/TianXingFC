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

S106 = r'论文初稿/波粒互根的判据化：桥层判据、分序协议与约束层起源.md'
S108 = r'论文初稿/洛伦兹力定律的元相子定理化：绕数荷、两通道分工与射程边界.md'
S112 = r'论文初稿/浴谱到阻尼核与阻尼作用点：γd不是原语.md'

# ==================== 106：同根错误连锁 ====================
rep(S106,
    r'动能度规给中心处 $M_Q=27\mu/4$、$M_B=2\mu/3$；约化质量 $54\mu/89$ 与结算率对齐 $6\kappa=\lambda$ 同给 $\kappa=\lambda/6$、$\eta=9\mu\lambda/89$',
    r'动能度规给中心处 $M_Q=27\mu/2$、$M_B=2\mu/3$；约化质量 $54\mu/85$ 与结算率对齐 $6\kappa=\lambda$ 同给 $\kappa=\lambda/6$、$\eta=9\mu\lambda/85$')

rep(S106,
    r'$M_Q=27\mu/(2g^2)$、$M_B=\mu g^2/3$，中心处 $M_Q=6.75\mu$、$M_B=0.667\mu$，比值 $81/8=10.125$',
    r'$M_Q=27\mu/g^2$、$M_B=\mu g^2/3$，中心处 $M_Q=13.5\mu$、$M_B=0.667\mu$，比值 $81/4=20.25$')

rep(S106, r'$\kappa=89\eta/(54\mu)$', r'$\kappa=85\eta/(54\mu)$')

rep(S106,
    r'$M_{\rm rel}=M_QM_B/(M_Q+M_B)=54\mu/89$，故 $\eta=9\mu\lambda/89$、$\eta/\lambda=9\mu/89=0.101124$',
    r'$M_{\rm rel}=M_QM_B/(M_Q+M_B)=54\mu/85$，故 $\eta=9\mu\lambda/85$、$\eta/\lambda=9\mu/85=0.105882$')

rep(S106,
    r'率对齐给的系数是 $9/89$：$2$ 大 $19.78$ 倍，$\eta=\lambda$ 大 $9.889$ 倍',
    r'率对齐给的系数是 $9/85$：$2$ 大 $18.89$ 倍，$\eta=\lambda$ 大 $9.444$ 倍')

rep(S106,
    r'正确值 9mu/89=0.1011；错档 eta=lambda 与 eta=2lambda 分别放大 9.889 与 19.778 倍',
    r'正确值 9mu/85=0.1059；错档 eta=lambda 与 eta=2lambda 分别放大 9.444 与 18.889 倍')

rep(S106,
    r'$M_Q/M_B=81/8$，约化质量 $54\mu/89$ 与率对齐 $6\kappa=\lambda$ 同给 $\kappa=\lambda/6$ 与 $\eta=9\mu\lambda/89$',
    r'$M_Q/M_B=81/4$，约化质量 $54\mu/85$ 与率对齐 $6\kappa=\lambda$ 同给 $\kappa=\lambda/6$ 与 $\eta=9\mu\lambda/85$')

rep(S106,
    r'| $M_Q$、$M_B$（中心） | $6.75\mu$、$0.667\mu$ | $27\mu/4$、$2\mu/3$ |',
    r'| $M_Q$、$M_B$（中心） | $13.5\mu$、$0.667\mu$ | $27\mu/2$、$2\mu/3$ |')

rep(S106,
    r'| $\eta/\lambda$ | $0.101124$ | $9\mu/89$ |',
    r'| $\eta/\lambda$ | $0.105882$ | $9\mu/85$ |')

# ==================== 108：作用量与运动方程符号 ====================
rep(S108,
    r'S_{\mathrm{AB}}=2\pi w\oint_\gamma',
    r'S_{\mathrm{AB}}=-2\pi w\oint_\gamma')

rep(S108,
    r'F_{\mu\nu}\dot x^\mu',
    r'F_{\nu\mu}\dot x^\mu')

# ==================== 112：记忆核、弛豫时间、平衡方差 ====================
rep(S112,
    r'K(t)=\frac{2}{\pi}a\Gamma(s)',
    r'K(t)=\frac{2}{\pi}a\,\Omega^{1-s}\Gamma(s)')

rep(S112,
    r'\tau=\frac{m}{\eta\,m^{\alpha-1}}',
    r'\tau=\frac{1}{\eta\,m^{\alpha-1}}=\frac{m}{\eta\,m^{\alpha}}')

rep(S112,
    r'\langle p^2\rangle=\frac{MT\Omega}{\Omega+\Gamma},\qquad \Gamma=\frac{\eta m^{\alpha-1}}{m}.',
    r'$\langle p^2\rangle=MT$（能量均分，与 $\Omega$、$\eta$ 无关；原文式来自马尔可夫摩擦 $\Gamma\delta(t)$ 与 Drude 色噪声的不一致混合，2026-11-19 数学审查订正）。')
print('---- 正文完成 ----')

# ==================== 修订记录 ====================
append_rec(r'修订记录/波粒互根的判据化：桥层判据、分序协议与约束层起源-修订记录.md',
    [r'波粒互根的判据化：桥层判据、分序协议与约束层起源', r'论文初稿/波粒互根的判据化：桥层判据、分序协议与约束层起源'],
    N.join([
    r'- **2026-11-19 数学审查订正：动能度规质量约定混用的连锁更正**（触发：全库逐篇数学审查，由 $T=\frac{3\mu}{2}(\dot g^2+g^2\dot\varphi^2)$ 复算）',
    r'    - 由 $Q=1/3+g^2/6,\ B=3\varphi$ 得 $T_Q=\frac{27\mu}{2g^2}\dot Q^2$、$T_B=\frac{\mu g^2}{6}\dot B^2$；按统一质量约定 $T=\frac12M\dot q^2$ 得 $M_Q=27\mu/g^2$、$M_B=\mu g^2/3$。原文 $M_Q=27\mu/(2g^2)$ 误用二次型系数（漏 $1/2$），与 $M_B$ 的约定不一致；中心 $g^2=2$ 处 $M_Q=13.5\mu$（原 $6.75\mu$）、质量比 $81/4=20.25$（原 $81/8$）。交叉验证：本文图 4 自报 $\omega_g=2.449=\sqrt6=\sqrt{81/13.5}$，与正确 $M_Q$ 一致、与原文值矛盾',
    r'    - 连锁更正：约化质量 $54\mu/85$（原 $54\mu/89$）、$\eta=9\mu\lambda/85$、$\eta/\lambda=9/85\approx0.105882$（原 $9/89$）、$\kappa=85\eta/(54\mu)$、验证表与摘要同步；同源注记 wikilink 目标（含「9μ-89」）为文档标题，不改以免死链',
    r'']))

append_rec(r'修订记录/洛伦兹力定律的元相子定理化：绕数荷、两通道分工与射程边界-修订记录.md',
    [r'洛伦兹力定律的元相子定理化：绕数荷、两通道分工与射程边界', r'论文初稿/洛伦兹力定律的元相子定理化：绕数荷、两通道分工与射程边界'],
    N.join([
    r'- **2026-11-19 数学审查订正：AB 作用量与协变运动方程指标次序**（触发：全库逐篇数学审查，按本文第 46/69 行自写约定复算）',
    r'    - 本文约定 $F^{0i}=-E_i,\ F^{ij}=-\epsilon^{ijk}B_k$、四维力 $f^\mu=qF^{\mu\nu}u_\nu$（第 69 行正确）；但第 42 行写 $m\ddot x_\nu=2\pi w F_{\mu\nu}\dot x^\mu$，因 $F$ 反对称，等于标准式 $qF_{\nu\mu}\dot x^\mu$ 的负值，给出 $\mathbf F=-q(\mathbf E+\mathbf v\times\mathbf B)$，与第 44/95 行声称的洛伦兹力及 $-Bv_x$ 反号。就地改指标次序为 $F_{\nu\mu}$',
    r'    - 同源修正 AB 作用量号差：$A_\mu=(\phi,-\mathbf A)$ 下 $S=+q\oint A_\mu dx^\mu$ 给 $L=q(\phi-\mathbf A\cdot\mathbf v)$，与标准 $-q\phi+q\mathbf A\cdot\mathbf v$ 反号；就地改为 $-2\pi w\oint A_\mu dx^\mu$，闭合路径模 $2\pi$ 不变结论不受影响',
    r'']))

append_rec(r'修订记录/浴谱到阻尼核与阻尼作用点：γd不是原语-修订记录.md',
    [r'浴谱到阻尼核与阻尼作用点：γd不是原语', r'论文初稿/浴谱到阻尼核与阻尼作用点：γd不是原语'],
    N.join([
    r'- **2026-11-19 数学审查订正：记忆核漏因子、弛豫时间与平衡方差**（触发：全库逐篇数学审查，按 P1/P2/FDT 逐式复算）',
    r'    - §4 记忆核闭式漏 $\Omega^{1-s}$：由 P3 $J/\omega=a\Omega^{1-s}\omega^{s-1}e^{-\omega/\Omega}$ 与 $\int\omega^{s-1}e^{-\omega/\Omega}\cos\omega t=\Gamma(s)(\Omega^{-2}+t^2)^{-s/2}\cos(s\arctan\Omega t)$，闭式应含 $a\Omega^{1-s}\Gamma(s)$；数值比值恰为 $\Omega^{s-1}=\sqrt3$（$\Omega=3,s=1.5$），量纲亦要求该因子。就地补齐',
    r'    - §5.1 弛豫时间多一个质量因子：$\dot p=F-\eta m^{\alpha-1}p$ 衰减率 $1/(\eta m^{\alpha-1})$，故 $\tau=m/(\eta m^{\alpha})$（即 $m^{1-\alpha}/\eta$），原文 $m/(\eta m^{\alpha-1})=m^{2-\alpha}/\eta$ 错；与 §1「$\tau=M_{\rm tan}/\gamma$」及 $\alpha=1$ 质量无关一致',
    r'    - §6 平衡方差与 P1+P2+FDT 矛盾：Drude 核配 $\langle\xi\xi\rangle=TK$ 给出 $\langle p^2\rangle=MT$（能量均分，与 $\Omega$ 无关）；原文 $MT\Omega/(\Omega+\Gamma)$ 对应把核换成马尔可夫 $\Gamma\delta(t)$ 却保留 Drude 色噪声的不一致混合。就地改为 $MT$',
    r'']))

print('==== ALL DONE ====')
