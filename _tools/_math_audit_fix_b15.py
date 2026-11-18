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

S144 = r'论文初稿/粒子与时空的同生：凝固波前的缺陷形成机制.md'
S149 = r'论文初稿/统摄万物兴衰演化的天行方程.md'
S151 = r'论文初稿/缺陷动力学：孤子的质量、迁移率与最小量子化.md'
S153 = r'论文初稿/自旋2的涌现：记录场的约束结构、螺旋度正负2与引力子运动学.md'

# ==================== 144：能隙因子 + 缺陷密度单位 ====================
rep(S144, r'相对相位模式的特征频率为 $\omega_0 \sim \sqrt{\kappa_\phi}$', r'相对相位模式的特征频率为 $\omega_0 \sim \sqrt{3\omega_P\kappa_\phi}$')
rep(S144, r'm_f \sim \frac{\hbar\sqrt{\kappa_\phi}}{c^2}', r'm_f \sim \frac{\hbar\sqrt{3\omega_P\kappa_\phi}}{c^2}')
rep(S144, r'$y_f = \sqrt2\,\hbar\sqrt{\kappa_\phi}/v$', r'$y_f = \sqrt2\,\hbar\sqrt{3\omega_P\kappa_\phi}/v$')
rep(S144, r'$m_f \sim \hbar\sqrt{\kappa_\phi}/c^2$，$y_f$ 为导出量', r'$m_f \sim \hbar\sqrt{3\omega_P\kappa_\phi}/c^2$，$y_f$ 为导出量')
rep(S144, r'$m \sim \hbar\sqrt{\kappa_\phi}/c^2$、$y_f$ 导出', r'$m \sim \hbar\sqrt{3\omega_P\kappa_\phi}/c^2$、$y_f$ 导出')
rep(S144,
    r'估计的缺陷密度约 $10^{105}\,\mathrm{cm^{-3}}$，对照观测约 $10^{-5}\,\mathrm{cm^{-3}}$，相差约 110 个数量级',
    r'估计的缺陷密度约 $2.4\times10^{98}\,\mathrm{cm^{-3}}$（原文 $10^{105}$ 系把 $\mathrm{m^{-3}}$ 数值冠以 $\mathrm{cm^{-3}}$，差 $10^6$），与重子数密度 $2.5\times10^{-7}\,\mathrm{cm^{-3}}$ 相差约 105 个数量级')
rep(S144, r'Kibble 估计的缺陷密度与观测物质密度相差约 110 个数量级', r'Kibble 估计的缺陷密度与观测物质密度相差约 105 个数量级')
rep(S144, r'三个杠杆在量级上足以覆盖 110 个数量级的缺口', r'三个杠杆在量级上足以覆盖 105 个数量级的缺口')

# ==================== 149：终末结算与 LaTeX 定界符 ====================
rep(S149, r'天行方程对此路径的终末结算为 $\Xi \to -1$', r'天行方程对此路径的终末结算为 $\Xi \to 0$')
rep(S149,
    r'\Xi(T)=\tanh\left\{\Re\left[\left(\int_0^T \mathcal P(t)e^{i\Phi(t)}\,dt\right)^2\right]\right)',
    r'\Xi(T)=\tanh\left\{\Re\left[\left(\int_0^T \mathcal P(t)e^{i\Phi(t)}\,dt\right)^2\right]\right\}')

# ==================== 151：判据求和与孤子质量系数 ====================
rep(S151, r'七轮共 62 条判据', r'七轮共 61 条判据')
rep(S151, r'| 合计 | 62 | 七轮判据全部通过 |', r'| 合计 | 61 | 七轮判据全部通过 |')
rep(S151,
    r'拓扑孤子的静止能量 $M_K=4k_b/\pi\cdot m_e=8m_e$（第 1052 号）',
    r'拓扑孤子的静止能量 $M_K=4k_b/\pi\cdot m_e\approx1.27\,m_e$（$k_b=1$；原文 $8m_e$ 与本文口径不符，2026-11-19 数学审查订正；第 1052 号）')

# ==================== 153：份额比与频率比 ====================
rep(S153,
    r'$l=4$ 份额按 $(R_0\omega)^2$ 标度（两档频率比 $4.0000$）',
    r'$l=4$ 份额按 $(R_0\omega)^2$ 标度（两档份额比 $4.0000$、频率比 $2$）')
print('---- 正文完成 ----')

# ==================== 修订记录 ====================
newfile(r'修订记录/粒子与时空的同生：凝固波前的缺陷形成机制-修订记录.md',
    N.join([
    r'# 粒子与时空的同生：凝固波前的缺陷形成机制 修订记录',
    r'',
    r'> 来源：[[粒子与时空的同生：凝固波前的缺陷形成机制]]',
    r'',
    r'- **2026-11-19 数学审查订正：能隙量纲因子与 Kibble 密度单位**（触发：全库逐篇数学审查，对照本文所引恒等式与量纲复算）',
    r'    - §2.1/§2.3/§4.2 表/附录共五处原写 $\omega_0\sim\sqrt{\kappa_\phi}$、$m_f\sim\hbar\sqrt{\kappa_\phi}/c^2$、$y_f=\sqrt2\hbar\sqrt{\kappa_\phi}/v$，量纲崩坏（$\sqrt{\kappa_\phi}$ 为 $T^{-1/2}$）：本文异类耦合 $\mathcal H=-\hbar\kappa_\phi\sum\cos$ 要求 $[\kappa_\phi]=T^{-1}$，正确闭式为 $\omega_0=\sqrt{3\omega_P\kappa_\phi}$（见 wiki/能隙 与本文所引公设降级正稿），质量/ Yukawa 式相应补 $\sqrt{3\omega_P}$。就地统一更正五处',
    r'    - §4.4 原写缺陷密度 $10^{105}\,\mathrm{cm^{-3}}$、观测 $10^{-5}\,\mathrm{cm^{-3}}$、缺口 110 个数量级：$1/(ct_P)^3=2.37\times10^{98}\,\mathrm{cm^{-3}}$（原式把 $\mathrm{m^{-3}}$ 数值冠以 $\mathrm{cm^{-3}}$，差 $10^6$），重子密度 $2.5\times10^{-7}\,\mathrm{cm^{-3}}$，缺口约 105。就地更正密度与三处缺口声明；三杠杆覆盖结论不变',
    r'']))

add_pointer(S144, '粒子与时空的同生：凝固波前的缺陷形成机制-修订记录')

newfile(r'修订记录/统摄万物兴衰演化的天行方程-修订记录.md',
    N.join([
    r'# 统摄万物兴衰演化的天行方程 修订记录',
    r'',
    r'> 来源：[[统摄万物兴衰演化的天行方程]]',
    r'',
    r'- **2026-11-19 数学审查订正：崩溃吸引子终末结算与公式定界符**（触发：全库逐篇数学审查，按 $\Xi=\tanh(A^2-B^2)$ 复算）',
    r'    - 附件 D §D.4 原写崩溃吸引子 $(0,0,0,1)$ 的终末结算 $\Xi\to-1$：该点 $\mathcal P=\sqrt{OG/A}=0\Rightarrow A=B=0\Rightarrow\Xi=\tanh0=0$，趋近过程的高频抵消亦给 0；$\Xi\to-1$ 需 $B^2-A^2\to+\infty$ 而 $\mathcal P\to0$ 使 $B\to0$，不可能。就地改为 $\Xi\to0$，与 §C.5/公设一自述一致',
    r'    - 第一节振幅相位版公式原以 $\tanh\left\{$ 开头、$\right)$ 结尾（缺 $\right\}$），与同文其余各版不一致；就地补 $\right\}$',
    r'']))

add_pointer(S149, '统摄万物兴衰演化的天行方程-修订记录')

append_rec(r'修订记录/缺陷动力学：孤子的质量、迁移率与最小量子化-修订记录.md',
    [r'缺陷动力学：孤子的质量、迁移率与最小量子化', r'论文初稿/缺陷动力学：孤子的质量、迁移率与最小量子化'],
    N.join([
    r'- **2026-11-19 数学审查订正：判据计数与孤子质量系数**（触发：全库逐篇数学审查，逐项求和与系数复算）',
    r'    - §验证材料原写「七轮共 62 条判据」、合计行 62：D-1 至 D-7 分项 $5+4+4+11+8+12+17=61$。就地改正文与合计行为 61',
    r'    - §7 口径注原写拓扑孤子静止能量 $M_K=4k_b/\pi\cdot m_e=8m_e$：由本文 $k_b=1$ 得 $4/\pi\approx1.27$，非 8（$4k_b/\pi=8$ 需 $k_b=2\pi$）；且与 §3 $m_{\rm gap}/M=\pi^2/2$ 推出的 $M\approx0.203\,m_e$ 冲突。就地改为 $M_K\approx1.27\,m_e$',
    r'']))

append_rec(r'修订记录/自旋2的涌现：记录场的约束结构、螺旋度正负2与引力子运动学-修订记录.md',
    [r'自旋2的涌现：记录场的约束结构、螺旋度正负2与引力子运动学', r'论文初稿/自旋2的涌现：记录场的约束结构、螺旋度正负2与引力子运动学'],
    N.join([
    r'- **2026-11-19 数学审查订正：份额比与频率比标注**（触发：全库逐篇数学审查，核对第 1411 号 J2 脚本）',
    r'    - §10 增补段原写「$l=4$ 份额按 $(R_0\omega)^2$ 标度（两档频率比 $4.0000$）」：第 1411 号 J2 两档角频率取 $0.5$、$1.0$，频率比为 $2$，$4.0000$ 是份额比 $(\omega_2/\omega_1)^2$。若按原文把 4 当频率比则份额比应为 16，自相矛盾。就地改为「份额比 $4.0000$、频率比 $2$」',
    r'']))

print('==== ALL DONE ====')
