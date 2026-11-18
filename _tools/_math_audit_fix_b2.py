# -*- coding: utf-8 -*-
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = chr(10)

def rep(rel, old, new):
    p = os.path.join(ROOT, rel)
    s = open(p, encoding='utf-8', newline='').read()
    if old not in s:
        if new in s:
            print('SKIP(already)', rel.split('/')[-1][:20], repr(old[:26]))
            return
        raise AssertionError((rel, 'old not found', old[:60]))
    n = s.count(old)
    if n != 1:
        print('WARN count=%d' % n, rel.split('/')[-1][:20], repr(old[:26]))
    s = s.replace(old, new)
    open(p, 'w', encoding='utf-8', newline='').write(s)
    print('OK', rel.split('/')[-1][:20], repr(old[:26]))

def append_rec(rel, src, entry):
    p = os.path.join(ROOT, rel)
    s = open(p, encoding='utf-8', newline='').read()
    anchor = r'> 来源：[[' + src + r']]' + N + N
    assert anchor in s, ('anchor missing', rel)
    if entry.split(N)[0] in s:
        print('SKIP(rec already)', rel.split('/')[-1][:20])
        return
    s = s.replace(anchor, anchor + entry, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)
    print('REC', rel.split('/')[-1][:20])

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
            lines[i+1:i+1] = ['', line]
            break
    else:
        raise AssertionError(('no title', rel))
    open(p, 'w', encoding='utf-8', newline='').write(N.join(lines))
    print('PTR', rel.split('/')[-1][:20])

S12 = r'论文初稿/从对称性公设到实体涌现：规范场论假设的审查与天行新学的自然化方案.md'
S13 = r'论文初稿/从感知-校正链到麦克斯韦方程组：对齐代价、显式方程组与传导电流的拓扑形态.md'
S16 = r'论文初稿/从静动质量两难到源强定标裁决：运动源承载判据的完整解决.md'
S18 = r'论文初稿/份额的抽样口径与半经典分工：束缚振荡晶格上的抽样机制读数.md'
S19 = r'论文初稿/低能各向同性与高能方向指纹的并存机制：632签名的恒等式保护与四阶不变量唯一性.md'

# ==================== 正文 8 处 ====================
rep(S12,
    r'规范群取这些等距群的普适覆盖（$SU(2)$、$SU(3)$），$\mathbb{Z}_3$ 中心保留',
    r'规范群取 $S^3\cong SU(2)$ 的群流形本身与 $PU(3)$ 的普适覆盖 $SU(3)$（$SO(4)$ 的普适覆盖是 $\mathrm{Spin}(4)=SU(2)\times SU(2)$，并非单个 $SU(2)$），$\mathbb{Z}_3$ 中心保留')

rep(S13,
    r'\ddot\theta_i = {\rm AMP}\big[\sin\tilde\Delta_{i,i+1} - \sin\tilde\Delta_{i-1,i} + \sin\tilde\Delta^0_{i}(t) - \sin\tilde\Delta^0_{i}(t-\!1)\big]',
    r'\ddot\theta_i = {\rm AMP}\big[\sin\tilde\Delta_{i,i+1} - \sin\tilde\Delta_{i-1,i}\big]')

rep(S16,
    r'乙档（四维流 $S=\gamma$）$0.7071/0.3162/0.2294$、丙档（$S=\gamma^2$）$0.6083/0.2604/0.1000$',
    r'乙档（四维流 $S=\gamma$）$0.7071/0.3162/0.1000$、丙档（$S=\gamma^2$）$0.6083/0.2604/0.0817$')

rep(S16,
    r'其二，三档中只有丙的 $O(v^2)$ 总系数与广义相对论的 $\gamma^2(1+\beta^2)$ 同为 $3/2$，甲档源强侧为零、乙档差一半',
    r'其二，丙的 $O(v^2)$ 总系数为 $3/2$，而广义相对论的 $\gamma^2(1+\beta^2)=1+2\beta^2+2\beta^4+\cdots$ 的 $O(v^2)$ 系数为 $2$，两者在弱场一阶即分道（原文误记为同为 $3/2$）；甲档源强侧为零、乙档差一半')

rep(S16,
    r'弱场层两边对齐（丙档 $O(v^2)$ 系数同为 $3/2$）',
    r'弱场层不对齐（丙档 $O(v^2)$ 系数 $3/2$ 对广义相对论的 $2$）')

rep(S18,
    r'$\eta = 10^{-2}$ 需 $g = 0.0071$，$\eta = 1$ 需 $g \approx 0.011\,\omega_P$',
    r'$\eta = 10^{-2}$ 需 $g = 0.0071$，$\eta = 1$ 需 $g \approx 0.071\,\omega_P$')

rep(S18,
    r"转折点带宽度取标准 Airy 转折点尺度 $(\hbar^2/(2mV''))^{1/3}$ 在格点单位下的对应值",
    r"转折点带宽度取标准 Airy 转折点尺度 $(\hbar^2/(2mV'))^{1/3}$（$V'=dV/dx$ 为转折点处的力；原文误写二阶导 $V''$，量纲给 $L^{4/3}$ 而非长度）在格点单位下的对应值")

rep(S18,
    r'该式在格点单位下成立（$\kappa$ 与 $K$ 分别以 $1/t_P$ 与 $1/(t_P l_P^2)$ 计，比值量纲为 $l_P^2$），物理长度需乘 $l_P$；',
    r'该式在格点单位下成立（$\kappa$ 与 $K$ 分别以 $1/t_P$ 与 $1/(t_P l_P^2)$ 计，比值量纲为 $l_P^2$，故 $(\kappa/K)^{1/3}$ 自带 $l_P^{2/3}$ 量纲；$17.1$ 站为格点站数读数，物理长度换算不能简单乘 $l_P$，2026-11-19 数学审查订正）；')

rep(S19, r'二十项', r'十九项')
print('---- 正文完成 ----')

# ==================== 修订记录追加 4 份 ====================
append_rec(r'修订记录/从对称性公设到实体涌现：规范场论假设的审查与天行新学的自然化方案-修订记录.md',
    r'从对称性公设到实体涌现：规范场论假设的审查与天行新学的自然化方案',
    N.join([
    r'  - **2026-11-19 数学审查订正：$SO(4)$ 普适覆盖误记**（触发：全库逐篇数学审查，核对李群普适覆盖）',
    r'    - §6.2 2026-11-03 术语更正段原写「规范群取这些等距群的普适覆盖（$SU(2)$、$SU(3)$）」，对 $SO(4)$ 不成立：$\pi_1(SO(4))=\mathbb{Z}_2$，其普适覆盖为 $\mathrm{Spin}(4)\cong SU(2)\times SU(2)$（维数 6），$SU(2)\cong\mathrm{Spin}(3)$ 是 $SO(3)$ 的覆盖（维数 3），不能覆盖 $SO(4)$',
    r'    - 就地改为「取 $S^3\cong SU(2)$ 的群流形本身与 $PU(3)$ 的普适覆盖 $SU(3)$」；$PU(3)$ 一项原本正确，$\mathbb{Z}_3$ 中心保留只对后者成立',
    r'']))

append_rec(r'修订记录/从感知-校正链到麦克斯韦方程组：对齐代价、显式方程组与传导电流的拓扑形态-修订记录.md',
    r'从感知-校正链到麦克斯韦方程组：对齐代价、显式方程组与传导电流的拓扑形态',
    N.join([
    r'  - **2026-11-19 数学审查订正：逐拍方程双重计入惯性项**（触发：全库逐篇数学审查，由 $H_{\rm cov}$ 求梯度并对照库内脚本 p832_covariant_precheck.py）',
    r'    - §4 第 55 行物质相位方程原含时间边项 $+\sin\tilde\Delta^0_i(t)-\sin\tilde\Delta^0_i(t-1)$，该项已是对 $H_{\rm cov}$ 求 $-\partial/\partial\theta_i$ 得来，而左端 $\ddot\theta_i$ 又是惯性项，构成双重计入；小角度线性化只剩 $k=0$ 平凡解，与 §3、§5 色散式 $\omega^2=2\omega_PK_0(1-\cos k)$ 矛盾',
    r'    - 就地删去时间边两项、只留空间边（与 §2 第 37 行「时间边承载惯性」及脚本 g_cov_theta、stiffness 仅对空间边求和一致）；第 857 号注记方程同此',
    r'']))

append_rec(r'修订记录/份额的抽样口径与半经典分工：束缚振荡晶格上的抽样机制读数-修订记录.md',
    r'论文初稿/份额的抽样口径与半经典分工：束缚振荡晶格上的抽样机制读数',
    N.join([
    r'  - **2026-11-19 数学审查订正：黄金规则代入值与 Airy 尺度量纲**（触发：全库逐篇数学审查，独立复算 $\eta\propto g^2$ 与量纲代数）',
    r'    - 第 263 行原写「$\eta=10^{-2}$ 需 $g=0.0071$，$\eta=1$ 需 $g\approx0.011\,\omega_P$」，由同一式 $\eta=2\pi\rho t_P g^2$ 定标 $2\pi\rho t_P\approx198.4$，$\eta=1$ 应需 $g\approx0.071$（$0.011$ 仅给 $\eta\approx0.024$），恰差 10 倍；就地更正为 $0.071$',
    r"    - §4.3 原写 Airy 尺度 $(\hbar^2/(2mV''))^{1/3}$ 用二阶导，量纲 $L^{4/3}$ 非长度，应为转折点处的力 $V'=dV/dx$；又 $(\kappa/K)^{1/3}$ 按所给单位量纲为 $l_P^{2/3}$，乘 $l_P$ 得 $l_P^{5/3}$ 不成立，就地补量纲说明并声明 $17.1$ 为格点站数读数",
    r'']))

append_rec(r'修订记录/低能各向同性与高能方向指纹的并存机制：632签名的恒等式保护与四阶不变量唯一性-修订记录.md',
    r'低能各向同性与高能方向指纹的并存机制：632签名的恒等式保护与四阶不变量唯一性',
    N.join([
    r'- **2026-11-19 数学审查订正：复核项计数多计一项**（触发：全库逐篇数学审查，逐行点算 §6.2 对照表）',
    r'    - §6.2 对照表数据行为第 137 至 155 行共 19 项（正文「前十四项」对应第 137 至 150 行，与表严格吻合，$14+5=19$）；摘要、§1.3、§6.2 正文、§9、附录 A 五处原写「二十项」，就地统一更正为「十九项」',
    r'']))

print('---- 修订记录追加完成 ----')

# ==================== 016 新建档案 + 指针 ====================
newfile(r'修订记录/从静动质量两难到源强定标裁决：运动源承载判据的完整解决-修订记录.md',
    N.join([
    r'# 从静动质量两难到源强定标裁决：运动源承载判据的完整解决 修订记录',
    r'',
    r'> 来源：[[从静动质量两难到源强定标裁决：运动源承载判据的完整解决]]',
    r'',
    r'- **2026-11-19 数学审查订正：$m=0.99$ 档代入值与 GR 弱场系数**（触发：全库逐篇数学审查，独立复算 $\beta_{\max}$ 与 $\gamma^2(1+\beta^2)$ 展开）',
    r'    - 第四节第 56 行 $m=0.99\,m_P$ 列：乙档 $S=\gamma$ 给 $\beta=\sqrt{1-m}=0.1000$（原写 0.2294）、丙档 $S=\gamma^2$ 给 $\beta=\sqrt{1-m^{2/3}}=0.0817$（原写 0.1000）；三档前两列均吻合，错限于第三列代入，丙档误值恰为乙档正确值',
    r'    - 第五节第 66 行与第七节第 109 行把 GR 对照量 $\gamma^2(1+\beta^2)=1+2\beta^2+2\beta^4+\cdots$ 的 $O(v^2)$ 系数误记为 $3/2$（$3/2$ 是丙档 $\gamma^3$ 的系数），GR 侧应为 $2$，弱场一阶即分道；同段 $v^4$ 系数 $2$ 与 $\beta=0.99$ 时 $99.5$ 均算对，就地更正两处 $O(v^2)$ 表述',
    r'']))

add_pointer(S16, '从静动质量两难到源强定标裁决：运动源承载判据的完整解决-修订记录')
print('==== ALL DONE ====')
