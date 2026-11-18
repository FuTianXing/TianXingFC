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

S66 = r'论文初稿/完成形式的四段判定：二阶靶子、装配恒等式、携源锁定与连续极限.md'
S68 = r'论文初稿/实轴方向场与规范结构的涌现：相位指针的局域自由度的几何起源.md'
S70 = r'论文初稿/对易关系的元相子根基：从[x,p]=iℏ到ℏ的几何锚定.md'
S73 = r'论文初稿/带电分界与统计前提的统一几何判据：从缠绕流量到自旋-统计三前提.md'

# ==================== 正文 ====================
rep(S66,
    r'完成式级数收敛半径 $2$（视界 $\theta = 1/2$ 有四倍余量）',
    r'完成式级数收敛半径 $2$（视界场值 $\theta=1/2$ 对应展开变量 $t=2$，正落在收敛边界，余量为零）')

rep(S66,
    r'体系内的视界读数 $\theta = 1/2$（文献 [7]）距半径有四倍余量；半径外（$\theta = 2.5$）级数发散而闭式仍有值',
    r'视界场值 $\theta=1/2$ 对应展开变量 $t=2$（闭式 $t/(1+t/2)^2=1/2$ 的重根），正好落在收敛半径 $|t|=R=2$ 上，级数在视界处发散、余量为零（原文「四倍余量」系把 $t$ 空间半径与 $\theta$ 空间场值相比的变量错配，与 §8 补判二十三「半径与精确视界同点」一致）；半径外（$t=2.5$）级数发散而闭式仍有值')

rep(S68,
    r'$\delta\omega/\omega \sim -(E/E_P)^2 \cdot \sum_a k_a^4/(12 k^2)$',
    r'$\delta\omega/\omega \sim -\frac{(E/E_P)^2}{24}\cdot\frac{\sum_a k_a^4}{k^4}$')

rep(S68, r'TeV 尺度约 $10^{-34}$', r'TeV 尺度约 $10^{-32}$')

rep(S68,
    r'这里 $U_0$ 的存在以基准方向的逐摆程变化为前提：若基准方向在时间方向冻结，则 $U_0 = 1$，电场为零；这正是静电学情形的格点对应（磁静场中 $\partial_t \mathbf{A} = 0$，电场仅来自 $\partial_i A_0$，仍由 $F_{0i}$ 的 $A_0$ 项承载）。',
    r'这里 $U_0=e^{iA_0l_P}$ 的存在以基准方向的逐摆程变化为前提：时间方向冻结只给出 $\partial_0A_0=0$，并不使 $A_0$ 为零；静电学情形的格点对应是 $\partial_0A_i=0$ 而 $A_0(\mathbf x)\neq0$（电场来自 $\partial_iA_0$，由 $F_{0i}$ 的 $A_0$ 项承载），此时 $U_0\neq1$、电场非零。原文「冻结 $\Rightarrow U_0=1\Rightarrow$ 电场为零即静电学」与括号内 $A_0$ 项承载电场自相矛盾，2026-11-19 数学审查订正。')

rep(S70,
    r'\Delta J \cdot \Delta(e^{i\theta}) \geq \frac{\hbar}{2}',
    r'\Delta J \cdot \Delta(e^{i\theta}) \geq \frac{\hbar}{2}\left|\langle e^{i\theta}\rangle\right|')

rep(S73,
    r'数值合拢斜率 $0.219$ 对展开预期 $0.25$',
    r'数值合拢斜率 $0.219$ 对展开预期 $0.5$（由 $v_{\max}$ 闭式展开 $1-v_{\max}=\mu/2+O(\mu^2)$ 得，原文 $0.25$ 差一倍）')

rep(S73,
    r'| 第 1237 号 S2 | $1-v_{\max}\approx0.25\mu$ | 数值斜率 $0.219$ | PASS |',
    r'| 第 1237 号 S2 | $1-v_{\max}\approx0.5\mu$ | 数值斜率 $0.219$ | 待复核（按正确预期 $0.5\mu$ 偏离约 56%，原 PASS 基于错误的 $0.25\mu$ 基准） |')
print('---- 正文完成 ----')

# ==================== 修订记录 ====================
append_rec(r'修订记录/完成形式的四段判定：二阶靶子、装配恒等式、携源锁定与连续极限-修订记录.md',
    [r'完成形式的四段判定：二阶靶子、装配恒等式、携源锁定与连续极限', r'论文初稿/完成形式的四段判定：二阶靶子、装配恒等式、携源锁定与连续极限'],
    N.join([
    r'- **2026-11-19 数学审查订正：视界余量的变量错配**（触发：全库逐篇数学审查，由闭式 $t/(1+t/2)^2=1/2$ 复解）',
    r'    - 摘要与 §6 原写「视界 $\theta=1/2$ 距收敛半径 $2$ 有四倍余量」，把 $t$ 空间的半径与 $\theta$ 空间的场值相比：视界场值 $\theta=1/2$ 代入闭式给展开变量 $t=2$（重根），正好落在 $|t|=R=2$ 的收敛边界，余量为零、级数在视界处发散。$4$ 来自 $R/\theta=2/(1/2)$，属变量错配；§8 补判二十三已记「半径与精确视界同点」，摘要与 §6 与之矛盾，就地统一',
    r'']))

append_rec(r'修订记录/实轴方向场与规范结构的涌现：相位指针的局域自由度的几何起源-修订记录.md',
    [r'实轴方向场与规范结构的涌现：相位指针的局域自由度的几何起源', r'论文初稿/实轴方向场与规范结构的涌现：相位指针的局域自由度的几何起源'],
    N.join([
    r'- **2026-11-19 数学审查订正：色散展开系数、TeV 量级与静电学对应**（触发：全库逐篇数学审查，逐式复算与标准电磁学核对）',
    r'    - §5.3 预言 1 原写 $\delta\omega/\omega\sim-(E/E_P)^2\sum k_a^4/(12k^2)$：由本文色散展开 $\delta\omega/\omega=-\frac{l_P^2}{24}\frac{\sum k_a^4}{k^2}$，系数应为 $1/24$（$1/12$ 是 $\delta(\omega^2)/\omega^2$ 的系数，开方漏 $1/2$），且原式量纲带 $L^{-2}$；就地改为 $-\frac{(E/E_P)^2}{24}\frac{\sum k_a^4}{k^4}$，$6:3:2$ 各向异性比不变',
    r'    - §5.3 预言 3 原写 1 eV 破坏 $10^{-56}$、TeV 破坏 $10^{-34}$，违反平方律 $E^2$ 要求的 $10^{24}$ 倍（文中两数仅差 $10^{22}$），TeV 应为 $\sim10^{-32}$，就地更正',
    r'    - §3.4 原写「时间冻结 $\Rightarrow U_0=1\Rightarrow$ 电场为零即静电学」，与同段括号内「电场由 $\partial_iA_0$ 项承载」自相矛盾：$U_0=e^{iA_0l_P}$，冻结只给 $\partial_0A_0=0$，静电学要求 $A_0(\mathbf x)\neq0$、$U_0\neq1$、电场非零；就地更正推理链',
    r'']))

newfile(r'修订记录/对易关系的元相子根基：从[x,p]=iℏ到ℏ的几何锚定-修订记录.md',
    N.join([
    r'# 对易关系的元相子根基：从 [x,p]=iℏ 到 ℏ 的几何锚定 修订记录',
    r'',
    r'> 来源：[[对易关系的元相子根基：从[x,p]=iℏ到ℏ的几何锚定]]',
    r'',
    r'- **2026-11-19 数学审查订正：Robertson 关系漏期望值因子**（触发：全库逐篇数学审查，核对 $[\hat J,e^{i\theta}]=\hbar e^{i\theta}$ 的 Robertson 下界）',
    r'    - §5.1 原写 $\Delta J\cdot\Delta(e^{i\theta})\ge\hbar/2$（与态无关的常数），漏掉期望值因子：由 Robertson $\Delta A\Delta B\ge\frac12|\langle[A,B]\rangle|$ 与对易子得下界 $\frac{\hbar}{2}|\langle e^{i\theta}\rangle|$。若默认 $|\langle e^{i\theta}\rangle|=1$，则 $\Delta(e^{i\theta})=\sqrt{1-|\langle e^{i\theta}\rangle|^2}=0$ 使不等式失效；本文 §5.3 第 2 项已用带因子的正确形式 $\Delta L\Delta\Omega\ge|\langle e^{i\theta}\rangle|/2$。就地补齐因子，与 §5.3 一致',
    r'']))

add_pointer(S70, '对易关系的元相子根基：从[x,p]=iℏ到ℏ的几何锚定-修订记录')

append_rec(r'修订记录/带电分界与统计前提的统一几何判据：从缠绕流量到自旋-统计三前提-修订记录.md',
    [r'带电分界与统计前提的统一几何判据：从缠绕流量到自旋-统计三前提', r'论文初稿/带电分界与统计前提的统一几何判据：从缠绕流量到自旋-统计三前提'],
    N.join([
    r'- **2026-11-19 数学审查订正：$1-v_{\max}$ 线性系数差一倍**（触发：全库逐篇数学审查，由本文 $v_{\max}$ 闭式展开）',
    r'    - §3 第二轮正文与验证表 S2 原写「$1-v_{\max}\approx0.25\mu$、数值斜率 $0.219$、PASS」：由本文自用闭式 $v_{\max}=(\sqrt{\mu^2+4}-\mu)/2=1-\mu/2+\mu^2/8+O(\mu^4)$ 得 $1-v_{\max}=\mu/2+O(\mu^2)$，系数应为 $0.5$ 而非 $0.25$（$\mu=0.1$ 复算 $1-v_{\max}=0.04875$，贴近 $0.5\mu=0.05$）。就地更正系数为 $0.5$，并把 S2 状态由 PASS 改为待复核（实测 $0.219$ 按正确预期偏离约 $56\%$，原 PASS 基于错误基准）',
    r'']))

print('==== ALL DONE ====')
