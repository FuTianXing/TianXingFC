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

S164 = r'论文初稿/论引力机制的微观起源.md'
S174 = r'论文初稿/质能关系的晶格推导：四环合并、无循环性与双路验证.md'
S175 = r'论文初稿/转换波的有效质量与相对论性色散：晶格kink运动学的数值验证.md'
S181 = r'论文初稿/量子力学数学结构的单位圆根基：Hilbert空间、概率幅与幺正性的几何对应方案.md'

# ==================== 164：作废链代数留痕 + 顶夸克 + 压低量级 ====================
rep(S164,
    r'展开得 $\dot{\kappa} = m c^4 / \hbar G$。此量是曲率产生率的裸值。',
    r'展开得 $\dot{\kappa} = m c^4 / \hbar G$。（2026-11-19 数学审查订正：按上一式正确展开为 $m c^5/(\hbar^2 G)$，且经无量纲 $4\pi$ 得不出 boxed 式，两者量纲不同；该曲率源链已于 2026-09-11 裁决降级作废，此处只登记代数错误、不复活作废式。）此量是曲率产生率的裸值。')

rep(S164,
    r'对于顶夸克，$\delta\theta_t \approx 7.4 \times 10^{-18}$',
    r'对于顶夸克，$\delta\theta_t \approx 1.42 \times 10^{-17}$（取 $m_t=172.76\ \mathrm{GeV}/c^2$，2026-11-19 数学审查订正）')

rep(S164,
    r'这一偏离约为 $10^{-68}$，完全可以忽略',
    r'这一偏离约为 $2.6\times10^{-66}$（$(1.6163\times10^{-35}/10^{-2})^2$，2026-11-19 数学审查订正），完全可以忽略')

# ==================== 174：v_max 闭式多套一层根号 ====================
rep(S174,
    r'为网格内部极值 $\sqrt{(\sqrt5-1)/2}$',
    r'为网格内部极值 $(\sqrt5-1)/2$（$m=1$ 时闭式，2026-11-19 数学审查订正）')

# ==================== 175：终端速度上限数值与表格矛盾 ====================
rep(S175,
    r'速度上限保持（$|v_{term}| < c_s$，实测最大 0.0695）',
    r'速度上限保持（$|v_{term}| < c_s$，实测最大 $0.486$，取上表 $f=0.010$ 档；原文 $0.0695$ 与表内数据不符，2026-11-19 数学审查订正）')

# ==================== 181：内积线性归属 + 概率流 + 推导句 + Robertson 因子 ====================
rep(S181,
    r'对第一变元的线性、正定性',
    r'对第二变元的线性、正定性（按 Dirac 约定，上式对第一变元共轭线性，2026-11-19 数学审查订正）')

rep(S181,
    r'概率流 $j = (\hbar/m)\Im(\Psi^*\partial\Psi/\partial\theta)$ 满足',
    r'概率流 $j = \omega\rho = \omega|\Psi|^2$ 满足（本文 $H=-i\hbar\omega\partial_\theta$ 给 $\partial_t\rho=-\omega\partial_\theta\rho$；原式 $(\hbar/m)\Im(\Psi^*\partial_\theta\Psi)$ 属二阶哈密顿量之流，与本文不符，2026-11-19 订正）')

rep(S181,
    r'完整推导从薛定谔方程出发，乘以 $\Psi^*$ 后取虚部即可得到。',
    r'完整推导从本文一阶薛定谔方程及其共轭出发，分别乘 $\Psi^*$、$\Psi$ 后相加即可得到（2026-11-19 订正）。')

rep(S181,
    r'$$\Delta J \cdot \Delta(e^{i\theta}) \geq \frac{\hbar}{2}$$',
    r'$$\Delta J \cdot \Delta(e^{i\theta}) \geq \frac{\hbar}{2}\left|\langle e^{i\theta}\rangle\right|$$')

rep(S181,
    r'这是 $S^1$ 上的不确定性关系，其根源是',
    r'Robertson 关系给出右端含 $|\langle e^{i\theta}\rangle|$ 因子；Fourier 基态 $\Psi=e^{in\theta}$ 使 $\Delta J=0$、$\langle e^{i\theta}\rangle=0$，构成原式漏因子的反例（2026-11-19 数学审查订正）。这是 $S^1$ 上的不确定性关系，其根源是')
print('---- 正文完成 ----')

# ==================== 修订记录 ====================
append_rec(r'修订记录/论引力机制的微观起源-修订记录.md',
    [r'论引力机制的微观起源', r'论文初稿/论引力机制的微观起源'],
    N.join([
    r'- **2026-11-19 数学审查订正：作废链代数留痕、顶夸克偏转数值、普朗克压低量级**（触发：全库逐篇数学审查，按本文定义独立复算）',
    r'    - §2.4 原写中间量「展开得 $\dot\kappa=mc^4/\hbar G$」：由同段中间式 $m\sqrt{G/(\hbar c)}\,c^{11/2}/(\hbar G)^{3/2}$ 正确展开应为 $mc^5/(\hbar^2G)$（量纲 $L^{-2}T^{-1}$）；且 $[Gm/\hbar]=LT^{-1}$ 与曲率率不同量纲，无量纲 $4\pi$ 无法联系。该曲率源链已于 2026-09-11 裁决降级作废，只就地登记代数错误、不改写作废式、不复活',
    r'    - §2.2 原写顶夸克 $\delta\theta_t\approx7.4\times10^{-18}$：由 $\delta\theta=m/m_P$、$m_t=172.76\ \mathrm{GeV}/c^2=3.080\times10^{-25}$ kg、$m_P=2.176\times10^{-8}$ kg 得 $1.42\times10^{-17}$；原式反解约 90 GeV，无依据。就地更正；同句电子值 $4.2\times10^{-23}$ 复算正确',
    r'    - §3.2 原写 $L\sim1$ cm 下 $(l_P/L)^2$ 偏离约 $10^{-68}$：$(1.6163\times10^{-35}/10^{-2})^2=2.61\times10^{-66}$。就地更正为 $2.6\times10^{-66}$',
    r'']))

append_rec(r'修订记录/质能关系的晶格推导：四环合并、无循环性与双路验证-修订记录.md',
    [r'质能关系的晶格推导：四环合并、无循环性与双路验证', r'论文初稿/质能关系的晶格推导：四环合并、无循环性与双路验证'],
    N.join([
    r'- **2026-11-19 数学审查订正：完整色散群速上限闭式**（触发：全库逐篇数学审查，闭式代入复算）',
    r'    - §6 原写实测最大 $0.618$ 的闭式为 $\sqrt{(\sqrt5-1)/2}$：该根式 $=\sqrt{0.618}=0.786$，与所报数值不符。本文框架 $m=1$ 时 $v_{\max}=(\sqrt{m^2+4}-m)/2=(\sqrt5-1)/2=0.618$，与同系列转换波论文 §8 闭式一致。就地删去多余外层根号；数值 $0.618$ 本身正确',
    r'']))

newfile(r'修订记录/转换波的有效质量与相对论性色散：晶格kink运动学的数值验证-修订记录.md',
    N.join([
    r'# 转换波的有效质量与相对论性色散：晶格 kink 运动学的数值验证 修订记录',
    r'',
    r'> 来源：[[转换波的有效质量与相对论性色散：晶格kink运动学的数值验证]]',
    r'',
    r'- **2026-11-19 数学审查订正：终端速度上限数值**（触发：全库逐篇数学审查，核对本文 §5.1 表格）',
    r'    - §5.1 原写 $|v_{term}|$ 实测最大 $0.0695$：紧邻表格三档实测为 $-0.266/-0.486/-0.193$，绝对值最大 $0.486$（$f=0.010$ 档）；全文无 $0.0695$ 的定义或来源。就地更正为 $0.486$；$|v_{term}|<c_s=1$ 的速度上限结论不受影响',
    r'']))

add_pointer(S175, '转换波的有效质量与相对论性色散：晶格kink运动学的数值验证-修订记录')

newfile(r'修订记录/量子力学数学结构的单位圆根基：Hilbert空间、概率幅与幺正性的几何对应方案-修订记录.md',
    N.join([
    r'# 量子力学数学结构的单位圆根基：Hilbert 空间、概率幅与幺正性的几何对应方案 修订记录',
    r'',
    r'> 来源：[[量子力学数学结构的单位圆根基：Hilbert空间、概率幅与幺正性的几何对应方案]]',
    r'',
    r'- **2026-11-19 数学审查订正：内积线性归属、概率流、Robertson 因子**（触发：全库逐篇数学审查，按本文一阶哈密顿量复算）',
    r'    - §2.2 引理 2.1 原写内积「对第一变元的线性」：定义式 $\langle\Psi|\Phi\rangle=\frac1{2\pi}\int\Psi^*\Phi\,d\theta$ 对第一变元共轭线性、对第二变元线性（Dirac 约定）。就地改为「对第二变元的线性」',
    r'    - §4.2 原写概率流 $j=(\hbar/m)\Im(\Psi^*\partial_\theta\Psi)$：本文 §3.2 哈密顿量 $H=-i\hbar\omega\partial_\theta$ 为一阶，方程给 $\partial_t\rho=-\omega\partial_\theta\rho$，正确流为 $j=\omega\rho$；原式属二阶哈密顿量 $H=-\hbar^2\partial_\theta^2/2m$ 之流且量纲 $L^2/T$ 非 $1/T$。就地更正流式与推导句',
    r'    - §8.3 原写 $\Delta J\,\Delta(e^{i\theta})\ge\hbar/2$：Robertson 关系给 $\Delta A\Delta B\ge\frac12|\langle[A,B]\rangle|$，本题右端为 $\frac\hbar2|\langle e^{i\theta}\rangle|$；Fourier 基态 $\Psi=e^{in\theta}$ 给 $\Delta J=0$、$\langle e^{i\theta}\rangle=0$，是原式反例。就地补因子并加反例注记',
    r'']))
add_pointer(S181, '量子力学数学结构的单位圆根基：Hilbert空间、概率幅与幺正性的几何对应方案-修订记录')

print('==== ALL DONE ====')
