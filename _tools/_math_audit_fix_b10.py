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

S96 = r'论文初稿/本体论断崖：规范场论从纯约定生成物理效应的因果跳跃与元相子的实轴实在论方案.md'
S99 = r'论文初稿/杨-米尔斯方程的晶格推导：模态联络、plaquette作用量与公设降级.md'
S100 = r'论文初稿/校准的事件级语义：重拨擦除、锚核截断与失锁的维数无关性.md'
S101 = r'论文初稿/格点改进项的体系导出：plaquette展开的统一闭式与改进形式唯一性.md'
S103 = r'论文初稿/法线场倾角的几何来源：写入幅度为什么是质量与普朗克质量之比.md'

# ==================== 正文 ====================
rep(S96, r'约 TeV 尺度为 $10^{-34}$、1 eV 光子为 $10^{-56}$', r'约 TeV 尺度为 $10^{-32}$、1 eV 光子为 $10^{-56}$')
rep(S96, r'判决窗口在 $10^{-34}$ 量级（TeV）', r'判决窗口在 $10^{-32}$ 量级（TeV）')
rep(S96, r'晶格各向异性的洛伦兹破坏在 $10^{-34}$（TeV）量级', r'晶格各向异性的洛伦兹破坏在 $10^{-32}$（TeV）量级')

rep(S99,
    r'1 - \mathrm{Re}\,\mathrm{Tr}\,U_P \to \frac{1}{2}\,g^2\,l_P^4\,\mathrm{Tr}(F_{ab}^2)',
    r'N - \mathrm{Re}\,\mathrm{Tr}\,U_P \to \frac{1}{2}\,g^2\,l_P^4\,\mathrm{Tr}(F_{ab}^2)')

rep(S100,
    r'核边界失配与解析 $2\pi w\,\mathrm{sigmoid}(r_c/\delta)\bmod2\pi$ 偏差 0.00%',
    r'核边界失配与解析 $2\pi w\,[1-\mathrm{sigmoid}((r_c+1)/\delta)]$ 偏差 0.00%（印刷式原写 $2\pi w\,\mathrm{sigmoid}(r_c/\delta)\bmod2\pi$，漏核外一格 $+1$，2026-11-19 数学审查订正）')

rep(S100,
    r'四档密度（1/2/4/8 对）格点化偏差全 0.00%',
    r'四档密度（1/2/4/8 对）格点化偏差全 0.00%（判据核对发现该偏差为恒真读数：$ref$ 由同一 $disk\_mask$ 重建使 $rel\equiv0$；对 $\pi r_c^2/N^2$ 的真实偏差约 $0.1\%$ 至 $1.3\%$，2026-11-19 数学审查订正）')

rep(S100,
    r'四档密度格点化偏差全 0.00%',
    r'四档密度格点化偏差全 0.00%（第 1313 号 SEE 文本已订正该偏差为恒真读数，真实偏差约 $0.1\%$ 至 $1.3\%$）')

rep(S101,
    r'领头归一倍数 $n(W) = 2W^2$',
    r'领头归一倍数 $n(W) = W^2$（单朝向圈口径，与同段 $\Sigma$、$p(W)$ 自洽）')

rep(S103,
    r'$$\frac{m_g}{m_i} = \frac{E t_P/\hbar}{E/c^2} = \frac{c^2 t_P}{\hbar} = \frac{1}{m_P}$$',
    r'$$\frac{\delta\theta}{m}=\frac{E t_P/\hbar}{E/c^2}=\frac{c^2 t_P}{\hbar}=\frac{1}{m_P},\qquad m_g/m_i=m_P c^2t_P/\hbar=1$$')
print('---- 正文完成 ----')

# ==================== 修订记录 ====================
append_rec(r'修订记录/本体论断崖：规范场论从纯约定生成物理效应的因果跳跃与元相子的实轴实在论方案-修订记录.md',
    [r'本体论断崖：规范场论从纯约定生成物理效应的因果跳跃与元相子的实轴实在论方案', r'论文初稿/本体论断崖：规范场论从纯约定生成物理效应的因果跳跃与元相子的实轴实在论方案'],
    N.join([
    r'- **2026-11-19 数学审查订正：TeV 洛伦兹破坏量级**（触发：全库逐篇数学审查，按 $(E/E_P)^2$ 平方律复算）',
    r'    - §6.1 与 §6.4 原写 TeV 处洛伦兹破坏约 $10^{-34}$、1 eV 处 $10^{-56}$：两数比 $10^{22}$，与平方律要求的 $(10^{12})^2=10^{24}$ 差两个数量级；按 $E_P=1.22\times10^{28}$ eV 算 1 TeV 处 $(E/E_P)^2=6.7\times10^{-33}\approx10^{-32}$。就地更正两处 TeV 值为 $10^{-32}$（1 eV 值原本正确）',
    r'']))

append_rec(r'修订记录/杨-米尔斯方程的晶格推导：模态联络、plaquette作用量与公设降级-修订记录.md',
    [r'杨-米尔斯方程的晶格推导：模态联络、plaquette作用量与公设降级', r'论文初稿/杨-米尔斯方程的晶格推导：模态联络、plaquette作用量与公设降级'],
    N.join([
    r'- **2026-11-19 数学审查订正：亏量式被减数未同步更正**（触发：全库逐篇数学审查，对照本文 §3.1 第 106 行自身更正）',
    r'    - §4 第 140 行仍写 $1-\mathrm{ReTr}U_P\to\frac12g^2l_P^4\mathrm{Tr}(F^2)$，而第 106 行已更正为 $N-\mathrm{ReTr}U_P$（$U_P\to I$ 时 $1-\mathrm{ReTr}U_P\to1-N\ne0$，非规范亏量）。就地改被减数 $1$ 为 $N$；右侧系数 $\frac12g^2l_P^4$ 本就正确',
    r'']))

append_rec(r'修订记录/校准的事件级语义：重拨擦除、锚核截断与失锁的维数无关性-修订记录.md',
    [r'校准的事件级语义：重拨擦除、锚核截断与失锁的维数无关性', r'论文初稿/校准的事件级语义：重拨擦除、锚核截断与失锁的维数无关性'],
    N.join([
    r'- **2026-11-19 数学审查订正：失配解析式 off-by-one 与面积比恒真读数**（触发：全库逐篇数学审查，核对第 1310/1313 号判据脚本）',
    r'    - §4 第 1310 号原写解析 $2\pi w\,\mathrm{sigmoid}(r_c/\delta)\bmod2\pi$ 偏差 0.00%：按 $r_c=10,\delta=5,w=1$ 该式给最短角距 $0.749$，而脚本实测点取核外一格 $(r_c+1)/\delta=2.2$ 给 $0.6268$。就地更正解析式为 $2\pi w[1-\mathrm{sigmoid}((r_c+1)/\delta)]$',
    r'    - §5 第 1313 号原写面积比「格点化偏差全 0.00%」：脚本 rel 由同一 disk_mask 重建的 ref 计算，恒为 0，与 $\pi r_c^2$ 无关（判据恒真、无区分力）；真实格点圆与连续圆偏差约 $0.1\%$ 至 $1.3\%$。就地补注该恒真性',
    r'']))

append_rec(r'修订记录/格点改进项的体系导出：plaquette展开的统一闭式与改进形式唯一性-修订记录.md',
    [r'格点改进项的体系导出：plaquette展开的统一闭式与改进形式唯一性', r'论文初稿/格点改进项的体系导出：plaquette展开的统一闭式与改进形式唯一性'],
    N.join([
    r'- **2026-11-19 数学审查订正：领头归一次数内部不一致**（触发：全库逐篇数学审查，按本文 $\Sigma$ 展开复算）',
    r'    - §5.1 原写「领头归一倍数 $n(W)=2W^2$」，与同段 $\Sigma(\theta_W^2/2)=\varepsilon^2L^2\sin^2(W\pi/L)$ 矛盾：展开领头项为 $\varepsilon^2W^2\pi^2$，配套归一为 $n(W)=W^2$（若坚持 $2W^2$ 则 $p(W)$ 须取双朝向值，与本文 $p(W)$ 不符）。就地改为 $n(W)=W^2$；最终闭式 $-1/(W^4-W^2)$ 与 $c_1^{(2)}=-1/12$ 等值不受影响',
    r'']))

append_rec(r'修订记录/法线场倾角的几何来源：写入幅度为什么是质量与普朗克质量之比-修订记录.md',
    [r'法线场倾角的几何来源：写入幅度为什么是质量与普朗克质量之比', r'论文初稿/法线场倾角的几何来源：写入幅度为什么是质量与普朗克质量之比'],
    N.join([
    r'- **2026-11-19 数学审查订正：等效原理比值量纲不一致**（触发：全库逐篇数学审查，与写入份额定理同源核对）',
    r'    - §7 原写 $\frac{m_g}{m_i}=\frac{Et_P/\hbar}{E/c^2}=\frac{c^2t_P}{\hbar}=\frac{1}{m_P}$：左端 $m_g/m_i$ 无量纲、右端 $1/m_P$ 量纲 $M^{-1}$，不可通约；$Et_P/\hbar$ 实为无量纲写入份额。就地改为「单位质量写入幅度 $\delta\theta/m=c^2t_P/\hbar=1/m_P$，等效原理无量纲系数 $m_g/m_i=m_Pc^2t_P/\hbar=1$」，与写入份额定理（041）口径一致',
    r'']))

print('==== ALL DONE ====')
