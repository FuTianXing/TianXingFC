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

S45 = r'论文初稿/动量公式P=mV的元相子推导：能隙质量、色散割线与低速极限的三重身份.md'
S46 = r'论文初稿/包络射程的工作点函数：一阶链式近似在两端的分化与四阶系数定界.md'
S49 = r'论文初稿/变化磁场与变化电场的相互产生：从几何必然到实体根源.md'
S52 = r'论文初稿/台阶面的拓扑：三维元相子缺陷的结构、保护与写入节拍.md'

# ==================== 正文 ====================
rep(S45,
    r'偏差降到精确值 $\gamma-1=0.0035\%$（展开首阶 $0.005\%$）',
    r'偏差为 $\sqrt{1+(k/m)^2}-1=0.005\%$（精确与首阶同），同速口径下才是 $0.0035\%$（精确与首阶亦同）；原文混用两口径')

rep(S46,
    r'精确 $\theta$ 分布救回包络，六档工作点乘三档抖动差 $7.1\times10^{-3}$；',
    r'精确 $\theta$ 分布救回包络，五档工作点乘三档抖动（十五组）差 $7.1\times10^{-3}$；')

rep(S49,
    r'D_\mu\psi = (\partial_\mu - iqA_\mu)\psi, \qquad F_{\mu\nu} = [D_\mu, D_\nu]',
    r'D_\mu\psi = (\partial_\mu - iqA_\mu)\psi, \qquad F_{\mu\nu} = \frac{i}{q}[D_\mu, D_\nu]')

rep(S52, r'm = 2\pi\sqrt{2K/k}', r'm = 2\pi\sqrt{K/k}')

rep(S52,
    r'衰减长度 $\xi = 1/m = 1/(2\pi\sqrt{2K})$。对 $K = 0.001$，$\xi = 3.56$ 格。',
    r'衰减长度 $\xi = 1/m = 1/(2\pi\sqrt{K/k})$。对 $K = 0.001,\ k = 1$，$\xi = 5.03$ 格。')

rep(S52,
    r'w_{\rm an} = \frac{1}{\sqrt{2K}}\int_{0.1}^{0.9}\frac{dv}{\sin\pi v}',
    r'w_{\rm an} = \frac{1}{2\sqrt{K}}\int_{0.1}^{0.9}\frac{dv}{\sin\pi v}')

rep(S52,
    r'与同节的衰减长度 $\xi = 1/(2\pi\sqrt{2K})$ 是两个量：$K = 0.001$ 档上 $w_{\rm an} = 18.55$ 格、$\xi = 3.56$ 格，比值 $5.21$。',
    r'与同节的衰减长度 $\xi = 1/(2\pi\sqrt{K/k})$ 是两个量：$K = 0.001$ 档上 $w_{\rm an} = 18.55$ 格、$\xi = 5.03$ 格，比值 $3.69$。')
print('---- 正文完成 ----')

# ==================== 修订记录 ====================
append_rec(r'修订记录/动量公式P=mV的元相子推导：能隙质量、色散割线与低速极限的三重身份-修订记录.md',
    [r'动量公式P=mV的元相子推导：能隙质量、色散割线与低速极限的三重身份', r'论文初稿/动量公式P=mV的元相子推导：能隙质量、色散割线与低速极限的三重身份'],
    N.join([
    r'- **2026-11-19 数学审查订正：连续色散对照的口径混用**（触发：全库逐篇数学审查，独立复算 $\gamma-1$）',
    r'    - §4 原写「换连续色散偏差降到精确值 $\gamma-1=0.0035\%$（展开首阶 $0.005\%$）」，两句分属不同口径：保持 $k=1/l_P$ 时 $\sqrt{1+(k/m)^2}-1=0.005\%$ 且首阶同为 $0.005\%$；保持晶格低速 $v=0.00841c$ 时 $\gamma-1=0.0035\%$ 且首阶同为 $0.0035\%$。原文把同速精确值与同波数首阶并列，均不自洽。就地分开写明两种口径',
    r'']))

append_rec(r'修订记录/包络射程的工作点函数：一阶链式近似在两端的分化与四阶系数定界-修订记录.md',
    [r'包络射程的工作点函数：一阶链式近似在两端的分化与四阶系数定界', r'论文初稿/包络射程的工作点函数：一阶链式近似在两端的分化与四阶系数定界'],
    N.join([
    r'- **2026-11-19 数学审查订正：结论段组数口径**（触发：全库逐篇数学审查，核对全文档数声明）',
    r'    - §6 结论原写「六档工作点乘三档抖动差 $7.1\times10^{-3}$」，与摘要、§4 判据四、图 1 图注的「五档工作点乘三档共十五组」不符（六档是判据三 $\sigma_{\rm crit}$ 的读数档数，属另一组）。就地改为五档十五组',
    r'']))

append_rec(r'修订记录/变化磁场与变化电场的相互产生：从几何必然到实体根源-修订记录.md',
    [r'变化磁场与变化电场的相互产生：从几何必然到实体根源', r'论文初稿/变化磁场与变化电场的相互产生：从几何必然到实体根源'],
    N.join([
    r'- **2026-11-19 数学审查订正：协变导数对易子缺归一化因子**（触发：全库逐篇数学审查，直接展开 $[D_\mu,D_\nu]$）',
    r'    - §3.1 式原写 $F_{\mu\nu}=[D_\mu,D_\nu]$，与本文式 (1) $F_{\mu\nu}=\partial_\mu A_\nu-\partial_\nu A_\mu$ 冲突：按 $D_\mu=\partial_\mu-iqA_\mu$ 展开得 $[D_\mu,D_\nu]=-iq(\partial_\mu A_\nu-\partial_\nu A_\mu)=-iqF_{\mu\nu}$。就地更正为 $F_{\mu\nu}=\frac{i}{q}[D_\mu,D_\nu]$，比安基恒等式等后续结论不变',
    r'']))

append_rec(r'修订记录/台阶面的拓扑：三维元相子缺陷的结构、保护与写入节拍-修订记录.md',
    [r'台阶面的拓扑：三维元相子缺陷的结构、保护与写入节拍', r'论文初稿/台阶面的拓扑：三维元相子缺陷的结构、保护与写入节拍'],
    N.join([
    r'- **2026-11-19 数学审查订正：sine-Gordon 剖面 $\sqrt2$ 因子**（触发：全库逐篇数学审查，由首次积分复解 $m$ 与 $\xi$）',
    r'    - §4 原写 $m=2\pi\sqrt{2K/k}$，代回首次积分 $\frac12kv\prime^2=K(1-\cos2\pi v)$ 给左端 $4K$、右端 $2K$ 差 2 倍；正确为 $m=2\pi\sqrt{K/k}$（由 $v\prime=-(m/\pi)\mathrm{sech}(mx)$、$1-\cos2\pi v=2\mathrm{sech}^2$ 得出），与张力 $\sigma=\frac4\pi\sqrt{kK}$ 一致',
    r'    - 连带更正衰减长度 $\xi=1/(2\pi\sqrt{K/k})=5.03$ 格（原 $3.56$）、$w_{\rm an}$ 首项系数 $\frac1{\sqrt{2K}}$ 改为 $\frac1{2\sqrt K}$（数值 $18.55$ 原本正确）、$w/\xi$ 比值 $5.21$ 改为 $3.69$（与严格积分 $3.686$ 一致），全文四处就地更正',
    r'']))

print('==== ALL DONE ====')
