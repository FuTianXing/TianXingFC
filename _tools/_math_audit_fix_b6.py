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

S57 = r'论文初稿/复合位错粒子的形态收束：宽度的波性侧承载、边界保护与锚核驻留判据.md'
S59 = r'论文初稿/多体薛定谔方程与交换统计：束缚振荡晶格的联合包络动力学.md'
S62 = r'论文初稿/天行力与规范原理的物理来源：去中心化校准作为规范对称性与相干基态的基础.md'

# ==================== 正文 ====================
rep(S57,
    r'把芯停在中心（逃逸距离 $32$）按 $l_{\max} \approx 0.16\,w_a$ 外推需要 $w_a \gtrsim 47$，即凹口宽度接近全盒（$N = 64$）；',
    r'把芯停在中心（逃逸距离 $32$）按 $l_{\max} \approx 0.16\,w_a$ 外推需要 $w_a \gtrsim 200$，即凹口宽度约为全盒宽（$N = 64$）的三倍；')

rep(S59,
    r'Born 失效阈值 $n^{*}$ 为 $3.0\times10^{4}$ 至 $8.9\times10^{8}$',
    r'Born 失效阈值 $n^{*}$ 为 $3.0\times10^{4}$ 至 $4.3\times10^{8}$')

rep(S62, r'TeV 尺度约 $10^{-34}$', r'TeV 尺度约 $10^{-32}$')
print('---- 正文完成 ----')

# ==================== 修订记录 ====================
append_rec(r'修订记录/复合位错粒子的形态收束：宽度的波性侧承载、边界保护与锚核驻留判据-修订记录.md',
    [r'复合位错粒子的形态收束：宽度的波性侧承载、边界保护与锚核驻留判据', r'论文初稿/复合位错粒子的形态收束：宽度的波性侧承载、边界保护与锚核驻留判据'],
    N.join([
    r'- **2026-11-19 数学审查订正：锚核驻留外推解变量错误**（触发：全库逐篇数学审查，按 $l_{\max}\approx0.16w_a$ 复解）',
    r'    - §5.4 原写「逃逸距离 $32$ 按 $l_{\max}\approx0.16w_a$ 外推需要 $w_a\gtrsim47$」，解变量算错：由 $0.16w_a\ge32$ 得 $w_a\ge200$（用未舍入系数 $1.26/8$ 得 $203$）；反代 $0.16\times47=7.52<32$，与「逃逸距离 $32$」直接矛盾。就地更正为 $w_a\gtrsim200$、凹口宽约为全盒（$N=64$）三倍；负结论「局域锚核内驻不可达」不变',
    r'']))

append_rec(r'修订记录/多体薛定谔方程与交换统计：束缚振荡晶格的联合包络动力学-修订记录.md',
    [r'多体薛定谔方程与交换统计：束缚振荡晶格的联合包络动力学', r'论文初稿/多体薛定谔方程与交换统计：束缚振荡晶格的联合包络动力学'],
    N.join([
    r'- **2026-11-19 数学审查订正：Born 失效阈值上限漏 $4\pi^2$**（触发：全库逐篇数学审查，按本文 $R_2=4\pi^2n^5(m/m_P)^2$ 复算）',
    r'    - §4.2 原写电子 Born 失效阈值 $n^*$ 为 $3.0\times10^4$ 至 $8.9\times10^8$：下限自 $R_3=n^5(m/m_P)=1$ 得 $3.0\times10^4$（正确）；上限按 $R_2=1$、$R_2(n=1)=6.9\times10^{-44}$ 应为 $(1/6.9\times10^{-44})^{1/5}=4.3\times10^8$。文中 $8.9\times10^8$ 对应无 $4\pi^2$ 的 $R_2=n^5(m/m_P)^2$，比值 $(4\pi^2)^{1/5}\approx2.08$。就地更正上限为 $4.3\times10^8$',
    r'']))

append_rec(r'修订记录/天行力与规范原理的物理来源：去中心化校准作为规范对称性与相干基态的基础-修订记录.md',
    [r'天行力与规范原理的物理来源：去中心化校准作为规范对称性与相干基态的基础', r'论文初稿/天行力与规范原理的物理来源：去中心化校准作为规范对称性与相干基态的基础'],
    N.join([
    r'- **2026-11-19 数学审查订正：TeV 破坏幅度幂次**（触发：全库逐篇数学审查，按 $E^2$ 破坏律复算）',
    r'    - §5.2 原写「1 eV 光子破坏约 $10^{-56}$，TeV 尺度约 $10^{-34}$」，两数比 $10^{22}$ 与破坏律 $\propto E^2$ 要求的 $(10^{12})^2=10^{24}$ 差 $10^2$ 倍；按 $E_P=1.22\times10^{28}$ eV 独立算得 1 eV 为 $6.7\times10^{-57}$、1 TeV 为 $6.7\times10^{-33}\approx10^{-32}$。就地更正 TeV 值为 $\sim10^{-32}$，观测窗口结论不变',
    r'']))

print('==== ALL DONE ====')
