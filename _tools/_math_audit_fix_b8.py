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

S74 = r'论文初稿/序参量份额定理：Born规则、归一化与幺正性的系综推导.md'
S82 = r'论文初稿/手征性的几何本质与宇称不守恒：模态复结构与宇称自发破缺.md'
S83 = r'论文初稿/探测器与记录：从物侧输入到实验界.md'

# ==================== 正文 ====================
rep(S74,
    r'\|x+y\|^2 - \|x-y\|^2 + i\|x+iy\|^2 - i\|x-iy\|^2',
    r'\|x+y\|^2 - \|x-y\|^2 - i\|x+iy\|^2 + i\|x-iy\|^2')

rep(S82,
    r'在无质量极限下手征与螺旋度重合（右手螺旋度粒子即左手手征分量），有质量后分离。',
    r'在无质量极限下手征与螺旋度重合（右手螺旋度粒子属右手手征分量、左手螺旋度粒子属左手手征分量；反粒子则异号对应），有质量后分离。')

rep(S82,
    r'数学依据是 $CP^2$ 为 Kähler 流形，等距群保持其复结构，模态论文已用该等距群给出 $SU(3)$[2]；',
    r'数学依据是 $CP^2$ 为 Kähler 流形，其全等距群 $PU(3)\rtimes\mathbb{Z}_2$ 中只有恒等分支 $PU(3)$（全纯等距）保持复结构 $J$，反全纯分支把 $J$ 送到 $-J$；模态论文用的是 $PU(3)$ 这一支给出 $SU(3)$[2]；')

rep(S83,
    r'对论文值 $2.15$ 的相对偏差 $1.58\times10^{-5}$',
    r'对论文值 $2.15$ 的相对偏差 $1.88\times10^{-3}$（若参考值取 $2.146$ 则为 $1.58\times10^{-5}$，原文两口径混用，2026-11-19 数学审查订正）')
print('---- 正文完成 ----')

# ==================== 修订记录 ====================
append_rec(r'修订记录/序参量份额定理：Born规则、归一化与幺正性的系综推导-修订记录.md',
    [r'序参量份额定理：Born规则、归一化与幺正性的系综推导', r'论文初稿/序参量份额定理：Born规则、归一化与幺正性的系综推导'],
    N.join([
    r'- **2026-11-19 数学审查订正：极化恒等式虚部符号**（触发：全库逐篇数学审查，按本文 Dirac 内积约定复算）',
    r'    - §5.2 原写 $\langle x,y\rangle=\frac14(\|x+y\|^2-\|x-y\|^2+i\|x+iy\|^2-i\|x-iy\|^2)$，虚部两项符号与本文对第一变量共轭线性的 Dirac 约定相反：该约定下 $\|x+iy\|^2-\|x-iy\|^2=-4\mathrm{Im}\langle x,y\rangle$，原式给 $\overline{\langle x,y\rangle}$。数值反例 $x=1,y=i$：$\langle x,y\rangle=i$，原式给 $-i$。就地调换虚部两项符号（第一变量线性的数学约定才用原写法）；保范映射保内积模的下游结论不变',
    r'']))

append_rec(r'修订记录/手征性的几何本质与宇称不守恒：模态复结构与宇称自发破缺-修订记录.md',
    [r'手征性的几何本质与宇称不守恒：模态复结构与宇称自发破缺', r'论文初稿/手征性的几何本质与宇称不守恒：模态复结构与宇称自发破缺'],
    N.join([
    r'- **2026-11-19 数学审查订正：手征—螺旋度关系与 Kähler 等距定理**（触发：全库逐篇数学审查，核对标准场论/微分几何结果）',
    r'    - §3.2 原写「手征与螺旋度重合（右手螺旋度粒子即左手手征分量）」，与「重合」自相矛盾：无质量粒子为同号对应（右手螺旋度 $\leftrightarrow$ 右手手征 $\gamma_5=+1$），异号只对应反粒子（本文 §5.4 反中微子句正确）。就地补「粒子同号、反粒子异号」',
    r'    - §5.3 原写「$CP^2$ 为 Kähler 流形，等距群保持其复结构」，定理误用：全等距群为 $PU(3)\rtimes\mathbb{Z}_2$，反全纯分支（复共轭）把 $J\to-J$；只有恒等分支 $PU(3)$ 保持 $J$。就地更正为「$PU(3)$ 全纯等距保持 $J$」，实现 $SU(3)$ 的结论不变',
    r'']))

append_rec(r'修订记录/探测器与记录：从物侧输入到实验界-修订记录.md',
    [r'探测器与记录：从物侧输入到实验界', r'论文初稿/探测器与记录：从物侧输入到实验界'],
    N.join([
    r'- **2026-11-19 数学审查订正：门限读数相对偏差口径**（触发：全库逐篇数学审查，按本文闭式复算）',
    r'    - §4.2 原写「$G^*=2.145966$ 对论文值 $2.15$ 的相对偏差 $1.58\times10^{-5}$」：由 $G^*=\sqrt{2\ln10}=2.145966$ 复算，对 $2.15$ 的偏差为 $1.88\times10^{-3}$；$1.58\times10^{-5}$ 恰对应参考值 $2.146$（而文中只写 $2.15$）。就地写明两口径：对 $2.15$ 为 $1.88\times10^{-3}$、若取 $2.146$ 为 $1.58\times10^{-5}$，待核原文献真值',
    r'']))

print('==== ALL DONE ====')
